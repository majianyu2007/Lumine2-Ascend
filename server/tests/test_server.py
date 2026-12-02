"""Smoke-test for server.py: exercises _handle_chat directly (no HTTP)."""
import base64, os, sys, unittest
from pathlib import Path
from PIL import Image
import io
import torch
from fastapi import HTTPException

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ != "__main__" and not os.environ.get("MODEL_PATH"):
    raise unittest.SkipTest("test_server requires MODEL_PATH to load model weights")

from sash import server

server.init_engine()   # load weights, build and warm up the executor
from sash.server import _handle_chat, _do_reset, _state, _executor  # noqa: E402
from sash.special_tokens import ACTION_END_ID, IM_END_ID, NEWLINE_ID  # noqa: E402

_SCREENSHOT_DIR = Path(__file__).resolve().parent / "test_data" / "screenshots"
SCREENSHOTS = [
    _SCREENSHOT_DIR / "corridor.png",
    _SCREENSHOT_DIR / "room.png",
]

SYSTEM = (
    "You are a video game AI agent controlling a character in a 3D action game. "
    "Given a screenshot and the conversation history, output the single best next "
    "action as one short imperative sentence."
)

INSTRUCTIONS = [
    "What do you see? What is the best immediate action?",
    "Has the scene changed from before? What should you do next?",
    "Given what you have done so far, what is the logical next step?",
    "Are you making progress? What action continues the task?",
    "Given your action history, what should you do now?",
    "The previous actions brought you here. What is next?",
]


def _img_to_b64(path: Path) -> str:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _user_msg(img_b64: str, instruction: str) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": instruction},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        ],
    }


_cache_checks = 0   # turns on which the cache-vs-reply invariant was actually asserted


def run_session(n_turns: int, window: int, seed: int = 0):
    """Simulate the evaluation runner: send n_turns requests with a sliding window (--no-reasoning)."""
    global _cache_checks
    orig_reasoning = server._reasoning
    server._reasoning = False
    try:
        return _run_session_inner(n_turns, window, seed)
    finally:
        server._reasoning = orig_reasoning


def _run_session_inner(n_turns: int, window: int, seed: int = 0):
    global _cache_checks
    _do_reset()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pils       = [_img_to_b64(p) for p in SCREENSHOTS]
    sys_msg    = {"role": "system", "content": SYSTEM}
    history    = []   # list of (user_msg, asst_msg)
    results    = []

    for turn in range(n_turns):
        img_b64     = pils[turn % len(pils)]
        instruction = INSTRUCTIONS[turn % len(INSTRUCTIONS)]
        u_msg       = _user_msg(img_b64, instruction)

        # Sliding window: keep last `window` pairs.
        hist_window = history[-window:] if window > 0 else []
        flat_hist   = [m for pair in hist_window for m in pair]
        messages    = [sys_msg] + flat_hist + [u_msg]

        kv_before = _executor.kv_seq.item()
        reply, ex = _handle_chat(messages, max_tokens=32)
        kv_after  = _executor.kv_seq.item()

        history.append((u_msg, {"role": "assistant", "content": reply}))

        # The cache must hold exactly the tokens of the prefill plus the reply that was
        # returned — no speculative tokens sampled past the stop token, and nothing
        # returned that never got a row.  The one legitimate shortfall is the final
        # token, which the next prefill carries in (tail_unbacked).
        if not ex["n_evicted"]:
            _cache_checks += 1
            expected = ex["n_prefill_tok"] + ex["n_generated"] - int(ex["tail_unbacked"])
            assert kv_after - kv_before == expected, (
                f"turn {turn+1}: cache grew {kv_after - kv_before} but prefill "
                f"({ex['n_prefill_tok']}) + reply ({ex['n_generated']}) - unbacked tail "
                f"({int(ex['tail_unbacked'])}) = {expected}"
            )

        # turn_kv_counts is what _evict_one pops from, so it must account for every
        # token in the cache except the never-evicted system prefix.  This is the
        # invariant the deferred <|im_end|>\n has to preserve: those 2 tokens are
        # prefilled with turn N+1 but are credited back to turn N.
        booked = _state.system_prefix + sum(_state.turn_kv_counts)
        assert booked == _state.req.pos, (
            f"turn {turn+1}: turn_kv_counts sum to {booked} but req.pos is "
            f"{_state.req.pos} (system_prefix={_state.system_prefix}, "
            f"counts={list(_state.turn_kv_counts)})"
        )
        assert _state.req.pos == kv_after, (
            f"turn {turn+1}: req.pos {_state.req.pos} != kv_seq {kv_after}"
        )

        # Same invariant in M-RoPE space.  It has to hold separately: eviction rotates
        # retained keys by the position span, so a turn_rope_counts entry that does not
        # match what was actually encoded silently corrupts every key it spins back.
        booked_rope = _state.system_prefix + sum(_state.turn_rope_counts)
        assert booked_rope == _state.req.rope_pos, (
            f"turn {turn+1}: turn_rope_counts sum to {booked_rope} but req.rope_pos is "
            f"{_state.req.rope_pos} (counts={list(_state.turn_rope_counts)})"
        )
        # Each image turn compresses 880 image tokens into max(22, 40) = 40 positions.
        assert _state.req.rope_pos < _state.req.pos, (
            f"turn {turn+1}: rope_pos {_state.req.rope_pos} not below req.pos "
            f"{_state.req.pos} — image positions are not being compressed"
        )

        evicted = len(history) - 1 > window > 0
        print(
            f"  turn {turn+1:>2}  kv={kv_after:>5}  rope={_state.req.rope_pos:>5}  "
            f"cached_turns={len(_state.turn_kv_counts)}  "
            f"{'[evict]' if evicted else '       '}  "
            f"{reply[:50]}"
        )
        results.append(reply)

    return results


def check_image_preprocess():
    """The split CPU/GPU pipeline must be bit-identical to the HF processor.

    Not "close" — bit-identical.  Running the whole processor on GPU differs on
    0.040% of elements by at most 0.0078 and that alone moves the first token's
    distribution by KL 0.087, because the fp8 activation path amplifies tiny input
    perturbations.  Any tolerance here would hide exactly that class of change.
    """
    from sash import server
    for path in SCREENSHOTS:
        pil = Image.open(path).convert("RGB").resize((1280, 720), Image.LANCZOS)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=90)
        raw = buf.getvalue()

        pv, thw, nH, nW = server._image_preprocess(raw, True)
        ref = server._ip(images=[Image.open(io.BytesIO(raw)).convert("RGB")],
                         return_tensors="pt")
        ref_pv = ref["pixel_values"].to(pv.device, dtype=pv.dtype)

        assert thw.tolist() == ref["image_grid_thw"].tolist(), (
            f"{path.name}: grid {thw.tolist()} != HF {ref['image_grid_thw'].tolist()}"
        )
        assert pv.shape == ref_pv.shape, f"{path.name}: {pv.shape} != {ref_pv.shape}"
        assert torch.equal(pv, ref_pv), (
            f"{path.name}: pixel_values differ from the HF processor — "
            f"max|d|={(pv.float() - ref_pv.float()).abs().max():.3e}, "
            f"{(pv != ref_pv).float().mean()*100:.4f}% of elements"
        )
    print(f"  {len(SCREENSHOTS)} frames bit-identical to the HF processor")


def check_turn_tail_ids():
    """The carried close must not write <|im_end|> twice.

    <|im_end|> is a stop token, so a reply can end on one.  Adding the close's own
    copy on top of a carried tail that is already <|im_end|> would put it in the
    cache twice, which no KV-accounting assertion would catch — the counts stay
    self-consistent, only the content is wrong.
    """
    IM_END, NL, ACTION_END = IM_END_ID, NEWLINE_ID, ACTION_END_ID
    cases = [
        # (unbacked tail, reply ended with im_end) -> ids the next prefill writes
        ((None,       False), [IM_END, NL]),
        ((None,       True),  [NL]),
        ((ACTION_END, False), [ACTION_END, IM_END, NL]),
        ((IM_END,     True),  [IM_END, NL]),
    ]
    for (tail, closed), want in cases:
        got = _executor.turn_tail_ids(tail, closed)[0].tolist()
        assert got == want, f"turn_tail_ids({tail}, {closed}) = {got}, want {want}"
        assert got.count(IM_END) <= 1, f"duplicated <|im_end|>: {got}"
    print(f"  checked {len(cases)} close cases, no duplicated <|im_end|>")


def run_overflow():
    """A turn that will not fit must reset the episode and still be served.

    Squeezing _executor.max_len rather than reloading with a small MAX_LEN: the KV
    buffers stay full size, only the logical ceiling moves, which is exactly what a
    long session walks into.
    """
    real_max_len = _executor.max_len
    orig_reasoning = server._reasoning
    try:
        server._reasoning = False
        _do_reset()
        img_b64 = _img_to_b64(SCREENSHOTS[0])
        sys_msg = {"role": "system", "content": SYSTEM}
        history = []

        for turn in range(2):
            u_msg    = _user_msg(img_b64, INSTRUCTIONS[turn])
            messages = [sys_msg] + [m for pair in history for m in pair] + [u_msg]
            reply, _ = _handle_chat(messages, max_tokens=32)
            history.append((u_msg, {"role": "assistant", "content": reply}))
        warm_pos    = _state.req.pos
        warm_cached = len(_state.turn_kv_counts)
        print(f"  warm: req.pos={warm_pos}  cached_turns={warm_cached}")
        assert warm_cached == 2

        # Leave less headroom than one turn needs, the way a deep cycle does.
        _executor.max_len = warm_pos + 64
        u_msg    = _user_msg(img_b64, INSTRUCTIONS[2])
        messages = [sys_msg] + [m for pair in history for m in pair] + [u_msg]
        reply, extras = _handle_chat(messages, max_tokens=32)

        assert reply, "overflow turn returned an empty reply"
        assert extras["cold_start"], "overflow turn did not cold-start"
        assert len(_state.turn_kv_counts) == 1, (
            f"expected 1 cached turn after the overflow reset, "
            f"got {len(_state.turn_kv_counts)}"
        )
        assert _state.req.pos < warm_pos, (
            f"req.pos={_state.req.pos} did not drop below the pre-overflow "
            f"{warm_pos} — the episode was not dropped"
        )
        booked = _state.system_prefix + sum(_state.turn_kv_counts)
        assert booked == _state.req.pos, (
            f"after overflow reset: turn_kv_counts sum to {booked} but req.pos "
            f"is {_state.req.pos} (system_prefix={_state.system_prefix})"
        )
        print(f"  after overflow: req.pos={_state.req.pos}  "
              f"cached_turns={len(_state.turn_kv_counts)}  {reply[:50]}")

        # A request that cannot fit even from cold is still a hard error: resetting
        # again would only produce an infinite retry loop.
        _do_reset()
        _executor.max_len = 32   # below one image turn, so it cannot fit from cold
        try:
            _handle_chat([sys_msg, _user_msg(img_b64, INSTRUCTIONS[3])], max_tokens=32)
        except HTTPException as exc:
            assert exc.status_code == 507, f"expected 507, got {exc.status_code}"
            print(f"  unservable request still raises 507: {str(exc.detail)[:60]}…")
        else:
            raise AssertionError("a request larger than max_len did not raise 507")
    finally:
        _executor.max_len = real_max_len
        server._reasoning = orig_reasoning
        _do_reset()


def check_async_sash_bit_exact_parity():
    """Verify reasoning-mode async compaction parity and reasoning_context image stripping.

    Clean GDN rewind + cached-vision R_new prefill + action-window sliding +
    sawtooth clear on each thought must be 100% bit-exact between ASYNC_CONTEXT_COMPACT=0
    (fresh ViT) and ASYNC_CONTEXT_COMPACT=1 (cached vision_embeds), and
    include_reasoning_context responses must stay < 8 KiB with image_ref
    placeholders unless ALLOW_CONTEXT_IMAGE_ECHO=1.
    """
    from fastapi.testclient import TestClient

    orig_reasoning = server._reasoning
    orig_rounds = server._reasoning_history_rounds
    orig_force = server._force_thinking_steps
    orig_window = server._action_window_frames
    orig_idle = server._idle_secs
    orig_async_ctx = os.environ.get("ASYNC_CONTEXT_COMPACT")
    orig_echo_env = os.environ.get("ALLOW_CONTEXT_IMAGE_ECHO")

    pils = [_img_to_b64(p) for p in SCREENSHOTS]
    prompt_path = Path(__file__).resolve().parents[1] / "sash" / "assets" / "default_prompt.txt"
    rs_system = (
        prompt_path.read_text(encoding="utf-8")
        .replace("<thinking_mode>", "Adaptive Thinking")
        .replace("<instruction>", "向前移动并观察四周。")
    )
    sys_msg = {"role": "system", "content": rs_system}

    def _snapshot_state():
        server._drain_pending_context_compact()
        torch.cuda.synchronize()
        kv_seq = int(_executor.kv_seq.item())
        mtp_seq = int(_executor.mtp_seq.item())
        assert kv_seq == _state.req.pos, f"kv_seq {kv_seq} != req.pos {_state.req.pos}"
        assert mtp_seq == getattr(_executor, "_mtp_seq_cpu", mtp_seq)
        convs, rec_ins = _executor._gdn_state_tensors()
        kv_bytes = _executor.kv_backend.snapshot_state(_executor, kv_seq)
        return {
            "kv_seq": kv_seq,
            "req_pos": _state.req.pos,
            "rope_pos": _state.req.rope_pos,
            "mtp_seq": mtp_seq,
            "reasoning_prefix_turns": int(_state.reasoning_prefix_turns),
            "turn_kv_counts": list(_state.turn_kv_counts),
            "turn_rope_counts": list(_state.turn_rope_counts),
            "turn_mtp_counts": list(_state.turn_mtp_counts),
            "spec_seed": _executor.spec_seed.detach().clone().cpu(),
            "spec_counter": _executor.spec_counter.detach().clone().cpu(),
            "conv": [c.detach().clone().cpu() for c in convs],
            "rec_in": [r.detach().clone().cpu() for r in rec_ins],
            "kv": kv_bytes,
            "mtp_kc": _executor.mtp_kc[:, :mtp_seq].detach().clone().cpu(),
            "mtp_vc": _executor.mtp_vc[:, :mtp_seq].detach().clone().cpu(),
        }

    def _run_rs_http(async_flag: str, allow_cached_vision: bool = True):
        os.environ["ASYNC_CONTEXT_COMPACT"] = async_flag
        os.environ.pop("ALLOW_CONTEXT_IMAGE_ECHO", None)
        orig_tok_pair = server._tokenise_turn_pair
        if not allow_cached_vision:
            def _no_cache_tok_pair(user_msg, assistant_content, cached_vision=None):
                return orig_tok_pair(user_msg, assistant_content, cached_vision=None)
            server._tokenise_turn_pair = _no_cache_tok_pair
        try:
            with TestClient(server.app) as client:
                assert client.post("/reset").status_code == 200
                torch.manual_seed(202605)
                torch.cuda.manual_seed_all(202605)
                _executor.spec_seed.fill_(202605)
                _executor.spec_counter.zero_()
                replies = []
                prompt_toks = []
                snapshots_before_turn = []
                for turn in range(10):
                    payload = {
                        "messages": [sys_msg, _user_msg(pils[turn % len(pils)], INSTRUCTIONS[turn % len(INSTRUCTIONS)])],
                        "max_tokens": 256,
                        "include_reasoning_context": True,
                    }
                    resp = client.post("/v1/chat/completions", json=payload)
                    assert resp.status_code == 200, resp.text
                    raw_bytes = resp.content
                    assert len(raw_bytes) < 8192, (
                        f"turn {turn}: include_reasoning_context payload {len(raw_bytes)}B >= 8192B"
                    )
                    assert b"data:image" not in raw_bytes, f"turn {turn}: leaked base64 image in response"
                    data = resp.json()
                    replies.append(data["choices"][0]["message"]["content"])
                    prompt_toks.append(data["usage"]["prompt_tokens"])
                    snapshots_before_turn.append(data["reasoning_context"])
                h_resp = client.get("/health")
                assert h_resp.status_code == 200
                h = h_resp.json()
                for req_key in (
                    "mtp_post_norm", "mtp_local_prefill", "mtp_local_max_tokens",
                    "phase_adaptive_draft", "action_grammar", "reasoning_temp",
                    "reasoning_top_p", "action_temp", "action_top_p", "async_context_compact",
                ):
                    assert req_key in h, f"Missing /health key: {req_key}"
                assert h["reasoning"] is True
                assert h["async_context_compact"] == (async_flag == "1")
                assert h["kv_seq"] == h["req_pos"]
                assert h["reasoning_rounds"] == 2, f"Expected 2 retained reasoning rounds, got {h['reasoning_rounds']}"
                assert any(s["history"] for s in snapshots_before_turn), (
                    "Expected non-empty image_ref history in reasoning_context"
                )
                for post_think_turn in (3, 6, 9):
                    assert prompt_toks[post_think_turn] < 220, (
                        f"Turn {post_think_turn} after thought prefilled {prompt_toks[post_think_turn]} tok "
                        f"(expected single observation only)"
                    )
                if h.get("tp_size", 1) == 2:
                    assert h.get("tp2_consensus_ok") is True, f"TP2 consensus failed: {h}"
                os.environ["ALLOW_CONTEXT_IMAGE_ECHO"] = "1"
                resp_echo = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [sys_msg, _user_msg(pils[0], INSTRUCTIONS[0])],
                        "max_tokens": 24,
                        "include_reasoning_context": True,
                        "include_reasoning_context_images": True,
                    },
                )
                assert resp_echo.status_code == 200
                assert b"image_url" in resp_echo.content
                return replies, _snapshot_state(), h
        finally:
            server._tokenise_turn_pair = orig_tok_pair

    try:
        server._reasoning = True
        server._reasoning_history_rounds = 2
        server._force_thinking_steps = 3
        # Two action frames follow each forced thought, so every segment slides once.
        server._action_window_frames = 2
        server._idle_secs = 3600.0

        replies_sync, state_sync, health_sync = _run_rs_http("0", allow_cached_vision=False)
        replies_async, state_async, health_async = _run_rs_http("1", allow_cached_vision=True)

        assert not health_sync["async_context_compact"]
        assert health_async["async_context_compact"]
        assert replies_sync == replies_async, (
            f"reasoning sync vs async replies diverged:\n  sync={replies_sync}\n  async={replies_async}"
        )
        for field in (
            "kv_seq", "req_pos", "rope_pos", "mtp_seq", "reasoning_prefix_turns",
            "turn_kv_counts", "turn_rope_counts", "turn_mtp_counts",
        ):
            assert state_sync[field] == state_async[field], (
                f"reasoning sync vs async {field} differed: {state_sync[field]} != {state_async[field]}"
            )
        assert torch.equal(state_sync["spec_seed"], state_async["spec_seed"]), "spec_seed diverged"
        assert torch.equal(state_sync["spec_counter"], state_async["spec_counter"]), "spec_counter diverged"
        for idx, (c0, c1) in enumerate(zip(state_sync["conv"], state_async["conv"])):
            assert torch.equal(c0, c1), f"GDN conv layer {idx} diverged"
        for idx, (r0, r1) in enumerate(zip(state_sync["rec_in"], state_async["rec_in"])):
            assert torch.equal(r0, r1), f"GDN rec_in layer {idx} diverged"
        for idx, ((k0, v0), (k1, v1)) in enumerate(zip(state_sync["kv"], state_async["kv"])):
            assert torch.equal(k0, k1), f"K cache layer {idx} diverged"
            assert torch.equal(v0, v1), f"V cache layer {idx} diverged"
        assert torch.equal(state_sync["mtp_kc"], state_async["mtp_kc"]), "MTP K cache diverged"
        assert torch.equal(state_sync["mtp_vc"], state_async["mtp_vc"]), "MTP V cache diverged"
        print("  10-turn reasoning HTTP (clean GDN rewind + cached vision) bit-exact between ASYNC_CONTEXT_COMPACT=0 and 1")
    finally:
        server._drain_pending_context_compact()
        server._reasoning = orig_reasoning
        server._reasoning_history_rounds = orig_rounds
        server._force_thinking_steps = orig_force
        server._action_window_frames = orig_window
        server._idle_secs = orig_idle
        if orig_async_ctx is None:
            os.environ.pop("ASYNC_CONTEXT_COMPACT", None)
        else:
            os.environ["ASYNC_CONTEXT_COMPACT"] = orig_async_ctx
        if orig_echo_env is None:
            os.environ.pop("ALLOW_CONTEXT_IMAGE_ECHO", None)
        else:
            os.environ["ALLOW_CONTEXT_IMAGE_ECHO"] = orig_echo_env
        _do_reset()


def main():
    print("=== window=inf (no eviction) ===")
    # Long enough to hit the range of stop positions within a T=4 step: whether the
    # stop token lands on an accepted draft (tokens sampled past it must be dropped)
    # or on the freshly sampled tail (nothing to drop, the token is carried instead).
    r_inf = run_session(n_turns=20, window=99)
    print()

    print("=== window=2 ===")
    r_2 = run_session(n_turns=6, window=2)
    print()

    print("=== window=1 ===")
    r_1 = run_session(n_turns=4, window=1)
    print()

    # Sampling is stochastic (_gumbel_argmax) and manual_seed does not fully pin it
    # across sessions, so replies are NOT comparable across configs — the per-turn
    # KV bookkeeping asserts in run_session are the real regression check.  What is
    # checkable here is that a windowed session keeps the cache bounded.
    bound = _state.system_prefix + 2 * 950
    assert _state.req.pos <= bound, (
        f"window=1 session left req.pos={_state.req.pos}, expected <= {bound}"
    )
    assert _cache_checks >= 20, (
        f"cache-vs-reply invariant only asserted on {_cache_checks} turns — eviction "
        f"skipped too many for this to be meaningful"
    )
    print(f"PASS: cache holds exactly the returned reply on {_cache_checks} turns")
    print(f"PASS: KV bookkeeping consistent across {len(r_inf) + len(r_2) + len(r_1)} turns")
    print(f"PASS: windowed session bounded (req.pos={_state.req.pos} <= {bound})")

    print("\n=== image preprocessing ===")
    check_image_preprocess()
    print("PASS: preprocessing bit-identical to the checkpoint's processor")

    print("\n=== turn close ===")
    check_turn_tail_ids()
    print("PASS: carried close never duplicates <|im_end|>")

    print("\n=== overflow recovery ===")
    run_overflow()
    print("PASS: overflow resets the episode and serves the turn")

    print("\n=== async reasoning compaction ===")
    check_async_sash_bit_exact_parity()
    print("PASS: async reasoning bit-exact & include_reasoning_context < 8 KiB")


if __name__ == "__main__":
    main()
