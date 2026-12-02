"""CPU regressions for the decode format guard: thought and action checks, rollback,
retries and buffered streaming.

server.py runs on CPU fakes (see server_harness); nothing loads model weights.
"""
import asyncio
import copy
import json
from pathlib import Path
import re
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.protocol.action_validation import MAX_MOUSE_DELTA, MAX_WHEEL_DELTA, validate_action_reply
from sash.special_tokens import (
    ACTION_END_ID,
    ACTION_START_ID,
    IM_END_ID,
    THOUGHT_END_ID,
    THOUGHT_START_ID,
)
from tests.server_harness import load_server

ACTION = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"


def thought(text, action=ACTION):
    return "<|thought_start|>" + text + "<|thought_end|>" + action


UNCLOSED = "<|thought_start|>unfinished plan" + ACTION
EMPTY = thought("  ")


def load_server_functions(*names):
    ns = load_server()
    missing = [name for name in names if name not in ns]
    if missing:
        raise AssertionError(f"Missing server function: {missing}")
    ns.update(
        _action_format_guard_enabled=lambda: True,
        _max_decode_retries=lambda: 8,
        _min_action_tokens=lambda: 6,
        # Context-compaction hooks; exercised by test_reasoning_cache.
        _trim_mtp_cache=lambda: False,
        _drain_pending_context_compact_locked=lambda: None,
    )
    return ns


class Scalar(int):
    def item(self):
        return int(self)

    def __add__(self, other):
        return Scalar(int(self) + other)


class FakeExecutor:
    """An append-only KV prefix with mutable GDN state and logical cursors."""

    def __init__(self, replies):
        self.replies = replies
        self.runs = []
        self.snapshots = []
        self.restores = []
        self.kv_seq = Scalar(10)
        self.mtp_seq = Scalar(3)
        self.gdn = [1, 2, 3]
        self.tail_unbacked = False
        self.rng_draws = 0

    def set_action_only(self, enabled):
        self.action_only = enabled

    def current_state(self, req):
        return dict(pos=req.pos, rope_pos=req.rope_pos, kv_seq=self.kv_seq,
                    mtp_seq=self.mtp_seq, gdn=list(self.gdn),
                    tail_unbacked=self.tail_unbacked)

    def snapshot_decode_start(self, req):
        snapshot = self.current_state(req)
        self.snapshots.append(copy.deepcopy(snapshot))
        return snapshot

    def restore_decode_start(self, req, snapshot):
        self.restores.append(copy.deepcopy(snapshot))
        req.pos = snapshot["pos"]
        req.rope_pos = snapshot["rope_pos"]
        self.kv_seq = snapshot["kv_seq"]
        self.mtp_seq = snapshot["mtp_seq"]
        self.gdn[:] = snapshot["gdn"]
        self.tail_unbacked = snapshot["tail_unbacked"]

    def run(self, req, first_tok, draft, max_new_tokens):
        attempt = len(self.runs)
        if attempt >= len(self.replies):
            raise AssertionError("A passing candidate was unexpectedly retried")
        self.runs.append(dict(first_tok=first_tok, draft=draft,
                              max_new_tokens=max_new_tokens,
                              state=self.current_state(req)))
        count = attempt + 2
        req.pos += count
        req.rope_pos += count
        self.kv_seq += count
        self.mtp_seq += count
        self.gdn[:] = [100 + attempt] * 3
        self.tail_unbacked = True
        self.rng_draws += 1  # Deliberately absent from the restored checkpoint.
        return [attempt] * count, 0.5 + attempt / 10, count

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens is False
        return self.replies[tokens[0]]


class _ProtocolTokenizer:
    def __init__(self):
        self.ids = {
            "<|action_start|>": ACTION_START_ID,
            "<|action_end|>": ACTION_END_ID,
            "<|thought_start|>": THOUGHT_START_ID,
            "<|thought_end|>": THOUGHT_END_ID,
            "<|im_end|>": IM_END_ID,
        }
        self.pieces = {tok: piece for piece, tok in self.ids.items()}

    def encode(self, text, add_special_tokens=False):
        out = []
        for piece in re.findall(r"<\|[^>]+\|>|.", text, re.DOTALL):
            if piece not in self.ids:
                tok = len(self.ids) + 100
                self.ids[piece] = tok
                self.pieces[tok] = piece
            out.append(self.ids[piece])
        return out

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.pieces[t] for t in tokens)

    def convert_tokens_to_ids(self, marker):
        return self.encode(marker)[0]


class _ReplayExecutor(FakeExecutor):
    def __init__(self, replies, tokenizer):
        super().__init__(replies)
        self.tokenizer = tokenizer
        self.cache = [0] * 10
        self.prefills = []
        self.set_action_only = Mock()
        self.active_checkpoint = None

    def snapshot_decode_start(self, req):
        ckpt = super().snapshot_decode_start(req)
        ckpt["cache"] = self.cache[:]
        self.active_checkpoint = ckpt
        return ckpt

    def restore_decode_start(self, req, checkpoint):
        if checkpoint is not self.active_checkpoint:
            raise AssertionError("Tried to restore invalidated checkpoint")
        super().restore_decode_start(req, checkpoint)
        self.cache = checkpoint["cache"][:]

    def prefill(self, req, ids):
        prefix = list(ids[0])
        self.prefills.append(prefix)
        self.cache.extend(prefix)
        req.pos += len(prefix)
        req.rope_pos += len(prefix)
        self.kv_seq += len(prefix)
        self.gdn = [200] * 3
        self.active_checkpoint = None
        return None, None

    def run(self, req, first_tok, draft, max_new_tokens):
        attempt = len(self.runs)
        _, rate, steps = super().run(req, first_tok, draft, max_new_tokens)
        tokens = self.tokenizer.encode(self.replies[attempt])
        assert len(tokens) <= max_new_tokens
        correction = len(tokens) - 1 - (attempt + 2)
        req.pos += correction
        req.rope_pos += correction
        self.kv_seq += correction
        self.cache.extend(tokens[:-1])
        return tokens, rate, steps


def _setup_replay(replies, reasoning=True, max_retries=8):
    ns, state, _, forced = DecodeGuardTests.setup_case(replies, reasoning=reasoning)
    tok = _ProtocolTokenizer()
    ex = _ReplayExecutor(replies, tok)
    ns.update(
        _executor=ex,
        _processor=SimpleNamespace(tokenizer=tok),
        torch=SimpleNamespace(tensor=lambda v, **kw: v, long="long"),
        DEVICE="cpu",
        _max_decode_retries=lambda: max_retries,
    )
    return ns, state, ex, forced


class FakeRequest:
    """The two members of starlette's Request that chat_completions reads."""

    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")
        self.headers = {}

    async def body(self):
        return self._raw


class DecodeGuardTests(unittest.TestCase):
    @staticmethod
    def setup_case(replies, reasoning=True, extra_functions=()):
        ns = load_server_functions("_decode_with_format_guard", *extra_functions)
        state = SimpleNamespace(req=SimpleNamespace(pos=10, rope_pos=20),
                                history=[{"role": "assistant", "content": "kept"}],
                                turn_kv_counts=[4, 6], turn_rope_counts=[9, 11],
                                turn_mtp_counts=[1, 2], total_turns=2,
                                episode_turns=2, steps_since_thinking=8)
        executor = FakeExecutor(replies)
        forced_token = object()
        ns.update(_executor=executor, _state=state, _reasoning=reasoning,
                  _processor=SimpleNamespace(tokenizer=SimpleNamespace(decode=executor.decode)),
                  _sample_first_token=Mock(return_value=forced_token),
                  _emit=Mock(), _do_reset=Mock(), _record_history=Mock())
        return ns, state, executor, forced_token

    def test_malformed_thoughts_retry_from_the_restored_decode_start(self):
        replies = [UNCLOSED, EMPTY, thought("向前走")]
        ns, state, executor, forced_token = self.setup_case(replies)
        before = copy.deepcopy(vars(state))
        first_token, draft = object(), object()
        tokens, rate, steps, reply, info = ns["_decode_with_format_guard"](
            first_token, draft, 64)
        self.assertEqual(reply, replies[-1])
        self.assertEqual((tokens, rate, steps), ([2] * 4, 0.7, 4))
        self.assertEqual((info["retries"], info["thought_retries"], info["action_retries"]), (2, 2, 0))
        self.assertEqual(info["rejected_tokens"], 5)
        self.assertTrue(info["accepted"])
        self.assertEqual(len(executor.snapshots), 1)
        self.assertEqual(executor.restores, executor.snapshots * 2)
        self.assertEqual([run["state"] for run in executor.runs], executor.snapshots * 3)
        self.assertEqual([run["max_new_tokens"] for run in executor.runs], [64] * 3)
        self.assertIs(executor.runs[0]["first_tok"], first_token)
        self.assertIs(executor.runs[0]["draft"], draft)
        for run in executor.runs[1:]:
            self.assertIs(run["first_tok"], forced_token)
            self.assertIsNone(run["draft"])
        self.assertEqual(ns["_sample_first_token"].call_count, 2)
        for call in ns["_sample_first_token"].call_args_list:
            self.assertTrue(call.kwargs["force_thinking"])
        self.assertEqual(executor.rng_draws, 3)
        self.assertEqual((state.req.pos, state.req.rope_pos, executor.kv_seq,
                          executor.mtp_seq), (14, 24, 14, 7))
        self.assertEqual(executor.gdn, [102] * 3)
        self.assertTrue(executor.tail_unbacked)
        self.assertEqual({key: value for key, value in vars(state).items() if key != "req"},
                         {key: value for key, value in before.items() if key != "req"})
        ns["_do_reset"].assert_not_called()
        ns["_record_history"].assert_not_called()
        events = [call.args[0] for call in ns["_emit"].call_args_list]
        self.assertEqual([event["event"] for event in events], ["thought_format_retry"] * 2)
        self.assertEqual([event["reason"] for event in events], ["incomplete_thought", "empty_thought"])
        self.assertEqual([event["retry"] for event in events], [1, 2])
        self.assertEqual([event["n_generated"] for event in events], [2, 3])

    def test_action_response_cannot_bypass_previously_failed_thought(self):
        ns, _, executor, _ = self.setup_case([UNCLOSED, ACTION, thought("ok")])
        _, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, 32)
        self.assertEqual(reply, thought("ok"))
        self.assertEqual(info["retries"], 2)
        self.assertEqual(len(executor.restores), 2)
        events = [call.args[0] for call in ns["_emit"].call_args_list]
        self.assertEqual(events[1]["reason"], "missing_thought")

    def test_ordinary_action_response_does_not_force_reasoning(self):
        ns, _, executor, _ = self.setup_case([ACTION])
        _, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, 32)
        self.assertEqual(reply, ACTION)
        self.assertEqual(info["retries"], 0)
        self.assertEqual(executor.restores, [])
        ns["_sample_first_token"].assert_not_called()

    def test_thoughts_in_any_language_pass(self):
        for text in ("English only", "中文", "mixed 中文 123"):
            with self.subTest(text=text):
                ns, _, executor, _ = self.setup_case([thought(text)])
                _, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, 16)
                self.assertEqual(reply, thought(text))
                self.assertEqual((info["accepted"], info["retries"]), (True, 0))
                self.assertEqual(executor.restores, [])
                ns["_emit"].assert_not_called()

    def test_disabled_action_guard_skips_every_check(self):
        ns, _, executor, _ = self.setup_case([UNCLOSED])
        ns["_action_format_guard_enabled"] = lambda: False
        _, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, 16)
        self.assertEqual(reply, UNCLOSED)
        self.assertIsNone(info)
        self.assertEqual(executor.snapshots, [])

    def test_full_turn_prefills_once_and_books_only_accepted_attempt(self):
        replies = [UNCLOSED, EMPTY, thought("ok now")]
        ns, state, executor, _ = self.setup_case(
            replies, extra_functions=("_prefill_and_decode", "_run_turn", "_record_thinking_result"))
        state.system_prefix = 0
        state.pending_close = False
        state.pending_tail = None
        state.pending_closed_by_reply = False
        original_history = copy.deepcopy(state.history)
        executor._slot_accept_rates = [0.1, 0.2, 0.3]
        messages = [{"role": "user", "content": "current frame"}]
        ids = SimpleNamespace(shape=(1, 7))
        logits, draft = object(), object()
        events = [SimpleNamespace(record=Mock(), elapsed_time=Mock(return_value=1.0))
                  for _ in range(5)]

        def prefill(prepared, prompt_ids, pv, thw):
            self.assertIs(prepared, messages)
            self.assertIs(prompt_ids, ids)
            state.req.pos += 7
            state.req.rope_pos += 5
            executor.kv_seq += 7
            return logits, draft

        ns.update(_ev=events, THOUGHT_START_ID=2, IM_END_ID=-1, STOP_IDS=(-1,),
                  torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock())),
                  _prepare_chat=Mock(return_value=(messages, [], None, 0, False)),
                  _snapshot_reasoning_context=Mock(return_value={"history": []}),
                  _should_force_thinking=Mock(return_value=False),
                  _tokenise=Mock(return_value=(ids, None, None)),
                  _pending_prefix_len=Mock(return_value=0),
                  _prepend_pending_close=lambda value: value,
                  _check_capacity=Mock(),
                  _prefill_reasoning=Mock(side_effect=prefill),
                  _account_pending_close=Mock(side_effect=lambda kv, rope, carried: (kv, rope)))
        reply, extras = ns["_run_turn"](messages, 64, 1.5)
        self.assertEqual(reply, replies[-1])
        ns["_prepare_chat"].assert_called_once_with(messages)
        ns["_tokenise"].assert_called_once_with(messages, [])
        ns["_prefill_reasoning"].assert_called_once()
        ns["_check_capacity"].assert_called_once_with(74)
        self.assertEqual(len(executor.runs), 3)
        self.assertEqual(len(executor.snapshots), 1)
        self.assertEqual([run["state"]["pos"] for run in executor.runs], [17] * 3)
        self.assertEqual([run["state"]["rope_pos"] for run in executor.runs], [25] * 3)
        self.assertEqual(state.turn_kv_counts, [4, 6, 11])
        self.assertEqual(state.turn_rope_counts, [9, 11, 9])
        self.assertEqual(state.turn_mtp_counts, [1, 2, 4])
        self.assertEqual((state.req.pos, state.req.rope_pos, executor.mtp_seq), (21, 29, 7))
        self.assertEqual((state.total_turns, state.episode_turns), (3, 3))
        self.assertEqual(state.steps_since_thinking, 0)
        self.assertEqual(state.history, original_history)
        self.assertTrue(state.pending_close)
        self.assertEqual(state.pending_tail, 2)
        self.assertFalse(state.pending_closed_by_reply)
        self.assertEqual((extras["n_generated"], extras["n_prefill_tok"]), (4, 7))
        self.assertEqual(extras["decode_guard"]["retries"], 2)
        self.assertEqual(extras["decode_guard"]["rejected_tokens"], 5)
        self.assertTrue(extras["started_thinking"])
        self.assertEqual(extras["steps_since_thinking"], 0)
        ns["_do_reset"].assert_not_called()
        ns["_record_history"].assert_not_called()


class BufferedStreamingTests(unittest.TestCase):
    def test_rejected_tokens_never_stream_and_history_is_published_once(self):
        rejected, accepted = UNCLOSED, thought("good plan")
        ns, state, executor, _ = DecodeGuardTests.setup_case(
            [rejected, accepted], extra_functions=("_stream_checked_reasoning", "_stream_chat_sync"))
        lock = threading.Lock()
        order = []
        user = {"role": "user", "content": "current frame"}
        messages = [{"role": "system", "content": "system"}, user]
        state.system_prefix = 2

        def handle(received, max_tokens, parse_ms, action_only=False):
            self.assertTrue(lock.locked())
            self.assertIs(received, messages)
            self.assertEqual((max_tokens, parse_ms), (32, 1.5))
            tokens, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, max_tokens)
            state.total_turns += 1
            state.episode_turns += 1
            order.append("accepted")
            return reply, dict(pos_before=10, image_wh=None, n_prefill_tok=7,
                               n_generated=len(tokens), decode_guard=info,
                               reasoning_context={"image_payload": "do not log"})

        def record(current_user, reply):
            self.assertIs(current_user, user)
            self.assertEqual(reply, accepted)
            state.history.extend([current_user, {"role": "assistant", "content": reply}])
            order.append("history")

        def advance():
            order.append("advance")
            return False

        ns.update(_inference_lock=lock, _handle_chat=Mock(side_effect=handle),
                  _record_history=Mock(side_effect=record),
                  _advance_context_window=Mock(side_effect=advance))
        stream = ns["_stream_chat_sync"](messages, 32, "chat-1", "test-model", 1.5)
        first = next(stream)
        self.assertTrue(lock.locked())
        self.assertEqual(order, ["accepted", "history", "advance"])
        chunks = [first, *stream]
        self.assertFalse(lock.locked())
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[-1], b"data: [DONE]\n\n")
        payloads = [json.loads(chunk.decode()[6:]) for chunk in chunks[:-1]]
        content = "".join(item["choices"][0]["delta"].get("content", "") for item in payloads)
        self.assertEqual(content, accepted)
        self.assertNotIn("unfinished", content)
        self.assertEqual(payloads[-1]["usage"], dict(prompt_tokens=7, completion_tokens=3, total_tokens=10))
        self.assertEqual(payloads[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual((state.total_turns, state.episode_turns), (3, 3))
        self.assertEqual(len(state.history), 3)
        ns["_handle_chat"].assert_called_once()
        ns["_record_history"].assert_called_once()
        ns["_advance_context_window"].assert_called_once()
        requests = [call.args[0] for call in ns["_emit"].call_args_list
                    if call.args[0]["event"] == "request"]
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0]["stream_buffered"])
        self.assertEqual(requests[0]["decode_guard"]["retries"], 1)
        self.assertNotIn("reasoning_context", requests[0])

    def test_all_modes_buffer_before_streaming(self):
        for reasoning in (True, False):
            with self.subTest(reasoning=reasoning):
                ns = load_server_functions("_stream_chat_sync")
                lock = threading.Lock()
                checked = Mock(return_value=iter([b"checked"]))
                ns.update(_reasoning=reasoning,
                          _inference_lock=lock, _executor=SimpleNamespace(set_action_only=Mock()),
                          _stream_checked_reasoning=checked, HTTPException=RuntimeError)
                self.assertEqual(list(ns["_stream_chat_sync"]([], 32, "chat-1", "test-model")), [b"checked"])
                self.assertFalse(lock.locked())
                checked.assert_called_once()


class ActionRetryTests(unittest.TestCase):
    def test_wheel_121_and_dx_10001_rejected_while_bounds_accepted(self):
        validate_action_reply(f"<|action_start|>-{MAX_MOUSE_DELTA} {MAX_MOUSE_DELTA} -{MAX_WHEEL_DELTA}<|action_sep|>W<|action_end|>")
        validate_action_reply(f"<|action_start|>{MAX_MOUSE_DELTA} -{MAX_MOUSE_DELTA} {MAX_WHEEL_DELTA}<|action_sep|>LMB Shift<|action_end|>")
        for bad in (
            "<|action_start|>0 0 121<|action_sep|>W<|action_end|>",
            "<|action_start|>0 0 -121<|action_sep|>W<|action_end|>",
            "<|action_start|>10001 0 0<|action_sep|>W<|action_end|>",
            "<|action_start|>0 -10001 0<|action_sep|>W<|action_end|>",
            "<|action_start|>0 0 0<|action_sep|>NOT_A_KEY<|action_end|>",
            "<|action_start|>0 0 0<|action_sep|>W<|action_end|>trailing",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_action_reply(bad)

    def test_thought_preserving_retry_on_wheel_121_and_dx_10001(self):
        for bad_action in (
            "<|action_start|>0 0 121<|action_sep|>W<|action_end|>",
            "<|action_start|>10001 0 0<|action_sep|>W<|action_end|>",
        ):
            with self.subTest(bad_action=bad_action):
                ns, state, ex, _ = _setup_replay([thought("保留有效思考", bad_action), ACTION])
                tokens, _, _, reply, info = ns["_decode_with_format_guard"](object(), None, 64)
                self.assertEqual(reply, thought("保留有效思考"))
                self.assertEqual(info["action_retries"], 1)
                self.assertEqual(info["retries"], 1)
                prefix = ns["_processor"].tokenizer.encode("<|thought_start|>保留有效思考<|thought_end|>")
                self.assertEqual(ex.prefills, [prefix])
                self.assertEqual(ex.cache, [0] * 10 + tokens[:-1])
                self.assertEqual(state.req.pos, 10 + len(tokens) - 1)
                self.assertEqual([c.args for c in ex.set_action_only.call_args_list], [(True,), (False,)])
                ns["_sample_first_token"].assert_called_once_with(None, action_only=True)

    def test_bounded_retry_cap_prevents_infinite_loop_and_cleans_up(self):
        bad = thought("保留有效思考", "<|action_start|>0 0 121<|action_sep|>W<|action_end|>")
        bad_suffix = "<|action_start|>10001 0 0<|action_sep|>W<|action_end|>"
        ns, _, ex, _ = _setup_replay([bad, bad_suffix, bad_suffix, bad_suffix], max_retries=2)
        with self.assertRaisesRegex(RuntimeError, "Exceeded max decode retries"):
            ns["_decode_with_format_guard"](object(), None, 64)
        self.assertEqual(len(ex.runs), 3)  # 1 initial + 2 retries max
        ns["_do_reset"].assert_called_once_with(source="decode_retry_exhausted")
        self.assertEqual([c.args for c in ex.set_action_only.call_args_list], [(True,), (False,)])

    def test_retry_exhaustion_without_retained_thought_still_resets_state(self):
        bad_action = "<|action_start|>0 0 121<|action_sep|>W<|action_end|>"
        ns, _, ex, _ = _setup_replay([bad_action, bad_action, bad_action], max_retries=2)
        with self.assertRaisesRegex(RuntimeError, "Exceeded max decode retries"):
            ns["_decode_with_format_guard"](object(), None, 64)
        self.assertEqual(len(ex.runs), 3)
        ns["_do_reset"].assert_called_once_with(source="decode_retry_exhausted")

    def test_max_tokens_1_short_circuits_retries_and_preserves_clean_next_turn(self):
        """max_tokens=1 (normal & action_only) must not return HTTP 500 or corrupt the next turn."""
        for mode_name, action_only, first_reply, force_thought in (
            ("normal_action", False, "<|action_start|>", False),
            ("normal_guarded_thought", False, "<|thought_start|>", True),
            ("action_only", True, "<|action_start|>", True),
        ):
            with self.subTest(mode=mode_name):
                tok = _ProtocolTokenizer()
                from fastapi import HTTPException
                state = SimpleNamespace(
                    req=SimpleNamespace(pos=0, rope_pos=0),
                    history=[],
                    system_prefix=0,
                    system_prompt=None,
                    turn_kv_counts=[],
                    turn_rope_counts=[],
                    turn_mtp_counts=[],
                    total_turns=0,
                    episode_turns=0,
                    steps_since_thinking=0,
                    last_request_ts=0.0,
                    pending_close=False,
                    pending_tail=None,
                    pending_closed_by_reply=False,
                    context_initialized=False,
                    reasoning_context=None,
                    reasoning_boundary=None,
                    pending_compact_fn=None,
                    last_compact_error=None,
                    reasoning_prefix_turns=0,
                )

                class _TinyBudgetExecutor:
                    def __init__(self, reply_seq):
                        self.reply_seq = list(reply_seq)
                        self.runs = []
                        self.kv_seq = Scalar(0)
                        self.mtp_seq = Scalar(0)
                        self._mtp_seq_cpu = 0
                        self.max_len = 2048
                        self.tail_unbacked = False
                        self.last_finish_reason = "stop"
                        self._slot_accept_rates = [0.0, 0.0, 0.0]
                        self.action_temperature = 1.0
                        self.action_top_p = 1.0
                        self.action_grammar = None
                        self.set_action_only = Mock()
                        self.resets = 0

                    def prefill(self, req, ids, pixel_values=None, grid_thw=None):
                        n = int(ids.shape[1])
                        req.pos += n
                        req.rope_pos += n
                        self.kv_seq += n
                        return torch.zeros(1, 1, 16), None

                    def snapshot_decode_start(self, req):
                        return dict(pos=req.pos, rope_pos=req.rope_pos, kv_seq=self.kv_seq,
                                    mtp_seq=self.mtp_seq, mtp_seq_cpu=self._mtp_seq_cpu)

                    def restore_decode_start(self, req, ckpt):
                        req.pos = ckpt["pos"]
                        req.rope_pos = ckpt["rope_pos"]
                        self.kv_seq = ckpt["kv_seq"]
                        self.mtp_seq = ckpt["mtp_seq"]
                        self._mtp_seq_cpu = ckpt["mtp_seq_cpu"]

                    def run(self, req, first_tok, draft, max_new_tokens):
                        idx = len(self.runs)
                        self.runs.append(max_new_tokens)
                        ids = tok.encode(self.reply_seq[idx])[:max_new_tokens]
                        self.tail_unbacked = True
                        if len(ids) > 1:
                            req.pos += len(ids) - 1
                            req.rope_pos += len(ids) - 1
                            self.kv_seq += len(ids) - 1
                            self.mtp_seq += 1
                            self._mtp_seq_cpu += 1
                        self.last_finish_reason = (
                            "stop" if ids[-1] in (ACTION_END_ID, IM_END_ID) else "length"
                        )
                        return ids, 0.0, 0

                ex = _TinyBudgetExecutor([first_reply, ACTION])
                _ev = [SimpleNamespace(record=lambda: None, elapsed_time=lambda o: 0.1) for _ in range(5)]

                def fake_tokenise(msgs, imgs):
                    ids = torch.zeros((1, 5), dtype=torch.long)
                    ids._n_image_tok = 0
                    return ids, None, None

                def fake_prepend(ids):
                    if not state.pending_close:
                        return ids
                    extra = (0 if state.pending_tail is None else 1) + (0 if state.pending_closed_by_reply else 1) + 1
                    out = torch.zeros((1, ids.shape[1] + extra), dtype=torch.long)
                    out._n_image_tok = getattr(ids, "_n_image_tok", 0)
                    return out

                def fake_record_history(user_msg, reply):
                    state.history.append(user_msg)
                    state.history.append({"role": "assistant", "content": reply.removesuffix("<|im_end|>")})

                ns = load_server()
                ns.update({
                    "_state": state, "_executor": ex, "_ev": _ev,
                    "_processor": SimpleNamespace(tokenizer=tok),
                    # Reasoning mode, with action_only chosen per request.
                    "_reasoning": True,
                    "_reasoning_messages": lambda m: m,
                    "_prefill_reasoning": lambda m, ids, pv, thw: ex.prefill(
                        state.req, ids, pixel_values=pv, grid_thw=thw),
                    "_stateless": False,
                    "_force_thinking_steps": -1,
                    "_action_format_guard_enabled": lambda: True,
                    "_max_decode_retries": lambda: 8,
                    "_async_context_compact_enabled": lambda: False,
                    "_needs_mtp_trim": lambda: False,
                    "_trim_mtp_cache": lambda: False,
                    "_drain_pending_context_compact_locked": lambda: None,
                    "_predecode_user_image_maybe_async": lambda u: asyncio.sleep(0, result=None),
                    "_check_idle_reset": lambda: False,
                    "_prepare_chat": lambda m: (m[-1:], [], None, 0, len(state.turn_kv_counts) == 0),
                    "_should_force_thinking": lambda: (not action_only and force_thought),
                    "_tokenise": fake_tokenise,
                    "_prepend_pending_close": fake_prepend,
                    "_check_capacity": lambda n: None,
                    "_sample_first_token": lambda logits, force_thinking=False, action_only=False: torch.tensor(
                        [[ACTION_START_ID if action_only else (THOUGHT_START_ID if force_thinking else ACTION_START_ID)]]
                    ),
                    "_record_history": fake_record_history,
                    "_advance_context_window": lambda: False,
                    "_do_reset": Mock(),
                    "_emit": Mock(),
                    "_cuda_sync": lambda: None,
                })

                async def _scenario():
                    # Turn 1: max_tokens=1 must return HTTP 200 with finish_reason="length", zero retries, no 500.
                    r1 = await ns["chat_completions"](FakeRequest({
                        "messages": [{"role": "user", "content": "frame-1"}],
                        "max_tokens": 1,
                        "action_only": action_only,
                    }))
                    self.assertEqual(r1.status_code, 200)
                    b1 = json.loads(r1.body.decode())
                    self.assertEqual(b1["choices"][0]["finish_reason"], "length")
                    self.assertEqual(b1["choices"][0]["message"]["content"], first_reply)
                    self.assertEqual(ex.runs, [1])  # zero wasted retries!
                    if action_only:
                        self.assertTrue(b1["decoder_policy"]["action_only_effective"])
                        self.assertEqual(b1["decoder_policy"]["reasoning_tokens_generated"], 0)
                    ns["_do_reset"].assert_not_called()
                    self.assertEqual(state.req.pos, int(ex.kv_seq))
                    self.assertTrue(state.pending_close)
                    self.assertIsNotNone(state.pending_tail)

                    # Turn 2 immediately follows WITHOUT /reset: must succeed cleanly with valid action!
                    r2 = await ns["chat_completions"](FakeRequest({
                        "messages": [{"role": "user", "content": "frame-2"}],
                        "max_tokens": 64,
                        "action_only": action_only,
                    }))
                    self.assertEqual(r2.status_code, 200)
                    b2 = json.loads(r2.body.decode())
                    self.assertEqual(b2["choices"][0]["finish_reason"], "stop")
                    self.assertEqual(b2["choices"][0]["message"]["content"], ACTION)
                    validate_action_reply(b2["choices"][0]["message"]["content"])
                    self.assertEqual(ex.runs, [1, 64])
                    self.assertEqual(state.req.pos, int(ex.kv_seq))
                    self.assertEqual(state.req.pos, sum(state.turn_kv_counts))
                    self.assertEqual(len(state.turn_kv_counts), 2)

                    # Invalid non-positive max_tokens rejected with 400 before touching state.
                    pos_before = state.req.pos
                    with self.assertRaises(HTTPException) as bad_mt:
                        await ns["chat_completions"](FakeRequest({
                            "messages": [{"role": "user", "content": "frame-3"}],
                            "max_tokens": 0,
                        }))
                    self.assertEqual(bad_mt.exception.status_code, 400)
                    self.assertEqual(state.req.pos, pos_before)

                asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
