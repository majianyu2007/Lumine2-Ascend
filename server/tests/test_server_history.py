"""CPU tests for server-owned history alignment — no model load, no server start.

server.py runs on CPU fakes (see server_harness), so this covers the bookkeeping
that test_server.py cannot reach cheaply: the streaming path, which used to write a
turn's KV without ever recording the turn.
"""
import base64
import copy
import json
import unittest
from types import SimpleNamespace

import torch

from tests.server_harness import load_server

NS: dict = {}


def user(i):
    return {"role": "user", "content": str(i)}


def pair(i):
    return [user(i), {"role": "assistant", "content": "a" + str(i)}]


class HistoryTests(unittest.TestCase):
    def setUp(self):
        global NS
        NS = load_server()
        self.state = SimpleNamespace(
            history=[], turn_kv_counts=[], turn_rope_counts=[], turn_mtp_counts=[],
            system_prefix=10, system_prompt="system", total_turns=0,
            episode_turns=0, req=SimpleNamespace(pos=100, rope_pos=40),
        )
        self.ex = SimpleNamespace(kv_seq=torch.tensor([100]), mtp_seq=torch.tensor([90]))
        self.evicted_mtp = []
        def _evict(req, n, prefix, rope_count=None, mtp_count=None):
            self.evicted_mtp.append(mtp_count)
            self.ex.mtp_seq.sub_(mtp_count or 0)
            return self.ex.kv_seq.sub_(n)
        self.ex.evict_oldest_turn = _evict
        self.resets = []
        NS.update(
            _state=self.state, _executor=self.ex, _emit=lambda event: None,
            _parse_user_content=lambda content: ("", None),
            _do_reset=lambda source="api": (self.resets.append(source),
                                            setattr(self.state, "history", []),
                                            setattr(self.state, "turn_kv_counts", []),
                                            setattr(self.state, "turn_rope_counts", []),
                                            setattr(self.state, "turn_mtp_counts", [])),
            _action_window_frames=3, _reasoning=False,
        )

    # ── _record_history ──────────────────────────────────────────────────────
    def test_user_message_is_copied_not_aliased(self):
        msg = user(0)
        NS["_record_history"](msg, "a0")
        msg["content"] = "mutated"
        self.assertEqual(self.state.history[0]["content"], "0")

    def test_chat_envelope_is_not_stored_in_assistant_content(self):
        NS["_record_history"](user(0), "<|action_start|>x<|action_end|><|im_end|>")
        self.assertEqual(self.state.history[-1]["content"],
                         "<|action_start|>x<|action_end|>")

    # ── the context window does the bounding, not _record_history ────────────
    def test_sliding_window_bounds_history(self):
        for i in range(4):
            NS["_record_history"](user(i), "a" + str(i))
            NS["_advance_context_window"]()
        self.assertEqual(self.state.history, pair(2) + pair(3))

    # ── eviction ─────────────────────────────────────────────────────────────
    def test_eviction_retains_matching_tail_and_both_books(self):
        self.state.history = pair(0) + pair(1) + pair(2)
        self.state.turn_kv_counts   = [20, 30, 40]
        self.state.turn_rope_counts = [12, 13, 14]
        self.state.turn_mtp_counts  = [21, 33, 36]
        NS["_evict_one"](3)
        self.assertEqual(self.state.history, pair(1) + pair(2))
        self.assertEqual(self.state.turn_kv_counts, [30, 40])
        self.assertEqual(self.state.turn_rope_counts, [13, 14])
        self.assertEqual(self.ex.kv_seq.item(), 80)
        # The MTP book is the third of three that must move together: it is what
        # tells the executor which draft entries belonged to the evicted turn, and
        # a book that drifts from the cache shifts it wrongly for ever after.
        self.assertEqual(self.state.turn_mtp_counts, [33, 36])
        self.assertEqual(self.evicted_mtp, [21])
        self.assertEqual(self.ex.mtp_seq.item(), 69)

    # ── the streaming bug this file exists for ───────────────────────────────
    def test_cache_alignment_is_identical_in_both_modes(self):
        """Streaming used to skip alignment entirely, so a mode switch evicted
        live context to match a history that streaming had never appended to."""
        outcomes = []
        for streaming in (False, True):
            self.setUp()
            self.state.turn_kv_counts   = [20, 30, 40]
            self.state.turn_rope_counts = [12, 13, 14]
            self.state.turn_mtp_counts  = [21, 33, 36]
            # Oldest KV turn is already outside the bounded text history.
            self.state.history = pair(1) + pair(2)
            messages = ([{"role": "system", "content": "system"}]
                        + copy.deepcopy(self.state.history) + [user(3)])
            prefill, images, wh, evicted, cold = NS["_prepare_chat"](
                messages, streaming=streaming)
            outcomes.append((prefill, evicted, cold,
                             list(self.state.turn_kv_counts),
                             list(self.state.turn_rope_counts),
                             list(self.state.turn_mtp_counts)))
        self.assertEqual(outcomes[0], outcomes[1])
        prefill, evicted, cold, kv, rope, mtp = outcomes[0]
        self.assertEqual((prefill, evicted, cold), ([user(3)], 1, False))
        self.assertEqual((kv, rope, mtp), ([30, 40], [13, 14], [33, 36]))


class ReasoningContextTests(unittest.TestCase):
    def test_prior_turns_are_shared_not_deep_copied(self):
        # Prior turns (with their base64 frames) are reused as-is every turn.
        ns = load_server()
        history = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x" * 1000}}]},
                   {"role": "assistant", "content": "a"}]
        ns["_state"].history = history
        current = {"role": "user", "content": "now"}
        rebuilt = ns["_reasoning_messages"]([{"role": "system", "content": "s"}, current])
        self.assertIs(rebuilt[1], history[0])
        self.assertIs(rebuilt[2], history[1])
        self.assertEqual(rebuilt[3], current)
        self.assertIsNot(rebuilt[3], current)

    def test_snapshot_reasoning_context_strips_base64_to_under_8kib(self):
        fake_b64 = base64.b64encode(b"x" * 300_000).decode("ascii")  # 400 KB base64 per frame
        rounds = []
        for k in range(15):
            rounds.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fake_b64}"}},
                        {"type": "text", "text": f"turn {k}"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": f"<|thought_start|>思考步骤 {k}<|thought_end|><|action_start|>0 0 0<|action_end|>",
                },
            ])
        state = SimpleNamespace(
            reasoning_context=SimpleNamespace(reasoning=rounds, continuous=[], action_frames=0),
            _include_reasoning_context_images=False,
        )
        ns = load_server()
        ns.update(_state=state, _reasoning_history_rounds=15, _action_window_frames=120)
        stripped = ns["_snapshot_reasoning_context"]()
        payload = json.dumps(stripped, ensure_ascii=False).encode("utf-8")
        self.assertLess(len(payload), 8192)
        self.assertEqual(stripped["history"][0][0]["content"][0], {"type": "image_ref", "turn": 0, "bytes": 300_000})
        self.assertEqual(stripped["history"][14][0]["content"][1]["text"], "turn 14")
        self.assertIn("思考步骤 14", stripped["history"][14][1]["content"])

        # Explicit opt-in preserves raw images.
        raw_snap = ns["_snapshot_reasoning_context"](allow_images=True)
        self.assertGreater(len(json.dumps(raw_snap).encode("utf-8")), 5_000_000)


if __name__ == "__main__":
    unittest.main()
