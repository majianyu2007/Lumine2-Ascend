"""action_only requests: the reasoning-token mask, history check and decoder policy."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.protocol.action_only import (
    FORBIDDEN_IDS,
    PROTOCOL_VERSION,
    ActionOnlyViolation,
    mask_reasoning_logits,
    parse_action_only,
    validate_clean_history,
    validated_decoder_policy,
)
from sash.special_tokens import ACTION_END_ID, ACTION_START_ID
from tests.test_decode_guard import ACTION, thought
from tests.server_harness import load_server


class ActionOnlyPolicyTests(unittest.TestCase):
    def test_mask_parse_clean_history_and_policy_metadata(self):
        self.assertFalse(parse_action_only({}))
        self.assertTrue(parse_action_only({"action_only": True}))
        with self.assertRaises(ValueError):
            parse_action_only({"action_only": "true"})

        logits = torch.randn(2, max(FORBIDDEN_IDS) + 2)
        orig = logits.clone()
        mask_reasoning_logits(logits, torch.tensor(False), torch.tensor(FORBIDDEN_IDS))
        self.assertTrue(torch.equal(logits, orig))
        mask_reasoning_logits(logits, torch.tensor(True), torch.tensor(FORBIDDEN_IDS))
        self.assertTrue(torch.all(logits[:, list(FORBIDDEN_IDS)] == -1e30))

        validate_clean_history([{"role": "user", "content": "u"}, {"role": "assistant", "content": ACTION}])
        with self.assertRaises(ActionOnlyViolation):
            validate_clean_history([{"role": "assistant", "content": thought("思考")}])

        pol = validated_decoder_policy(True, [ACTION_START_ID, ACTION_END_ID], ACTION)
        self.assertEqual(pol["protocol_version"], PROTOCOL_VERSION)
        self.assertTrue(pol["action_only_effective"])
        self.assertEqual(pol["reasoning_tokens_generated"], 0)

    def test_action_only_suppresses_force_thinking_and_natural_thought_start(self):
        ns = load_server()
        ns["_executor"] = SimpleNamespace(action_temperature=1.0, action_top_p=1.0, action_grammar=None)
        tok = ns["_sample_first_token"](torch.zeros(1, 1, 16), force_thinking=True, action_only=True)
        self.assertEqual(int(tok[0, 0].item()), ACTION_START_ID)

        # _run_turn with action_only=True must suppress _should_force_thinking().
        state = SimpleNamespace(
            req=SimpleNamespace(pos=10, rope_pos=10),
            system_prefix=0, turn_kv_counts=[10], turn_rope_counts=[10], turn_mtp_counts=[1],
            total_turns=1, episode_turns=1, steps_since_thinking=120, last_request_ts=0.0,
        )
        seen = {}
        def fake_pf_dec(msgs, images, max_tokens, image_wh, force_thinking=False, action_only=False):
            seen["force_thinking"] = force_thinking
            seen["action_only"] = action_only
            state.req.pos += 5
            state.req.rope_pos += 5
            return ACTION, 5, {
                "started_thinking": False, "carried_prev": 0, "net_mtp": 1,
                "decoder_policy": {"protocol_version": PROTOCOL_VERSION, "action_only_effective": True},
            }
        ns.update(
            _state=state,
            _reasoning=True,
            _prepare_chat=lambda m: (m, [], None, 0, False),
            _should_force_thinking=Mock(return_value=True),
            _prefill_and_decode=fake_pf_dec,
            _record_thinking_result=lambda st: None,
            _account_pending_close=lambda kv, rope, c: (kv, rope),
        )
        reply, extras = ns["_run_turn"]([{"role": "user", "content": "hi"}], 32, 0.5, action_only=True)
        self.assertEqual(reply, ACTION)
        self.assertFalse(seen["force_thinking"])
        self.assertTrue(seen["action_only"])
        ns["_should_force_thinking"].assert_not_called()
        self.assertTrue(extras["decoder_policy"]["action_only_effective"])

if __name__ == "__main__":
    unittest.main()
