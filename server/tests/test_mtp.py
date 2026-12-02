"""MTP speculative decoding on CPU: step truncation/rollback and MTP prefill bookkeeping.

GraphExecutor methods are lifted out of engine.py (which needs CUDA to import).
"""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash import special_tokens
from tests import test_reasoning_cache as cache_fixture

REPO = Path(__file__).resolve().parents[1]
INFER_PATH = REPO / "sash" / "engine.py"


class TruncateStepTests(unittest.TestCase):
    def test_truncate_step_rolls_back_all_accept_keep_combinations(self):
        src = (REPO / "sash" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphExecutor")
        cls.body = [n for n in cls.body if getattr(n, "name", None) == "truncate_step"]
        ns = {"torch": torch, "MTP_ROLLBACK": True}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "engine.py", "exec"), ns)
        Ex = ns["GraphExecutor"]

        cases = [
            (3, 2, 2),
            (3, 3, 1),
            (3, 4, 1),
            (2, 2, 2),
            (2, 3, 1),
            (1, 2, 1),
        ]
        for acc_count, keep, exp_drop_mtp in cases:
            ex = Ex()
            ex._restore_slot = lambda idx: setattr(ex, "restored", idx)
            ex.restored = None
            ex.kv_seq = torch.tensor([100 + (acc_count + 1)], dtype=torch.int32)
            req = SimpleNamespace(pos=100 + (acc_count + 1), rope_pos=50 + (acc_count + 1))
            mtp_added = min(acc_count, 2) + 1
            ex.mtp_seq = torch.tensor([20 + mtp_added], dtype=torch.int32)
            ex._mtp_seq_cpu = 20 + mtp_added
            ex._step_kv_rows = acc_count + 1
            ex._last_step_accept_count = acc_count
            ex.truncate_step(req, keep)
            self.assertEqual(ex.kv_seq.item(), 100 + keep)
            self.assertEqual(req.pos, 100 + keep)
            self.assertEqual(req.rope_pos, 50 + keep)
            self.assertEqual(ex.mtp_seq.item(), 20 + mtp_added - exp_drop_mtp)
            self.assertEqual(ex._mtp_seq_cpu, ex.mtp_seq.item())
            # Calling truncate_step again at same keep is a safe no-op.
            ex.truncate_step(req, keep)
            self.assertEqual(ex.mtp_seq.item(), 20 + mtp_added - exp_drop_mtp)

        # Also test chain_entries=1 (2-hop reasoning decode): only 1 chained MTP entry written.
        for acc_count, keep, exp_drop_mtp in ((2, 2, 1), (2, 3, 1), (1, 2, 1)):
            ex = Ex()
            ex._restore_slot = lambda idx: setattr(ex, "restored", idx)
            ex.kv_seq = torch.tensor([100 + (acc_count + 1)], dtype=torch.int32)
            req = SimpleNamespace(pos=100 + (acc_count + 1), rope_pos=50 + (acc_count + 1))
            mtp_added = min(acc_count, 1) + 1
            ex.mtp_seq = torch.tensor([20 + mtp_added], dtype=torch.int32)
            ex._mtp_seq_cpu = 20 + mtp_added
            ex._step_kv_rows = acc_count + 1
            ex._last_step_accept_count = acc_count
            ex._last_step_chain_entries = 1
            ex.truncate_step(req, keep)
            self.assertEqual(ex.mtp_seq.item(), 20 + mtp_added - exp_drop_mtp)
            self.assertEqual(ex._mtp_seq_cpu, ex.mtp_seq.item())

    def test_3hop_clamped_to_2hop_restores_exact_2hop_gdn_state_and_length_reason(self):
        tree = ast.parse(INFER_PATH.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphExecutor")
        cls.body = [n for n in cls.body if getattr(n, "name", None) in ("_restore_slot", "truncate_step", "run")]
        ns = {
            "torch": torch,
            "MTP_ROLLBACK": True,
            "begin_sampling_request": lambda *a, **kw: None,
            "st": special_tokens,
        }
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(INFER_PATH), "exec"), ns)
        Ex = ns["GraphExecutor"]

        ex = Ex()
        _ev = SimpleNamespace(record=lambda: None, elapsed_time=lambda other: 0.1)
        ex._phase_timing_pool = {"start": _ev, "end": _ev, "steps": [(_ev, _ev)] * 16}
        ex.spec_seed = torch.tensor(0)
        ex.spec_counter = torch.tensor(0)
        ex.temperature_phase = torch.zeros((), dtype=torch.bool)
        ex.action_grammar = None
        ex._advance_phase_cpu = lambda tid: None
        ex._ensure_mtp_prefill = lambda req, tok, draft: draft

        # Distinct GDN recurrent & conv tensors per slot: slot0=10, slot1=20, slot2=30 (2-hop), live=40 (3-hop).
        rec_in = torch.full((1, 2, 4, 4), 40.0)
        rec0 = torch.full((1, 2, 4, 4), 10.0)
        rec1 = torch.full((1, 2, 4, 4), 20.0)
        rec2 = torch.full((1, 2, 4, 4), 30.0)
        conv = torch.full((1, 4, 3), 40.0)
        mid0 = torch.full((1, 4, 3), 10.0)
        mid1 = torch.full((1, 4, 3), 20.0)
        mid2 = torch.full((1, 4, 3), 30.0)
        ex._rec_in_list = [rec_in]
        ex._rec_srcs = [[rec0], [rec1], [rec2]]
        ex._conv_list = [conv]
        ex._conv_srcs = [[mid0], [mid1], [mid2]]
        ex._last_step_rec_srcs = ex._rec_srcs
        ex._last_step_use_r2 = False
        ex._tp2_coord = Mock()

        ex.kv_seq = torch.tensor([10], dtype=torch.int32)
        ex.mtp_seq = torch.tensor([5], dtype=torch.int32)
        ex._mtp_seq_cpu = 5
        req = SimpleNamespace(pos=10, rope_pos=10)

        def fake_step(r, confirm, draft):
            # 3 drafts accepted -> 4 emitted tokens [101, 102, 103, 104], live GDN at 3-hop (40.0).
            ex._emitted_token_ids = [101, 102, 103, 104]
            ex._last_draft_token_ids = [101, 102, 103]
            ex._last_step_drafts = 3
            ex._last_step_accept_count = 3
            ex._last_step_chain_entries = 2
            ex._step_kv_rows = 4
            r.pos += 4
            r.rope_pos += 4
            ex.kv_seq += 4
            ex.mtp_seq += 3
            ex._mtp_seq_cpu += 3
            rec_in.fill_(40.0)
            conv.fill_(40.0)
            return [torch.tensor([[t]]) for t in (101, 102, 103, 104)], 3, torch.tensor([[105]])

        ex.decode_step_spec4 = fake_step

        # max_new_tokens=3: first_tok (100) + 2 hops (101, 102) -> clamps 3-hop accepted step to 2 hops!
        toks, _, _ = ex.run(req, torch.tensor([[100]]), None, max_new_tokens=3)
        self.assertEqual(toks, [100, 101, 102])
        self.assertEqual(ex.last_finish_reason, "length")
        self.assertFalse(ex.tail_unbacked)
        self.assertEqual((req.pos, req.rope_pos, ex.kv_seq.item()), (13, 13, 13))
        # Must restore 2-hop GDN state (30.0), NOT 3-hop live state (40.0)!
        self.assertTrue(torch.equal(rec_in, rec2))
        self.assertTrue(torch.equal(conv, mid2))
        self.assertEqual(ex.mtp_seq.item(), 7)  # 5 + 3 - 1
        self.assertEqual(ex._mtp_seq_cpu, 7)
        ex._tp2_coord.truncate_step.assert_called_once()
        self.assertFalse(ex._tp2_coord.truncate_step.call_args.kwargs["use_r2"])

    def test_r2_graph_truncation_selects_r2_rec_srcs_and_forwards_use_r2(self):
        tree = ast.parse(INFER_PATH.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphExecutor")
        cls.body = [n for n in cls.body if getattr(n, "name", None) in ("_restore_slot", "truncate_step")]
        ns = {"torch": torch, "MTP_ROLLBACK": True}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(INFER_PATH), "exec"), ns)
        ex = ns["GraphExecutor"]()
        rec_in = torch.zeros(1, 2, 2, 2)
        conv = torch.zeros(1, 2, 3)
        r3_rec1 = torch.full((1, 2, 2, 2), 99.0)
        r2_rec1 = torch.full((1, 2, 2, 2), 22.0)
        ex._rec_in_list = [rec_in]
        ex._rec_srcs = [[torch.zeros_like(rec_in)], [r3_rec1], [torch.zeros_like(rec_in)]]
        ex._rec_srcs_r2 = [[torch.zeros_like(rec_in)], [r2_rec1], [torch.zeros_like(rec_in)]]
        ex._conv_list = [conv]
        ex._conv_srcs = [[torch.zeros_like(conv)], [torch.full_like(conv, 22.0)], [torch.zeros_like(conv)]]
        ex._last_step_use_r2 = True
        ex._last_step_rec_srcs = None  # even if unset, _last_step_use_r2 selects _rec_srcs_r2
        ex._step_kv_rows = 3
        ex._last_step_accept_count = 2
        ex._last_step_chain_entries = 1
        ex.kv_seq = torch.tensor([13], dtype=torch.int32)
        ex.mtp_seq = torch.tensor([7], dtype=torch.int32)
        ex._mtp_seq_cpu = 7
        ex._tp2_coord = Mock()
        req = SimpleNamespace(pos=13, rope_pos=13)
        ex.truncate_step(req, 2)
        self.assertTrue(torch.equal(rec_in, r2_rec1))
        self.assertTrue(ex._tp2_coord.truncate_step.call_args.kwargs["use_r2"])


class MtpPrefillTests(unittest.TestCase):
    def test_mtp_body_returns_post_norm_activation(self):
        src = (REPO / "sash" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_mtp_body")
        returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
        self.assertGreaterEqual(len(returns), 2)
        for ret in returns:
            self.assertIsInstance(ret.value, ast.Tuple)
            first = ret.value.elts[0]
            self.assertIsInstance(first, ast.Name)
            self.assertEqual(first.id, "act")

    def test_prefill_layers_keep_tail_materializes_last_k_tokens(self):
        src = (REPO / "sash" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_prefill_layers")

        def _fake_step(x, prev_down, prev_sa, prev_sb, lw, ex, i, rope_cos, rope_sin, kv_start, defer_down=True):
            if prev_down is not None:
                x.add_(prev_down)
            return torch.full_like(x, float(i + 1)), None, None

        ns = {
            "DTYPE": torch.float32,
            "_layer_prefill_step": _fake_step,
            "fp8_epilogue_scale": lambda raw, sa, sb, out_dtype=torch.float32: raw,
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "engine.py", "exec"), ns)
        ex = SimpleNamespace(w=SimpleNamespace(layers=[SimpleNamespace() for _ in range(3)]))
        x_in = torch.zeros(1, 6, 4, dtype=torch.float32)
        out = ns["_prefill_layers"](x_in, ex, None, None, 0, keep_tail=4)
        # Layers 0 and 1 added across all positions (1 + 2 = 3); layer 2 added only to final 4 tokens (+3 = 6).
        self.assertTrue(torch.all(out[0, :2] == 3.0))
        self.assertTrue(torch.all(out[0, 2:] == 6.0))

    def test_older_action_turns_lose_their_mtp_rows(self):
        ns = cache_fixture._load_server_ns()
        ex = cache_fixture._make_numeric_executor(ns, max_len=16384)
        ex._slot_accept_rates = [0.8, 0.7, 0.6]
        sim = cache_fixture._NumericSim(ex)
        state = ns["SessionState"]()
        class _FakeTok:
            def __call__(self, text, return_tensors=None, add_special_tokens=False):
                return SimpleNamespace(
                    input_ids=(torch.arange(10, 10 + max(len(text), 4)).unsqueeze(0)
                               if return_tensors == "pt" else [11, 12, 13, 14])
                )

            def decode(self, ids, skip_special_tokens=False):
                return "<|action_start|>W<|action_end|>"

        ns.update(
            _state=state,
            _executor=ex,
            _reasoning_history_rounds=15,
            _processor=SimpleNamespace(
                apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=False: (
                    "".join(f"[{m['role']}]" for m in msgs)
                ),
                tokenizer=_FakeTok(),
            ),
            _ev=[SimpleNamespace(record=lambda: None, elapsed_time=lambda other: 0.1) for _ in range(5)],
            _sample_first_token=lambda logits, force_thinking=False: torch.tensor([[201]]),
        )

        # Simulate GPU _prefill populating up to min(cap, 20) MTP entries + RoPE keys.
        def _prefill_with_mtp(req, ids, pixel_values=None, grid_thw=None):
            sim.prefill(req, ids, pixel_values=pixel_values, grid_thw=grid_thw)
            cap = getattr(ex, "_next_prefill_mtp_cap", None)
            add_m = 20 if cap is None else min(cap, 20)
            if add_m > 0:
                c0 = ex._mtp_seq_cpu
                for k in range(add_m):
                    ex.mtp_kc[0, c0 + k, 0] = sim.key_at(req.rope_pos - add_m - 1 + k)
                ex._mtp_seq_cpu += add_m
                ex.mtp_seq.fill_(ex._mtp_seq_cpu)
            return torch.zeros(1, 1, 8), None

        ex.prefill = _prefill_with_mtp

        def _fake_decode(first_tok, draft, max_tokens):
            ex._mtp_seq_cpu += 5
            ex.mtp_seq.fill_(ex._mtp_seq_cpu)
            req = state.req
            for t in (201, 202):
                ex.kv["layer"][0][0, req.pos, 0] = sim.key_at(req.rope_pos)
                sim.gdn_step(t)
                req.pos += 1
                req.rope_pos += 1
            ex.kv_seq.fill_(req.pos)
            ex.tail_unbacked = True
            return [201, 202], 0.8, 3, "<|action_start|>W<|action_end|>", None

        ns["_decode_with_format_guard"] = _fake_decode

        # Drive 5 turns (1 cold action + 3 more action turns): action MTP trims all but latest action turn!
        for i in range(4):
            umsg = {"role": "user", "content": f"a{i}"}
            msgs = [{"role": "system", "content": "SYS"}] + list(state.history) + [umsg]
            reply, _ = ns["_handle_chat"](msgs, 32, 0.1)
            ns["_record_history"](umsg, reply)
            ns["_advance_context_window"]()
            self.assertEqual(int(ex.mtp_seq.item()), ex._mtp_seq_cpu)
            self.assertEqual(int(ex.mtp_seq.item()), sum(state.turn_mtp_counts))
            # Bounded: after trims, at most the newest action turn's <= 25 MTP rows remain.
            self.assertLessEqual(int(ex.mtp_seq.item()), 50)
            # Every older action turn (before last) was zeroed in turn_mtp_counts.
            if len(state.turn_mtp_counts) > 2:
                self.assertEqual(sum(state.turn_mtp_counts[:-2]), 0)

    def test_mtp_capacity_clamp_occurs_before_flash_attn_write(self):
        src = INFER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_mtp_attn")
        fn_src = ast.get_source_segment(src, fn)
        clamp_pos = fn_src.index("ex.mtp_seq.clamp_")
        write_pos = fn_src.index("flash_attn_with_kvcache")
        self.assertLess(clamp_pos, write_pos, "ex.mtp_seq must be clamped BEFORE flash_attn_with_kvcache writes")


if __name__ == "__main__":
    unittest.main()
