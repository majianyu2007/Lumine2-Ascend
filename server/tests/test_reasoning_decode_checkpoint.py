"""CPU checks for decode retry checkpoints without importing model/CUDA startup."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


def load_executor_methods():
    path = Path(__file__).resolve().parents[1] / "sash" / "engine.py"
    tree = ast.parse(path.read_text())
    executor = next(node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "GraphExecutor")
    names = {"snapshot_decode_start", "restore_decode_start", "prefill", "reset", "_reset_local"}
    executor.body = [node for node in executor.body if getattr(node, "name", None) in names]

    def prefill(ids, ex, req, pixel_values, grid_thw):
        req.pos += ids.shape[1]
        req.rope_pos += ids.shape[1]
        ex.kv_seq.fill_(req.pos)
        return ex._prefill_hidden + 1, torch.zeros(1, 1, 4)

    namespace = {"torch": torch, "_prefill": prefill}
    exec(compile(ast.Module(body=[executor], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["GraphExecutor"]


Executor = load_executor_methods()


def make_executor(mtp_seq=3, mtp_capacity=8, device="cpu", layers=2,
                  heads=2, head_dim=3, conv_width=9):
    ex = Executor()
    ex.max_len = 32
    ex.mtp_max_len = mtp_capacity
    ex.kv_seq = torch.tensor([7], dtype=torch.int32, device=device)
    ex.mtp_seq = torch.tensor([mtp_seq], dtype=torch.int32, device=device)
    ex._conv_list = [torch.full((1, 3, conv_width), float(i + 1),
                               dtype=torch.bfloat16, device=device).permute(0, 2, 1)
                     for i in range(layers)]
    ex._rec_in_list = [torch.full((1, heads, head_dim, head_dim), float(i + 2),
                                 dtype=torch.float32, device=device)
                       for i in range(layers)]
    ex.dn = {i: [conv, rec] for i, (conv, rec)
             in enumerate(zip(ex._conv_list, ex._rec_in_list))}
    ex.mtp_kc = torch.arange(mtp_capacity * 4, dtype=torch.float32,
                             device=device).reshape(1, mtp_capacity, 2, 2)
    ex.mtp_vc = ex.mtp_kc + 100
    ex._prefill_hidden = torch.ones(1, 1, 4, device=device)
    ex._mtp_prefill_pending = True
    ex._mtp_prefill_pos = 7
    ex._mtp_prefill_rope_pos = 5
    ex._step_kv_rows = 0
    ex.tail_unbacked = False
    ex.spec_seed = torch.tensor(10, device=device)
    ex.spec_counter = torch.tensor(15, device=device)
    ex.stream_copy = SimpleNamespace(synchronize=lambda: None)
    ex.action_grammar = None
    return ex, SimpleNamespace(pos=7, rope_pos=5)


class DecodeCheckpointTests(unittest.TestCase):
    def test_repeated_rejections_restore_prompt_and_gdn_without_rewinding_rng(self):
        ex, req = make_executor()
        conv = [tensor.clone() for tensor in ex._conv_list]
        rec = [tensor.clone() for tensor in ex._rec_in_list]
        prompt_hidden = ex._prefill_hidden.clone()
        main_kv = torch.arange(32, dtype=torch.float32)
        prefix = main_kv[:req.pos].clone()
        checkpoint = ex.snapshot_decode_start(req)
        for attempt in range(1, 4):
            # Decode appends main KV and mutates recurrent state in place.
            main_kv[req.pos:req.pos + 6] = -attempt
            req.pos += 6
            req.rope_pos += 6
            ex.kv_seq.add_(6)
            ex.mtp_seq.add_(2)
            for tensor in ex._conv_list + ex._rec_in_list:
                tensor.add_(attempt)
            ex._mtp_prefill_pending = False
            ex._step_kv_rows = 4
            ex.tail_unbacked = True
            ex.spec_seed.add_(1)
            ex.spec_counter.add_(7)
            ex.restore_decode_start(req, checkpoint)
            self.assertEqual((req.pos, req.rope_pos), (7, 5))
            self.assertEqual((ex.kv_seq.item(), ex.mtp_seq.item()), (7, 3))
            self.assertTrue(ex._mtp_prefill_pending)
            self.assertEqual((ex._mtp_prefill_pos, ex._mtp_prefill_rope_pos), (7, 5))
            self.assertEqual(ex._step_kv_rows, 0)
            self.assertFalse(ex.tail_unbacked)
            self.assertEqual(ex.spec_seed.item(), 10 + attempt)
            self.assertEqual(ex.spec_counter.item(), 15 + 7 * attempt)
            for actual, expected in zip(ex._conv_list + ex._rec_in_list, conv + rec):
                torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(ex._prefill_hidden, prompt_hidden)
            torch.testing.assert_close(main_kv[:req.pos], prefix)

    @staticmethod
    def append_mtp(ex, value):
        cursor = ex.mtp_seq.item()
        # Reproduce the existing saturating cursor and its in-range writes.
        # The FA kernel's handling of an already-full append is outside this
        # checkpoint test; all live rows it can change are modelled here.
        if cursor < ex.mtp_max_len:
            ex.mtp_kc[:, cursor].fill_(value)
            ex.mtp_vc[:, cursor].fill_(-value)
        ex.mtp_seq.fill_(min(cursor, ex.mtp_max_len - 1) + 1)

    def test_saturated_mtp_rollbacks_restore_every_preexisting_prefix_row(self):
        for capacity in (2, 3, 8):
            for start in range(capacity + 1):
                for pattern in ((0,), (1,), (2,), (3,), (0, 3, 1, 2)):
                    with self.subTest(capacity=capacity, start=start, pattern=pattern):
                        ex, req = make_executor(start, capacity)
                        before_k = ex.mtp_kc[:, :start].clone()
                        before_v = ex.mtp_vc[:, :start].clone()
                        checkpoint = ex.snapshot_decode_start(req)
                        for retry in range(2):
                            self.append_mtp(ex, 500)  # deferred MTP primer
                            for step in range(20):
                                self.append_mtp(ex, 600 + step)  # d1
                                self.append_mtp(ex, 700 + step)  # d2
                                accepted = pattern[step % len(pattern)]
                                if accepted < 2:
                                    ex.mtp_seq.sub_(2 - accepted)
                                self.append_mtp(ex, 800 + step)  # next d0
                            ex.restore_decode_start(req, checkpoint)
                            self.assertEqual(ex.mtp_seq.item(), start)
                            torch.testing.assert_close(ex.mtp_kc[:, :start], before_k)
                            torch.testing.assert_close(ex.mtp_vc[:, :start], before_v)

    def test_buffers_are_reused_and_superseded_checkpoint_is_rejected(self):
        ex, req = make_executor()
        first = ex.snapshot_decode_start(req)
        pointers = [tensor.data_ptr() for tensor in first["buffers"]]
        second = ex.snapshot_decode_start(req)
        self.assertEqual([tensor.data_ptr() for tensor in second["buffers"]], pointers)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            ex.restore_decode_start(req, first)
        other, other_req = make_executor()
        with self.assertRaisesRegex(RuntimeError, "another executor"):
            other.restore_decode_start(other_req, second)

    def test_checkpoint_requires_fresh_prefill(self):
        ex, req = make_executor()
        for change in ("pending", "pos", "rope_pos"):
            with self.subTest(change=change):
                ex, req = make_executor()
                if change == "pending":
                    ex._mtp_prefill_pending = False
                else:
                    setattr(req, change, getattr(req, change) + 1)
                with self.assertRaisesRegex(RuntimeError, "fresh prefill"):
                    ex.snapshot_decode_start(req)

    def test_new_prefill_and_reset_invalidate_saved_checkpoint(self):
        for action in ("prefill", "reset"):
            with self.subTest(action=action):
                ex, req = make_executor()
                checkpoint = ex.snapshot_decode_start(req)
                if action == "prefill":
                    ex.prefill(req, torch.tensor([[4, 5]]))
                else:
                    ex.reset()
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    ex.restore_decode_start(req, checkpoint)


if __name__ == "__main__":
    unittest.main()
