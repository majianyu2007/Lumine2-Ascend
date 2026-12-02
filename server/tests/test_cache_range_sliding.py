"""CPU numerical tests for cached turn removal through the contiguous BF16 KV backend
(KV_CACHE_DTYPE=bf16); no CUDA imports or model load."""
import ast
import contextlib
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sash.kernels.kv_backend import ContigBF16Backend


_TREE = ast.parse((Path(__file__).resolve().parents[1] / "sash" / "engine.py").read_text())
_CLASS = next(node for node in _TREE.body
              if isinstance(node, ast.ClassDef) and node.name == "GraphExecutor")
_NAMES = {"_apply_rope_shift", "_spinback_factors", "_spin_back",
          "evict_mtp_span", "evict_oldest_mtp", "evict_turn_span", "evict_oldest_turn"}
_NODE = ast.ClassDef(name="CacheExecutor", bases=[], keywords=[], decorator_list=[],
                     body=[node for node in _CLASS.body
                           if isinstance(node, ast.FunctionDef) and node.name in _NAMES])
_NS = {"torch": torch, "os": os, "ROT_DIMS": 4, "DEVICE": "cpu",
       "DTYPE": torch.float64, "RUNTIME_THETA": 100.0}
exec(compile(ast.fix_missing_locations(ast.Module(body=[_NODE], type_ignores=[])),
             "engine.py", "exec"), _NS)
CacheExecutor = _NS["CacheExecutor"]


def encode(base, positions):
    """Independent forward RoPE, used to check spinback at target positions."""
    result = base.clone()
    angles = positions[:, None, None] * torch.tensor([1.0, 0.1], dtype=base.dtype)
    first, second = base[..., :2], base[..., 2:4]
    result[..., :2] = first * angles.cos() - second * angles.sin()
    result[..., 2:4] = second * angles.cos() + first * angles.sin()
    return result


class CacheRangeSlidingTests(unittest.TestCase):
    def setUp(self):
        self.ex = CacheExecutor()
        self.ex.kv_backend = ContigBF16Backend(SimpleNamespace(decode_nsplit=1), q_heads=4, kv_heads=2,
                                               head_dim=6, dtype=torch.float64)
        # Production factors are built in float32 before converting to cache
        # dtype.  Use exact float64 factors here to isolate span/rotation math
        # from that intentional rounding, with no CUDA device dependencies.
        def factors(count):
            angles = count * torch.tensor([1.0, 0.1], dtype=torch.float64)
            return angles.cos().repeat(2), angles.sin().repeat(2)
        self.ex._spinback_factors = factors
        self.ex.kv_seq = torch.tensor([30])
        self.ex.mtp_seq = torch.tensor([12])
        self.req = SimpleNamespace(pos=30, rope_pos=100)
        generator = torch.Generator().manual_seed(17)
        self.bases = [torch.randn((30, 2, 6), generator=generator,
                                  dtype=torch.float64) for _ in range(2)]
        self.positions = torch.arange(30, dtype=torch.float64) * 3
        self.ex.kv = {i: [encode(base, self.positions)[None],
                          (base + 50 + i)[None].clone()]
                      for i, base in enumerate(self.bases)}
        self.mtp_base = torch.randn((12, 2, 6), generator=generator, dtype=torch.float64)
        self.mtp_positions = torch.arange(12, dtype=torch.float64) * 5
        self.ex.mtp_kc = encode(self.mtp_base, self.mtp_positions)[None]
        self.ex.mtp_vc = (self.mtp_base + 80)[None].clone()
        self.ex.dn = {0: [torch.randn((2, 3), generator=generator),
                          torch.randn((2, 2), generator=generator)]}
        self.initial_dn = [value.clone() for value in self.ex.dn[0]]

    def check_kv(self, indices, shifts):
        indices = torch.tensor(indices, dtype=torch.long)
        positions = self.positions[indices] - torch.tensor(shifts, dtype=torch.float64)
        for layer, (keys, values) in self.ex.kv.items():
            expected = encode(self.bases[layer][indices], positions)
            torch.testing.assert_close(keys[0, :len(indices)], expected,
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(values[0, :len(indices)],
                                       self.bases[layer][indices] + 50 + layer,
                                       rtol=0, atol=0)
        self.assertEqual(self.ex.kv_seq.item(), len(indices))
        self.assertEqual(self.req.pos, len(indices))
        for actual, expected in zip(self.ex.dn[0], self.initial_dn):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def check_mtp(self, indices, shifts):
        indices = torch.tensor(indices, dtype=torch.long)
        positions = self.mtp_positions[indices] - torch.tensor(shifts, dtype=torch.float64)
        expected = encode(self.mtp_base[indices], positions)
        torch.testing.assert_close(self.ex.mtp_kc[0, :len(indices)], expected,
                                   rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(self.ex.mtp_vc[0, :len(indices)],
                                   self.mtp_base[indices] + 80, rtol=0, atol=0)
        self.assertEqual(self.ex.mtp_seq.item(), len(indices))

    def test_middle_span_preserves_prefix_and_rotates_only_retained_suffix(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 4, 7, rope_count=6, mtp_count=3, mtp_offset=4))
        self.check_kv(list(range(7)) + list(range(11, 30)), [0] * 7 + [6] * 19)
        self.check_mtp(list(range(4)) + list(range(7, 12)), [0] * 4 + [6] * 5)
        self.assertEqual(self.req.rope_pos, 94)

    def test_zero_mtp_span_still_rotates_its_suffix(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 3, 5, rope_count=7, mtp_count=0, mtp_offset=2))
        self.check_kv(list(range(5)) + list(range(8, 30)), [0] * 5 + [7] * 22)
        self.check_mtp(list(range(12)), [0] * 2 + [7] * 10)

    def test_zero_kv_span_supports_positional_compaction(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 0, 5, rope_count=4, mtp_count=0, mtp_offset=2))
        self.check_kv(list(range(30)), [0] * 5 + [4] * 25)
        self.check_mtp(list(range(12)), [0] * 2 + [4] * 10)
        self.assertEqual(self.req.rope_pos, 96)

    def test_zero_counts_are_noop_with_explicit_mtp_bookkeeping(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 0, 30, rope_count=0, mtp_count=0, mtp_offset=12))
        self.check_kv(list(range(30)), [0] * 30)
        self.check_mtp(list(range(12)), [0] * 12)
        self.assertEqual(self.req.rope_pos, 100)

    def test_tail_removal_does_not_rotate_retained_prefix(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 4, 26, rope_count=8, mtp_count=2, mtp_offset=10))
        self.check_kv(list(range(26)), [0] * 26)
        self.check_mtp(list(range(10)), [0] * 10)

    def test_all_entries_can_be_removed(self):
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 30, 0, rope_count=100, mtp_count=12, mtp_offset=0))
        self.check_kv([], [])
        self.check_mtp([], [])
        self.assertEqual(self.req.rope_pos, 0)

    def test_invalid_span_leaves_both_caches_and_cursors_unchanged(self):
        cases = [dict(offset=-1), dict(evict_count=-1), dict(offset=29),
                 dict(rope_count=-1), dict(rope_count=101), dict(mtp_offset=-1),
                 dict(mtp_count=-1), dict(mtp_offset=11), dict(evict_count=31)]
        for change in cases:
            with self.subTest(change=change), contextlib.redirect_stdout(io.StringIO()):
                options = dict(evict_count=4, offset=7, rope_count=6,
                               mtp_count=3, mtp_offset=4)
                options.update(change)
                self.assertFalse(self.ex.evict_turn_span(self.req, **options))
                self.check_kv(list(range(30)), [0] * 30)
                self.check_mtp(list(range(12)), [0] * 12)
                self.assertEqual(self.req.rope_pos, 100)

    def test_missing_mtp_bookkeeping_clears_only_draft_length(self):
        before = self.ex.mtp_kc.clone()
        self.assertTrue(self.ex.evict_turn_span(self.req, 4, 7, rope_count=6))
        self.check_kv(list(range(7)) + list(range(11, 30)), [0] * 7 + [6] * 19)
        self.assertEqual(self.ex.mtp_seq.item(), 0)
        torch.testing.assert_close(self.ex.mtp_kc, before, rtol=0, atol=0)

    def test_oldest_wrapper_preserves_system_prefix_and_zero_count_behavior(self):
        self.ex.evict_oldest_turn(self.req, 4, 3, rope_count=6, mtp_count=2)
        self.check_kv(list(range(3)) + list(range(7, 30)), [0] * 3 + [6] * 23)
        self.check_mtp(list(range(2, 12)), [6] * 10)
        with contextlib.redirect_stdout(io.StringIO()):
            self.ex.evict_oldest_turn(self.req, 0, 3)
        self.assertEqual(self.ex.mtp_seq.item(), 10)

    def test_oldest_mtp_zero_entries_rotates_and_oversized_count_clears(self):
        self.ex.evict_oldest_mtp(0, 7)
        self.check_mtp(list(range(12)), [7] * 12)
        self.ex.evict_oldest_mtp(100, 7)
        self.assertEqual(self.ex.mtp_seq.item(), 0)

    def test_remove_ordinary_span_then_h1_puts_h16_next_to_retained_history(self):
        # KV: system[3], H1[4], H2..H15[7], ordinary[5], H16[11].
        # MTP: H1[2], H2..H15[3], ordinary[4], H16[3].
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 5, 14, rope_count=8, mtp_count=4, mtp_offset=5))
        self.assertTrue(self.ex.evict_turn_span(
            self.req, 4, 3, rope_count=6, mtp_count=2, mtp_offset=0))
        self.check_kv(list(range(3)) + list(range(7, 14)) + list(range(19, 30)),
                      [0] * 3 + [6] * 7 + [14] * 11)
        self.check_mtp(list(range(2, 5)) + list(range(9, 12)), [6] * 3 + [14] * 3)
        self.assertEqual(self.req.rope_pos, 86)


if __name__ == "__main__":
    unittest.main()
