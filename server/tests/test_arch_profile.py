"""CPU/mock unit tests for centralized ArchProfile & KVCacheBackend dispatch."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sash.kernels import arch_profile as ap
from sash.kernels.kv_backend import PagedFP8Backend, SM90ContigFP8VTBackend, make_kv_backend


class ArchProfileTests(unittest.TestCase):
    def test_sm90_defaults(self):
        prof = ap.resolve_arch_profile((9, 0), sm_count=132, kv_heads=4, env={})
        self.assertEqual(prof.arch_name, "sm90")
        self.assertEqual(prof.capability, (9, 0))
        self.assertEqual(prof.sm_count, 132)
        self.assertTrue(prof.is_sm90)
        self.assertFalse(prof.is_sm120)
        self.assertTrue(prof.use_fast_accum)
        self.assertEqual(prof.kv_backend_kind, "sm90_contig_fp8_vt")
        self.assertEqual(prof.decode_nsplit, 33)
        self.assertEqual(prof.gdn_bv, 8)
        self.assertEqual(prof.draft_block_h, 256)
        self.assertTrue(prof.draft_use_fp16)
        self.assertEqual(prof.vit_attn_mode, "sm90_split96_wgmma")
        self.assertTrue(prof.unified_decode_graph)
        self.assertTrue(prof.fused_fp8_decode)
        self.assertTrue(prof.vit_fp8_opt)

        backend = make_kv_backend(prof, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16)
        self.assertIsInstance(backend, SM90ContigFP8VTBackend)
        self.assertEqual(backend.kind, "sm90_contig_fp8_vt")
        self.assertEqual(backend.kv_dtype_name, "fp8")
        self.assertTrue(backend.is_sm90_contig_fp8)
        self.assertFalse(backend.uses_sm120_prefill)
        self.assertEqual(backend.nsplit, 33)

    def test_sm120_defaults_keep_proven_paths_until_opted_in(self):
        prof = ap.resolve_arch_profile((12, 0), sm_count=170, kv_heads=4, env={})
        self.assertEqual(prof.arch_name, "sm120")
        self.assertEqual(prof.capability, (12, 0))
        self.assertEqual(prof.sm_count, 170)
        self.assertFalse(prof.is_sm90)
        self.assertTrue(prof.is_sm120)
        self.assertFalse(prof.use_fast_accum)
        self.assertEqual(prof.kv_backend_kind, "paged_fp8")
        self.assertEqual(prof.decode_nsplit, 32)
        self.assertEqual(prof.gdn_bv, 16)
        self.assertEqual(prof.draft_block_h, 128)
        self.assertFalse(prof.draft_use_fp16)
        self.assertEqual(prof.vit_attn_mode, "fa_varlen")
        self.assertFalse(prof.unified_decode_graph)
        self.assertFalse(prof.fused_fp8_decode)
        self.assertFalse(prof.vit_fp8_opt)

        backend = make_kv_backend(prof, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16)
        self.assertIsInstance(backend, PagedFP8Backend)
        self.assertEqual(backend.kind, "paged_fp8")
        self.assertEqual(backend.kv_dtype_name, "paged_fp8")
        self.assertFalse(backend.is_sm90_contig_fp8)
        self.assertTrue(backend.uses_sm120_prefill)
        self.assertEqual(backend.nsplit, 32)

    def test_generic_capability_defaults(self):
        for cap in ((8, 9), None):
            with self.subTest(cap=cap):
                prof = ap.resolve_arch_profile(cap, sm_count=128, kv_heads=4, env={})
                self.assertEqual(prof.arch_name, "generic")
                self.assertFalse(prof.is_sm90)
                self.assertFalse(prof.is_sm120)
                self.assertFalse(prof.use_fast_accum)
                self.assertEqual(prof.kv_backend_kind, "paged_fp8")
                self.assertEqual(prof.vit_attn_mode, "fa_varlen")
                self.assertFalse(prof.unified_decode_graph)
                self.assertFalse(prof.fused_fp8_decode)
                self.assertFalse(prof.vit_fp8_opt)
                backend = make_kv_backend(prof, 16, 4, 256, torch.bfloat16)
                self.assertIsInstance(backend, PagedFP8Backend)
                self.assertFalse(backend.uses_sm120_prefill)

    def test_sm120_ab_env_overrides_preserve_sm120_safe_invariants(self):
        env = {
            "UNIFIED_DECODE_GRAPH": "1",
            "FUSED_FP8_DECODE": "1",
            "VIT_FP8_OPT": "1",
            "FUSED_DECODE_NSPLIT": "40",
        }
        prof = ap.resolve_arch_profile((12, 0), sm_count=170, kv_heads=4, env=env)
        self.assertTrue(prof.unified_decode_graph)
        self.assertTrue(prof.fused_fp8_decode)
        self.assertTrue(prof.vit_fp8_opt)
        self.assertEqual(prof.decode_nsplit, 40)
        # Critical SM120 safety invariants must NOT flip when opting into shared paths:
        self.assertFalse(prof.use_fast_accum)
        self.assertEqual(prof.kv_backend_kind, "paged_fp8")
        self.assertEqual(prof.vit_attn_mode, "fa_varlen")
        self.assertEqual(prof.gdn_bv, 16)
        self.assertEqual(prof.draft_block_h, 128)
        self.assertFalse(prof.draft_use_fp16)

    def test_env_flags_disable_sm90_defaults(self):
        off = {
            "UNIFIED_DECODE_GRAPH": "0",
            "FUSED_FP8_DECODE": "0",
            "VIT_FP8_OPT": "0",
            "SM90_FA3_KV": "0",
        }
        prof = ap.resolve_arch_profile((9, 0), sm_count=132, kv_heads=4, env=off)
        self.assertFalse(prof.unified_decode_graph)
        self.assertFalse(prof.fused_fp8_decode)
        self.assertFalse(prof.vit_fp8_opt)
        self.assertEqual(prof.kv_backend_kind, "paged_fp8")
        self.assertEqual(prof.decode_nsplit, 32)

    def test_removed_sm90_prefixed_flags_are_ignored(self):
        old_names = {
            "SM90_UNIFIED_DECODE_GRAPH": "0",
            "SM90_FUSED_FP8_DECODE": "0",
            "SM90_VIT_OPT": "0",
            "SM90_FP8_NSPLIT": "44",
        }
        prof = ap.resolve_arch_profile((9, 0), sm_count=132, kv_heads=4, env=old_names)
        self.assertTrue(prof.unified_decode_graph)
        self.assertTrue(prof.fused_fp8_decode)
        self.assertTrue(prof.vit_fp8_opt)
        self.assertEqual(prof.kv_backend_kind, "sm90_contig_fp8_vt")
        self.assertEqual(prof.decode_nsplit, 44)

    def test_frozen_profile_and_mocked_get_arch_profile(self):
        prof = ap.resolve_arch_profile((9, 0), sm_count=132, env={})
        with self.assertRaises(FrozenInstanceError):
            prof.use_fast_accum = False  # type: ignore[misc]

        with (
            patch.object(ap, "get_device_capability_cached", return_value=(12, 0)),
            patch.object(ap, "get_sm_count_cached", return_value=170),
            patch.dict("os.environ", {"VIT_FP8_OPT": "1"}, clear=False),
        ):
            p120 = ap.get_arch_profile("cuda:0")
            self.assertEqual(p120.arch_name, "sm120")
            self.assertTrue(p120.vit_fp8_opt)
            self.assertEqual(p120.vit_attn_mode, "fa_varlen")


if __name__ == "__main__":
    unittest.main()
