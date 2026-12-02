"""KV_CACHE_DTYPE=bf16: ContigBF16Backend selection, cache writes and attention.

Turn removal (slide_and_rotate) is covered numerically in test_cache_range_sliding.
"""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash import config
from sash.kernels import arch_profile as ap
from sash.kernels.kv_backend import (ContigBF16Backend, PagedFP8Backend, SM90ContigFP8VTBackend,
                                     make_kv_backend)

Q_HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8


def reference_attention(q, k, v):
    """Causal GQA attention with the mask aligned to the end of the keys, in float32."""
    t_q, t_k = q.shape[1], k.shape[1]
    group = q.shape[2] // k.shape[2]
    k = k.float().repeat_interleave(group, dim=2)
    v = v.float().repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) * q.shape[-1] ** -0.5
    query_pos = torch.arange(t_q)[:, None] + (t_k - t_q)
    scores = scores.masked_fill(torch.arange(t_k)[None, :] > query_pos, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v).to(q.dtype)


def reference_flash_module():
    """FlashAttention's documented semantics, so the cache bookkeeping can run on CPU."""
    def flash_attn_func(q, k, v, causal):
        assert causal
        return reference_attention(q, k, v)

    def flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, causal):
        assert causal
        start = int(cache_seqlens.item())
        end = start + q.shape[1]
        k_cache[:, start:end].copy_(k)
        v_cache[:, start:end].copy_(v)
        return reference_attention(q, k_cache[:, :end], v_cache[:, :end])

    module = types.ModuleType("sash.kernels.attention_backend")
    module.flash_attn_func = flash_attn_func
    module.flash_attn_with_kvcache = flash_attn_with_kvcache
    return module


def run_turns(backend, ex, q, k, v, prefill_chunks, decode_steps, device):
    """Prefill in chunks, then decode T=4 steps; return every output in order."""
    outputs, pos = [], 0
    for size in prefill_chunks:
        sl = slice(pos, pos + size)
        outputs.append(backend.prefill_attn(ex, 0, q[:, sl], k[:, sl], v[:, sl], pos))
        pos += size
    for _ in range(decode_steps):
        sl = slice(pos, pos + 4)
        kv_len = torch.tensor([pos], dtype=torch.int32, device=device)
        outputs.append(backend.decode_attn(ex, 0, q[:, sl], k[:, sl], v[:, sl], kv_len))
        pos += 4
    return torch.cat(outputs, dim=1), pos


def random_qkv(n, dtype, device):
    gen = torch.Generator().manual_seed(5)
    make = lambda heads: torch.randn((1, n, heads, HEAD_DIM), generator=gen).to(dtype=dtype, device=device)
    return make(Q_HEADS), make(KV_HEADS), make(KV_HEADS)


class SelectionTests(unittest.TestCase):
    def test_bf16_is_opt_in_on_every_architecture(self):
        for capability, sm_count, fp8_backend in (((9, 0), 132, SM90ContigFP8VTBackend),
                                                   ((12, 0), 170, PagedFP8Backend),
                                                   ((8, 9), 128, PagedFP8Backend)):
            with self.subTest(capability=capability):
                prof = ap.resolve_arch_profile(capability, sm_count=sm_count, kv_heads=KV_HEADS, env={})
                default = make_kv_backend(prof, Q_HEADS, KV_HEADS, HEAD_DIM, torch.bfloat16)
                self.assertIsInstance(default, fp8_backend)
                bf16 = make_kv_backend(prof, Q_HEADS, KV_HEADS, HEAD_DIM, torch.bfloat16, "bf16")
                self.assertIsInstance(bf16, ContigBF16Backend)
                self.assertEqual((bf16.kind, bf16.kv_dtype_name), ("contig_bf16", "bf16"))
                self.assertFalse(bf16.is_sm90_contig_fp8 or bf16.uses_sm120_prefill)

    def test_setting_defaults_to_fp8_and_rejects_unknown_values(self):
        self.assertEqual(config.get_str("KV_CACHE_DTYPE", environ={}), "fp8")
        self.assertEqual(config.get_str("KV_CACHE_DTYPE", environ={"KV_CACHE_DTYPE": "bf16"}), "bf16")
        for value in ("fp16", "BF16", "1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "KV_CACHE_DTYPE"):
                config.validate({"KV_CACHE_DTYPE": value})
        prof = ap.resolve_arch_profile((12, 0), sm_count=170, kv_heads=KV_HEADS, env={})
        with self.assertRaisesRegex(ValueError, "KV_CACHE_DTYPE"):
            make_kv_backend(prof, Q_HEADS, KV_HEADS, HEAD_DIM, torch.bfloat16, "fp16")


class CacheTests(unittest.TestCase):
    def setUp(self):
        prof = ap.resolve_arch_profile((12, 0), sm_count=170, kv_heads=KV_HEADS, env={})
        self.backend = make_kv_backend(prof, Q_HEADS, KV_HEADS, HEAD_DIM, torch.float32, "bf16")
        self.ex = types.SimpleNamespace(kv={0: self.backend.alloc(64, "cpu")})

    def test_alloc_is_contiguous_and_sized_by_max_len(self):
        for cache in self.ex.kv[0]:
            self.assertEqual(tuple(cache.shape), (1, 64, KV_HEADS, HEAD_DIM))
            self.assertEqual(cache.dtype, torch.float32)
            self.assertTrue(cache.is_contiguous())

    def test_chunked_prefill_and_decode_match_full_attention(self):
        q, k, v = random_qkv(40, torch.float32, "cpu")
        with patch.dict(sys.modules, {"sash.kernels.attention_backend": reference_flash_module()}):
            out, n = run_turns(self.backend, self.ex, q, k, v, (13, 11, 4), 3, "cpu")
        torch.testing.assert_close(out, reference_attention(q[:, :n], k[:, :n], v[:, :n]))
        kc, vc = self.ex.kv[0]
        torch.testing.assert_close(kc[:, :n], k[:, :n], rtol=0, atol=0)
        torch.testing.assert_close(vc[:, :n], v[:, :n], rtol=0, atol=0)
        self.assertEqual(kc[:, n:].abs().sum().item(), 0)

    def test_snapshot_restores_the_saved_prefix(self):
        q, k, v = random_qkv(24, torch.float32, "cpu")
        with patch.dict(sys.modules, {"sash.kernels.attention_backend": reference_flash_module()}):
            self.backend.prefill_attn(self.ex, 0, q[:, :16], k[:, :16], v[:, :16], 0)
            snap = self.backend.snapshot_state(self.ex, 16)
            self.backend.prefill_attn(self.ex, 0, q[:, :8], k[:, 16:], v[:, 16:], 8)
        self.backend.restore_state(self.ex, snap)
        torch.testing.assert_close(self.ex.kv[0][0][:, :16], k[:, :16], rtol=0, atol=0)
        torch.testing.assert_close(self.ex.kv[0][1][:, :16], v[:, :16], rtol=0, atol=0)

    def test_slide_and_rotate_chunked_overlapping_matches_exact_copy(self):
        # Covers drop_len < keep_len, drop_len > keep_len, and keep_len > 4096 chunks.
        for seq, offset, drop_len in ((32, 4, 3), (32, 4, 20), (10000, 128, 900)):
            with self.subTest(seq=seq, offset=offset, drop_len=drop_len):
                kc = torch.arange(seq * KV_HEADS * HEAD_DIM, dtype=torch.float32).reshape(1, seq, KV_HEADS, HEAD_DIM)
                vc = -kc.clone()
                expected_k = kc.clone()
                expected_v = vc.clone()
                new_seq = seq - drop_len
                expected_k[0, offset:new_seq].copy_(kc[0, offset + drop_len:seq].clone())
                expected_v[0, offset:new_seq].copy_(vc[0, offset + drop_len:seq].clone())
                ex = types.SimpleNamespace(kv={0: [kc, vc]})
                self.backend.slide_and_rotate(ex, offset, seq, drop_len, rope_count=0)
                torch.testing.assert_close(kc, expected_k, rtol=0, atol=0)
                torch.testing.assert_close(vc, expected_v, rtol=0, atol=0)


def _has_flash_attn():
    if not torch.cuda.is_available():
        return False
    try:
        from sash.kernels import attention_backend  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_has_flash_attn(), "CUDA and FlashAttention required")
class FlashAttentionTests(unittest.TestCase):
    def test_real_flash_attention_matches_reference(self):
        prof = ap.get_arch_profile("cuda", kv_heads=KV_HEADS)
        backend = make_kv_backend(prof, Q_HEADS, KV_HEADS, 128, torch.bfloat16, "bf16")
        global HEAD_DIM
        saved, HEAD_DIM = HEAD_DIM, 128   # FlashAttention needs a realistic head size
        try:
            q, k, v = random_qkv(1100, torch.bfloat16, "cuda")
        finally:
            HEAD_DIM = saved
        ex = types.SimpleNamespace(kv={0: backend.alloc(2048, "cuda")})
        out, n = run_turns(backend, ex, q, k, v, (512, 300, 264), 6, "cuda")
        expected = reference_attention(q[:, :n].cpu(), k[:, :n].cpu(), v[:, :n].cpu())
        torch.testing.assert_close(out.float().cpu(), expected.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
