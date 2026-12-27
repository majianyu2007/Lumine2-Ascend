"""Unit and GPU tests for AMD ROCm dispatch, FP8 gating, and BF16-dot paged-FP8 prefill."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash import config
from sash.kernels import arch_profile
from sash.kernels import attention_portable as ap
from sash.kernels import paged_kv as pkv


def _ref_br_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    B, T_q, QH, D = q.shape
    T_k = k.shape[1]
    KVH = k.shape[2]
    rep = QH // KVH
    qf = q.transpose(1, 2).float()
    kf = k.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    vf = v.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (D ** -0.5)
    if causal:
        offset = T_k - T_q
        q_pos = torch.arange(T_q, device=q.device)[:, None]
        k_pos = torch.arange(T_k, device=q.device)[None, :]
        mask = k_pos <= (offset + q_pos)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2)


def _triton_cache_count(jit_fn) -> int:
    dc = getattr(jit_fn, "device_caches", None)
    if dc is not None:
        return sum(len(entry[0]) if isinstance(entry, tuple) else len(entry) for entry in dc.values())
    c = getattr(jit_fn, "cache", {})
    return sum(len(v) for v in c.values())


class ROCmConfigAndDispatchTests(unittest.TestCase):
    def test_recommended_backend_routes_rocm_to_portable(self):
        with patch.object(torch.version, "hip", "7.2.0"):
            self.assertEqual(config.recommended_backend(), "portable")

    def test_fa3_backend_rejects_rocm_even_at_capability_9_0(self):
        import sash.kernels.attention_backend as ab

        try:
            with (
                patch.dict("os.environ", {"ATTENTION_BACKEND": "fa3"}, clear=False),
                patch.object(torch.version, "hip", "7.2.0"),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(gcnArchName="gfx90a:sramecc+:xnack-"),
                ),
                self.assertRaisesRegex(RuntimeError, r"ROCm gfx90a"),
            ):
                importlib.reload(ab)
        finally:
            importlib.reload(ab)

    def test_probe_fp8_mm_supported_requires_both_bf16_and_fp32_out_dtypes(self):
        seen_dtypes = []
        fake_probe = torch.zeros(16, 16, dtype=torch.bfloat16)
        fake_unit = torch.ones(1, dtype=torch.float32)

        def fake_scaled_mm(*args, out_dtype=None, **kwargs):
            seen_dtypes.append(out_dtype)
            if out_dtype == torch.float32:
                raise RuntimeError("fp32 output unsupported")
            return fake_probe

        with (
            patch.dict(arch_profile._FP8_MM_CACHE, {}, clear=True),
            patch.object(arch_profile, "_resolve_device_index", return_value=0),
            patch.object(torch, "zeros", return_value=fake_probe),
            patch.object(torch, "ones", return_value=fake_unit),
            patch.object(torch, "_scaled_mm", side_effect=fake_scaled_mm),
        ):
            self.assertFalse(arch_profile.probe_fp8_mm_supported("cuda:0"))
            self.assertEqual(seen_dtypes, [torch.bfloat16, torch.float32])

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_use_tens_f32_fp8_false_when_fp8_mm_unsupported(self):
        already_loaded = "sash.engine" in sys.modules
        tmp_ctx = None
        env_ctx = None
        if not already_loaded and not os.environ.get("MODEL_PATH"):
            tmp_ctx = tempfile.TemporaryDirectory()
            cfg = {
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "vocab_size": 248320,
                "num_hidden_layers": 32,
                "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)],
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_conv_kernel_dim": 4,
            }
            (Path(tmp_ctx.name) / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            env_ctx = patch.dict("os.environ", {"MODEL_PATH": tmp_ctx.name}, clear=False)
            env_ctx.start()
        try:
            from sash import engine

            torch.manual_seed(0)
            with (
                patch.object(engine, "_SUPPORTS_FP8_MM", False),
                patch.object(engine, "_ROWWISE_FP8", False),
            ):
                for m in (1, 4, 64, 512):
                    self.assertFalse(engine._use_tens_f32_fp8(m, 4096, 4096))

                # Verify M <= 4 routes to fp8w_bf16a_gemm instead of _fp8_mm_raw.
                x_fp8 = torch.zeros(1, 4, 64, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                sa = torch.ones(4, 1, device="cuda", dtype=torch.float32)
                w_fp8 = torch.zeros(32, 64, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                ws = torch.ones(1, 32, device="cuda", dtype=torch.float32)
                sentinel = torch.zeros(4, 32, device="cuda", dtype=torch.bfloat16)
                with (
                    patch.object(engine, "fp8w_bf16a_gemm", return_value=sentinel) as mock_gemv,
                    patch.object(engine, "_fp8_mm_raw", side_effect=AssertionError("must not call _fp8_mm_raw")),
                ):
                    out = engine._fp8_linear_or_raw(x_fp8, sa, w_fp8, ws, raw_ok=True)
                    mock_gemv.assert_called_once()
                    self.assertEqual(tuple(out.shape), (1, 4, 32))

                # Verify M > 4 and fp8_linear_tensor fall back to BF16 F.linear without _scaled_mm.
                x_m8 = (torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.5)
                w_bf16 = (torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 0.5)
                x_m8_fp8, sa_m8 = engine.fp8_quant_act(x_m8)
                x_t_fp8, sa_t = engine.fp8_quant_tensor(x_m8.reshape(8, 64))
                w_q, ws_q = engine.fp8_quant_w(w_bf16)
                w_qt, ws_qt = engine.fp8_quant_w_tensor(w_bf16)
                with patch.object(torch, "_scaled_mm", side_effect=AssertionError("must not call _scaled_mm")):
                    out_m8 = engine._fp8_linear_or_raw(x_m8_fp8, sa_m8, w_q, ws_q, raw_ok=True)
                    out_tens = engine.fp8_linear_tensor(x_t_fp8.reshape(1, 8, 64), sa_t, w_qt, ws_qt)
                ref_m8 = torch.nn.functional.linear(
                    x_m8_fp8.reshape(8, 64).float() * sa_m8.float(),
                    w_q.float(),
                ) * ws_q.float()
                ref_tens = torch.nn.functional.linear(
                    x_t_fp8.float() * (sa_t * ws_qt).float(),
                    w_qt.float(),
                )
                torch.testing.assert_close(out_m8.reshape(8, 32).float(), ref_m8, atol=5e-2, rtol=2e-2)
                torch.testing.assert_close(out_tens.reshape(8, 32).float(), ref_tens, atol=5e-2, rtol=2e-2)

                # Verify chunked fp8_quant_w matches the single-shot quantization path bit-for-bit.
                w_ref_fp8, ws_ref = engine.fp8_quant_w(w_bf16)
                with (
                    patch.object(engine, "_FP8_QUANT_CHUNK_THRESHOLD", 128),
                    patch.object(engine, "_FP8_QUANT_CHUNK_ELEMS", 512),
                ):
                    w_chk_fp8, ws_chk = engine.fp8_quant_w(w_bf16)
                self.assertTrue(torch.equal(w_chk_fp8.view(torch.uint8), w_ref_fp8.view(torch.uint8)))
                self.assertTrue(torch.equal(ws_chk, ws_ref))
        finally:
            if not already_loaded:
                sys.modules.pop("sash.engine", None)
            if env_ctx is not None:
                env_ctx.stop()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    @torch.inference_mode()
    def test_paged_fp8_prefill_bf16_dot_matches_reference_and_zero_extra_jit(self):
        torch.manual_seed(2)
        H, KH, D = 16, 4, 256
        sm_scale = D ** -0.5
        max_len = 1024
        k_all = torch.randn(1, max_len, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        v_all = torch.randn(1, max_len, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        k_fp8 = k_all.to(torch.float8_e4m3fn)
        v_fp8 = v_all.to(torch.float8_e4m3fn)
        kpool = pkv.alloc_paged_pool(max_len, KH, D, torch.float8_e4m3fn, "cuda")
        vpool = pkv.alloc_paged_pool(max_len, KH, D, torch.float8_e4m3fn, "cuda")
        fi = pkv._tok_flat(0, max_len, KH, pkv.PAGE_SIZE, "cuda")
        pkv.paged_append(kpool, None, k_fp8[0], fi=fi)
        pkv.paged_append(vpool, None, v_fp8[0], fi=fi)

        # Warm one call so subsequent shapes/splits must hit the compiled kernel cache.
        q_warm = torch.randn(1, 16, H, D, device="cuda", dtype=torch.bfloat16) * 0.5
        pkv.fused_prefill_attn_fp8_paged(
            q_warm, kpool, vpool, 256, sm_scale, nsplit=2, use_fp8_dot=False,
        )
        cache_before = _triton_cache_count(pkv._prefill_attn_split_kernel_fp8_paged)

        cases = [
            (1, 50, 1),
            (1, 50, 4),      # num_blocks < nsplit exercises empty-split early exit
            (13, 128, 1),
            (13, 129, 2),
            (45, 218, 4),
            (137, 1024, 8),
        ]
        for Lq, Lk, nsplit in cases:
            with self.subTest(Lq=Lq, Lk=Lk, nsplit=nsplit):
                q = torch.randn(1, Lq, H, D, device="cuda", dtype=torch.bfloat16) * 0.5
                ref = _ref_br_causal_attn(
                    q, k_fp8[:, :Lk].to(torch.bfloat16), v_fp8[:, :Lk].to(torch.bfloat16), causal=True,
                )
                actual = pkv.fused_prefill_attn_fp8_paged(
                    q, kpool, vpool, Lk, sm_scale, nsplit=nsplit, use_fp8_dot=False,
                )
                self.assertFalse(torch.isnan(actual).any())
                torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)

        cache_after = _triton_cache_count(pkv._prefill_attn_split_kernel_fp8_paged)
        self.assertEqual(cache_after, cache_before, "Unexpected post-warmup Triton JIT specialization")

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    @torch.inference_mode()
    def test_portable_triton_prefill_matches_fp32_reference(self):
        torch.manual_seed(1)
        for T_q, T_k, QH, KVH, D in (
            (16, 16, 16, 4, 256),
            (37, 193, 16, 4, 256),
            (1, 129, 16, 4, 256),
            (64, 64, 16, 16, 72),
        ):
            with self.subTest(T_q=T_q, T_k=T_k, D=D):
                q = torch.randn(1, T_q, QH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                k = torch.randn(1, T_k, KVH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                v = torch.randn(1, T_k, KVH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                causal = (D == 256)
                actual = ap._launch_triton_prefill(q, k, v, causal=causal)
                ref = _ref_br_causal_attn(q, k, v, causal=causal)
                torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
