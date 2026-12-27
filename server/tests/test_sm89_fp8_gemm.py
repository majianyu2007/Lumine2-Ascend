"""Unit and GPU tests for the Ada SM89 staged FP8->FP16-accumulate Triton GEMM."""
from __future__ import annotations

import unittest

import torch
from sash.kernels.arch_profile import resolve_arch_profile
from sash.kernels.sm89_fp8_gemm import (
    SM89_F16ACC_WEIGHT_MAX,
    _sm89_fp8_f16acc_gemm_kernel,
    sm89_fp8_gemm,
)
from sash.kernels.triton_jit_guard import arm_guard, reset_guard, snapshot


class TestSM89ArchProfile(unittest.TestCase):
    def test_sm89_opt_in_default_off_and_override(self):
        p_default = resolve_arch_profile((8, 9), sm_count=76, env={})
        self.assertTrue(p_default.is_sm89)
        self.assertFalse(p_default.sm89_fp16_accum)
        self.assertTrue(p_default.sm89_rowwise_fast_accum)

        p_on = resolve_arch_profile((8, 9), sm_count=76, env={"SM89_FP16_ACCUM": "1"})
        self.assertTrue(p_on.sm89_fp16_accum)
        self.assertFalse(p_on.sm89_rowwise_fast_accum)

        p_off = resolve_arch_profile((8, 9), sm_count=76, env={"SM89_FP16_ACCUM": "0"})
        self.assertFalse(p_off.sm89_fp16_accum)
        self.assertTrue(p_off.sm89_rowwise_fast_accum)

        p_rw_off = resolve_arch_profile((8, 9), sm_count=76, env={"SM89_ROWWISE_FAST_ACCUM": "0"})
        self.assertFalse(p_rw_off.sm89_fp16_accum)
        self.assertFalse(p_rw_off.sm89_rowwise_fast_accum)

    def test_non_sm89_never_enables_sm89_fp8_paths(self):
        for cap in ((9, 0), (12, 0), (8, 6)):
            p = resolve_arch_profile(
                cap, sm_count=70, env={"SM89_FP16_ACCUM": "1", "SM89_ROWWISE_FAST_ACCUM": "1"}
            )
            self.assertFalse(p.sm89_fp16_accum)
            self.assertFalse(p.sm89_rowwise_fast_accum)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
    "Requires an Ada SM89 CUDA GPU",
)
class TestSM89FP8GemmGPU(unittest.TestCase):
    def test_rowwise_scalar_and_raw_fp32_accuracy_under_outliers(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        M, N, K = 137, 4096, 12288
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        x[:, :16] *= 15.0
        x[:, 16:20] *= 50.0
        w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * (K ** -0.5)
        w[:, :16] *= 4.0
        ref = x.float() @ w.float().t()

        amax_w = w.abs().max().clamp(min=1e-12)
        w_fp8 = (
            (w.float() * (SM89_F16ACC_WEIGHT_MAX / amax_w))
            .clamp(-SM89_F16ACC_WEIGHT_MAX, SM89_F16ACC_WEIGHT_MAX)
            .to(torch.float8_e4m3fn)
        )
        sb_col = (amax_w / SM89_F16ACC_WEIGHT_MAX).to(torch.float32).view(1, 1).expand(1, N).contiguous()
        sb_scalar = (amax_w / SM89_F16ACC_WEIGHT_MAX).to(torch.float32).view(1)

        amax_x = x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)
        x_fp8 = (x.float() * (448.0 / amax_x)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sa_row = (amax_x / 448.0).to(torch.float32)

        # Row-wise fused BF16
        out_row = sm89_fp8_gemm(x_fp8, sa_row, w_fp8, sb_col, sa_is_scalar=False, sb_is_scalar=False)
        self.assertEqual(out_row.shape, (M, N))
        self.assertEqual(out_row.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out_row).all())
        cos_row = torch.nn.functional.cosine_similarity(
            ref.flatten(), out_row.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_row, 0.998)

        # Raw unscaled FP32 (for fused_add_rms_norm_fp8_scaled / fused_silu_mul_fp8_scaled)
        raw_f32 = sm89_fp8_gemm(x_fp8, None, w_fp8, None, apply_scale=False, out_dtype=torch.float32)
        self.assertEqual(raw_f32.dtype, torch.float32)
        self.assertTrue(torch.isfinite(raw_f32).all())
        scaled_f32 = raw_f32 * sa_row * sb_col
        cos_raw = torch.nn.functional.cosine_similarity(
            ref.flatten(), scaled_f32.flatten(), dim=0
        ).item()
        self.assertGreater(cos_raw, 0.998)

        # Scalar activation quantization (ViT path)
        amax_xt = x.abs().max().clamp(min=1e-12)
        xt_fp8 = (x.float() * (448.0 / amax_xt)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sa_scalar = (amax_xt / 448.0).to(torch.float32).view(1)
        out_sc = sm89_fp8_gemm(xt_fp8, sa_scalar, w_fp8, sb_scalar, sa_is_scalar=True, sb_is_scalar=True)
        self.assertTrue(torch.isfinite(out_sc).all())
        cos_sc = torch.nn.functional.cosine_similarity(
            ref.flatten(), out_sc.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_sc, 0.995)

    def test_native_sm89_rowwise_bf16_fast_accum_accuracy(self):
        dev = torch.device("cuda")
        try:
            probe = torch.zeros(16, 16, device=dev).to(torch.float8_e4m3fn)
            torch._scaled_mm(
                probe[:4], probe.t(),
                scale_a=torch.ones(4, 1, device=dev),
                scale_b=torch.ones(1, 16, device=dev),
                out_dtype=torch.bfloat16, use_fast_accum=True,
            )
        except RuntimeError as exc:
            self.skipTest(f"Rowwise BF16 FP8 _scaled_mm unsupported on this PyTorch build: {exc}")

        torch.manual_seed(2)
        M, N, K = 137, 4096, 12288
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        x[:, :16] *= 15.0
        w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * (K ** -0.5)
        ref = x.float() @ w.float().t()

        amax_w = w.abs().max().clamp(min=1e-12)
        w_fp8 = (w.float() * (448.0 / amax_w)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sb_col = (amax_w / 448.0).to(torch.float32).view(1, 1).expand(1, N).contiguous()
        amax_x = x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)
        x_fp8 = (x.float() * (448.0 / amax_x)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sa_row = (amax_x / 448.0).to(torch.float32)

        out = torch._scaled_mm(
            x_fp8, w_fp8.t(), scale_a=sa_row, scale_b=sb_col,
            out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        self.assertEqual(out.shape, (M, N))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.998)

    def test_emits_f16_mma_and_zero_post_warmup_jit(self):
        torch.manual_seed(1)
        dev = torch.device("cuda")
        N, K = 1024, 4096
        w_fp8 = (torch.randn(N, K, device=dev) * 4.0).clamp(-28.0, 28.0).to(torch.float8_e4m3fn)
        sb = torch.ones(1, N, dtype=torch.float32, device=dev)

        x_w = torch.randn(17, K, device=dev).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sa_w = torch.ones(17, 1, dtype=torch.float32, device=dev)
        out_w = torch.empty((17, N), dtype=torch.bfloat16, device=dev)
        compiled = _sm89_fp8_f16acc_gemm_kernel[(1 * (N // 128),)](
            x_w, w_fp8, sa_w.reshape(-1), sb.reshape(-1), out_w,
            17, N, K,
            x_w.stride(0), x_w.stride(1), w_fp8.stride(0), w_fp8.stride(1), out_w.stride(0), out_w.stride(1),
            BM=128, BN=128, BK=64, GROUP_M=8,
            APPLY_SCALE=True, SA_SCALAR=False, SB_SCALAR=False, EVEN_K=True,
            num_warps=4, num_stages=3,
        )
        ptx = compiled.asm.get("ptx", "")
        self.assertIn(
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16",
            ptx,
            "Expected SM89 FP8->FP16 accumulate MMA instruction in compiled PTX",
        )
        # Also warm up raw FP32 variant
        sm89_fp8_gemm(x_w, None, w_fp8, None, apply_scale=False, out_dtype=torch.float32)

        arm_guard(strict=True)
        try:
            for M in (1, 16, 64, 905, 1024):
                x = torch.randn(M, K, device=dev).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                sa = torch.ones(M, 1, dtype=torch.float32, device=dev)
                out = sm89_fp8_gemm(x, sa, w_fp8, sb, sa_is_scalar=False, sb_is_scalar=False)
                raw = sm89_fp8_gemm(x, None, w_fp8, None, apply_scale=False, out_dtype=torch.float32)
                self.assertEqual(out.shape, (M, N))
                self.assertEqual(raw.shape, (M, N))
            snap = snapshot()
            self.assertEqual(snap["post_warmup_jit_compiles"], 0)
            self.assertEqual(snap["post_warmup_new_specializations"], 0)
        finally:
            reset_guard()


if __name__ == "__main__":
    unittest.main()
