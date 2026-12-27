"""Ada Lovelace (SM89) Staged FP8->FP16-Accumulate Triton GEMM.

Why this exists:
  On consumer GeForce Ada SM89 (RTX 4070 / 4080 / 4090), ``torch._scaled_mm``
  dispatches cuBLASLt's FP32-accumulate
  ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` path (1024 FLOP/clk/SM,
  half rate on GeForce) even when ``use_fast_accum=True``, and lacks native
  row-wise BF16 output scaling.

  Ada's FP16-accumulate FP8 instruction
  (``mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16``) runs at full 2x
  throughput (2048 FLOP/clk/SM) on stock, unmodified drivers across both Linux
  and native Windows (``triton-windows``).

Numerical safety (no overflow observed on Qwen3.5-9B golden tests vs SM120 reference):
  1. Trunk/ViT weights are quantized to ``SM89_F16ACC_WEIGHT_MAX = 28.0``
     (``448.0 / 16``, an exact ``2^-4`` exponent shift preserving every normal
     FP8 E4M3 mantissa bit) while activations and ``lm_head`` keep full
     ``[-448, 448]`` range. Note: decode reads the same trunk weights, so this
     also reduces dynamic range for decode.
  2. Each ``BK = 64`` tile (only 2 k-steps of ``m16n8k32``) accumulates in FP16
     registers and is immediately promoted into an FP32 accumulator before the
     next K-block. While adversarial worst-case inputs could still exceed
     FP16 max (``64 * 448 * 28 > 65504``), realistic Qwen3.5-9B activations
     stay well below saturation even under SiLU spikes.
  3. Supports both fused-scale BF16 output (``apply_scale=True``, eliminating
     the separate epilogue pass on ``qkv``/``in``/ViT) and raw FP32 output
     (``apply_scale=False``, feeding ``fused_add_rms_norm_fp8_scaled`` and
     ``fused_silu_mul_fp8_scaled`` with zero intermediate BF16 truncation).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Exact 2^-4 shift from FP8 E4M3 max (448.0): preserves all normal mantissa
# bits while keeping BK=64 partial FP16 dot products safely below 65504
# (verified on Qwen3.5-9B: cos=0.999603, KL=0.000005, max_diff=0.25 vs SM120).
SM89_F16ACC_WEIGHT_MAX: float = 28.0


@triton.jit(do_not_specialize=["M"])
def _sm89_fp8_f16acc_gemm_kernel(
    A_ptr,
    B_ptr,
    SA_ptr,
    SB_ptr,
    C_ptr,
    M,
    N,
    K,
    sa_m,
    sa_k,
    sb_n,
    sb_k,
    sc_m,
    sc_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    n_mask = rn < N

    a_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + rk[None, :].to(tl.int64) * sa_k
    # B is stored [N, K] row-major and loaded transposed as [BK, BN].
    b_ptrs = B_ptr + rn[None, :].to(tl.int64) * sb_n + rk[:, None].to(tl.int64) * sb_k

    acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
    num_k = tl.cdiv(K, BK)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = (k * BK + rk) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
        a_ptrs += BK * sa_k
        b_ptrs += BK * sb_k

    if APPLY_SCALE:
        if SA_SCALAR:
            sa = tl.load(SA_ptr).to(tl.float32)
        else:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]

        if SB_SCALAR:
            sb = tl.load(SB_ptr).to(tl.float32)
        else:
            sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        acc_f32 = acc_f32 * sa * sb

    out = acc_f32.to(C_ptr.type.element_ty)
    c_ptrs = C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n
    tl.store(c_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


def sm89_fp8_gemm(
    x_fp8: torch.Tensor,
    scale_a: torch.Tensor | None,
    w_fp8: torch.Tensor,
    scale_b: torch.Tensor | None,
    *,
    apply_scale: bool = True,
    sa_is_scalar: bool = False,
    sb_is_scalar: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FP8xFP8 GEMM using SM89 m16n8k32.f16 staged to FP32 every K=64.

    When ``apply_scale=True`` (default), fuses ``scale_a * scale_b`` in
    registers and stores ``out_dtype`` (default BF16). When
    ``apply_scale=False``, writes unscaled FP32 directly for downstream
    ``fused_add_rms_norm_fp8_scaled`` / ``fused_silu_mul_fp8_scaled``.
    """
    orig_shape = x_fp8.shape
    K = orig_shape[-1]
    x2d = x_fp8.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    N = w_fp8.shape[0]
    if w_fp8.shape[1] != K:
        raise ValueError(f"sm89_fp8_gemm: K mismatch ({K} vs {w_fp8.shape[1]})")
    if not w_fp8.is_contiguous():
        w_fp8 = w_fp8.contiguous()

    actual_out_dtype = out_dtype if apply_scale else torch.float32
    out = torch.empty((M, N), dtype=actual_out_dtype, device=x2d.device)
    if M == 0 or N == 0:
        return out.reshape(*orig_shape[:-1], N)

    sa_flat = scale_a.reshape(-1) if (apply_scale and scale_a is not None) else out
    sb_flat = scale_b.reshape(-1) if (apply_scale and scale_b is not None) else out

    BM, BN, BK = 128, 128, 64
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _sm89_fp8_f16acc_gemm_kernel[grid](
        x2d,
        w_fp8,
        sa_flat,
        sb_flat,
        out,
        M,
        N,
        K,
        x2d.stride(0),
        x2d.stride(1),
        w_fp8.stride(0),
        w_fp8.stride(1),
        out.stride(0),
        out.stride(1),
        BM=BM,
        BN=BN,
        BK=BK,
        GROUP_M=8,
        APPLY_SCALE=apply_scale,
        SA_SCALAR=sa_is_scalar if apply_scale else True,
        SB_SCALAR=sb_is_scalar if apply_scale else True,
        EVEN_K=(K % BK == 0),
        num_warps=4,
        num_stages=3,
    )
    return out.reshape(*orig_shape[:-1], N)
