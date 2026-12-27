"""
Custom Triton kernels for the Qwen3.5 inference stack.

Kernels
-------
gemma_rms_norm(x, w)
    Fused GemmaRMSNorm: out = (x / rms(x)) * (1 + w).
    fp32 RMS accumulation; intermediate bf16 cast before weight multiply
    matches the original eager formula's cast order exactly (bit-exact).
    Handles non-contiguous input strides (q/k head tensors after chunk()).

fused_rms_norm_fp8(x, w) -> (fp8_out, scale_a)
    GemmaRMSNorm + FP8 quantise in one kernel. Eliminates BF16 intermediate.
    For decode (T=1). scale_a is the activation scale for torch._scaled_mm.

fused_add_rms_norm_fp8(x, r, w) -> (fp8_out, scale_a)
    x += r in-place, then GemmaRMSNorm + FP8 quant. Fuses the residual add
    that sits between every pair of matmuls in the transformer decode loop.

fused_silu_mul_fp8(gate, up) -> (fp8_out, scale_a)
    silu(gate) * up + FP8 quantise. Replaces 3 eager kernels (silu, mul,
    quant_act) between FFN gate/up projections and down projection.

fused_sigmoid_mul_fp8(out, gate) -> (fp8_out, scale_a)
    out * sigmoid(gate) + FP8 quantise. Replaces 3 eager kernels between
    flash_attn output and o_proj.

fused_rms_norm_gated_fp8(out, z, w) -> (fp8_out, scale_a)
    Per-head RMSNorm(out) * w * silu(z), then FP8 quantise over the full
    concatenated inner dimension per token. Used for DeltaNet output before
    out_proj. out/z: [tokens, H, D]; w: [D]. fp8_out: [tokens, H*D].

fused_qk_norm_rope(qkv, qn, kn, cos, sin) -> (q, k)
    GemmaRMSNorm + RoPE for q and k heads in one kernel, reading directly
    from the QKV projection output. Replaces 2x gemma_rms_norm + apply_rope
    (5-6 kernels -> 1). q/k: [B*T, Q/KV_HEADS, HEAD_DIM].

fused_qk_norm_rope_prefill(qkv, qn, kn, cos, sin) -> (q, k, gate)
    Prefill variant: BLOCK_T tiling along T for weight-load amortisation.
    Also extracts gate contiguously, eliminating the implicit reshape copy.
    cos/sin: [T, ROT_HALF]. Returns q [B*T, Q_HEADS, HEAD_DIM],
    k [B*T, KV_HEADS, HEAD_DIM], gate [B*T, Q_HEADS, HEAD_DIM].

Numerical tests against eager references: tests/test_kernels.py.
"""
import torch
import triton
import triton.language as tl
from sash.kernels.decode_dequant import _dq_e4m3_bf16

_DEVICE = "cuda"


# ══════════════════════════════════════════════════════════════════════════════
# § 1  GemmaRMSNorm
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _gemma_rms_norm_kernel(
    X_ptr, W_ptr, O_ptr,
    stride_x_row,
    D:     tl.constexpr,
    BLOCK: tl.constexpr,
    EPS:   tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row
    O_ptr = O_ptr + row * D

    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x    = tl.load(X_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        ss  += x * x
    rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)

    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16)
        tl.store(O_ptr + cols, normed * (1.0 + w).to(tl.bfloat16), mask=mask)


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """GemmaRMSNorm: out = (x / rms(x)) * (1 + w).  x: [..., D]  w: [D]."""
    orig_shape = x.shape
    x2d  = x.reshape(-1, orig_shape[-1])
    rows, D = x2d.shape
    out  = torch.empty(rows, D, dtype=x.dtype, device=x.device)
    BLOCK = triton.next_power_of_2(D)
    _gemma_rms_norm_kernel[(rows,)](
        x2d, w, out,
        x2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return out.reshape(orig_shape)


@triton.jit
def _fused_add_gemma_rms_norm_1pass_kernel(
    X_ptr, R_ptr, W_ptr, O_ptr,
    stride_x_row, stride_r_row,
    D:     tl.constexpr,
    BLOCK: tl.constexpr,
    EPS:   tl.constexpr,
):
    row  = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xp   = X_ptr + row * stride_x_row + cols
    x    = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    r    = tl.load(R_ptr + row * stride_r_row + cols, mask=mask, other=0.0).to(tl.float32)
    nx   = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf   = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w    = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    tl.store(O_ptr + row * D + cols, normed, mask=mask)


def fused_add_gemma_rms_norm(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """In-place x += r followed by GemmaRMSNorm(x, w). Matches x.add_(r); gemma_rms_norm(x, w)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x2d = x.reshape(-1, D)
    r2d = r.reshape(-1, D)
    rows = x2d.shape[0]
    if D <= 4096:
        out = torch.empty(rows, D, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(D)
        _fused_add_gemma_rms_norm_1pass_kernel[(rows,)](
            x2d, r2d, w, out,
            x2d.stride(0), r2d.stride(0),
            D=D, BLOCK=BLOCK, EPS=eps,
            num_warps=max(1, min(16, BLOCK // 64)),
        )
        return out.reshape(orig_shape)
    x.add_(r)
    return gemma_rms_norm(x, w, eps=eps)


# ══════════════════════════════════════════════════════════════════════════════
# § 2b  GemmaRMSNorm + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════

_FP8MAX_TRITON = 448.0

@triton.jit
def _rms_norm_fp8_kernel(
    X_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_x_row,
    D:       tl.constexpr,
    BLOCK:   tl.constexpr,
    EPS:     tl.constexpr,
    FP8MAX:  tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row
    cols  = tl.arange(0, BLOCK)
    mask  = cols < D
    x     = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w     = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / D + EPS)
    normed  = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    val     = normed.to(tl.float32)
    amax_val = tl.maximum(tl.max(tl.where(mask, tl.abs(val), 0.0)), 1e-12)
    scale     = amax_val / FP8MAX
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, scale.to(tl.float32))
    q = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_rms_norm_fp8(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + FP8 quantise, per-token scales. Returns (fp8_out [...,D], scale_a [rows,1])."""
    orig_shape = x.shape
    x2d  = x.reshape(-1, orig_shape[-1])
    rows, D = x2d.shape
    fp8_out  = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=x.device)
    scale_a  = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
    BLOCK    = triton.next_power_of_2(D)
    _rms_norm_fp8_kernel[(rows,)](
        x2d, w, fp8_out, scale_a,
        x2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2c  Residual add + GemmaRMSNorm + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses: x += r  (in-place)  →  GemmaRMSNorm(x, w)  →  FP8 quant
# Eliminates the standalone residual-add kernel that sits between every
# matmul pair in the transformer loop. Single register pass for BLOCK == next_pow2(D).

@triton.jit
def _fused_add_rms_norm_fp8_kernel(
    X_ptr, R_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_x_row, stride_r_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row   = tl.program_id(0)
    cols  = tl.arange(0, BLOCK)
    mask  = cols < D
    xp    = X_ptr + row * stride_x_row + cols
    x     = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    r     = tl.load(R_ptr + row * stride_r_row + cols, mask=mask, other=0.0).to(tl.float32)
    nx    = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf    = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w     = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    val   = normed.to(tl.float32)
    amax_val = tl.maximum(tl.max(tl.where(mask, tl.abs(val), 0.0)), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))
    q     = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_add_rms_norm_fp8(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add r to x in-place, then GemmaRMSNorm + FP8 quant.

    x : [..., D]  bf16  modified in-place (x += r)
    r : [..., D]  bf16  residual
    w : [D]       bf16  norm weight
    Returns: (fp8_out [..., D], scale_a [rows, 1])
    """
    orig_shape = x.shape
    D   = orig_shape[-1]
    x2d = x.reshape(-1, D)
    r2d = r.reshape(-1, D)
    rows    = x2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=x.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_add_rms_norm_fp8_kernel[(rows,)](
        x2d, r2d, w, fp8_out, scale_a,
        x2d.stride(0), r2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


@triton.jit
def _fp8_epilogue_scale_kernel(
    IN_ptr, SA_ptr, SB_ptr, OUT_ptr,
    M, N, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask    = cols < N
    sa      = tl.load(SA_ptr + row)
    sb      = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    v       = tl.load(IN_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + row * N + cols, (v * sa * sb).to(tl.bfloat16), mask=mask)


def fp8_epilogue_scale(
    raw: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Apply rowwise scale_a [M, 1] * colwise scale_b [1, N] to tensorwise _scaled_mm FP32 output."""
    M, N = raw.shape
    out  = torch.empty(M, N, dtype=out_dtype, device=raw.device)
    _fp8_epilogue_scale_kernel[(M, triton.cdiv(N, 1024))](
        raw, sa, sb, out, M, N, BLOCK=1024, num_warps=8,
    )
    return out


@triton.jit
def _fused_add_rms_norm_fp8_scaled_kernel(
    X_ptr, RAW_ptr, SA_ptr, SB_ptr, W_ptr, FP8_ptr, OUT_SA_ptr,
    stride_x_row,
    D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, FP8MAX: tl.constexpr,
):
    row  = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xp   = X_ptr + row * stride_x_row + cols
    sa   = tl.load(SA_ptr + row)
    sb   = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    x    = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    r    = tl.load(RAW_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    nx   = (x + (r * sa * sb).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf   = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w    = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    val  = normed.to(tl.float32)
    amax_val = tl.maximum(tl.max(tl.where(mask, tl.abs(val), 0.0)), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(OUT_SA_ptr + row, (amax_val / FP8MAX).to(tl.float32))
    q    = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_add_rms_norm_fp8_scaled(
    x: torch.Tensor, raw: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
    w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x += (raw * sa * sb).bf16 in-place, then GemmaRMSNorm + FP8 quant."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x2d = x.reshape(-1, D)
    rows = x2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=x.device)
    out_sa  = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_add_rms_norm_fp8_scaled_kernel[(rows,)](
        x2d, raw.reshape(rows, D), sa, sb, w, fp8_out, out_sa,
        x2d.stride(0), D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), out_sa


# ══════════════════════════════════════════════════════════════════════════════
# § 2d  silu(gate) * up + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the FFN sequence between gate/up projections and down projection:
#   F.silu(gate) * up  ->  fp8_quant_act(result)

@triton.jit
def _fused_silu_mul_fp8_kernel(
    GATE_ptr, UP_ptr, FP8_ptr, SCALE_ptr,
    stride_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row      = tl.program_id(0)
    GATE_ptr = GATE_ptr + row * stride_row
    UP_ptr   = UP_ptr   + row * stride_row

    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u    = tl.load(UP_ptr   + cols, mask=mask, other=0.0).to(tl.float32)
        act  = (g / (1.0 + tl.exp(-g))) * u
        amax = tl.maximum(amax, tl.abs(act))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u    = tl.load(UP_ptr   + cols, mask=mask, other=0.0).to(tl.float32)
        act  = (g / (1.0 + tl.exp(-g))) * u
        q    = tl.clamp(act * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_silu_mul_fp8(
    gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up + FP8 quant. gate, up: [..., D]. Returns (fp8_out, scale_a [rows,1])."""
    orig_shape = gate.shape
    D       = orig_shape[-1]
    gate2d  = gate.reshape(-1, D)
    up2d    = up.reshape(-1, D)
    rows    = gate2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=gate.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=gate.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_silu_mul_fp8_kernel[(rows,)](
        gate2d, up2d, fp8_out, scale_a,
        gate2d.stride(0),
        D=D, BLOCK=BLOCK, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


@triton.jit
def _fused_silu_mul_bf16_kernel(
    GATE_ptr, UP_ptr, OUT_ptr,
    stride_g_row, stride_u_row, stride_o_row,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask    = cols < D
    g       = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u       = tl.load(UP_ptr   + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
    res     = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
    tl.store(OUT_ptr + row * stride_o_row + cols, res.to(tl.bfloat16), mask=mask)


def fused_silu_mul_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused F.silu(gate) * up in BF16 (decode path). Handles strided gate/up views."""
    orig_shape = gate.shape
    D       = orig_shape[-1]
    gate2d  = gate.reshape(-1, D)
    up2d    = up.reshape(-1, D)
    rows    = gate2d.shape[0]
    out     = torch.empty(rows, D, dtype=gate.dtype, device=gate.device)
    BLOCK   = min(1024, triton.next_power_of_2(D))
    _fused_silu_mul_bf16_kernel[(rows, triton.cdiv(D, BLOCK))](
        gate2d, up2d, out,
        gate2d.stride(0), up2d.stride(0), out.stride(0),
        D=D, BLOCK=BLOCK, num_warps=8,
    )
    return out.reshape(orig_shape)


@triton.jit
def _fused_silu_mul_fp8_scaled_kernel(
    RAW_ptr, SA_ptr, SB_ptr, FP8_ptr, OUT_SA_ptr,
    M, H_DIM: tl.constexpr, BLOCK: tl.constexpr, FP8MAX: tl.constexpr,
):
    # Applies *(sa * sb) in-flight on [M, 2*H_DIM] gate+up raw FP32 -> silu(gate)*up -> FP8.
    # Reuses RAW_ptr[0:H_DIM] scratch to avoid re-evaluating exp() on pass 2.
    row = tl.program_id(0)
    if row >= M:
        return
    sa = tl.load(SA_ptr + row)
    amax = 0.0
    for start in range(0, H_DIM, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < H_DIM
        g_raw = tl.load(RAW_ptr + row * (2 * H_DIM) + cols, mask=mask, other=0.0).to(tl.float32)
        sb_g  = tl.load(SB_ptr + cols, mask=mask, other=0.0)
        g     = (g_raw * sa * sb_g).to(tl.bfloat16).to(tl.float32)
        u_raw = tl.load(RAW_ptr + row * (2 * H_DIM) + H_DIM + cols, mask=mask, other=0.0).to(tl.float32)
        sb_u  = tl.load(SB_ptr + H_DIM + cols, mask=mask, other=0.0)
        u     = (u_raw * sa * sb_u).to(tl.bfloat16).to(tl.float32)
        act   = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
        tl.store(RAW_ptr + row * (2 * H_DIM) + cols, act, mask=mask)
        amax  = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(act), 0.0)))
    amax_val  = tl.maximum(amax, 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(OUT_SA_ptr + row, (amax_val / FP8MAX).to(tl.float32))
    for start in range(0, H_DIM, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < H_DIM
        act  = tl.load(RAW_ptr + row * (2 * H_DIM) + cols, mask=mask, other=0.0).to(tl.float32)
        q    = tl.clamp(act * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * H_DIM + cols, q, mask=mask)


def fused_silu_mul_fp8_scaled(
    raw: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale tensorwise FP32 gate+up output [..., 2*D], apply silu(gate)*up, and quantize to FP8."""
    orig_shape = raw.shape
    H_DIM   = orig_shape[-1] // 2
    raw2d   = raw.reshape(-1, 2 * H_DIM)
    M       = raw2d.shape[0]
    fp8_out = torch.empty(M, H_DIM, dtype=torch.float8_e4m3fn, device=raw.device)
    out_sa  = torch.empty(M, 1,     dtype=torch.float32,        device=raw.device)
    _fused_silu_mul_fp8_scaled_kernel[(M,)](
        raw2d, sa, sb, fp8_out, out_sa,
        M, H_DIM=H_DIM, BLOCK=1024, FP8MAX=_FP8MAX_TRITON, num_warps=8,
    )
    return fp8_out.reshape(*orig_shape[:-1], H_DIM), out_sa


# ══════════════════════════════════════════════════════════════════════════════
# § 2e  out * sigmoid(gate) + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the sequence between flash_attn and o_proj:
#   out.reshape(B,T,-1) * torch.sigmoid(gate)  ->  fp8_quant_act(result)

@triton.jit
def _fused_sigmoid_mul_fp8_kernel(
    OUT_ptr, GATE_ptr, FP8_ptr, SCALE_ptr,
    stride_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row      = tl.program_id(0)
    OUT_ptr  = OUT_ptr  + row * stride_row
    GATE_ptr = GATE_ptr + row * stride_row

    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        o    = tl.load(OUT_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        act  = o * (1.0 / (1.0 + tl.exp(-g)))
        amax = tl.maximum(amax, tl.abs(act))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        o    = tl.load(OUT_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        act  = o * (1.0 / (1.0 + tl.exp(-g)))
        q    = tl.clamp(act * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_sigmoid_mul_fp8(
    out: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """out * sigmoid(gate) + FP8 quant. out, gate: [..., D]. Returns (fp8_out, scale_a [rows,1])."""
    orig_shape = out.shape
    D       = orig_shape[-1]
    out2d   = out.reshape(-1, D)
    gate2d  = gate.reshape(-1, D)
    rows    = out2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=out.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=out.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_sigmoid_mul_fp8_kernel[(rows,)](
        out2d, gate2d, fp8_out, scale_a,
        out2d.stride(0),
        D=D, BLOCK=BLOCK, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


@triton.jit
def _fused_sigmoid_mul_bf16_kernel(
    OUT_ptr, GATE_ptr, RES_ptr,
    stride_o_row, stride_g_row, stride_r_row,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask    = cols < D
    o       = tl.load(OUT_ptr  + row * stride_o_row + cols, mask=mask, other=0.0).to(tl.float32)
    g       = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    res     = o * (1.0 / (1.0 + tl.exp(-g)))
    tl.store(RES_ptr + row * stride_r_row + cols, res.to(tl.bfloat16), mask=mask)


def fused_sigmoid_mul_bf16(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused out * sigmoid(gate) in BF16 (decode path)."""
    orig_shape = out.shape
    D       = orig_shape[-1]
    out2d   = out.reshape(-1, D)
    gate2d  = gate.reshape(-1, D)
    rows    = out2d.shape[0]
    res     = torch.empty(rows, D, dtype=out.dtype, device=out.device)
    BLOCK   = min(1024, triton.next_power_of_2(D))
    _fused_sigmoid_mul_bf16_kernel[(rows, triton.cdiv(D, BLOCK))](
        out2d, gate2d, res,
        out2d.stride(0), gate2d.stride(0), res.stride(0),
        D=D, BLOCK=BLOCK, num_warps=8,
    )
    return res.reshape(orig_shape)


# ══════════════════════════════════════════════════════════════════════════════
# § 2f  Per-head RMSNorm * silu(z) + FP8 quantise  (DeltaNet output)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the DeltaNet output sequence (between GDR recurrent and out_proj):
#   rms_norm(out, w) per head  ->  * silu(z)  ->  fp8_quant_act over inner dim
#
# Each CTA = one token. RMSNorm is per head (D=128); FP8 quant is per token
# (over H*D=2048). Two passes: pass 1 tracks global amax, pass 2 writes FP8.
#
# Inputs : out   [tokens, H, D]  bf16  contiguous
#          z     [tokens, H, D]  bf16  contiguous
#          w     [D]             bf16
# Outputs: fp8   [tokens, H*D]  fp8e4m3fn
#          scale [tokens, 1]    f32

@triton.jit
def _fused_rms_norm_gated_fp8_kernel(
    OUT_ptr, Z_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_out_tok, stride_out_head,
    stride_z_tok,   stride_z_head,
    H:      tl.constexpr,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    tok      = tl.program_id(0)
    base_out = OUT_ptr + tok * stride_out_tok
    base_z   = Z_ptr   + tok * stride_z_tok

    # Pass 1: per-head norm + gate, accumulate token-wide amax
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for h in range(H):
        o_ptr = base_out + h * stride_out_head
        z_ptr = base_z   + h * stride_z_head
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            amax   = tl.maximum(amax, tl.abs(val))

    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + tok, (amax_val / FP8MAX).to(tl.float32))

    # Pass 2: re-compute + write FP8 to flat [tok, H*D] output
    for h in range(H):
        o_ptr   = base_out + h * stride_out_head
        z_ptr   = base_z   + h * stride_z_head
        fp8_ptr = FP8_ptr + tok * H * D + h * D
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            q      = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
            tl.store(fp8_ptr + cols, q, mask=mask)


@triton.jit
def _fused_rms_norm_gated_fp8_1pass_kernel(
    OUT_ptr, Z_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_out_tok, stride_out_head,
    stride_z_tok,   stride_z_head,
    H:      tl.constexpr,
    D:      tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    # Register-tiled 1-pass [H, D] norm+gate+quant per token for power-of-2 shapes (e.g. 32x128).
    tok = tl.program_id(0)
    hs  = tl.arange(0, H)[:, None]
    ds  = tl.arange(0, D)[None, :]
    o   = tl.load(OUT_ptr + tok * stride_out_tok + hs * stride_out_head + ds).to(tl.float32)
    z   = tl.load(Z_ptr   + tok * stride_z_tok   + hs * stride_z_head   + ds).to(tl.float32)
    w   = tl.load(W_ptr   + tl.arange(0, D))[None, :].to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)[:, None]
    normed  = (o * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu_z  = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    val     = (normed * silu_z).to(tl.float32)
    amax_val  = tl.maximum(tl.max(tl.abs(val)), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + tok, (amax_val / FP8MAX).to(tl.float32))
    q = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(FP8_ptr + tok * (H * D) + hs * D + ds, q)


def fused_rms_norm_gated_fp8(
    out: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm(out)*w*silu(z) + FP8 quant over inner dim per token.

    out, z : [tokens, H, D]  bf16
    w      : [D]             bf16
    Returns: fp8_out [tokens, H*D], scale_a [tokens, 1].
    """
    tokens, H, D = out.shape
    fp8_out = torch.empty(tokens, H * D, dtype=torch.float8_e4m3fn, device=out.device)
    scale_a = torch.empty(tokens, 1,     dtype=torch.float32,        device=out.device)
    if H <= 64 and D <= 256 and (H & (H - 1)) == 0 and (D & (D - 1)) == 0 and H * D <= 8192:
        _fused_rms_norm_gated_fp8_1pass_kernel[(tokens,)](
            out, z, w, fp8_out, scale_a,
            out.stride(0), out.stride(1),
            z.stride(0),   z.stride(1),
            H=H, D=D, EPS=eps, FP8MAX=_FP8MAX_TRITON,
            num_warps=max(4, min(16, (H * D) // 256)),
        )
        return fp8_out, scale_a
    BLOCK   = triton.next_power_of_2(D)
    _fused_rms_norm_gated_fp8_kernel[(tokens,)](
        out, z, w, fp8_out, scale_a,
        out.stride(0), out.stride(1),
        z.stride(0),   z.stride(1),
        H=H, D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out, scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 3b  fused_qk_norm_rope
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _fused_qk_norm_rope_kernel(
    QKV_ptr, QN_ptr, KN_ptr, COS_ptr, SIN_ptr, Q_ptr, K_ptr,
    stride_qkv_tok, stride_cs_tok,
    Q_HEADS:    tl.constexpr,
    KV_HEADS:   tl.constexpr,
    HEAD_DIM:   tl.constexpr,
    ROT_HALF:   tl.constexpr,
    REST_BLOCK: tl.constexpr,
    EPS:        tl.constexpr,
):
    pid_tok  = tl.program_id(0)
    pid_head = tl.program_id(1)
    is_q = pid_head < Q_HEADS
    h_q  = pid_head
    h_k  = pid_head - Q_HEADS

    # q head h_q: q part at h_q*2*HEAD_DIM (gate follows at +HEAD_DIM)
    # k head h_k: at Q_HEADS*2*HEAD_DIM + h_k*HEAD_DIM
    qkv_base = tl.where(is_q,
        pid_tok * stride_qkv_tok + h_q * 2 * HEAD_DIM,
        pid_tok * stride_qkv_tok + Q_HEADS * 2 * HEAD_DIM + h_k * HEAD_DIM)

    # Pass 1: accumulate SS for RMSNorm
    x = tl.load(QKV_ptr + qkv_base + tl.arange(0, HEAD_DIM)).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / HEAD_DIM + EPS)

    out_q = pid_tok * Q_HEADS * HEAD_DIM + h_q * HEAD_DIM
    out_k = pid_tok * KV_HEADS * HEAD_DIM + h_k * HEAD_DIM

    # Pass 2a: lo/hi [0:2*ROT_HALF] — norm + RoPE
    offs_r = tl.arange(0, ROT_HALF)
    lo  = tl.load(QKV_ptr + qkv_base            + offs_r).to(tl.float32)
    hi  = tl.load(QKV_ptr + qkv_base + ROT_HALF + offs_r).to(tl.float32)
    wlo = tl.where(is_q, tl.load(QN_ptr + offs_r),            tl.load(KN_ptr + offs_r)           )
    whi = tl.where(is_q, tl.load(QN_ptr + ROT_HALF + offs_r), tl.load(KN_ptr + ROT_HALF + offs_r))
    # Match gemma_rms_norm cast order: (x*rms).to(bf16) * (1+w).to(bf16) → f32 for RoPE
    lo_n = ((lo * rms_inv).to(tl.bfloat16) * (1.0 + wlo).to(tl.bfloat16)).to(tl.float32)
    hi_n = ((hi * rms_inv).to(tl.bfloat16) * (1.0 + whi).to(tl.bfloat16)).to(tl.float32)
    cs  = tl.load(COS_ptr + pid_tok * stride_cs_tok + offs_r).to(tl.float32)
    sn  = tl.load(SIN_ptr + pid_tok * stride_cs_tok + offs_r).to(tl.float32)
    r_lo = (lo_n * cs - hi_n * sn).to(tl.bfloat16)
    r_hi = (hi_n * cs + lo_n * sn).to(tl.bfloat16)
    tl.store(Q_ptr + out_q            + offs_r, r_lo, mask=is_q)
    tl.store(Q_ptr + out_q + ROT_HALF + offs_r, r_hi, mask=is_q)
    tl.store(K_ptr + out_k            + offs_r, r_lo, mask=~is_q)
    tl.store(K_ptr + out_k + ROT_HALF + offs_r, r_hi, mask=~is_q)

    # Pass 2b: rest [2*ROT_HALF:HEAD_DIM] — norm only
    REST   = HEAD_DIM - 2 * ROT_HALF
    offs_b = tl.arange(0, REST_BLOCK)
    mask_b = offs_b < REST
    xb = tl.load(QKV_ptr + qkv_base + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0).to(tl.float32)
    wb = tl.where(is_q,
            tl.load(QN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0),
            tl.load(KN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0))
    xb_n = (xb * rms_inv).to(tl.bfloat16) * (1.0 + wb).to(tl.bfloat16)
    tl.store(Q_ptr + out_q + 2*ROT_HALF + offs_b, xb_n, mask=is_q & mask_b)
    tl.store(K_ptr + out_k + 2*ROT_HALF + offs_b, xb_n, mask=(~is_q) & mask_b)


def fused_qk_norm_rope(
    qkv: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    Q_HEADS: int = 8, KV_HEADS: int = 2, HEAD_DIM: int = 256, ROT_HALF: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + RoPE for q and k, reading directly from QKV projection output.

    qkv : [B, T, Q_HEADS*(2*HEAD_DIM) + 2*KV_HEADS*HEAD_DIM]  bf16
    qn, kn : [HEAD_DIM]  bf16
    cos, sin : [T, ROT_HALF]  bf16   (first-half frequencies only; symmetric)
    Returns: q [B*T, Q_HEADS, HEAD_DIM], k [B*T, KV_HEADS, HEAD_DIM]  bf16
    """
    B, T, _ = qkv.shape
    tokens = B * T
    q_out = torch.empty(tokens, Q_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty(tokens, KV_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    REST_BLOCK = triton.next_power_of_2(HEAD_DIM - 2 * ROT_HALF)
    _fused_qk_norm_rope_kernel[(tokens, Q_HEADS + KV_HEADS)](
        qkv, qn, kn, cos, sin, q_out, k_out,
        qkv.stride(1), cos.stride(0),
        Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS,
        HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
        REST_BLOCK=REST_BLOCK,
        EPS=1e-6,
        num_warps=4,
    )
    return q_out, k_out


# ══════════════════════════════════════════════════════════════════════════════
# § 3b-prefill  fused_qk_norm_rope_prefill
# ══════════════════════════════════════════════════════════════════════════════
# Like § 3b but tiled along T (BLOCK_T tokens per program) so the norm-weight
# vectors qn/kn [HEAD_DIM] are loaded once and reused across BLOCK_T tokens.
# Also outputs gate contiguously, avoiding the implicit non-contiguous reshape
# that the eager path triggers for every attention layer.
#
# Grid: (ceil(B*T / BLOCK_T), Q_HEADS + KV_HEADS)
#   axis-0 programs: tile T-dimension
#   axis-1 programs: each head (Q heads first, then KV heads)

@triton.jit
def _fused_qk_norm_rope_prefill_kernel(
    QKV_ptr, QN_ptr, KN_ptr, COS_ptr, SIN_ptr,
    Q_ptr, K_ptr, G_ptr,
    T, stride_qkv_tok, stride_cs_tok,
    Q_HEADS:    tl.constexpr,
    KV_HEADS:   tl.constexpr,
    HEAD_DIM:   tl.constexpr,
    ROT_HALF:   tl.constexpr,
    REST_BLOCK: tl.constexpr,
    BLOCK_T:    tl.constexpr,
    EPS:        tl.constexpr,
):
    pid_tb   = tl.program_id(0)
    pid_head = tl.program_id(1)
    is_q = pid_head < Q_HEADS
    h_q  = pid_head                 # used only when is_q
    h_k  = pid_head - Q_HEADS       # used only when ~is_q

    offs_r = tl.arange(0, ROT_HALF)
    offs_b = tl.arange(0, REST_BLOCK)
    mask_b = offs_b < (HEAD_DIM - 2 * ROT_HALF)

    # load norm weights once per (head, token-block)
    wlo = tl.where(is_q, tl.load(QN_ptr + offs_r),            tl.load(KN_ptr + offs_r)           ).to(tl.float32)
    whi = tl.where(is_q, tl.load(QN_ptr + ROT_HALF + offs_r), tl.load(KN_ptr + ROT_HALF + offs_r)).to(tl.float32)
    wb  = tl.where(is_q,
            tl.load(QN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0),
            tl.load(KN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0)).to(tl.float32)

    d_offs = tl.arange(0, HEAD_DIM)
    t_base = pid_tb * BLOCK_T

    for i in tl.static_range(BLOCK_T):
        t     = t_base + i
        valid = t < T

        # q heads: base at h_q * 2 * HEAD_DIM (gate follows at +HEAD_DIM)
        # k heads: base after all q_gate slots
        qkv_base = tl.where(is_q,
            t * stride_qkv_tok + h_q * 2 * HEAD_DIM,
            t * stride_qkv_tok + Q_HEADS * 2 * HEAD_DIM + h_k * HEAD_DIM)

        # Pass 1: load all HEAD_DIM for SS — single tl.sum matches PyTorch's .pow(2).mean(-1)
        x_all   = tl.load(QKV_ptr + qkv_base + d_offs, mask=valid, other=0.0).to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(x_all * x_all) / HEAD_DIM + EPS)

        # Pass 2: split loads for norm + RoPE
        lo  = tl.load(QKV_ptr + qkv_base            + offs_r, mask=valid, other=0.0).to(tl.float32)
        hi  = tl.load(QKV_ptr + qkv_base + ROT_HALF + offs_r, mask=valid, other=0.0).to(tl.float32)
        xb  = tl.load(QKV_ptr + qkv_base + 2*ROT_HALF + offs_b, mask=valid & mask_b, other=0.0).to(tl.float32)

        lo_n = ((lo * rms_inv).to(tl.bfloat16) * (1.0 + wlo).to(tl.bfloat16)).to(tl.float32)
        hi_n = ((hi * rms_inv).to(tl.bfloat16) * (1.0 + whi).to(tl.bfloat16)).to(tl.float32)
        xb_n = ((xb * rms_inv).to(tl.bfloat16) * (1.0 + wb ).to(tl.bfloat16))

        cs   = tl.load(COS_ptr + t * stride_cs_tok + offs_r, mask=valid, other=0.0).to(tl.float32)
        sn   = tl.load(SIN_ptr + t * stride_cs_tok + offs_r, mask=valid, other=0.0).to(tl.float32)
        r_lo = (lo_n * cs - hi_n * sn).to(tl.bfloat16)
        r_hi = (hi_n * cs + lo_n * sn).to(tl.bfloat16)

        out_q = t * Q_HEADS  * HEAD_DIM + h_q * HEAD_DIM
        out_k = t * KV_HEADS * HEAD_DIM + h_k * HEAD_DIM

        tl.store(Q_ptr + out_q            + offs_r, r_lo, mask=is_q & valid)
        tl.store(Q_ptr + out_q + ROT_HALF + offs_r, r_hi, mask=is_q & valid)
        tl.store(Q_ptr + out_q + 2*ROT_HALF + offs_b, xb_n, mask=is_q & valid & mask_b)
        tl.store(K_ptr + out_k            + offs_r, r_lo, mask=(~is_q) & valid)
        tl.store(K_ptr + out_k + ROT_HALF + offs_r, r_hi, mask=(~is_q) & valid)
        tl.store(K_ptr + out_k + 2*ROT_HALF + offs_b, xb_n, mask=(~is_q) & valid & mask_b)

        # gate: raw (un-normed) values at qkv_base + HEAD_DIM, q heads only
        gate_base = t * stride_qkv_tok + h_q * 2 * HEAD_DIM + HEAD_DIM
        g_lo = tl.load(QKV_ptr + gate_base            + offs_r, mask=is_q & valid, other=0.0)
        g_hi = tl.load(QKV_ptr + gate_base + ROT_HALF + offs_r, mask=is_q & valid, other=0.0)
        gb   = tl.load(QKV_ptr + gate_base + 2*ROT_HALF + offs_b, mask=is_q & valid & mask_b, other=0.0)
        out_g = t * Q_HEADS * HEAD_DIM + h_q * HEAD_DIM
        tl.store(G_ptr + out_g            + offs_r, g_lo, mask=is_q & valid)
        tl.store(G_ptr + out_g + ROT_HALF + offs_r, g_hi, mask=is_q & valid)
        tl.store(G_ptr + out_g + 2*ROT_HALF + offs_b, gb,  mask=is_q & valid & mask_b)


def fused_qk_norm_rope_prefill(
    qkv: torch.Tensor,
    qn: torch.Tensor, kn: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    Q_HEADS: int = 16, KV_HEADS: int = 4, HEAD_DIM: int = 256, ROT_HALF: int = 32,
    BLOCK_T: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + RoPE for prefill, tiled along T.

    qkv  : [B, T, Q_HEADS*(2*HEAD_DIM) + (KV_HEADS+KV_HEADS)*HEAD_DIM]  bf16
    qn, kn : [HEAD_DIM]  bf16
    cos, sin : [T, ROT_HALF]  bf16  (first-half frequencies only)
    Returns q [B*T, Q_HEADS, HEAD_DIM], k [B*T, KV_HEADS, HEAD_DIM],
            gate [B*T, Q_HEADS, HEAD_DIM]  all bf16.
    """
    B, T, _ = qkv.shape
    tokens   = B * T
    q_out    = torch.empty(tokens, Q_HEADS,  HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    k_out    = torch.empty(tokens, KV_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    gate_out = torch.empty(tokens, Q_HEADS,  HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    REST_BLOCK = triton.next_power_of_2(HEAD_DIM - 2 * ROT_HALF)
    grid = (triton.cdiv(tokens, BLOCK_T), Q_HEADS + KV_HEADS)
    _fused_qk_norm_rope_prefill_kernel[grid](
        qkv.contiguous(), qn, kn, cos, sin, q_out, k_out, gate_out,
        tokens, qkv.stride(1), cos.stride(0),
        Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS,
        HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
        REST_BLOCK=REST_BLOCK, BLOCK_T=BLOCK_T,
        EPS=1e-6,
        num_warps=8,
    )
    return q_out, k_out, gate_out


# ══════════════════════════════════════════════════════════════════════════════
# § 3c  fp8_quant_tensor  (per-tensor FP8 quant for large-N prefill)
# ══════════════════════════════════════════════════════════════════════════════
# Two-phase: (1) atomic-max reduction → scalar amax, (2) elementwise quantise.
# Returns (fp8_out, scale[1]) where scale = amax/FP8MAX, matching the
# tensor-wise _scaled_mm convention (scale_a must be a 1-element float32).

_FP8MAX_VAL = 448.0

@triton.jit
def _fp8_quant_amax_kernel(X_ptr, Amax_ptr, N, BLOCK: tl.constexpr):
    pid  = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x    = tl.load(X_ptr + offs, mask=offs < N, other=0.0).to(tl.float32)
    tl.atomic_max(Amax_ptr, tl.max(tl.abs(x)))

@triton.jit
def _fp8_quant_apply_kernel(X_ptr, Out_ptr, Amax_ptr, N,
                             FP8MAX: tl.constexpr, BLOCK: tl.constexpr):
    pid   = tl.program_id(0)
    offs  = pid * BLOCK + tl.arange(0, BLOCK)
    amax  = tl.maximum(tl.load(Amax_ptr), 1e-12)
    scale = FP8MAX / amax
    x     = tl.load(X_ptr + offs, mask=offs < N, other=0.0).to(tl.float32)
    q     = tl.clamp(x * scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(Out_ptr + offs, q, mask=offs < N)

def fp8_quant_tensor(x: torch.Tensor):
    """Per-tensor FP8 quant. Returns (fp8_out, scale[1]) for tensor-wise _scaled_mm."""
    flat  = x.reshape(-1)
    N     = flat.shape[0]
    out   = torch.empty(N, dtype=torch.float8_e4m3fn, device=x.device)
    amax  = torch.zeros(1, dtype=torch.float32, device=x.device)
    BLOCK = 1024
    grid  = (triton.cdiv(N, BLOCK),)
    _fp8_quant_amax_kernel[grid](flat, amax, N, BLOCK=BLOCK)
    _fp8_quant_apply_kernel[grid](flat, out, amax, N, FP8MAX=_FP8MAX_VAL, BLOCK=BLOCK)
    return out.reshape(x.shape), (amax / _FP8MAX_VAL)


# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# § 3d  fused_layer_norm_fp8_tensor  (LayerNorm + per-tensor FP8 quant)
# ══════════════════════════════════════════════════════════════════════════════
# Kernel 1: per-row LayerNorm in registers → BF16 output + tl.atomic_max for
#           global amax.  2 passes over data (read BF16 input, write BF16 norm).
# Kernel 2: reuses _fp8_quant_apply_kernel — read BF16, write FP8.
# Total: 2 launches, 3 memory passes vs 3 launches + 4 passes (F.layer_norm +
#        2×fp8_quant_tensor).  BLOCK must be a power of 2 ≥ D.

@triton.jit
def _layer_norm_fp8_amax_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr, Amax_ptr,
    stride_row, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    row  = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D

    x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean   = tl.sum(tl.where(mask, x, 0.0), axis=0) / D
    diff   = tl.where(mask, x - mean, 0.0)
    var    = tl.sum(diff * diff, axis=0) / D
    rstd   = tl.rsqrt(var + EPS)
    normed = diff * rstd * w + b

    tl.store(Out_ptr + row * D + cols, normed.to(tl.bfloat16), mask=mask)
    tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(normed), 0.0)))

def fused_layer_norm_fp8_tensor(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                                 eps: float = 1e-6):
    """LayerNorm + per-tensor FP8 quant. Returns (fp8_out, scale[1])."""
    x2d   = x.reshape(-1, x.shape[-1])
    rows, D = x2d.shape
    BLOCK = triton.next_power_of_2(D)
    bf16  = torch.empty(rows, D, dtype=torch.bfloat16, device=x.device)
    amax  = torch.zeros(1, dtype=torch.float32, device=x.device)
    _layer_norm_fp8_amax_kernel[(rows,)](
        x2d, w, b, bf16, amax,
        x2d.stride(0), D=D, BLOCK=BLOCK, EPS=eps,
    )
    N    = rows * D
    fp8  = torch.empty(N, dtype=torch.float8_e4m3fn, device=x.device)
    _fp8_quant_apply_kernel[(triton.cdiv(N, 1024),)](
        bf16.reshape(-1), fp8, amax, N, FP8MAX=_FP8MAX_VAL, BLOCK=1024,
    )
    return fp8.reshape(x.shape), amax / _FP8MAX_VAL


# ══════════════════════════════════════════════════════════════════════════════
# § 3e  fused_vit_qkv_bias_rope  (ViT qkv bias add + RoPE for q and k)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _fused_vit_qkv_bias_rope_kernel(
    QKV_ptr, Bias_ptr, Cos_ptr, Sin_ptr, Q_ptr, K_ptr, V_ptr,
    stride_qkv, stride_cos,
    H: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    h   = tl.program_id(1)
    d1  = tl.arange(0, BLOCK)
    m   = d1 < HALF
    d2  = HALF + d1
    dim_off  = h * HD
    row_qkv  = row * stride_qkv
    row_out  = row * (H * HD)
    c = tl.load(Cos_ptr + row * stride_cos + d1, mask=m, other=0.0).to(tl.float32)
    s = tl.load(Sin_ptr + row * stride_cos + d1, mask=m, other=0.0).to(tl.float32)

    # Round (qkv + bias) to BF16 before RoPE to match an unfused bias add + RoPE.
    q1 = (tl.load(QKV_ptr + row_qkv + dim_off + d1, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + dim_off + d1, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    q2 = (tl.load(QKV_ptr + row_qkv + dim_off + d2, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + dim_off + d2, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Q_ptr + row_out + dim_off + d1, (q1 * c - q2 * s).to(tl.bfloat16), mask=m)
    tl.store(Q_ptr + row_out + dim_off + d2, (q2 * c + q1 * s).to(tl.bfloat16), mask=m)

    k_off = H * HD + dim_off
    k1 = (tl.load(QKV_ptr + row_qkv + k_off + d1, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + k_off + d1, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    k2 = (tl.load(QKV_ptr + row_qkv + k_off + d2, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + k_off + d2, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(K_ptr + row_out + dim_off + d1, (k1 * c - k2 * s).to(tl.bfloat16), mask=m)
    tl.store(K_ptr + row_out + dim_off + d2, (k2 * c + k1 * s).to(tl.bfloat16), mask=m)

    v_off = 2 * H * HD + dim_off
    v1 = (tl.load(QKV_ptr + row_qkv + v_off + d1, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + v_off + d1, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16)
    v2 = (tl.load(QKV_ptr + row_qkv + v_off + d2, mask=m, other=0.0).to(tl.float32)
          + tl.load(Bias_ptr + v_off + d2, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16)
    tl.store(V_ptr + row_out + dim_off + d1, v1, mask=m)
    tl.store(V_ptr + row_out + dim_off + d2, v2, mask=m)


def fused_vit_qkv_bias_rope(
    qkv: torch.Tensor, bias: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV bias add, split [N, 3*H*D], RoPE on Q/K, and contiguous [N, H, D] outputs."""
    N, D3 = qkv.shape
    hdim = D3 // (3 * heads)
    half = hdim // 2
    q_out = torch.empty(N, heads, hdim, dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    _fused_vit_qkv_bias_rope_kernel[(N, heads)](
        qkv, bias, cos, sin, q_out, k_out, v_out,
        qkv.stride(0), cos.stride(0),
        H=heads, HD=hdim, HALF=half, BLOCK=triton.next_power_of_2(half),
        num_warps=2,
    )
    return q_out, k_out, v_out


# ══════════════════════════════════════════════════════════════════════════════
# § 3f  fused_bias_gelu_fp8q  (ViT MLP fc1 output: bias + GELU + fp8 quant)
# ══════════════════════════════════════════════════════════════════════════════
# Kernel 1: per-tile (2D grid over [N, D]) loads GEMM output + broadcasts bias,
#           applies tanh-GELU, writes BF16 result, atomically updates global amax.
# Kernel 2: reuses _fp8_quant_apply_kernel from §3c.
# Net: bias_add + gelu + quant_amax (3 separate kernels) → 1 kernel + shared apply.

@triton.jit
def _fused_bias_gelu_fp8_amax_kernel(
    X_ptr, Bias_ptr, Out_ptr, Amax_ptr,
    N, D,
    stride_xn,           # x.stride(0)
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs  = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask  = offs < D

    x    = tl.load(X_ptr    + pid_n * stride_xn + offs, mask=mask).to(tl.float32)
    bias = tl.load(Bias_ptr + offs,                      mask=mask).to(tl.float32)
    v    = x + bias

    # Tanh-approximate GELU  (matches F.gelu(..., approximate='tanh'))
    SQRT2OPI = 0.7978845608028654  # sqrt(2/pi)
    COEFF    = 0.044715
    arg  = SQRT2OPI * (v + COEFF * v * v * v)
    tanh = 2.0 * tl.sigmoid(2.0 * arg) - 1.0   # tanh via sigmoid identity
    out  = 0.5 * v * (1.0 + tanh)

    tl.store(Out_ptr + pid_n * D + offs, out.to(tl.bfloat16), mask=mask)
    tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(out), 0.0)))


@triton.jit
def _fp8_quant_pad_apply_kernel(
    X_ptr, Out_ptr, Amax_ptr,
    N_IN: tl.constexpr, N_PAD: tl.constexpr,
    FP8MAX: tl.constexpr, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    amax    = tl.maximum(tl.load(Amax_ptr), 1e-12)
    scale   = FP8MAX / amax
    x       = tl.load(X_ptr + row * N_IN + cols, mask=cols < N_IN, other=0.0).to(tl.float32)
    q       = tl.clamp(x * scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(Out_ptr + row * N_PAD + cols, q, mask=cols < N_PAD)


def fused_bias_gelu_fp8q(x: torch.Tensor, bias: torch.Tensor, pad_to: int = 0):
    """bias + tanh-GELU + per-tensor FP8 quant (with optional zero-padding to pad_to cols).

    x:    [N, D]  bf16  (fc1 GEMM output, contiguous)
    bias: [D]     bf16
    Returns (fp8_out [N, max(D, pad_to)], scale [1] float32).
    """
    N, D    = x.shape
    BLOCK_D = min(512, triton.next_power_of_2(D))
    bf16    = torch.empty(N, D, dtype=torch.bfloat16, device=x.device)
    amax    = torch.zeros(1, dtype=torch.float32, device=x.device)
    _fused_bias_gelu_fp8_amax_kernel[(N, triton.cdiv(D, BLOCK_D))](
        x, bias, bf16, amax,
        N, D, x.stride(0), BLOCK_D=BLOCK_D,
    )
    if pad_to > D:
        fp8 = torch.empty(N, pad_to, dtype=torch.float8_e4m3fn, device=x.device)
        _fp8_quant_pad_apply_kernel[(N, triton.cdiv(pad_to, 1024))](
            bf16, fp8, amax, N_IN=D, N_PAD=pad_to, FP8MAX=_FP8MAX_VAL, BLOCK=1024,
        )
        return fp8, amax / _FP8MAX_VAL
    Nflat = N * D
    fp8   = torch.empty(Nflat, dtype=torch.float8_e4m3fn, device=x.device)
    _fp8_quant_apply_kernel[(triton.cdiv(Nflat, 1024),)](
        bf16.reshape(-1), fp8, amax, Nflat, FP8MAX=_FP8MAX_VAL, BLOCK=1024,
    )
    return fp8.reshape(N, D), amax / _FP8MAX_VAL


# ══════════════════════════════════════════════════════════════════════════════
# § 3g  fused_add_bias_  (ViT residual + bias, inplace)
# ══════════════════════════════════════════════════════════════════════════════
# Computes x = x + y + bias inplace; replaces two elementwise passes.

@triton.jit
def _fused_add_bias_inplace_kernel(
    X_ptr, Y_ptr, Bias_ptr,
    N, D,
    stride_n,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs  = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask  = offs < D

    x    = tl.load(X_ptr    + pid_n * stride_n + offs, mask=mask).to(tl.float32)
    y    = tl.load(Y_ptr    + pid_n * stride_n + offs, mask=mask).to(tl.float32)
    bias = tl.load(Bias_ptr + offs,                    mask=mask).to(tl.float32)

    tl.store(X_ptr + pid_n * stride_n + offs, (x + y + bias).to(tl.bfloat16), mask=mask)


def fused_add_bias_(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor):
    """Inplace: x = x + y + bias.  All bf16, bias broadcast over rows."""
    assert x.is_contiguous() and y.is_contiguous()
    N, D    = x.shape
    BLOCK_D = min(512, triton.next_power_of_2(D))
    _fused_add_bias_inplace_kernel[(N, triton.cdiv(D, BLOCK_D))](
        x, y, bias, N, D, x.stride(0), BLOCK_D=BLOCK_D,
    )


# ══════════════════════════════════════════════════════════════════════════════
# § FP8-weight × BF16-activation GEMV  (decode path, M ≤ 8)
# ══════════════════════════════════════════════════════════════════════════════
#
# For the decode GEMV regime (M=1-8) the weight matrix dominates BW cost
# (~99 % of bytes).  Quantising activations to FP8 before _scaled_mm:
#   • creates a data-dependency (aten::max per token row)
#   • adds an extra kernel dispatch inside the CUDA graph
#
# This kernel instead:
#   • accepts activations as BF16 (direct norm output, no quant step)
#   • loads weights as FP8 from HBM, dequants to BF16 in registers
#   • executes BF16 MMA (tl.dot)
#   • applies the per-column weight scale in the epilogue (one FP32 multiply)
#
# CTA saturation: 1D grid (ceil(N, BLOCK_N)) gives only 32 CTAs for N=4096,
# BLOCK_N=128 → 19 % of 170 SMs → 19 % peak BW.  Split-K 2D grid fixes this:
#   grid = (ceil(N, BLOCK_N), SPLIT_K)
#   each CTA owns K_chunk = ceil(K, SPLIT_K) elements of the K dimension
#   partial sums accumulated via FP32 atomicAdd → no second pass needed
# For N=4096, BLOCK_N=32, SPLIT_K=8 → 1024 CTAs → fully saturates 170 SMs.
# x [M, K] (~16 KB for M=2, K=4096) fits in L2 and reuses across all CTAs.

_FP8W_AUTOTUNE_CONFIGS = (
    [
        # AMD ROCm (RDNA3 / 64 KB LDS): cap num_stages<=2 so LDS stays within 64 KB.
        triton.Config({'BLOCK_N': 16,  'BLOCK_K': 128, 'num_stages': 2}, num_warps=2),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K': 128, 'num_stages': 2}, num_warps=4),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K':  64, 'num_stages': 2}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 128, 'num_stages': 2}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K':  64, 'num_stages': 2}, num_warps=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128, 'num_stages': 2}, num_warps=8),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K':  64, 'num_stages': 2}, num_warps=8),
    ]
    if getattr(torch.version, "hip", None) is not None
    else [
        # Small BLOCK_N → more CTAs → SM saturation for small N (e.g. N=4096)
        # BLOCK_N=16, N=4096 → 256 CTAs on 170 SMs → ~150% utilisation → near-peak BW
        triton.Config({'BLOCK_N': 16,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=2),
        triton.Config({'BLOCK_N': 16,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=2),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=4),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128, 'num_stages': 3}, num_warps=8),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K':  64, 'num_stages': 4}, num_warps=8),
        triton.Config({'BLOCK_N': 256, 'BLOCK_K': 128, 'num_stages': 3}, num_warps=8),
    ]
)


@triton.autotune(
    configs=_FP8W_AUTOTUNE_CONFIGS,
    key=['M', 'N', 'K'],
)
@triton.jit
def _fp8w_bf16a_kernel(
    X_ptr,    # [M, K]  bfloat16
    W_ptr,    # [N, K]  float8_e4m3fn  (row-major)
    WS_ptr,   # [N]     float32        per-column weight scale
    Out_ptr,  # [M, N]  bfloat16
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,   # set by wrapper: next_power_of_2(max(M, 16))
    BLOCK_N: tl.constexpr,   # autotuned
    BLOCK_K: tl.constexpr,   # autotuned
):
    pid_n  = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn

    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)

        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )  # bfloat16

        w = _dq_e4m3_bf16(tl.load(
            w_base + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0.0,
        ))

        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    n_mask = offs_n < N
    m_mask = offs_m < M
    ws  = tl.load(WS_ptr + offs_n, mask=n_mask, other=1.0)
    acc = acc * ws[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def fp8w_bf16a_gemm(x: torch.Tensor,
                    w_fp8: torch.Tensor,
                    w_scale: torch.Tensor) -> torch.Tensor:
    """FP8-weight × BF16-activation GEMM/GEMV.

    Single-pass: 1D grid (ceil(N, BLOCK_N)) with small BLOCK_N options so
    that enough CTAs are launched to saturate the SM array even for small N.
    For N=4096, BLOCK_N=16 → 256 CTAs on 170 SMs → ~150% utilisation.

    Args:
        x:       [..., K] bfloat16  — activations straight from norm, no quant
        w_fp8:   [N, K]  float8_e4m3fn
        w_scale: [1, N]  float32    per-column weight scale from fp8_quant_w()

    Returns:
        [..., N] bfloat16
    """
    orig = x.shape
    x2d  = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2d.shape
    N    = w_fp8.shape[0]
    assert w_fp8.shape[1] == K
    assert w_fp8.is_contiguous()

    BLOCK_M = max(triton.next_power_of_2(M), 16)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']),)
    _fp8w_bf16a_kernel[grid](
        x2d, w_fp8, w_scale.flatten(), out,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
    )
    return out.reshape(*orig[:-1], N)


# ══════════════════════════════════════════════════════════════════════════════
# § GDN prefill preprocessing
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses 9–10 eager kernel dispatches per GDN layer into one:
#   l2_norm(q)  per key-head  →  repeat_interleave by ratio  →  q_out [T,H_VAL,D]
#   l2_norm(k)  per key-head  →  repeat_interleave by ratio  →  k_out [T,H_VAL,D]
#   sigmoid(b)                                               →  beta  [T,H_VAL]
#   -exp(A_log) * softplus(a + dt)                           →  g     [T,H_VAL]
#
# Grid: (T, H_VAL).  Each program handles one (t, h_val) pair.
# h_key = h_val // RATIO; both key heads map to the same normalised vector so
# we load once and write twice (ratio times).
#

@triton.jit
def _gdn_preprocess_kernel(
    Q_ptr, K_ptr,             # [T, H_KEY, D]  bf16
    B_ptr, A_ptr,             # [T, H_VAL]     bf16
    ALOG_ptr, DT_ptr,         # [H_VAL]        fp32
    QO_ptr, KO_ptr,           # [T, H_VAL, D]  bf16  (output)
    GO_ptr, BO_ptr,           # [T, H_VAL]     bf16  (output)
    H_KEY:  tl.constexpr,
    H_VAL:  tl.constexpr,
    RATIO:  tl.constexpr,
    D:      tl.constexpr,
    EPS:    tl.constexpr,
):
    pid_t  = tl.program_id(0)   # time step
    pid_hv = tl.program_id(1)   # value-head index
    h_key  = pid_hv // RATIO

    d_offs = tl.arange(0, D)

    # ── Q: load key-head slice, l2-normalise, write to val-head slot ──────────
    q = tl.load(Q_ptr + pid_t * H_KEY * D + h_key * D + d_offs).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q * q) + EPS)
    tl.store(QO_ptr + pid_t * H_VAL * D + pid_hv * D + d_offs,
             (q * q_inv).to(tl.bfloat16))

    # ── K: same ───────────────────────────────────────────────────────────────
    k = tl.load(K_ptr + pid_t * H_KEY * D + h_key * D + d_offs).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k * k) + EPS)
    tl.store(KO_ptr + pid_t * H_VAL * D + pid_hv * D + d_offs,
             (k * k_inv).to(tl.bfloat16))

    # ── beta = sigmoid(b) ─────────────────────────────────────────────────────
    b_f = tl.load(B_ptr + pid_t * H_VAL + pid_hv).to(tl.float32)
    tl.store(BO_ptr + pid_t * H_VAL + pid_hv,
             (1.0 / (1.0 + tl.exp(-b_f))).to(tl.bfloat16))

    # ── g = -exp(A_log) * softplus(a + dt) ───────────────────────────────────
    a_f    = tl.load(A_ptr    + pid_t * H_VAL + pid_hv).to(tl.float32)
    alog_f = tl.load(ALOG_ptr + pid_hv).to(tl.float32)
    dt_f   = tl.load(DT_ptr   + pid_hv).to(tl.float32)
    x      = a_f + dt_f
    sp     = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))   # stable softplus
    tl.store(GO_ptr + pid_t * H_VAL + pid_hv,
             (-tl.exp(alog_f) * sp).to(tl.bfloat16))


def gdn_prefill_preprocess(
    q_raw:  torch.Tensor,   # [B, T, H_KEY, D]  bf16
    k_raw:  torch.Tensor,   # [B, T, H_KEY, D]  bf16
    b:      torch.Tensor,   # [B, T, H_VAL]     bf16
    a:      torch.Tensor,   # [B, T, H_VAL]     bf16
    A_log:  torch.Tensor,   # [H_VAL]           fp32
    dt:     torch.Tensor,   # [H_VAL]           fp32
    ratio:  int  = 2,
    eps:    float = 1e-6,
) -> tuple:
    """
    Returns (q_out, k_out, g, beta) with shapes [B,T,H_VAL,D], [B,T,H_VAL,D],
    [B,T,H_VAL], [B,T,H_VAL] all in bfloat16.
    Replaces: l2norm×2, repeat_interleave×2, sigmoid, exp+softplus+mul (~9 kernels) → 1.
    Pass the returned q,k to chunk_gated_delta_rule with use_qk_l2norm_in_kernel=False.
    """
    B, T, H_KEY, D = q_raw.shape
    H_VAL = H_KEY * ratio
    assert H_VAL == b.shape[-1], "H_VAL mismatch"
    assert D & (D - 1) == 0,     "D must be a power of 2"

    q_raw  = q_raw.contiguous()
    k_raw  = k_raw.contiguous()
    b      = b.contiguous().view(B * T, H_VAL)
    a      = a.contiguous().view(B * T, H_VAL)
    A_log  = A_log.float().contiguous()
    dt     = dt.float().contiguous()
    qk_2d  = q_raw.view(B * T, H_KEY, D)
    kk_2d  = k_raw.view(B * T, H_KEY, D)

    q_out   = torch.empty(B * T, H_VAL, D, dtype=torch.bfloat16, device=q_raw.device)
    k_out   = torch.empty_like(q_out)
    g_out   = torch.empty(B * T, H_VAL,    dtype=torch.bfloat16, device=q_raw.device)
    beta_out = torch.empty_like(g_out)

    _gdn_preprocess_kernel[(B * T, H_VAL)](
        qk_2d, kk_2d, b, a, A_log, dt,
        q_out, k_out, g_out, beta_out,
        H_KEY=H_KEY, H_VAL=H_VAL, RATIO=ratio, D=D, EPS=eps,
    )

    return (q_out.view(B, T, H_VAL, D),
            k_out.view(B, T, H_VAL, D),
            g_out.view(B, T, H_VAL),
            beta_out.view(B, T, H_VAL))


# ══════════════════════════════════════════════════════════════════════════════
# § D  fused_decode_attn — single-pass T=4 GQA decode attention with causal tail
# ══════════════════════════════════════════════════════════════════════════════
#
# One flash-attention-style kernel over the whole live range [0, kv_seq + T), rather
# than an unmasked flash call plus a second kernel merging a causal tail into its
# output.  Two properties this buys:
#
#   * the GQA group is packed into the query tile -- T positions x G group members
#     become M = T*G rows against KV_HEADS heads -- so each K/V byte is read once per
#     step instead of the ~1.5-1.9x flash costs at seqlen_q=4;
#   * one fp32 accumulator from start to finish.  The causal mask is applied only
#     where the key index reaches kv_seq, so the newly appended tokens need no
#     separate pass and there are no partial outputs to merge.
#
# Split-K is still needed for occupancy (only KV_HEADS=4 heads), but the splits
# exchange fp32 (out, lse) partials, which is a different thing from merging a
# rounded bf16 output.  The combine also emits the unpacked [1, T, QH, D] layout
# directly, so no reshape copies bracket the kernel.
#
# k_new/v_new must already be written into the cache at [kv_seq, kv_seq+T).

@triton.jit
def _decode_attn_split_kernel(
    Q, KC, VC, KVSEQ, OPART, OLSE,
    sq_m, sq_h, sk_n, sk_h, sv_n, sv_h, sp_s, sp_h, sp_m, sl_s, sl_h,
    SCALE,
    T: tl.constexpr, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr,
):
    h  = tl.program_id(0)
    sp = tl.program_id(1)
    kv = tl.load(KVSEQ).to(tl.int32)
    total = kv + T

    nblk  = tl.cdiv(total, BLOCK_N)
    per   = tl.cdiv(nblk, NSPLIT)
    b0    = sp * per
    b1    = tl.minimum(b0 + per, nblk)

    m_idx = tl.arange(0, BLOCK_M)
    d     = tl.arange(0, D)
    offn  = tl.arange(0, BLOCK_N)
    tpos  = m_idx // G                      # query position of each packed row

    q = tl.load(Q + m_idx[:, None] * sq_m + h * sq_h + d[None, :],
                mask=(m_idx < M)[:, None], other=0.0)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    for b in range(b0, b1):
        key = b * BLOCK_N + offn
        # row t may attend keys [0, kv + t]; for keys below kv this is always true,
        # so the mask only bites on the final block.
        valid = key[None, :] <= (kv + tpos)[:, None]
        kt = tl.load(KC + h * sk_h + key[None, :] * sk_n + d[:, None],
                     mask=(key < total)[None, :], other=0.0)
        s  = tl.dot(q, kt) * SCALE
        s  = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A block can be entirely masked for some rows but not others -- with T=4 and
        # kv_seq just under a block boundary, keys [kv, kv+t] land in the next block and
        # row t=0 sees nothing.  Then m_i and m_new are both -inf and exp(-inf - -inf)
        # is NaN.  Those rows have acc = l_i = 0, so any finite alpha is correct.
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p     = tl.exp(s - m_new[:, None])
        p     = tl.where(valid, p, 0.0)
        v = tl.load(VC + h * sv_h + key[:, None] * sv_n + d[None, :],
                    mask=(key < total)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # Empty split (b0 >= b1, or every key masked): contribute nothing.
    empty = l_i == 0.0
    out   = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    lse   = tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i)))
    tl.store(OPART + sp * sp_s + h * sp_h + m_idx[:, None] * sp_m + d[None, :], out,
             mask=(m_idx < M)[:, None])
    tl.store(OLSE  + sp * sl_s + h * sl_h + m_idx, lse, mask=m_idx < M)


@triton.jit
def _decode_attn_combine_kernel(
    OPART, OLSE, OUT,
    sp_s, sp_h, sp_m, sl_s, sl_h, so_t, so_h,
    G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr,
):
    h = tl.program_id(0)
    j = tl.program_id(1)                    # packed row: j = t*G + mm
    d = tl.arange(0, D)
    s = tl.arange(0, NSPLIT)

    lse = tl.load(OLSE + s * sl_s + h * sl_h + j)
    mx  = tl.max(lse, 0)
    w   = tl.where(lse == float("-inf"), 0.0, tl.exp(lse - mx))
    den = tl.sum(w, 0)

    acc = tl.zeros([D], dtype=tl.float32)
    for i in range(NSPLIT):
        wi = tl.load(OLSE + i * sl_s + h * sl_h + j)
        wi = tl.where(wi == float("-inf"), 0.0, tl.exp(wi - mx))
        acc += wi * tl.load(OPART + i * sp_s + h * sp_h + j * sp_m + d)
    o = acc / den

    # unpack: packed row j of kv head h is query head h*G + (j % G) at position j // G
    t  = j // G
    qh = h * G + (j % G)
    tl.store(OUT + t * so_t + qh * so_h + d, o.to(OUT.dtype.element_ty))


def fused_decode_attn(q, kc, vc, kv_seq, n_kv_heads, scale, nsplit=32,
                      block_n=64, _ws={}):
    """T=4 GQA decode attention in one pass, causal tail included.

    q      : [1, T, QH, D]  bf16 -- k_new/v_new must already be in kc/vc at kv_seq
    kc, vc : [1, MAXLEN, KVH, D] bf16
    kv_seq : int32 [1] on device (cache length BEFORE the new tokens)
    Returns: [1, T, QH, D] bf16
    """
    _, T, QH, D = q.shape
    G = QH // n_kv_heads
    M = T * G
    qp = (q.view(1, T, n_kv_heads, G, D).permute(0, 1, 3, 2, 4)
           .reshape(M, n_kv_heads, D).contiguous())
    key = (nsplit, n_kv_heads, M, D, q.device)
    ws = _ws.get(key)
    if ws is None:
        ws = (torch.empty(nsplit, n_kv_heads, M, D, dtype=torch.float32, device=q.device),
              torch.empty(nsplit, n_kv_heads, M,    dtype=torch.float32, device=q.device))
        _ws[key] = ws
    part, lse = ws
    out = torch.empty_like(q)
    _decode_attn_split_kernel[(n_kv_heads, nsplit)](
        qp, kc, vc, kv_seq, part, lse,
        qp.stride(0), qp.stride(1), kc.stride(1), kc.stride(2),
        vc.stride(1), vc.stride(2),
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        # Hopper BF16 dot requires at least 16 rows; mask padding for T=1.
        SCALE=scale, T=T, G=G, M=M, D=D, BLOCK_M=max(16, triton.next_power_of_2(M)),
        BLOCK_N=block_n, NSPLIT=nsplit,
        num_warps=4, num_stages=2)
    _decode_attn_combine_kernel[(n_kv_heads, M)](
        part, lse, out,
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        out.stride(1), out.stride(2),
        G=G, M=M, D=D, NSPLIT=nsplit, num_warps=4)
    return out
