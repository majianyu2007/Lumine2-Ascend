"""Single-GPU M<=4 decode GEMM & fused FP8 decode epilogue kernels."""
import sash.kernels.kernels as _kernels_mod
import torch
import triton
import triton.language as tl
from sash.kernels.arch_profile import get_arch_profile, is_sm90_gpu
from sash.kernels.kernels import fp8w_bf16a_gemm as _original, _fp8w_bf16a_kernel

# SM120 (RTX 5090) L2-cold tuned configs: (BLOCK_N, BLOCK_K, num_stages, num_warps)
_CONFIGS = {
    (4, 4096, 12288): (32, 512, 3, 4),
    (4, 4096, 4096):  (32, 512, 3, 4),
    (4, 24576, 4096): (32, 256, 3, 4),
    (4, 12352, 4096): (32, 256, 3, 4),
    (4, 10240, 4096): (32, 256, 3, 4),
    (1, 4096, 12288): (32, 512, 3, 4),
    (1, 4096, 4096):  (32, 512, 3, 4),
    (1, 24576, 4096): (32, 256, 3, 4),
    (1, 10240, 4096): (32, 256, 3, 4),
    (1, 4096, 8192):  (32, 512, 3, 4),
}

# AMD ROCm (RDNA3 / 64 KB LDS) safe tuned configs: (BLOCK_N, BLOCK_K, num_stages, num_warps)
_IS_ROCM = getattr(torch.version, "hip", None) is not None
_ROCM_CONFIGS = {
    (4, 4096, 12288): (32, 128, 2, 4),
    (4, 4096, 4096):  (32, 128, 2, 4),
    (4, 24576, 4096): (64, 128, 2, 4),
    (4, 12352, 4096): (64, 128, 2, 4),
    (4, 10240, 4096): (64, 128, 2, 4),
    (1, 4096, 12288): (32, 128, 2, 4),
    (1, 4096, 4096):  (32, 128, 2, 4),
    (1, 24576, 4096): (64, 128, 2, 4),
    (1, 10240, 4096): (64, 128, 2, 4),
    (1, 4096, 8192):  (32, 128, 2, 4),
}

# Hopper SM90 (H100 NVL, 132 SMs) L2-cold deterministic configs keyed by (N, K)
# for ALL decode token counts 1 <= M <= 4 (eliminates M=2,3 unaligned fallback cliff):
# (BLOCK_N, BLOCK_K, num_stages, num_warps, SPLIT_K)
_SM90_SHAPE_CONFIGS = {
    (4096, 12288):  (64, 256, 4, 4, 4),
    (4096, 4096):   (64, 256, 3, 4, 4),
    (24576, 4096):  (64, 256, 3, 4, 1),
    (12352, 4096):  (64, 256, 3, 4, 2),
    (10240, 4096):  (64, 128, 4, 4, 4),
    (4096, 8192):   (64, 256, 4, 4, 4),
    (65536, 4096):  (64, 256, 3, 4, 1),
    (248320, 4096): (64, 256, 3, 4, 1),
    # TP2 sharded Qwen3.5-9B / MTP / Vocab shapes (H100 NVL CUDA-graph tuned)
    (4096, 6144):   (64, 256, 4, 4, 4),
    (4096, 2048):   (64, 128, 4, 4, 4),
    (12288, 4096):  (32, 256, 4, 4, 1),
    (6176, 4096):   (64, 256, 4, 4, 2),
    (5120, 4096):   (64, 256, 4, 4, 2),
    (32768, 4096):  (64, 256, 3, 4, 1),
    (124160, 4096): (64, 256, 3, 4, 1),
}

# Native FP8xFP8 SM90 decode configs (H100 NVL CUDA-graph tuned)
_SM90_FP8A_SHAPE_CONFIGS = {
    (4096, 12288):  (64, 256, 4, 4, 4),
    (4096, 4096):   (64, 128, 4, 4, 4),
    (24576, 4096):  (64, 256, 3, 4, 1),
    (12352, 4096):  (32, 256, 3, 4, 1),
    (10240, 4096):  (32, 256, 3, 4, 1),
    (4096, 8192):   (64, 256, 4, 4, 4),
    (65536, 4096):  (64, 256, 3, 4, 1),
    (248320, 4096): (64, 256, 3, 4, 1),
    # TP2 sharded Qwen3.5-9B decode trunk shapes
    (4096, 6144):   (64, 256, 4, 4, 4),
    (4096, 2048):   (64, 128, 4, 4, 4),
    (12288, 4096):  (32, 256, 4, 4, 1),
    (6176, 4096):   (64, 256, 4, 4, 2),
    (5120, 4096):   (64, 256, 4, 4, 2),
    (32768, 4096):  (64, 256, 3, 4, 1),
    (124160, 4096): (64, 256, 3, 4, 1),
}

@triton.jit
def _fp8w_f16a_sm90_kernel(
    X_ptr, W_ptr, WS_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Hopper SM90 FP8-weight x BF16-activation GEMV via native FP8->FP16 unpack.

    On SM90, `cvt.rn.f16x2.e4m3x2` unpacks two FP8 weights to FP16 in 1 instruction
    (exact for all 254 finite E4M3 codes). Activations (M<=4) are cast BF16->FP16
    and dot products accumulate in FP32 before BF16 epilogue.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_per = tl.cdiv(K, SPLIT_K)
    k_per = ((k_per + BLOCK_K - 1) // BLOCK_K) * BLOCK_K
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn

    for k_off in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        ).to(tl.float16)
        w = tl.load(
            w_base + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float16)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    if SPLIT_K == 1:
        ws = tl.load(WS_ptr + offs_n, mask=offs_n < N, other=1.0)
        acc = acc * ws[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@triton.jit
def _fp8w_fp8a_sm90_kernel(
    X_ptr, XS_ptr, W_ptr, WS_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Hopper SM90 native FP8xFP8 decode GEMM (row-wise FP8 activations, per-col FP8 weights)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_per = tl.cdiv(K, SPLIT_K)
    k_per = ((k_per + BLOCK_K - 1) // BLOCK_K) * BLOCK_K
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn

    for k_off in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_base + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    xs = tl.load(XS_ptr + offs_m, mask=offs_m < M, other=1.0)
    acc = acc * xs[:, None]
    if SPLIT_K == 1:
        ws = tl.load(WS_ptr + offs_n, mask=offs_n < N, other=1.0)
        acc = acc * ws[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@triton.jit
def _splitk_reduce_kernel(
    Part_ptr, WS_ptr, Out_ptr,
    M, N,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * N) + pid_m * N + offs_n, mask=mask, other=0.0)
    ws = tl.load(WS_ptr + offs_n, mask=mask, other=1.0)
    tl.store(Out_ptr + pid_m * N + offs_n, (acc * ws).to(tl.bfloat16), mask=mask)


# ── SM90 Fused Split-K Epilogue & Activation-Quantization Kernels ────────────
@triton.jit
def _gemma_rms_norm_fp8_row_kernel(
    X_ptr, NormW_ptr, Out_ptr, Scale_ptr,
    D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xf = tl.load(X_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(NormW_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_ptr + row * D + cols, q, mask=mask)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _fused_splitk_add_rms_norm_fp8_kernel(
    Part_ptr, WS_ptr, X_ptr, NormW_ptr, Out_ptr, Scale_ptr,
    M,
    D: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    """Single-pass Split-K reduce + residual x += r + GemmaRMSNorm + row-wise FP8 quant."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * D) + row * D + cols, mask=mask, other=0.0)
    ws = tl.load(WS_ptr + cols, mask=mask, other=1.0)
    r = (acc * ws).to(tl.bfloat16).to(tl.float32)
    xp = X_ptr + row * D + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    nx = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(NormW_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_ptr + row * D + cols, q, mask=mask)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _fused_splitk_add_gemma_rms_norm_bf16_kernel(
    Part_ptr, WS_ptr, X_ptr, NormW_ptr, Out_ptr,
    M,
    D: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    """Single-pass Split-K reduce + residual x += r + GemmaRMSNorm -> BF16 (final layer)."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * D) + row * D + cols, mask=mask, other=0.0)
    ws = tl.load(WS_ptr + cols, mask=mask, other=1.0)
    r = (acc * ws).to(tl.bfloat16).to(tl.float32)
    xp = X_ptr + row * D + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    nx = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(NormW_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    tl.store(Out_ptr + row * D + cols, y, mask=mask)


@triton.jit
def _fused_silu_mul_fp8_row_kernel(
    GU_ptr, Out_ptr, Scale_ptr,
    INTER: tl.constexpr, BLOCK: tl.constexpr,
):
    """Single-pass silu(gate) * up + row-wise FP8 E4M3 quantization."""
    row = tl.program_id(0)
    base = GU_ptr + row * (2 * INTER)
    cols = tl.arange(0, BLOCK)
    m = cols < INTER
    g = tl.load(base + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + cols, mask=m, other=0.0).to(tl.float32)
    y = (g / (1.0 + tl.exp(-g))) * u
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_ptr + row * INTER + cols, q, mask=m)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _fused_sigmoid_mul_fp8_row_kernel(
    O_ptr, G_ptr, Out_ptr, Scale_ptr,
    stride_o_row, stride_g_row,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    """Single-pass out * sigmoid(gate) + row-wise FP8 E4M3 quantization."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    o = tl.load(O_ptr + row * stride_o_row + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + row * stride_g_row + cols, mask=m, other=0.0).to(tl.float32)
    y = (o * (1.0 / (1.0 + tl.exp(-g)))).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_ptr + row * D + cols, q, mask=m)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _fused_gdn_norm4_fp8_row_kernel(
    O_ptr, Z_ptr, W_ptr, Out_ptr, Scale_ptr,
    stride_z_tok,
    H: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr,
):
    """Single-pass per-head RMSNorm(o) * w * silu(z) + per-token FP8 E4M3 quant."""
    tok = tl.program_id(0)
    hs = tl.arange(0, H)
    ds = tl.arange(0, D)
    o_off = tok * (H * D) + hs[:, None] * D + ds[None, :]
    z_off = tok * stride_z_tok + hs[:, None] * D + ds[None, :]
    o = tl.load(O_ptr + o_off).to(tl.float32)
    z = tl.load(Z_ptr + z_off).to(tl.float32)
    w = tl.load(W_ptr + ds).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)[:, None]
    normed = (o * rms_inv).to(tl.bfloat16)
    silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    y = (normed * w[None, :].to(tl.bfloat16) * silu_z).to(tl.float32)
    amax = tl.max(tl.abs(y))
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_ptr + tok * (H * D) + hs[:, None] * D + ds[None, :], q)
    tl.store(Scale_ptr + tok, scale)


_SPLITK_SCRATCH = {}


def _is_sm90_device(device) -> bool:
    return is_sm90_gpu(device)


def is_fused_fp8_decode_enabled(device) -> bool:
    """ArchProfile gate for 32L FP8xFP8 decode trunk + fused Split-K epilogues."""
    return get_arch_profile(device).fused_fp8_decode


def gemma_rms_norm_fp8_row(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    m, d = x2d.shape
    out = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty((m,), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(d)
    _gemma_rms_norm_fp8_row_kernel[(m,)](
        x2d, w, out, sc, D=d, BLOCK=block, EPS=eps, num_warps=max(4, min(16, block // 64)))
    return out, sc


def splitk_add_rms_norm_fp8(
    part: torch.Tensor, ws: torch.Tensor, x: torch.Tensor, norm_w: torch.Tensor,
    split_k: int, eps: float = 1e-6, tp_ctx=None,
):
    if tp_ctx is not None:
        return tp_ctx.splitk_p2p_add_rms_norm_fp8(part, ws.flatten(), x, norm_w, split_k, eps=eps)
    x2d = x.reshape(-1, x.shape[-1])
    m, d = x2d.shape
    out = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty((m,), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(d)
    _fused_splitk_add_rms_norm_fp8_kernel[(m,)](
        part, ws.flatten(), x2d, norm_w, out, sc, m,
        D=d, SPLIT_K=split_k, BLOCK=block, EPS=eps, num_warps=max(4, min(16, block // 64)))
    return out, sc


def splitk_add_gemma_rms_norm_bf16(
    part: torch.Tensor, ws: torch.Tensor, x: torch.Tensor, norm_w: torch.Tensor,
    split_k: int, eps: float = 1e-6, tp_ctx=None,
):
    if tp_ctx is not None:
        return tp_ctx.splitk_p2p_add_rms_norm_bf16(part, ws.flatten(), x, norm_w, split_k, eps=eps)
    orig = x.shape
    x2d = x.reshape(-1, orig[-1])
    m, d = x2d.shape
    out = torch.empty((m, d), dtype=torch.bfloat16, device=x.device)
    block = triton.next_power_of_2(d)
    _fused_splitk_add_gemma_rms_norm_bf16_kernel[(m,)](
        part, ws.flatten(), x2d, norm_w, out, m,
        D=d, SPLIT_K=split_k, BLOCK=block, EPS=eps, num_warps=max(4, min(16, block // 64)))
    return out.reshape(orig)


def silu_mul_fp8_row(gateup: torch.Tensor):
    gu2d = gateup.reshape(-1, gateup.shape[-1]).contiguous()
    m, n2 = gu2d.shape
    inter = n2 // 2
    out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=gateup.device)
    sc = torch.empty((m,), dtype=torch.float32, device=gateup.device)
    block = triton.next_power_of_2(inter)
    _fused_silu_mul_fp8_row_kernel[(m,)](
        gu2d, out, sc, INTER=inter, BLOCK=block, num_warps=16)
    return out, sc


def sigmoid_mul_fp8_row(out_attn: torch.Tensor, gate: torch.Tensor):
    o2d = out_attn.reshape(-1, out_attn.shape[-1])
    g2d = gate.reshape(-1, gate.shape[-1])
    m, d = o2d.shape
    out = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=out_attn.device)
    sc = torch.empty((m,), dtype=torch.float32, device=out_attn.device)
    block = triton.next_power_of_2(d)
    _fused_sigmoid_mul_fp8_row_kernel[(m,)](
        o2d, g2d, out, sc, o2d.stride(0), g2d.stride(0),
        D=d, BLOCK=block, num_warps=max(4, min(16, block // 64)))
    return out, sc


def gdn_norm4_fp8_row(out4: torch.Tensor, z: torch.Tensor, normw: torch.Tensor, eps: float = 1e-6):
    # out4: [B, 4, H, D] contiguous; z: [B, 4, H*D] (possibly non-contiguous stride(-2))
    h, d = out4.shape[-2], out4.shape[-1]
    out = torch.empty((4, h * d), dtype=torch.float8_e4m3fn, device=out4.device)
    sc = torch.empty((4,), dtype=torch.float32, device=out4.device)
    _fused_gdn_norm4_fp8_row_kernel[(4,)](
        out4.contiguous(), z, normw, out, sc,
        z.stride(-2), H=h, D=d, EPS=eps, num_warps=16)
    return out, sc


def fp8a_decode_gemm(x_fp8: torch.Tensor, x_scale: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor):
    """Native FP8xFP8 decode GEMM returning BF16 [M, N] (uses SPLIT_K=1 when configured)."""
    m, k = x_fp8.shape
    n = w_fp8.shape[0]
    bn, bk, stages, warps, split_k = _SM90_FP8A_SHAPE_CONFIGS.get((n, k), (64, 256, 3, 4, 1))
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
    if split_k == 1:
        _fp8w_fp8a_sm90_kernel[(triton.cdiv(n, bn), 1)](
            x_fp8, x_scale, w_fp8, w_scale.flatten(), out, m, n, k,
            x_fp8.stride(0), x_fp8.stride(1), w_fp8.stride(0), w_fp8.stride(1),
            BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1,
            num_stages=stages, num_warps=warps)
    else:
        skey = (split_k, m, n, x_fp8.device)
        part = _SPLITK_SCRATCH.get(skey)
        if part is None:
            part = torch.empty((split_k, m, n), dtype=torch.float32, device=x_fp8.device)
            _SPLITK_SCRATCH[skey] = part
        _fp8w_fp8a_sm90_kernel[(triton.cdiv(n, bn), split_k)](
            x_fp8, x_scale, w_fp8, w_scale.flatten(), part, m, n, k,
            x_fp8.stride(0), x_fp8.stride(1), w_fp8.stride(0), w_fp8.stride(1),
            BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
            num_stages=stages, num_warps=warps)
        _splitk_reduce_kernel[(m, triton.cdiv(n, 256))](
            part, w_scale.flatten(), out, m, n,
            SPLIT_K=split_k, BLOCK_N=256, num_warps=4)
    return out


def fp8a_decode_gemm_part(x_fp8: torch.Tensor, x_scale: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor):
    """Split-K FP8xFP8 decode GEMM returning raw FP32 partials [SPLIT_K, M, N] for fused epilogue."""
    m, k = x_fp8.shape
    n = w_fp8.shape[0]
    bn, bk, stages, warps, split_k = _SM90_FP8A_SHAPE_CONFIGS.get((n, k), (64, 256, 4, 4, 4))
    assert split_k > 1, f"fp8a_decode_gemm_part expects split_k > 1 for ({n}, {k})"
    skey = (split_k, m, n, x_fp8.device)
    part = _SPLITK_SCRATCH.get(skey)
    if part is None:
        part = torch.empty((split_k, m, n), dtype=torch.float32, device=x_fp8.device)
        _SPLITK_SCRATCH[skey] = part
    _fp8w_fp8a_sm90_kernel[(triton.cdiv(n, bn), split_k)](
        x_fp8, x_scale, w_fp8, w_scale.flatten(), part, m, n, k,
        x_fp8.stride(0), x_fp8.stride(1), w_fp8.stride(0), w_fp8.stride(1),
        BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
        num_stages=stages, num_warps=warps)
    return part, split_k


def fp8w_bf16a_gemm(x, w_fp8, w_scale):
    orig = x.shape
    k = orig[-1]
    m = x.numel() // k
    n = w_fp8.shape[0]
    if x.is_cuda and 1 <= m <= 4 and _is_sm90_device(x.device):
        sm90_cfg = _SM90_SHAPE_CONFIGS.get((n, k))
        if sm90_cfg is not None:
            assert w_fp8.dtype == torch.float8_e4m3fn
            assert w_fp8.is_contiguous() and w_fp8.shape[1] == k
            x2d = x.reshape(m, k).contiguous()
            out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
            bn, bk, stages, warps, split_k = sm90_cfg
            if split_k == 1:
                _fp8w_f16a_sm90_kernel[(triton.cdiv(n, bn), 1)](
                    x2d, w_fp8, w_scale.flatten(), out, m, n, k,
                    x2d.stride(0), x2d.stride(1), w_fp8.stride(0), w_fp8.stride(1),
                    BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1,
                    num_stages=stages, num_warps=warps)
            else:
                skey = (split_k, m, n, x.device)
                part = _SPLITK_SCRATCH.get(skey)
                if part is None:
                    part = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
                    _SPLITK_SCRATCH[skey] = part
                _fp8w_f16a_sm90_kernel[(triton.cdiv(n, bn), split_k)](
                    x2d, w_fp8, w_scale.flatten(), part, m, n, k,
                    x2d.stride(0), x2d.stride(1), w_fp8.stride(0), w_fp8.stride(1),
                    BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
                    num_stages=stages, num_warps=warps)
                _splitk_reduce_kernel[(m, triton.cdiv(n, 256))](
                    part, w_scale.flatten(), out, m, n,
                    SPLIT_K=split_k, BLOCK_N=256, num_warps=4)
            return out.reshape(*orig[:-1], n)

    cfg = (_ROCM_CONFIGS if _IS_ROCM else _CONFIGS).get((m, n, k))
    if cfg is None:
        return _original(x, w_fp8, w_scale)
    assert w_fp8.dtype == torch.float8_e4m3fn
    assert w_fp8.is_contiguous() and w_fp8.shape[1] == k
    x2d = x.reshape(m, k).contiguous()
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    bn, bk, stages, warps = cfg
    _fp8w_bf16a_kernel.fn[(triton.cdiv(n, bn),)](
        x2d, w_fp8, w_scale.flatten(), out, m, n, k,
        x2d.stride(0), x2d.stride(1), w_fp8.stride(0), w_fp8.stride(1),
        out.stride(0), out.stride(1), BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk,
        num_stages=stages, num_warps=warps)
    return out.reshape(*orig[:-1], n)


_kernels_mod.fp8w_bf16a_gemm = fp8w_bf16a_gemm
