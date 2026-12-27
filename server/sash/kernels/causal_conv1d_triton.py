"""Fused Triton depthwise causal Conv1d fallback matching ``causal_conv1d.causal_conv1d_fn``.

Provides near-CUDA performance on platforms without a compiled ``causal-conv1d``
extension (e.g., native Windows or new CUDA toolkits), with a plain PyTorch
reference fallback for CPU tensors or unusual kernel widths.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _causal_conv1d_fwd_kernel(
        X, W, B_ptr, INIT, Y,
        sxb, sxc, sxl,
        swc, sww,
        sib, sic, siw,
        syb, syc, syl,
        C, L,
        WIDTH: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_INIT: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_l = offs_l < L
        mask_c = offs_c < C
        mask_lc = mask_l[:, None] & mask_c[None, :]

        x_base = X + pid_b.to(tl.int64) * sxb + offs_c[None, :].to(tl.int64) * sxc
        y_base = Y + pid_b.to(tl.int64) * syb + offs_c[None, :].to(tl.int64) * syc
        if HAS_INIT:
            init_base = INIT + pid_b.to(tl.int64) * sib + offs_c[None, :].to(tl.int64) * sic

        if HAS_BIAS:
            bias = tl.load(B_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc = tl.broadcast_to(bias[None, :], (BLOCK_L, BLOCK_C))
        else:
            acc = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)

        for k in tl.static_range(WIDTH):
            w_k = tl.load(
                W + offs_c.to(tl.int64) * swc + k * sww,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            src_l = offs_l - (WIDTH - 1 - k)
            in_x = (src_l >= 0) & mask_l
            x_ptrs = x_base + src_l[:, None].to(tl.int64) * sxl
            val = tl.load(x_ptrs, mask=in_x[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            if HAS_INIT:
                init_idx = src_l + (WIDTH - 1)
                in_init = (src_l < 0) & (init_idx >= 0) & mask_l
                init_ptrs = init_base + init_idx[:, None].to(tl.int64) * siw
                init_val = tl.load(
                    init_ptrs,
                    mask=in_init[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                val = tl.where(src_l[:, None] < 0, init_val, val)
            acc += val * w_k[None, :]

        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)

        y_ptrs = y_base + offs_l[:, None].to(tl.int64) * syl
        tl.store(y_ptrs, acc.to(Y.type.element_ty), mask=mask_lc)


def _causal_conv1d_pytorch(x, weight, bias=None, activation=None, initial_states=None):
    channels, width = weight.shape[0], weight.shape[-1]
    kernel = weight.reshape(channels, 1, width).to(x.dtype)
    if width > 1:
        if initial_states is not None:
            x = torch.cat([initial_states.to(x.dtype), x], dim=-1)
        else:
            x = F.pad(x, (width - 1, 0))
    y = F.conv1d(x, kernel, bias, groups=channels)
    if activation == "silu":
        y = F.silu(y)
    elif activation not in (None, False):
        raise NotImplementedError(f"causal_conv1d_fn fallback supports silu, got {activation!r}")
    return y


def causal_conv1d_fn(x, weight, bias=None, activation=None, initial_states=None, **_):
    """Depthwise causal conv1d: x [B, C, L], weight [C, K] or [C, 1, K], initial_states [B, C, K-1]."""
    if activation not in (None, False, "silu"):
        raise NotImplementedError(f"causal_conv1d_fn fallback supports silu, got {activation!r}")
    width = weight.shape[-1]
    if triton is None or not x.is_cuda or width < 1 or width > 8 or x.ndim != 3:
        return _causal_conv1d_pytorch(x, weight, bias=bias, activation=activation, initial_states=initial_states)

    B, C, L = x.shape
    w2d = weight.reshape(C, width)
    if not w2d.is_cuda:
        w2d = w2d.to(x.device)
    has_bias = bias is not None
    b_ptr = bias.contiguous() if has_bias else x
    has_init = initial_states is not None and width > 1
    if has_init:
        init_t = initial_states if initial_states.is_cuda else initial_states.to(x.device)
        sib, sic, siw = init_t.stride(0), init_t.stride(1), init_t.stride(2)
    else:
        init_t = x
        sib = sic = siw = 0

    out = torch.empty_like(x)
    # Coalesce along the contiguous inner axis: channel-last (sxc == 1) vs channel-first (sxl == 1).
    if x.stride(1) == 1:
        block_l, block_c = 16, 128
    else:
        block_l, block_c = 64, 32

    grid = (triton.cdiv(L, block_l), triton.cdiv(C, block_c), B)
    _causal_conv1d_fwd_kernel[grid](
        x, w2d, b_ptr, init_t, out,
        x.stride(0), x.stride(1), x.stride(2),
        w2d.stride(0), w2d.stride(1),
        sib, sic, siw,
        out.stride(0), out.stride(1), out.stride(2),
        C, L,
        WIDTH=width,
        HAS_BIAS=has_bias,
        HAS_INIT=has_init,
        APPLY_SILU=(activation == "silu"),
        BLOCK_L=block_l,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out
