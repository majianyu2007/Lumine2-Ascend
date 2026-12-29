"""Ascend 910 (d801 / dav-c100) FP16/FP32 math primitives for Qwen3.5-9B.

Key d801 hardware optimizations verified by real-device benchmarking:
1. All linear weights are pre-transposed to [in_features, out_features] and cast
   to Ascend FRACTAL_NZ (format 29) -> 2.3x faster FP16 matmul (~650 GB/s) and
   equal latency for T=1 and T=4 (ideal for MTP speculative decoding).
2. Gemma RMSNorm weights are pre-shifted to (1.0 + w) at load time and executed
   via torch_npu.npu_rms_norm.
3. Partial M-RoPE and ViT 2D RoPE use torch_npu.npu_rotary_mul (0.0 max_diff).
4. Gated DeltaNet prefill uses exact chunked WY representation with unconditionally
   stable recursive 2x2 block lower-triangular inversion; decode uses exact FP32
   T=4 (or T=1) recurrence with per-slot rollback snapshots.
5. GQA KV cache is stored in BNSD [1, KV_HEADS, MAX_LEN, HEAD_DIM] FP16 so decode
   attention runs as a single grouped Cube matmul without transposing K/V.
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import torch_npu

from sash.npu import ascendc_ops

USE_FRACTAL_NZ = os.environ.get("ASCEND_USE_NZ", "1").strip().lower() not in ("0", "false", "off", "no")
_NZ_FORMAT = 29
_DTYPE = torch.float16


def to_nz_weight(w_out_in: torch.Tensor, device: str | torch.device, *, use_nz: bool | None = None) -> torch.Tensor:
    """Convert [out_features, in_features] weight -> [in_features, out_features] FP16 (FRACTAL_NZ)."""
    wt = w_out_in.to(dtype=_DTYPE).t().contiguous().to(device)
    nz = USE_FRACTAL_NZ if use_nz is None else use_nz
    if nz and wt.ndim == 2 and (wt.shape[0] % 16 == 0) and (wt.shape[1] % 16 == 0):
        wt = torch_npu.npu_format_cast(wt, _NZ_FORMAT)
    return wt


def nz_linear(
    x: torch.Tensor,
    w_nz: torch.Tensor | ascendc_ops.W8A8Weight | ascendc_ops.Fp16CubeWeight,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linear projection x @ w (+ optional bias) via Ascend C W8A8/FP16 Cube or FP16 FRACTAL_NZ."""
    if isinstance(w_nz, ascendc_ops.W8A8Weight):
        return ascendc_ops.w8a8_linear(x, w_nz, bias)
    if isinstance(w_nz, ascendc_ops.Fp16CubeWeight):
        return ascendc_ops.fp16_cube_linear(x, w_nz, bias)
    out = torch.matmul(x, w_nz)
    if bias is not None:
        out = out + bias
    return out


def gemma_rms_norm(x: torch.Tensor, w_plus_1: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gemma-style RMSNorm using pre-shifted (1 + w) weight via npu_rms_norm."""
    return torch_npu.npu_rms_norm(x, w_plus_1, epsilon=eps)[0]


def plain_rms_norm_gated(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head plain RMSNorm (weight w, NOT 1+w) * SiLU(z), matching gdn_t4.py."""
    o_f = o.float()
    normed = (o_f * torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(_DTYPE) * w
    return normed * F.silu(z)


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_dims: int = 64,
) -> torch.Tensor:
    """Apply rotary embedding to first `rot_dims` dims of x [B, T, H, D].

    cos, sin: [T, rot_dims] or [1, T, 1, rot_dims] in FP16.
    """
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
    xr = x[..., :rot_dims].contiguous()
    xr_rot = torch_npu.npu_rotary_mul(xr, cos, sin)
    if rot_dims == x.shape[-1]:
        return xr_rot
    return torch.cat([xr_rot, x[..., rot_dims:]], dim=-1)


def qk_norm_rope(
    qkv: torch.Tensor,
    qn_p1: torch.Tensor,
    kn_p1: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int = 256,
    rot_dims: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split QKV into (q, k, v, gate), apply Gemma QK-norm and partial M-RoPE.

    qkv: [B, T, q_heads*2*head_dim + 2*kv_heads*head_dim]
    Returns:
      q:    [B, T, q_heads, head_dim]
      k:    [B, T, kv_heads, head_dim]
      v:    [B, T, kv_heads, head_dim]
      gate: [B, T, q_heads * head_dim]
    """
    B, T, _ = qkv.shape
    q_end = q_heads * 2 * head_dim
    k_end = q_end + kv_heads * head_dim

    qg = qkv[..., :q_end].view(B, T, q_heads, 2, head_dim)
    q = qg[..., 0, :].contiguous()
    gate = qg[..., 1, :].reshape(B, T, q_heads * head_dim)
    k = qkv[..., q_end:k_end].view(B, T, kv_heads, head_dim).contiguous()
    v = qkv[..., k_end:].view(B, T, kv_heads, head_dim)

    q = gemma_rms_norm(q, qn_p1)
    k = gemma_rms_norm(k, kn_p1)

    q = apply_partial_rope(q, cos, sin, rot_dims=rot_dims)
    k = apply_partial_rope(k, cos, sin, rot_dims=rot_dims)
    return q, k, v, gate


# ── Causal Conv1d (width = 4) + SiLU (channel-last [B, T, DIM]) ───────────────

def causal_conv1d_prefill(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_taps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Depthwise causal conv1d (width 4) + SiLU for prefill [B, T, DIM].

    `conv_state` has channel-last shape [B, 3, DIM] FP16 (zero transposes).
    `conv_w_taps` is (w0, w1, w2, w3), each [1, 1, DIM] FP16.
    """
    ac_out = ascendc_ops.causal_conv1d_prefill_silu(qkv, conv_state, conv_w_taps)
    if ac_out is not None:
        return ac_out
    T = qkv.shape[1]
    buf = torch.cat([conv_state, qkv], dim=1)  # [B, T + 3, DIM]
    conv_state.copy_(buf[:, -3:, :])
    w0, w1, w2, w3 = conv_w_taps
    y = (
        buf[:, 0:T, :] * w0
        + buf[:, 1 : T + 1, :] * w1
        + buf[:, 2 : T + 2, :] * w2
        + buf[:, 3 : T + 3, :] * w3
    )
    return F.silu(y)


def causal_conv1d_step_t1(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_taps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Single-token causal conv1d (width 4) + SiLU for decode [B, 1, DIM]."""
    buf = torch.cat([conv_state, qkv], dim=1)  # [B, 4, DIM]
    conv_state.copy_(buf[:, 1:4, :])
    w0, w1, w2, w3 = conv_w_taps
    y = (
        buf[:, 0:1, :] * w0
        + buf[:, 1:2, :] * w1
        + buf[:, 2:3, :] * w2
        + buf[:, 3:4, :] * w3
    )
    return F.silu(y)


def causal_conv1d_step_t4(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_buf: torch.Tensor,
    conv_w_taps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Vectorized channel-last T=4 depthwise causal conv1d + SiLU (0.325 ms on d801).

    Saves the 7-row [B, 7, DIM] window into `conv_buf` (zero per-slot copies during
    forward) and advances `conv_state` to post-tok-3 (`buf[:, 4:7, :]`).
    Rollback to slot k (0, 1, 2) simply copies `conv_buf[:, k+1 : k+4, :]`!
    """
    buf = torch.cat([conv_state, qkv], dim=1)  # [B, 7, DIM]
    conv_buf.copy_(buf)
    conv_state.copy_(buf[:, 4:7, :])
    w0, w1, w2, w3 = conv_w_taps
    y = (
        buf[:, 0:4, :] * w0
        + buf[:, 1:5, :] * w1
        + buf[:, 2:6, :] * w2
        + buf[:, 3:7, :] * w3
    )
    return F.silu(y)


# ── Gated DeltaNet (GDN) ─────────────────────────────────────────────────────

def _invert_unit_lower_tri_block(A: torch.Tensor) -> torch.Tensor:
    """Compute (I + A)^{-1} where A is strictly lower triangular [..., C, C] (C power of 2).

    Uses 3D-flattened recursive 2-way block inversion:
      L = [[L11, 0], [A21, L22]]  =>  L^{-1} = [[L11^{-1}, 0], [-L22^{-1} A21 L11^{-1}, L22^{-1}]]
    Unlike Euler product (I-A)(I+A^2)...(I+A^{C/2}) which suffers severe catastrophic
    cancellation when similar vision patches push A_ij -> 0.8+, block recursion stays
    unconditionally stable (5e-5 residual at C=64, A_ij=0.8) and strictly <= 3D for CANN aclnn.
    """
    orig_shape = A.shape
    n = orig_shape[-1]
    A3 = A.reshape(-1, n, n)

    def _rec(M: torch.Tensor) -> torch.Tensor:
        k = M.shape[-1]
        if k == 1:
            return torch.ones_like(M)
        if k == 2:
            inv = torch.eye(2, dtype=M.dtype, device=M.device).unsqueeze(0).expand(M.shape[0], 2, 2).clone()
            inv[:, 1, 0] = -M[:, 1, 0]
            return inv
        h = k // 2
        B = M.shape[0]
        both = torch.cat([M[:, :h, :h], M[:, h:, h:]], dim=0)
        inv_both = _rec(both)
        inv11, inv22 = inv_both[:B], inv_both[B:]
        inv21 = -torch.bmm(torch.bmm(inv22, M[:, h:, :h]), inv11)
        zeros = torch.zeros_like(inv21)
        return torch.cat(
            [torch.cat([inv11, zeros], dim=-1), torch.cat([inv21, inv22], dim=-1)],
            dim=-2,
        )

    return _rec(A3).view(orig_shape)


def _gdn_preprocess_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 normalized q (scaled), k, log-decay g, and gate beta.

    q, k: [B, T, H, K] -> expanded to [B, T, HV, K]
    a, b: [B, T, HV]
    """
    HV = a.shape[-1]
    H = q.shape[2]
    ratio = HV // H

    qf = q.float()
    kf = k.float()
    qf = qf * (torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * scale)
    kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    if ratio > 1:
        qf = qf.repeat_interleave(ratio, dim=2)
        kf = kf.repeat_interleave(ratio, dim=2)

    x = a.float() + dt_bias.float()
    g = -torch.exp(A_log.float()) * F.softplus(x, beta=1.0, threshold=20.0)
    beta = torch.sigmoid(b.float())
    return qf, kf, g, beta


def gdn_prefill_sequential(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    scale: float = 128 ** -0.5,
) -> torch.Tensor:
    """Exact sequential GDN recurrence in FP32 (used for small T <= 8 and testing).

    Updates `state` ([1, HV, K, V] FP32) in place. Returns o [B, T, HV, V] FP16.
    """
    B, T, HV, V = v.shape
    assert B == 1
    qf, kf, g, beta = _gdn_preprocess_fp32(q, k, a, b, A_log, dt_bias, scale)
    vf = v.float()
    S = state[0]  # [HV, K, V]
    outs = []
    for t in range(T):
        decay = torch.exp(g[0, t]).view(HV, 1, 1)
        S = S * decay
        kt = kf[0, t]  # [HV, K]
        qt = qf[0, t]  # [HV, K]
        vt = vf[0, t]  # [HV, V]
        bt = beta[0, t].view(HV, 1)
        v_pred = torch.bmm(kt.unsqueeze(1), S).squeeze(1)  # [HV, V]
        delta = (vt - v_pred) * bt
        S = S + torch.bmm(kt.unsqueeze(2), delta.unsqueeze(1))
        ot = torch.bmm(qt.unsqueeze(1), S).squeeze(1)
        outs.append(ot)
    state[0].copy_(S)
    return torch.stack(outs, dim=0).unsqueeze(0).to(_DTYPE)


_TRIL_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_TRIU_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_tril_masks(C: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (C, str(device))
    hit = _TRIL_CACHE.get(key)
    if hit is None:
        hit = (
            torch.tril(torch.ones(C, C, dtype=torch.float32, device=device), diagonal=-1),
            torch.tril(torch.ones(C, C, dtype=torch.float32, device=device), diagonal=0),
        )
        _TRIL_CACHE[key] = hit
    return hit


def _get_triu_bool(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    hit = _TRIU_CACHE.get(key)
    if hit is None:
        hit = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1).unsqueeze(0).unsqueeze(0)
        _TRIU_CACHE[key] = hit
    return hit


def gdn_prefill_chunked(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    scale: float = 128 ** -0.5,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Fast mixed-precision chunked WY-representation Gated DeltaNet prefill.

    Keeps recursive lower-triangular inversion (I + A)^{-1}, cumulative decay, and
    recurrent state S strictly in FP32 for unconditional numerical stability on
    correlated vision patches (1.59e-4 residual at C=128), while executing large
    batched Cube matmuls in FP16 (max_diff 6.1e-5 vs full FP32, ~1.9x faster on d801).
    Updates `state` ([1, HV, K, V] FP32) in place.
    """
    B, T, HV, V = v.shape
    assert B == 1
    if T <= 8:
        return gdn_prefill_sequential(A_log, a, b, dt_bias, q, k, v, state, scale=scale)

    ac_out = ascendc_ops.gdn_prefill_chunked(
        A_log, a, b, dt_bias, q, k, v, state, scale=scale, chunk_size=chunk_size
    )
    if ac_out is not None:
        return ac_out

    qf, kf, g, beta = _gdn_preprocess_fp32(q, k, a, b, A_log, dt_bias, scale)
    vf = v.float()
    K = kf.shape[-1]
    dev = v.device

    # Rearrange to [HV, T, D]
    qf = qf[0].transpose(0, 1).contiguous()   # [HV, T, K]
    kf = kf[0].transpose(0, 1).contiguous()   # [HV, T, K]
    vf = vf[0].transpose(0, 1).contiguous()   # [HV, T, V]
    gf = g[0].transpose(0, 1).contiguous()    # [HV, T]
    bf = beta[0].transpose(0, 1).contiguous() # [HV, T]

    # Pick largest power-of-2 chunk <= chunk_size that avoids wasteful over-padding on short T
    C = chunk_size
    while C > 16 and T <= (C // 2):
        C //= 2
    pad = (C - (T % C)) % C
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))   # g=0 -> exp(0)=1, state unchanged
        bf = F.pad(bf, (0, pad))   # beta=0 -> delta=0, state unchanged

    nc = (T + pad) // C
    qc = qf.view(HV, nc, C, K)
    kc = kf.view(HV, nc, C, K)
    vc = vf.view(HV, nc, C, V)
    gc = gf.view(HV, nc, C).cumsum(dim=-1)  # cumulative log-decay within chunk
    bc = bf.view(HV, nc, C)

    tril_strict, tril_incl = _get_tril_masks(C, dev)
    g_diff = gc.unsqueeze(-1) - gc.unsqueeze(-2)  # [HV, nc, C, C]
    decay_lower = torch.exp(g_diff.clamp(max=0.0))

    # FP16 Cube matmuls for kk, qk, u, w; FP32 for exact triangular inversion and state S
    qc16 = qc.to(_DTYPE).reshape(HV * nc, C, K)
    kc16 = kc.to(_DTYPE).reshape(HV * nc, C, K)
    kk = torch.bmm(kc16, kc16.transpose(1, 2)).float().view(HV, nc, C, C)
    A = kk * decay_lower * bc.unsqueeze(-1) * tril_strict
    T_inv = _invert_unit_lower_tri_block(A)  # (I + A)^{-1} in FP32, [HV, nc, C, C]

    g_exp = torch.exp(gc)  # [HV, nc, C]
    T16 = T_inv.to(_DTYPE).reshape(HV * nc, C, C)
    v_b16 = (vc * bc.unsqueeze(-1)).to(_DTYPE).reshape(HV * nc, C, V)
    k_bg16 = (kc * (bc * g_exp).unsqueeze(-1)).to(_DTYPE).reshape(HV * nc, C, K)
    u = torch.bmm(T16, v_b16).view(HV, nc, C, V)
    w = torch.bmm(T16, k_bg16).view(HV, nc, C, K)
    qk_attn = (torch.bmm(qc16, kc16.transpose(1, 2)).float().view(HV, nc, C, C) * decay_lower * tril_incl).to(_DTYPE)

    q_ge16 = (qc * g_exp.unsqueeze(-1)).to(_DTYPE)
    g_end = gc[:, :, -1:]                                              # [HV, nc, 1]
    k_decay16 = (kc * torch.exp((g_end - gc).clamp(max=0.0)).unsqueeze(-1)).to(_DTYPE)
    g_end_exp = torch.exp(g_end).unsqueeze(-1)                         # [HV, nc, 1, 1] FP32

    S = state[0].clone()  # [HV, K, V] FP32
    outs = []
    for ci in range(nc):
        S16 = S.to(_DTYPE)
        v_new16 = u[:, ci] - torch.bmm(w[:, ci], S16)                  # [HV, C, V] FP16
        o_c = torch.bmm(q_ge16[:, ci], S16) + torch.bmm(qk_attn[:, ci], v_new16)
        outs.append(o_c)
        S = S * g_end_exp[:, ci] + torch.bmm(k_decay16[:, ci].transpose(1, 2), v_new16).float()

    state[0].copy_(S)
    out = torch.cat(outs, dim=1)[:, :T, :]  # [HV, T, V] FP16
    return out.transpose(0, 1).unsqueeze(0).contiguous()  # [1, T, HV, V]


def gdn_step_t4(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    rec0: torch.Tensor,
    rec1: torch.Tensor,
    rec2: torch.Tensor,
    scale: float = 128 ** -0.5,
) -> torch.Tensor:
    """Exact 4-token GDN decode recurrence in FP32 with 3 rollback snapshots.

    Updates `state` in place to post-tok-3 and copies post-tok-0/1/2 into rec0/1/2.
    """
    B, T, HV, V = v.shape
    assert B == 1 and T == 4
    qf, kf, g, beta = _gdn_preprocess_fp32(q, k, a, b, A_log, dt_bias, scale)
    vf = v.float()
    decays = torch.exp(g[0])  # [4, HV]
    S = state[0]
    outs = []
    snaps = (rec0, rec1, rec2)
    for t in range(4):
        S = S * decays[t].view(HV, 1, 1)
        kt = kf[0, t]
        qt = qf[0, t]
        vt = vf[0, t]
        bt = beta[0, t].view(HV, 1)
        v_pred = torch.bmm(kt.unsqueeze(1), S).squeeze(1)
        delta = (vt - v_pred) * bt
        S = S + torch.bmm(kt.unsqueeze(2), delta.unsqueeze(1))
        ot = torch.bmm(qt.unsqueeze(1), S).squeeze(1)
        outs.append(ot)
        if t < 3:
            snaps[t][0].copy_(S)
        else:
            state[0].copy_(S)
    return torch.stack(outs, dim=0).unsqueeze(0).to(_DTYPE)


# ── GQA Attention with BNSD FP16 KV Cache ────────────────────────────────────

def gqa_prefill_attn(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_start: int,
    *,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Write K/V (if supplied) into BNSD cache [1, KV_H, MAX_LEN, D] and run causal GQA prefill.

    q: [1, T, Q_H, D], k/v: [1, T, KV_H, D] or None if already written by fused qk_norm_rope_kvwrite.
    Returns: [1, T, Q_H, D] FP16
    """
    B, T, Q_H, D = q.shape
    KV_H = int(k_cache.shape[1])
    G = Q_H // KV_H
    scale = D ** -0.5

    # Store K/V into cache [1, KV_H, MAX_LEN, D] unless already written by fused Ascend C kernel
    if k is not None and v is not None:
        k_cache[:, :, kv_start : kv_start + T, :].copy_(k.transpose(1, 2))
        v_cache[:, :, kv_start : kv_start + T, :].copy_(v.transpose(1, 2))

    # Fast path when kv_start == 0 and T <= 2048: use F.sdpa (proven 0.9ms on d801)
    if kv_start == 0 and T <= 2048:
        q_bnsd = q.transpose(1, 2)  # [1, Q_H, T, D]
        k_exp = k_cache[:, :, :T, :].repeat_interleave(G, dim=1)
        v_exp = v_cache[:, :, :T, :].repeat_interleave(G, dim=1)
        out = F.scaled_dot_product_attention(q_bnsd, k_exp, v_exp, is_causal=True, scale=scale)
        return out.transpose(1, 2).contiguous()

    # Ascend C causal GQA FlashAttention-2 fast path (dav-c100)
    ac_out = ascendc_ops.gqa_flash_prefill(q, k_cache, v_cache, kv_start)
    if ac_out is not None:
        return ac_out

    # Incremental prefill: FP16 pre-scaled grouped Cube matmul + tail-only causal mask
    outs = []
    dev = q.device
    K_base = k_cache[0]
    V_base = v_cache[0]
    for q0 in range(0, T, q_chunk):
        q1 = min(q0 + q_chunk, T)
        ql = q1 - q0
        kv_len = kv_start + q1
        q_blk = (q[:, q0:q1] * scale).view(1, ql, KV_H, G, D).permute(0, 2, 3, 1, 4).reshape(KV_H, G * ql, D)
        K_all = K_base[:, :kv_len, :]  # [KV_H, kv_len, D]
        V_all = V_base[:, :kv_len, :]  # [KV_H, kv_len, D]
        scores = torch.bmm(q_blk, K_all.transpose(1, 2)).view(KV_H, G, ql, kv_len)
        if ql > 1:
            tri = _get_triu_bool(ql, dev)
            scores[:, :, :, kv_start + q0 : kv_len].masked_fill_(tri, -65000.0)
        probs = torch.softmax(scores, dim=-1).view(KV_H, G * ql, kv_len)
        o_blk = torch.bmm(probs, V_all).view(KV_H, G, ql, D).permute(2, 0, 1, 3).reshape(1, ql, Q_H, D)
        outs.append(o_blk)
    return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


def gqa_decode_attn(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_seq: int,
) -> torch.Tensor:
    """Write T (1 or 4) tokens into BNSD cache (if supplied) at kv_seq and run causal GQA decode.

    q: [1, T, Q_H, D], k/v: [1, T, KV_H, D] or None if already written by fused qk_norm_rope_kvwrite.
    Returns: [1, T, Q_H, D] FP16.
    """
    B, T, Q_H, D = q.shape
    KV_H = int(k_cache.shape[1])
    G = Q_H // KV_H
    scale = D ** -0.5

    kv_end = kv_seq + T
    if k is not None and v is not None:
        k_cache[:, :, kv_seq:kv_end, :].copy_(k.transpose(1, 2))
        v_cache[:, :, kv_seq:kv_end, :].copy_(v.transpose(1, 2))

    # Ascend C Split-KV FlashDecoding fast path (dav-c100, ~5.2x faster at kv=20K)
    ac_out = ascendc_ops.gqa_flash_decode(q, k_cache, v_cache, kv_seq)
    if ac_out is not None:
        return ac_out

    # [1, T, KV_H, G, D] -> [KV_H, G*T, D]
    qg = (q * scale).view(1, T, KV_H, G, D).permute(0, 2, 3, 1, 4).reshape(KV_H, G * T, D)
    K_all = k_cache[0, :, :kv_end, :]
    V_all = v_cache[0, :, :kv_end, :]

    scores = torch.bmm(qg, K_all.transpose(1, 2))  # [KV_H, G*T, kv_end] FP16
    if T > 1:
        scores = scores.view(KV_H, G, T, kv_end)
        scores[:, :, :, kv_seq:kv_end].masked_fill_(_get_triu_bool(T, q.device), -65000.0)
        probs = torch.softmax(scores, dim=-1).view(KV_H, G * T, kv_end)
    else:
        probs = torch.softmax(scores, dim=-1)

    out = torch.bmm(probs, V_all)  # [KV_H, G*T, D]
    return out.view(KV_H, G, T, D).permute(2, 0, 1, 3).reshape(1, T, Q_H, D).contiguous()


def spin_back_k_cache_bnsd(
    k_cache: torch.Tensor,
    offset: int,
    new_seq: int,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    rot_dims: int = 64,
) -> None:
    """In-place inverse RoPE rotation R(-delta) on BNSD K cache [1, KV_H, MAX_LEN, D]."""
    if new_seq <= offset:
        return
    half = rot_dims // 2
    k = k_cache[0, :, offset:new_seq, :rot_dims].float()  # [KV_H, n, rot_dims]
    k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
    c = cos_c.float().view(1, 1, rot_dims)
    s = sin_c.float().view(1, 1, rot_dims)
    k_cache[0, :, offset:new_seq, :rot_dims].copy_((k * c - k_rot * s).to(_DTYPE))
