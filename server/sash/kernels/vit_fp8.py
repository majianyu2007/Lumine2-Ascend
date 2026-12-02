"""Fused FP8 ViT Encoder Kernels (Shared 1-Pass Epilogues + Arch-Dispatched Attention).

Engineered for Qwen3.5-9B's 27-layer ViT (`hidden=1152, heads=16, head_dim=72,
intermediate=4304 -> padded 4352`):
  * Shared across SM90 & SM120:
    - Unit-scale BF16 `torch._scaled_mm(..., out_dtype=bf16, use_fast_accum=profile.use_fast_accum)`
      with per-row activation scale * weight scale folded into downstream epilogues.
    - Fused single-pass `AddScaledBias + LayerNorm + RowFP8`.
    - True 1-pass `ScaledBias + GELU + RowFP8` (`4x1024 + 256` split for 4304/4352).
  * Inner bidirectional attention dispatched via `ArchProfile.vit_attn_mode`:
    - SM90 (`"sm90_split96_wgmma"`): Zero-waste Split96 (`64+32` Q/K, `64+16` V_T)
      TMA + FP8 WGMMA bidirectional attention (`4.17 ms` vs `6.04 ms` FA3 BF16).
    - SM120 / generic (`"fa_varlen"`): `fused_vit_qkv_bias_rope` + `attention_backend.flash_attn_func`
      so non-WGMMA GPUs never execute Hopper FP8 WGMMA kernels.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from sash.kernels.arch_profile import get_arch_profile

_LOG2E = 1.4426950408889634
_D_QK_PAD = 96   # 64 + 32 (minimum Hopper FP8 WGMMA K-split covering head_dim=72)
_D_V_PAD = 80    # 64 + 16 (minimum Hopper FP8 WGMMA N-split covering head_dim=72)
_K_GAIN = 8.0    # headroom up to |K| <= 56.0 (4x above observed max ~14.3)
_V_GAIN = 8.0    # headroom up to |V| <= 56.0 (4x above observed max ~12.9)


@triton.jit
def _gelu_tanh(v):
    arg = 0.7978845608028654 * (v + 0.044715 * v * v * v)
    return 0.5 * v * (1.0 + (2.0 * tl.sigmoid(2.0 * arg) - 1.0))


@triton.jit
def _vit_add_scaled_bias_ln_rowfp8(
    X_IO, Y_RAW, Y_ROW_SC, Y_W_SC, BIAS, NW, NB, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * stride_x + cols
    x = tl.load(X_IO + off, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
        y = (
            tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
            + tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
        )
        x = x + y
        tl.store(X_IO + off, x.to(tl.bfloat16), mask=mask)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.math.rsqrt(var + EPS)
    nw = tl.load(NW + cols, mask=mask, other=0.0).to(tl.float32)
    nb = tl.load(NB + cols, mask=mask, other=0.0).to(tl.float32)
    y_ln = xc * rstd * nw + nb
    amax = tl.maximum(tl.max(tl.where(mask, tl.abs(y_ln), 0.0), axis=0), 1e-12)
    q = tl.clamp(y_ln * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8 + row.to(tl.int64) * D + cols, q, mask=mask)
    tl.store(SCALE_OUT + row, amax / 448.0)


@triton.jit
def _vit_add_scaled_bias_inplace(
    X_IO, Y_RAW, Y_ROW_SC, Y_W_SC, BIAS,
    N, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * D + cols
    sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
    x = tl.load(X_IO + off, mask=mask, other=0.0).to(tl.float32)
    y = (
        tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
        + tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
    )
    tl.store(X_IO + off, (x + y).to(tl.bfloat16), mask=mask)


@triton.jit
def _vit_scaled_bias_gelu_rowfp8_1pass_4304(
    X_RAW, X_ROW_SC, X_W_SC, BIAS, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D_IN: tl.constexpr, D_PAD: tl.constexpr,
):
    """True 1-pass Bias+GELU+RowFP8 for D_IN=4304, D_PAD=4352 (4x1024 + 256, 0 spills)."""
    row = tl.program_id(0)
    base_in = X_RAW + row.to(tl.int64) * stride_x
    base_out = OUT_FP8 + row.to(tl.int64) * D_PAD
    sc = tl.load(X_ROW_SC + row) * tl.load(X_W_SC)

    c0 = tl.arange(0, 1024)
    c1 = 1024 + c0
    c2 = 2048 + c0
    c3 = 3072 + c0
    c4 = 4096 + tl.arange(0, 256)
    m4 = c4 < D_IN

    g0 = _gelu_tanh(tl.load(base_in + c0).to(tl.float32) * sc + tl.load(BIAS + c0).to(tl.float32))
    g1 = _gelu_tanh(tl.load(base_in + c1).to(tl.float32) * sc + tl.load(BIAS + c1).to(tl.float32))
    g2 = _gelu_tanh(tl.load(base_in + c2).to(tl.float32) * sc + tl.load(BIAS + c2).to(tl.float32))
    g3 = _gelu_tanh(tl.load(base_in + c3).to(tl.float32) * sc + tl.load(BIAS + c3).to(tl.float32))
    g4 = tl.where(
        m4,
        _gelu_tanh(
            tl.load(base_in + c4, mask=m4, other=0.0).to(tl.float32) * sc
            + tl.load(BIAS + c4, mask=m4, other=0.0).to(tl.float32)
        ),
        0.0,
    )

    am01 = tl.maximum(tl.max(tl.abs(g0), axis=0), tl.max(tl.abs(g1), axis=0))
    am23 = tl.maximum(tl.max(tl.abs(g2), axis=0), tl.max(tl.abs(g3), axis=0))
    amax = tl.maximum(tl.maximum(tl.maximum(am01, am23), tl.max(tl.abs(g4), axis=0)), 1e-12)
    inv_s = 448.0 / amax
    tl.store(SCALE_OUT + row, amax / 448.0)

    tl.store(base_out + c0, tl.clamp(g0 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c1, tl.clamp(g1 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c2, tl.clamp(g2 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c3, tl.clamp(g3 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c4, tl.clamp(g4 * inv_s, -448.0, 448.0).to(tl.float8e4nv))


@triton.jit
def _vit_scaled_bias_gelu_rowfp8_tiled(
    X_RAW, X_ROW_SC, X_W_SC, BIAS, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D_IN: tl.constexpr, D_PAD: tl.constexpr, TILE: tl.constexpr,
):
    """General tiled Bias+GELU+RowFP8 fallback for arbitrary D_IN <= D_PAD."""
    row = tl.program_id(0)
    base_in = X_RAW + row.to(tl.int64) * stride_x
    base_out = OUT_FP8 + row.to(tl.int64) * D_PAD
    sc = tl.load(X_ROW_SC + row) * tl.load(X_W_SC)
    amax = 1e-12
    for off in tl.static_range(0, D_IN, TILE):
        cols = off + tl.arange(0, TILE)
        m = cols < D_IN
        v = tl.load(base_in + cols, mask=m, other=0.0).to(tl.float32) * sc + tl.load(BIAS + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.where(m, _gelu_tanh(v), 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(g), axis=0))
    inv_s = 448.0 / amax
    tl.store(SCALE_OUT + row, amax / 448.0)
    for off in tl.static_range(0, D_PAD, TILE):
        cols = off + tl.arange(0, TILE)
        m_in = cols < D_IN
        m_pad = cols < D_PAD
        v = tl.load(base_in + cols, mask=m_in, other=0.0).to(tl.float32) * sc + tl.load(BIAS + cols, mask=m_in, other=0.0).to(tl.float32)
        g = tl.where(m_in, _gelu_tanh(v), 0.0)
        tl.store(base_out + cols, tl.clamp(g * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=m_pad)


@triton.jit
def _vit_row_fp8_quant(X, OUT_FP8, SCALE_OUT, N, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row.to(tl.int64) * D + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0), 1e-12)
    q = tl.clamp(x * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8 + row.to(tl.int64) * D + cols, q, mask=mask)
    tl.store(SCALE_OUT + row, amax / 448.0)


@triton.jit
def _vit_qkv_rope_fp8_split96(
    QKV_RAW, QKV_ROW_SC, QKV_W_SC, BIAS, COS, SIN,
    Q_F8, K_F8, VT_F8, Q_SC,
    N, N_PAD, stride_qkv, stride_cos,
    H: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr,
    D_QK: tl.constexpr, D_V: tl.constexpr,
    ROW_BLK: tl.constexpr,
    K_GAIN: tl.constexpr, V_GAIN: tl.constexpr,
):
    """Fused QKV scale + bias + RoPE + FP8 packing into Q/K [H, N_PAD, 96] & V_T [H, 80, N_PAD].

    Launched over `cdiv(N_PAD, ROW_BLK)` so tail padding rows `[N, N_PAD)` are
    explicitly zeroed every block.
    """
    rb = tl.program_id(0)
    h = tl.program_id(1)
    rows = rb * ROW_BLK + tl.arange(0, ROW_BLK)
    r_pad_ok = rows < N_PAD
    r_ok = rows < N
    d1 = tl.arange(0, 64)
    m = d1 < HALF
    d2 = HALF + d1
    dim_off = h * HD
    row_qkv = rows[:, None].to(tl.int64) * stride_qkv
    sc = (tl.load(QKV_ROW_SC + rows, mask=r_ok, other=1.0) * tl.load(QKV_W_SC))[:, None]

    c = tl.load(COS + rows[:, None] * stride_cos + d1[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32)
    s = tl.load(SIN + rows[:, None] * stride_cos + d1[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32)

    q1 = tl.load(QKV_RAW + row_qkv + dim_off + d1[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc + tl.load(BIAS + dim_off + d1[None, :], mask=m[None, :], other=0.0).to(tl.float32)
    q2 = tl.load(QKV_RAW + row_qkv + dim_off + d2[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc + tl.load(BIAS + dim_off + d2[None, :], mask=m[None, :], other=0.0).to(tl.float32)
    qr1 = tl.where(r_ok[:, None] & m[None, :], q1 * c - q2 * s, 0.0)
    qr2 = tl.where(r_ok[:, None] & m[None, :], q2 * c + q1 * s, 0.0)
    q_amax = tl.maximum(tl.maximum(tl.max(tl.abs(qr1), axis=1), tl.max(tl.abs(qr2), axis=1)), 1e-6)
    q_inv = 448.0 / q_amax[:, None]
    tl.store(Q_SC + h * N_PAD + rows, tl.where(r_ok, q_amax / 448.0, 1.0), mask=r_pad_ok)

    q_base = Q_F8 + (h * N_PAD + rows[:, None]).to(tl.int64) * D_QK
    tl.store(q_base + d1[None, :], (qr1 * q_inv).to(tl.float8e4nv), mask=r_pad_ok[:, None] & m[None, :])
    tl.store(q_base + d2[None, :], (qr2 * q_inv).to(tl.float8e4nv), mask=r_pad_ok[:, None] & m[None, :])
    dp = tl.arange(0, 32)
    p_col = HD + dp
    tl.store(q_base + p_col[None, :], tl.zeros([ROW_BLK, 32], dtype=tl.float8e4nv), mask=r_pad_ok[:, None] & (p_col < D_QK)[None, :])

    k_off = H * HD + dim_off
    k1 = tl.load(QKV_RAW + row_qkv + k_off + d1[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc + tl.load(BIAS + k_off + d1[None, :], mask=m[None, :], other=0.0).to(tl.float32)
    k2 = tl.load(QKV_RAW + row_qkv + k_off + d2[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc + tl.load(BIAS + k_off + d2[None, :], mask=m[None, :], other=0.0).to(tl.float32)
    kr1 = tl.where(r_ok[:, None] & m[None, :], tl.clamp((k1 * c - k2 * s) * K_GAIN, -448.0, 448.0), 0.0)
    kr2 = tl.where(r_ok[:, None] & m[None, :], tl.clamp((k2 * c + k1 * s) * K_GAIN, -448.0, 448.0), 0.0)
    k_base = K_F8 + (h * N_PAD + rows[:, None]).to(tl.int64) * D_QK
    tl.store(k_base + d1[None, :], kr1.to(tl.float8e4nv), mask=r_pad_ok[:, None] & m[None, :])
    tl.store(k_base + d2[None, :], kr2.to(tl.float8e4nv), mask=r_pad_ok[:, None] & m[None, :])
    tl.store(k_base + p_col[None, :], tl.zeros([ROW_BLK, 32], dtype=tl.float8e4nv), mask=r_pad_ok[:, None] & (p_col < D_QK)[None, :])

    v_off = 2 * H * HD + dim_off
    v1 = tl.where(
        r_ok[:, None] & m[None, :],
        tl.clamp(
            (tl.load(QKV_RAW + row_qkv + v_off + d1[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc
             + tl.load(BIAS + v_off + d1[None, :], mask=m[None, :], other=0.0).to(tl.float32)) * V_GAIN,
            -448.0, 448.0,
        ),
        0.0,
    ).to(tl.float8e4nv)
    v2 = tl.where(
        r_ok[:, None] & m[None, :],
        tl.clamp(
            (tl.load(QKV_RAW + row_qkv + v_off + d2[None, :], mask=r_ok[:, None] & m[None, :], other=0.0).to(tl.float32) * sc
             + tl.load(BIAS + v_off + d2[None, :], mask=m[None, :], other=0.0).to(tl.float32)) * V_GAIN,
            -448.0, 448.0,
        ),
        0.0,
    ).to(tl.float8e4nv)
    vt_base = VT_F8 + (h * D_V).to(tl.int64) * N_PAD
    tl.store(vt_base + d1[:, None].to(tl.int64) * N_PAD + rows[None, :], tl.trans(v1), mask=m[:, None] & r_pad_ok[None, :])
    tl.store(vt_base + d2[:, None].to(tl.int64) * N_PAD + rows[None, :], tl.trans(v2), mask=m[:, None] & r_pad_ok[None, :])


@triton.jit
def _vit_fp8_attn_split96(
    Q0_DESC, Q1_DESC, K0_DESC, K1_DESC, VT0_DESC, VT1_DESC, Q_SC, OUT_BF16,
    N, N_PAD, SCALE_LOG2E, INV_V_GAIN,
    H: tl.constexpr, HD: tl.constexpr, D_V: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    """Zero-waste d=72 Hopper TMA + FP8 WGMMA bidirectional ViT attention."""
    q_blk = tl.program_id(0)
    h = tl.program_id(1)
    q_offs = q_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    q_ok = q_offs < N
    h_row_base = h * N_PAD
    vt_row_base = h * D_V

    q0 = Q0_DESC.load([h_row_base + q_blk * BLOCK_M, 0])
    q1 = Q1_DESC.load([h_row_base + q_blk * BLOCK_M, 64])
    eff_scale = SCALE_LOG2E * tl.load(Q_SC + h * N_PAD + q_offs, mask=q_ok, other=1.0)

    acc0 = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    n_full = N // BLOCK_N
    for b in tl.range(0, n_full, num_stages=NUM_STAGES):
        n0 = b * BLOCK_N
        k0 = K0_DESC.load([h_row_base + n0, 0])
        k1 = K1_DESC.load([h_row_base + n0, 64])
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        row_max = tl.max(s, 1) * eff_scale
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s * eff_scale[:, None] - m_new[:, None])
        pf = (p * 448.0).to(tl.float8e4nv)
        vt0 = VT0_DESC.load([vt_row_base, n0])
        vt1 = VT1_DESC.load([vt_row_base + 64, n0])
        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(pf, tl.trans(vt0), acc0)
        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(pf, tl.trans(vt1), acc1)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    if N % BLOCK_N != 0:
        n0 = n_full * BLOCK_N
        key = n0 + tl.arange(0, BLOCK_N)
        valid = key < N
        k0 = K0_DESC.load([h_row_base + n0, 0])
        k1 = K1_DESC.load([h_row_base + n0, 64])
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        s = tl.where(valid[None, :], s * eff_scale[:, None], float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.math.exp2(m_i - m_new))
        p = tl.where(valid[None, :], tl.math.exp2(s - m_new[:, None]), 0.0)
        pf = (p * 448.0).to(tl.float8e4nv)
        vt0 = VT0_DESC.load([vt_row_base, n0])
        vt1 = VT1_DESC.load([vt_row_base + 64, n0])
        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(pf, tl.trans(vt0), acc0)
        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(pf, tl.trans(vt1), acc1)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    inv_l = (INV_V_GAIN / 448.0) / tl.where(l_i == 0.0, 1.0, l_i)
    out0 = (acc0 * inv_l[:, None]).to(tl.bfloat16)
    out1 = (acc1 * inv_l[:, None]).to(tl.bfloat16)
    d0 = tl.arange(0, 64)
    d1 = 64 + tl.arange(0, 16)
    base_out = OUT_BF16 + q_offs[:, None].to(tl.int64) * (H * HD) + h * HD
    tl.store(base_out + d0[None, :], out0, mask=q_ok[:, None])
    tl.store(base_out + d1[None, :], out1, mask=q_ok[:, None] & (d1 < HD)[None, :])


@triton.jit
def _vit_scale_raw_bf16_inplace(
    Y_RAW, Y_ROW_SC, Y_W_SC,
    N, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * D + cols
    sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
    y = tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
    tl.store(Y_RAW + off, y.to(tl.bfloat16), mask=mask)


_VIT_FP8_WS: dict = {}


def _get_vit_ws(
    n: int, h: int, d: int, d_attn: int, d_pad_fc2: int, device: torch.device, use_split96: bool,
):
    key = (n, h, d, d_attn, d_pad_fc2, device, use_split96)
    ws = _VIT_FP8_WS.get(key)
    if ws is None:
        if len(_VIT_FP8_WS) >= 8:
            _VIT_FP8_WS.clear()
        n_pad = max(128, ((n + 127) // 128) * 128)
        unit = torch.ones(1, dtype=torch.float32, device=device)
        unit_row = torch.ones((n,), dtype=torch.float32, device=device)
        attn_bf16 = torch.empty((n, d_attn), dtype=torch.bfloat16, device=device)
        h_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=device)
        attn_fp8 = h_fp8 if d_attn == d else torch.empty((n, d_attn), dtype=torch.float8_e4m3fn, device=device)
        h_sc = torch.empty((n,), dtype=torch.float32, device=device)
        fc1_fp8 = torch.empty((n, d_pad_fc2), dtype=torch.float8_e4m3fn, device=device)
        fc1_sc = torch.empty((n,), dtype=torch.float32, device=device)
        if use_split96:
            from triton.tools.tensor_descriptor import TensorDescriptor
            bm, bn = 64, 128
            q_f8 = torch.zeros((h, n_pad, _D_QK_PAD), dtype=torch.float8_e4m3fn, device=device)
            k_f8 = torch.zeros((h, n_pad, _D_QK_PAD), dtype=torch.float8_e4m3fn, device=device)
            vt_f8 = torch.zeros((h, _D_V_PAD, n_pad), dtype=torch.float8_e4m3fn, device=device)
            q_sc = torch.ones((h, n_pad), dtype=torch.float32, device=device)
            q0d = TensorDescriptor.from_tensor(q_f8.view(h * n_pad, _D_QK_PAD), block_shape=[bm, 64])
            q1d = TensorDescriptor.from_tensor(q_f8.view(h * n_pad, _D_QK_PAD), block_shape=[bm, 32])
            k0d = TensorDescriptor.from_tensor(k_f8.view(h * n_pad, _D_QK_PAD), block_shape=[bn, 64])
            k1d = TensorDescriptor.from_tensor(k_f8.view(h * n_pad, _D_QK_PAD), block_shape=[bn, 32])
            vt0d = TensorDescriptor.from_tensor(vt_f8.view(h * _D_V_PAD, n_pad), block_shape=[64, bn])
            vt1d = TensorDescriptor.from_tensor(vt_f8.view(h * _D_V_PAD, n_pad), block_shape=[16, bn])
        else:
            q_f8 = k_f8 = vt_f8 = q_sc = q0d = q1d = k0d = k1d = vt0d = vt1d = None
        ws = (
            n_pad, unit, unit_row, q_f8, k_f8, vt_f8, q_sc, attn_bf16,
            h_fp8, attn_fp8, h_sc, fc1_fp8, fc1_sc,
            q0d, q1d, k0d, k1d, vt0d, vt1d,
        )
        _VIT_FP8_WS[key] = ws
    return ws


def vit_blocks_forward_fp8(
    xi: torch.Tensor,
    vit_w,
    cos: torch.Tensor,
    sin: torch.Tensor,
    tp_ctx=None,
) -> torch.Tensor:
    """Run all ViT transformer blocks on `xi` [N, D] in place using fused FP8 epilogues."""
    N, D = xi.shape
    H_full = vit_w.heads
    HD = D // H_full
    assert HD == 72, f"vit_blocks_forward_fp8 specialized for head_dim=72, got {HD}"
    blocks = vit_w.blocks
    if not blocks:
        return xi
    tp_sharded = bool(getattr(vit_w, "tp_sharded", False) and tp_ctx is not None)
    H = int(getattr(vit_w, "local_heads", H_full)) if tp_sharded else H_full
    D_attn = H * HD
    profile = get_arch_profile(xi.device)
    use_split96 = profile.vit_attn_mode == "sm90_split96_wgmma"
    use_fast_accum = profile.use_fast_accum

    d_in_fc1 = int(blocks[0].fc1_b.shape[0])
    d_pad_fc2 = int(blocks[0].fc2_fp8.shape[1])
    block_d = max(128, triton.next_power_of_2(D))
    block_d_attn = max(128, triton.next_power_of_2(D_attn))
    assert block_d <= 2048, f"hidden dim {D} exceeds single-CTA LN block"

    (
        n_pad, unit, unit_row, q_f8, k_f8, vt_f8, q_sc, attn_bf16,
        h_fp8, attn_fp8, h_sc, fc1_fp8, fc1_sc,
        q0d, q1d, k0d, k1d, vt0d, vt1d,
    ) = _get_vit_ws(N, H, D, D_attn, d_pad_fc2, xi.device, use_split96)

    xi = xi.contiguous()
    use_1pass_4304 = (d_in_fc1 == 4304 and d_pad_fc2 == 4352)
    attn_scale = (HD ** -0.5) * _LOG2E / _K_GAIN
    inv_v_gain = 1.0 / _V_GAIN
    qkv_grid = (triton.cdiv(n_pad, 32), H)
    attn_grid = (triton.cdiv(N, 64), H)

    if not use_split96:
        from sash.kernels.attention_backend import flash_attn_func
        from sash.kernels.kernels import fused_vit_qkv_bias_rope

    # Initial LayerNorm + RowFP8 for block 0 (no residual add).
    b0 = blocks[0]
    _vit_add_scaled_bias_ln_rowfp8[(N,)](
        xi, xi, h_sc, unit, b0.proj_b, b0.n1w, b0.n1b, h_fp8, h_sc,
        N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=False,
        num_warps=4,
    )

    n_blocks = len(blocks)
    for bi, vb in enumerate(blocks):
        qkv_raw = torch._scaled_mm(
            h_fp8, vb.qkv_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        if use_split96:
            _vit_qkv_rope_fp8_split96[qkv_grid](
                qkv_raw, h_sc, vb.qkv_s, vb.qkv_b, cos, sin,
                q_f8, k_f8, vt_f8, q_sc,
                N, n_pad, qkv_raw.stride(0), cos.stride(0),
                H=H, HD=HD, HALF=HD // 2, D_QK=_D_QK_PAD, D_V=_D_V_PAD,
                ROW_BLK=32, K_GAIN=_K_GAIN, V_GAIN=_V_GAIN,
                num_warps=4, num_stages=2,
            )
            _vit_fp8_attn_split96[attn_grid](
                q0d, q1d, k0d, k1d, vt0d, vt1d, q_sc, attn_bf16,
                N, n_pad, attn_scale, inv_v_gain,
                H=H, HD=HD, D_V=_D_V_PAD, BLOCK_M=64, BLOCK_N=128, NUM_STAGES=3,
                num_warps=4, num_stages=3,
            )
        else:
            qkv_scaled = (qkv_raw.float() * (h_sc[:, None] * vb.qkv_s)).to(torch.bfloat16)
            q, k, v = fused_vit_qkv_bias_rope(qkv_scaled, vb.qkv_b, cos, sin, H)
            attn_out = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=False)[0]
            attn_bf16.copy_(attn_out.reshape(N, D_attn))
        _vit_row_fp8_quant[(N,)](
            attn_bf16, attn_fp8, h_sc, N, D=D_attn, BLOCK=block_d_attn, num_warps=4,
        )
        proj_raw = torch._scaled_mm(
            attn_fp8, vb.proj_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        if tp_sharded:
            _vit_scale_raw_bf16_inplace[(N,)](proj_raw, h_sc, vb.proj_s, N, D=D, BLOCK=block_d, num_warps=4)
            tp_ctx.allreduce_bf16_(proj_raw)
            proj_row_sc, proj_w_sc = unit_row, unit
        else:
            proj_row_sc, proj_w_sc = h_sc, vb.proj_s
        _vit_add_scaled_bias_ln_rowfp8[(N,)](
            xi, proj_raw, proj_row_sc, proj_w_sc, vb.proj_b, vb.n2w, vb.n2b, h_fp8, h_sc,
            N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=True,
            num_warps=4,
        )
        fc1_raw = torch._scaled_mm(
            h_fp8, vb.fc1_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        if use_1pass_4304:
            _vit_scaled_bias_gelu_rowfp8_1pass_4304[(N,)](
                fc1_raw, h_sc, vb.fc1_s, vb.fc1_b, fc1_fp8, fc1_sc,
                N, fc1_raw.stride(0), D_IN=4304, D_PAD=4352, num_warps=8,
            )
        else:
            _vit_scaled_bias_gelu_rowfp8_tiled[(N,)](
                fc1_raw, h_sc, vb.fc1_s, vb.fc1_b, fc1_fp8, fc1_sc,
                N, fc1_raw.stride(0), D_IN=d_in_fc1, D_PAD=d_pad_fc2, TILE=1024, num_warps=4,
            )
        fc2_raw = torch._scaled_mm(
            fc1_fp8, vb.fc2_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        if tp_sharded:
            _vit_scale_raw_bf16_inplace[(N,)](fc2_raw, fc1_sc, vb.fc2_s, N, D=D, BLOCK=block_d, num_warps=4)
            tp_ctx.allreduce_bf16_(fc2_raw)
            fc2_row_sc, fc2_w_sc = unit_row, unit
        else:
            fc2_row_sc, fc2_w_sc = fc1_sc, vb.fc2_s
        if bi + 1 < n_blocks:
            nb = blocks[bi + 1]
            _vit_add_scaled_bias_ln_rowfp8[(N,)](
                xi, fc2_raw, fc2_row_sc, fc2_w_sc, vb.fc2_b, nb.n1w, nb.n1b, h_fp8, h_sc,
                N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=True,
                num_warps=4,
            )
        else:
            _vit_add_scaled_bias_inplace[(N,)](
                xi, fc2_raw, fc2_row_sc, fc2_w_sc, vb.fc2_b, N, D=D, BLOCK=block_d,
                num_warps=4,
            )
    return xi
