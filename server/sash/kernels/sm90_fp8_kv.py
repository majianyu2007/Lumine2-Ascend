"""Hopper (SM90) Native FP8 WGMMA Attention, Transposed V_T KV Cache & Fast Slide.

Engineered for NVIDIA Hopper SM90 GPUs (132 SMs: e.g., H100 SXM5 with
50 MB L2 / 3.35 TB/s HBM3 and H100 NVL with 60 MB L2 / 3.9 TB/s HBM3) and
Qwen3.5-9B full-attention geometry (QH=16, KVH=4, GQA=4, HEAD_DIM=256).

Key design points:
  * Head-major K_HM [1, KVH, max_len, 256] + sequence-contiguous transposed
    V_T [1, KVH, 256, max_len] in float8_e4m3fn (half the memory of BF16 KV,
    and eliminates the 537 MB BF16 prefill scratch buffer completely).
  * Native Hopper TMA + FP8 WGMMA prefill (`sm90_prefill_attn_fp8_wgmma`):
    both Q @ K^T (K contiguous along D=256) and P @ V_T^T (V_T contiguous
    along seq) satisfy Hopper's strict TN layout for
    `wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3` with 0 spills
    (~660 TFLOPS @ 50K, ~606 TFLOPS @ 123K; beats BF16 FA3 directly).
    Automatically engages split-KV when `T_Q` is small at long context so all
    132 SMs stay occupied on short text turns too.
  * Wave-aligned K_HM + V_T split-KV decode (`sm90_decode_attn_fp8_vt`):
    BLOCK_N=128, NSPLIT=33 (4*33 = 132 CTAs = 1 exact wave on 132-SM H100),
    128B coalesced V_T rows + 256B coalesced K_HM rows (~2.88 TB/s effective
    KV bandwidth @ 123K, ~74% of H100 NVL 3.9 TB/s theoretical HBM3 peak;
    100% CUDA-graph safe).
  * Fast K_HM + V_T turn-span eviction & M-RoPE spin-back (`sm90_contig_slide_all_fp8_vt`):
    1-pass 8,192-CTA coalesced V_T slide (~2.2 TB/s) + 32 MB L2-resident
    chunked K_HM rotate+copy (~1.9 TB/s combined, 2.2x faster than token-major).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_LOG2E = 1.4426950408889634


# ---------------------------------------------------------------------------
# 1. Fused K/V FP8 cast + K_HM / V_T cache append (decode graph-safe & prefill)
# ---------------------------------------------------------------------------
@triton.jit
def _kv_append_fp8_vt_decode_kernel(
    KC_HM, VT_HM, K_NEW, V_NEW, POS,
    sk_h, sk_t, sv_h, sv_d,
    snk_t, snk_h, snv_t, snv_h,
    T: tl.constexpr, D: tl.constexpr,
):
    h = tl.program_id(0)
    pos = tl.load(POS).to(tl.int64)
    d = tl.arange(0, D)
    kc_base = KC_HM + h.to(tl.int64) * sk_h
    vt_base = VT_HM + h.to(tl.int64) * sv_h + d.to(tl.int64) * sv_d
    for tok in tl.static_range(0, T):
        k_val = tl.load(K_NEW + tok * snk_t + h * snk_h + d).to(tl.float8e4nv)
        v_val = tl.load(V_NEW + tok * snv_t + h * snv_h + d).to(tl.float8e4nv)
        dst = pos + tok
        tl.store(kc_base + dst * sk_t + d, k_val)
        tl.store(vt_base + dst, v_val)


@triton.jit
def _kv_append_fp8_vt_prefill_kernel(
    KC_HM, VT_HM, K_NEW, V_NEW,
    sk_h, sk_t, sv_h, sv_d,
    snk_t, snk_h, snv_t, snv_h,
    KV_START, T_LEN,
    D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    ok_t = offs_t < T_LEN
    dst_t = (KV_START + offs_t).to(tl.int64)

    # K_HM [1, KVH, max_len, D]: coalesced 256B row stores
    d = tl.arange(0, D)
    k_val = tl.load(
        K_NEW + offs_t[:, None].to(tl.int64) * snk_t + h * snk_h + d[None, :],
        mask=ok_t[:, None],
        other=0.0,
    ).to(tl.float8e4nv)
    tl.store(
        KC_HM + h.to(tl.int64) * sk_h + dst_t[:, None] * sk_t + d[None, :],
        k_val,
        mask=ok_t[:, None],
    )

    # V_T [1, KVH, D, max_len]: register-transposed 32B coalesced stores along seq
    vt_h = VT_HM + h.to(tl.int64) * sv_h
    v_in_h = V_NEW + offs_t[:, None].to(tl.int64) * snv_t + h * snv_h
    for d0 in tl.static_range(0, D, 64):
        dd = d0 + tl.arange(0, 64)
        v_tile = tl.load(v_in_h + dd[None, :], mask=ok_t[:, None], other=0.0).to(tl.float8e4nv)
        tl.store(
            vt_h + dd[:, None].to(tl.int64) * sv_d + dst_t[None, :],
            tl.trans(v_tile),
            mask=ok_t[None, :],
        )


def sm90_kv_append_fp8_vt(
    kc_hm: torch.Tensor,
    vt_hm: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    pos,
) -> None:
    """Append BF16 k_new/v_new [1, T, KVH, D] as FP8 into K_HM [1, KVH, max_len, D] & V_T [1, KVH, D, max_len].

    `pos` may be either a `[1]` int32 device tensor (decode / CUDA-graph safe)
    or a Python `int` (eager prefill).
    """
    _, T, KVH, D = k_new.shape
    if isinstance(pos, torch.Tensor):
        _kv_append_fp8_vt_decode_kernel[(KVH,)](
            kc_hm, vt_hm, k_new, v_new, pos,
            kc_hm.stride(1), kc_hm.stride(2), vt_hm.stride(1), vt_hm.stride(2),
            k_new.stride(1), k_new.stride(2), v_new.stride(1), v_new.stride(2),
            T=T, D=D, num_warps=4, num_stages=1,
        )
    else:
        block_t = 32
        _kv_append_fp8_vt_prefill_kernel[(triton.cdiv(T, block_t), KVH)](
            kc_hm, vt_hm, k_new, v_new,
            kc_hm.stride(1), kc_hm.stride(2), vt_hm.stride(1), vt_hm.stride(2),
            k_new.stride(1), k_new.stride(2), v_new.stride(1), v_new.stride(2),
            int(pos), T, D=D, BLOCK_T=block_t, num_warps=4, num_stages=2,
        )


# ---------------------------------------------------------------------------
# 2. Native Hopper TMA + FP8 WGMMA Prefill Attention (Q@K^T & P@V_T^T)
# ---------------------------------------------------------------------------
@triton.jit
def _quant_q_gqa_pack_kernel(
    Q_BF16, Q_FP8, Q_SC,
    sq_t, sq_h,
    T_Q, T_PAD,
    G: tl.constexpr, D: tl.constexpr,
):
    """Pack Q [1, T_Q, QH, D] -> Q_FP8 [KVH, T_PAD, D] (row = t*G + g) with per-row E4M3 scale."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    dst_off = (h * T_PAD + row).to(tl.int64) * D + d
    m_q = T_Q * G
    if row >= m_q:
        tl.store(Q_FP8 + dst_off, tl.zeros([D], dtype=tl.float8e4nv))
        tl.store(Q_SC + h * T_PAD + row, 1.0)
        return
    t = row // G
    qh = h * G + (row % G)
    x = tl.load(Q_BF16 + t.to(tl.int64) * sq_t + qh * sq_h + d).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-6)
    inv_s = 448.0 / amax
    q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_FP8 + dst_off, q)
    tl.store(Q_SC + h * T_PAD + row, amax / 448.0)


@triton.jit
def _wgmma_prefill_gqa_kernel(
    Q_DESC, K_DESC, VT_DESC, Q_SC,
    OUT, OPART, OLSE,
    so_t, so_qh,
    sp_h, sp_s, sp_m, sl_h, sl_s,
    T_Q, T_PAD, KV_START, MAX_LEN, SCALE_LOG2E,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr, NSPLIT: tl.constexpr,
):
    """Native Hopper TMA + FP8 WGMMA prefill kernel (d=256 split 128+128).

    Emits `wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3` for both
    Q @ K^T and P @ V_T^T with 0 local-memory spills.
    When NSPLIT == 1 (all image prefills), writes directly to OUT with zero
    partial buffer or combine overhead. When NSPLIT > 1 (short text turns at
    long KV), splits keys across SMs and writes OPART/OLSE for reduction.
    """
    q_blk = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    m_offs = q_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    q_tok = m_offs // G
    q_g = m_offs % G
    q_ok = q_tok < T_Q
    total_kv = KV_START + T_Q
    q_pos = KV_START + q_tok

    max_q_pos = tl.minimum(KV_START + ((q_blk + 1) * BLOCK_M - 1) // G, total_kv - 1)
    min_q_pos = KV_START + (q_blk * BLOCK_M) // G
    total_k_blks = tl.cdiv(max_q_pos + 1, BLOCK_N)

    if NSPLIT == 1:
        b0 = 0
        b1 = total_k_blks
    else:
        per = tl.cdiv(total_k_blks, NSPLIT)
        b0 = sp * per
        b1 = tl.minimum(b0 + per, total_k_blks)
        if b0 >= b1:
            tl.store(
                OLSE + h * sl_h + sp * sl_s + m_offs,
                tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
                mask=q_ok,
            )
            return

    q_row_base = h * T_PAD + q_blk * BLOCK_M
    k_row_base = h * MAX_LEN
    vt_row_base = h * 256

    q0 = Q_DESC.load([q_row_base, 0])
    q1 = Q_DESC.load([q_row_base, 128])
    eff_scale = SCALE_LOG2E * tl.load(Q_SC + h * T_PAD + m_offs, mask=q_ok, other=1.0)

    acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    noncausal_end = tl.minimum(b1, (min_q_pos + 1) // BLOCK_N)

    # Loop 1: strictly non-causal interior blocks (zero masking overhead).
    for b in tl.range(b0, noncausal_end, num_stages=NUM_STAGES):
        n0 = b * BLOCK_N
        k0 = K_DESC.load([k_row_base + n0, 0])
        k1 = K_DESC.load([k_row_base + n0, 128])
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        row_max = tl.max(s, 1) * eff_scale
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s * eff_scale[:, None] - m_new[:, None])
        pf = (p * 448.0).to(tl.float8e4nv)
        vt0 = VT_DESC.load([vt_row_base, n0])
        vt1 = VT_DESC.load([vt_row_base + 128, n0])
        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(pf, tl.trans(vt0), acc0)
        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(pf, tl.trans(vt1), acc1)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # Loop 2: causal / boundary tail blocks.
    causal_start = tl.maximum(b0, noncausal_end)
    off_n = tl.arange(0, BLOCK_N)
    for b in tl.range(causal_start, b1, num_stages=NUM_STAGES):
        n0 = b * BLOCK_N
        key = n0 + off_n
        valid = q_ok[:, None] & (key[None, :] <= q_pos[:, None]) & (key[None, :] < total_kv)
        k0 = K_DESC.load([k_row_base + n0, 0])
        k1 = K_DESC.load([k_row_base + n0, 128])
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        s = tl.where(valid, s * eff_scale[:, None], float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.math.exp2(m_i - m_new))
        p = tl.where(valid, tl.math.exp2(s - m_new[:, None]), 0.0)
        pf = (p * 448.0).to(tl.float8e4nv)
        vt0 = VT_DESC.load([vt_row_base, n0])
        vt1 = VT_DESC.load([vt_row_base + 128, n0])
        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(pf, tl.trans(vt0), acc0)
        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(pf, tl.trans(vt1), acc1)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = (1.0 / 448.0) / tl.where(empty, 1.0, l_i)
    o0 = tl.where(empty[:, None], 0.0, acc0 * inv_l[:, None])
    o1 = tl.where(empty[:, None], 0.0, acc1 * inv_l[:, None])
    d0 = tl.arange(0, 128)
    d1 = 128 + d0

    if NSPLIT == 1:
        qh = h * G + q_g
        out_base = OUT + q_tok[:, None].to(tl.int64) * so_t + qh[:, None].to(tl.int64) * so_qh
        tl.store(out_base + d0[None, :], o0.to(OUT.dtype.element_ty), mask=q_ok[:, None])
        tl.store(out_base + d1[None, :], o1.to(OUT.dtype.element_ty), mask=q_ok[:, None])
    else:
        lse = tl.where(empty, float("-inf"), m_i + tl.math.log2(tl.where(empty, 1.0, l_i)))
        op_base = OPART + h * sp_h + sp * sp_s + m_offs[:, None].to(tl.int64) * sp_m
        tl.store(op_base + d0[None, :], o0.to(OPART.dtype.element_ty), mask=q_ok[:, None])
        tl.store(op_base + d1[None, :], o1.to(OPART.dtype.element_ty), mask=q_ok[:, None])
        tl.store(OLSE + h * sl_h + sp * sl_s + m_offs, lse, mask=q_ok)


@triton.jit
def _wgmma_prefill_combine_kernel(
    OPART, OLSE, OUT,
    sp_h, sp_s, sp_m, sl_h, sl_s, so_t, so_qh,
    G: tl.constexpr,
    NSPLIT: tl.constexpr, NSPLIT_P2: tl.constexpr,
    D_TILE: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1)
    d_blk = tl.program_id(2)

    s_idx = tl.arange(0, NSPLIT_P2)
    s_ok = s_idx < NSPLIT
    lv = tl.load(OLSE + h * sl_h + s_idx * sl_s + m, mask=s_ok, other=float("-inf"))
    mx = tl.max(lv, 0)
    active = s_ok & (lv != float("-inf"))
    wi = tl.where(active, tl.math.exp2(lv - mx), 0.0)
    den = tl.sum(wi, 0)

    d = d_blk * D_TILE + tl.arange(0, D_TILE)
    op = tl.load(
        OPART + h * sp_h + s_idx[:, None].to(tl.int64) * sp_s + m * sp_m + d[None, :],
        mask=active[:, None],
        other=0.0,
    ).to(tl.float32)
    o = tl.sum(wi[:, None] * op, axis=0) / tl.maximum(den, 1e-30)

    t = m // G
    qh = h * G + (m % G)
    tl.store(OUT + t.to(tl.int64) * so_t + qh * so_qh + d, o.to(OUT.dtype.element_ty))


_SM90_KV_DESC_CACHE: dict = {}
_SM90_PREFILL_Q_WS: dict = {}
_SM90_PREFILL_SPLIT_WS: dict = {}


def _get_kv_descs(kc_hm: torch.Tensor, vt_hm: torch.Tensor):
    key = (kc_hm.data_ptr(), vt_hm.data_ptr(), kc_hm.shape, vt_hm.shape)
    entry = _SM90_KV_DESC_CACHE.get(key)
    if entry is None:
        if len(_SM90_KV_DESC_CACHE) >= 128:
            _SM90_KV_DESC_CACHE.clear()
        _, KVH, max_len, D = kc_hm.shape
        k_desc = TensorDescriptor.from_tensor(kc_hm.view(KVH * max_len, D), block_shape=[128, 128])
        vt_desc = TensorDescriptor.from_tensor(vt_hm.view(KVH * D, max_len), block_shape=[128, 128])
        entry = (k_desc, vt_desc)
        _SM90_KV_DESC_CACHE[key] = entry
    return entry


def _get_prefill_q_ws(kvh: int, t_pad: int, d: int, device):
    key = (kvh, t_pad, d, device)
    entry = _SM90_PREFILL_Q_WS.get(key)
    if entry is None:
        if len(_SM90_PREFILL_Q_WS) >= 32:
            _SM90_PREFILL_Q_WS.clear()
        q_fp8 = torch.empty((kvh, t_pad, d), dtype=torch.float8_e4m3fn, device=device)
        q_sc = torch.empty((kvh, t_pad), dtype=torch.float32, device=device)
        q_desc = TensorDescriptor.from_tensor(q_fp8.view(kvh * t_pad, d), block_shape=[128, 128])
        entry = (q_fp8, q_sc, q_desc)
        _SM90_PREFILL_Q_WS[key] = entry
    return entry


def _get_prefill_split_ws(kvh: int, nsplit: int, t_pad: int, d: int, device):
    key = (kvh, nsplit, t_pad, d, device)
    entry = _SM90_PREFILL_SPLIT_WS.get(key)
    if entry is None:
        if len(_SM90_PREFILL_SPLIT_WS) >= 16:
            _SM90_PREFILL_SPLIT_WS.clear()
        part = torch.empty((kvh, nsplit, t_pad, d), dtype=torch.float16, device=device)
        lse = torch.empty((kvh, nsplit, t_pad), dtype=torch.float32, device=device)
        entry = (part, lse)
        _SM90_PREFILL_SPLIT_WS[key] = entry
    return entry


def sm90_prefill_attn_fp8_wgmma(
    q: torch.Tensor,
    kc_hm: torch.Tensor,
    vt_hm: torch.Tensor,
    kv_start: int,
    scale: float,
    nsplit: int | None = None,
) -> torch.Tensor:
    """Native Hopper TMA + FP8 WGMMA prefill attention on K_HM + V_T cache.

    q:     [1, T_Q, QH, 256] bf16
    kc_hm: [1, KVH, max_len, 256] float8_e4m3fn (new K already appended at kv_start)
    vt_hm: [1, KVH, 256, max_len] float8_e4m3fn (new V already appended at kv_start)
    """
    _, T_Q, QH, D = q.shape
    _, KVH, max_len, D_k = kc_hm.shape
    assert D == 256 and D_k == 256, f"Expected head_dim=256, got {D}/{D_k}"
    assert max_len % 128 == 0, f"K_HM/V_T max_len must be multiple of 128, got {max_len}"
    G = QH // KVH
    M_Q = T_Q * G
    BLOCK_M = 128
    BLOCK_N = 128
    n_q_blks = triton.cdiv(M_Q, BLOCK_M)
    T_PAD = n_q_blks * BLOCK_M
    total_kv = int(kv_start) + T_Q

    if nsplit is None:
        n_ctas = KVH * n_q_blks
        if n_ctas < 64 and total_kv >= 2048:
            target = max(1, 132 // n_ctas)
            if target >= 16 and total_kv >= 4096:
                nsplit = 16
            elif target >= 8:
                nsplit = 8
            elif target >= 4:
                nsplit = 4
            elif target >= 2:
                nsplit = 2
            else:
                nsplit = 1
        else:
            nsplit = 1

    q_fp8, q_sc, q_desc = _get_prefill_q_ws(KVH, T_PAD, D, q.device)
    k_desc, vt_desc = _get_kv_descs(kc_hm, vt_hm)

    _quant_q_gqa_pack_kernel[(T_PAD, KVH)](
        q, q_fp8, q_sc,
        q.stride(1), q.stride(2),
        T_Q, T_PAD, G=G, D=D,
        num_warps=4, num_stages=1,
    )

    out = torch.empty_like(q)
    if nsplit == 1:
        dummy_p = out
        dummy_l = q_sc
        _wgmma_prefill_gqa_kernel[(n_q_blks, KVH, 1)](
            q_desc, k_desc, vt_desc, q_sc,
            out, dummy_p, dummy_l,
            out.stride(1), out.stride(2),
            0, 0, 0, 0, 0,
            T_Q, T_PAD, int(kv_start), max_len, scale * _LOG2E,
            G=G, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, NUM_STAGES=3, NSPLIT=1,
            num_warps=8, num_stages=3,
        )
    else:
        part, lse = _get_prefill_split_ws(KVH, nsplit, T_PAD, D, q.device)
        _wgmma_prefill_gqa_kernel[(n_q_blks, KVH, nsplit)](
            q_desc, k_desc, vt_desc, q_sc,
            out, part, lse,
            out.stride(1), out.stride(2),
            part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
            T_Q, T_PAD, int(kv_start), max_len, scale * _LOG2E,
            G=G, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, NUM_STAGES=3, NSPLIT=nsplit,
            num_warps=8, num_stages=3,
        )
        d_tile = 64
        _wgmma_prefill_combine_kernel[(KVH, M_Q, D // d_tile)](
            part, lse, out,
            part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
            out.stride(1), out.stride(2),
            G=G, NSPLIT=nsplit, NSPLIT_P2=triton.next_power_of_2(nsplit),
            D_TILE=d_tile,
            num_warps=4, num_stages=1,
        )
    return out


# ---------------------------------------------------------------------------
# 3. Wave-Aligned K_HM + V_T Split-KV Decode
# ---------------------------------------------------------------------------
@triton.jit
def _sm90_decode_fp8_vt_split_kernel(
    Q, KC_HM, VT_HM, KVSEQ, OPART, OLSE,
    sq_t, sq_qh, sk_h, sk_t, sv_h, sv_d,
    sp_h, sp_s, sp_m, sl_h, sl_s,
    SCALE_LOG2E,
    T: tl.constexpr, G: tl.constexpr, M: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    kv = tl.load(KVSEQ).to(tl.int32)
    total = kv + T

    nblk = tl.cdiv(total, BLOCK_N)
    per = tl.cdiv(nblk, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, nblk)

    m_idx = tl.arange(0, BLOCK_M)
    m_ok = m_idx < M
    if b0 >= b1:
        tl.store(
            OLSE + h * sl_h + sp * sl_s + m_idx,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=m_ok,
        )
        return

    tpos = m_idx // G
    q_head = h * G + (m_idx % G)
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    q_base = Q + tpos[:, None] * sq_t + q_head[:, None] * sq_qh
    q0 = (tl.load(q_base + d0[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32) * SCALE_LOG2E).to(tl.float16)
    q1 = (tl.load(q_base + d1[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32) * SCALE_LOG2E).to(tl.float16)

    acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    offn = tl.arange(0, BLOCK_N)
    kc_h = KC_HM + h.to(tl.int64) * sk_h
    vt_h0 = VT_HM + h.to(tl.int64) * sv_h + d0[:, None].to(tl.int64) * sv_d
    vt_h1 = VT_HM + h.to(tl.int64) * sv_h + d1[:, None].to(tl.int64) * sv_d

    noncausal_end = tl.minimum(b1, (kv + 1) // BLOCK_N)

    # Fast inner loop over strictly non-causal interior blocks (coalesced 256B K_HM & 128B V_T).
    for b in tl.range(b0, noncausal_end):
        key = b * BLOCK_N + offn
        k_base = kc_h + key[:, None].to(tl.int64) * sk_t
        k0 = tl.load(k_base + d0[None, :], eviction_policy="evict_first").to(tl.float16)
        k1 = tl.load(k_base + d1[None, :], eviction_policy="evict_first").to(tl.float16)
        s = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        pf = p.to(tl.float16)
        vt0 = tl.load(vt_h0 + key[None, :].to(tl.int64), eviction_policy="evict_first").to(tl.float16)
        vt1 = tl.load(vt_h1 + key[None, :].to(tl.int64), eviction_policy="evict_first").to(tl.float16)
        acc0 = acc0 * alpha[:, None] + tl.dot(pf, tl.trans(vt0))
        acc1 = acc1 * alpha[:, None] + tl.dot(pf, tl.trans(vt1))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # Tail 1-2 blocks with causal & bounds mask.
    causal_start = tl.maximum(b0, noncausal_end)
    for b in tl.range(causal_start, b1):
        key = b * BLOCK_N + offn
        in_b = key < total
        valid = key[None, :] <= (kv + tpos)[:, None]
        k_base = kc_h + key[:, None].to(tl.int64) * sk_t
        k0 = tl.load(k_base + d0[None, :], mask=in_b[:, None], other=0.0, eviction_policy="evict_first").to(tl.float16)
        k1 = tl.load(k_base + d1[None, :], mask=in_b[:, None], other=0.0, eviction_policy="evict_first").to(tl.float16)
        s = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.math.exp2(m_i - m_new))
        p = tl.where(valid, tl.math.exp2(s - m_new[:, None]), 0.0)
        pf = p.to(tl.float16)
        vt0 = tl.load(vt_h0 + key[None, :].to(tl.int64), mask=in_b[None, :], other=0.0, eviction_policy="evict_first").to(tl.float16)
        vt1 = tl.load(vt_h1 + key[None, :].to(tl.int64), mask=in_b[None, :], other=0.0, eviction_policy="evict_first").to(tl.float16)
        acc0 = acc0 * alpha[:, None] + tl.dot(pf, tl.trans(vt0))
        acc1 = acc1 * alpha[:, None] + tl.dot(pf, tl.trans(vt1))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    o0 = tl.where(empty[:, None], 0.0, acc0 * inv_l[:, None])
    o1 = tl.where(empty[:, None], 0.0, acc1 * inv_l[:, None])
    lse = tl.where(empty, float("-inf"), m_i + tl.math.log2(tl.where(empty, 1.0, l_i)))

    op_base = OPART + h * sp_h + sp * sp_s + m_idx[:, None] * sp_m
    tl.store(op_base + d0[None, :], o0.to(OPART.dtype.element_ty), mask=m_ok[:, None])
    tl.store(op_base + d1[None, :], o1.to(OPART.dtype.element_ty), mask=m_ok[:, None])
    tl.store(OLSE + h * sl_h + sp * sl_s + m_idx, lse, mask=m_ok)


@triton.jit
def _sm90_decode_fp8_combine_kernel(
    OPART, OLSE, OUT,
    sp_h, sp_s, sp_m, sl_h, sl_s, so_t, so_qh,
    G: tl.constexpr,
    NSPLIT: tl.constexpr, NSPLIT_P2: tl.constexpr,
    D_TILE: tl.constexpr, S_CHUNK: tl.constexpr,
):
    """Zero-spill chunked 2D combine from L2-resident partial buffers."""
    h = tl.program_id(0)
    j = tl.program_id(1)
    d_blk = tl.program_id(2)

    s_all = tl.arange(0, NSPLIT_P2)
    s_all_ok = s_all < NSPLIT
    lse_all = tl.load(OLSE + h * sl_h + s_all * sl_s + j, mask=s_all_ok, other=float("-inf"))
    mx = tl.max(lse_all, 0)
    w_all = tl.where(lse_all == float("-inf"), 0.0, tl.math.exp2(lse_all - mx))
    den = tl.sum(w_all, 0)

    d = d_blk * D_TILE + tl.arange(0, D_TILE)
    acc = tl.zeros([D_TILE], dtype=tl.float32)
    op_hj = OPART + h * sp_h + j * sp_m
    olse_hj = OLSE + h * sl_h + j
    cs = tl.arange(0, S_CHUNK)
    for s0 in tl.static_range(0, NSPLIT, S_CHUNK):
        s_idx = s0 + cs
        s_ok = s_idx < NSPLIT
        lv = tl.load(olse_hj + s_idx * sl_s, mask=s_ok, other=float("-inf"))
        active = s_ok & (lv != float("-inf"))
        wi = tl.where(active, tl.math.exp2(lv - mx), 0.0)
        op = tl.load(op_hj + s_idx[:, None] * sp_s + d[None, :], mask=active[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wi[:, None] * op, axis=0)

    o = acc / tl.maximum(den, 1e-30)
    t = j // G
    qh = h * G + (j % G)
    tl.store(OUT + t * so_t + qh * so_qh + d, o.to(OUT.dtype.element_ty))


_SM90_SPLIT_WS: dict = {}


def _get_split_ws(n_kv_heads: int, nsplit: int, block_m: int, d: int, opart_dtype, device):
    key = (n_kv_heads, nsplit, block_m, d, opart_dtype, device)
    ws = _SM90_SPLIT_WS.get(key)
    if ws is None:
        part = torch.zeros((n_kv_heads, nsplit, block_m, d), dtype=opart_dtype, device=device)
        lse = torch.full((n_kv_heads, nsplit, block_m), float("-inf"), dtype=torch.float32, device=device)
        ws = (part, lse)
        _SM90_SPLIT_WS[key] = ws
    return ws


def sm90_decode_attn_fp8_vt(
    q: torch.Tensor,
    kc_hm: torch.Tensor,
    vt_hm: torch.Tensor,
    kv_seq: torch.Tensor,
    scale: float,
    nsplit: int = 33,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    opart_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Wave-aligned SM90 K_HM + V_T FP8 split-KV decode attention (CUDA-graph safe)."""
    _, T, QH, D = q.shape
    KVH = kc_hm.shape[1]
    assert D == 256, f"sm90_decode_attn_fp8_vt specialized for head_dim=256, got {D}"
    G = QH // KVH
    M = T * G
    BLOCK_M = max(16, triton.next_power_of_2(M))
    part, lse = _get_split_ws(KVH, nsplit, BLOCK_M, D, opart_dtype, q.device)
    out = torch.empty_like(q)

    _sm90_decode_fp8_vt_split_kernel[(KVH, nsplit)](
        q, kc_hm, vt_hm, kv_seq, part, lse,
        q.stride(1), q.stride(2),
        kc_hm.stride(1), kc_hm.stride(2), vt_hm.stride(1), vt_hm.stride(2),
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        scale * _LOG2E,
        T=T, G=G, M=M, BLOCK_M=BLOCK_M, BLOCK_N=block_n, NSPLIT=nsplit,
        num_warps=num_warps, num_stages=num_stages,
    )
    d_tile = 64
    _sm90_decode_fp8_combine_kernel[(KVH, M, D // d_tile)](
        part, lse, out,
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        out.stride(1), out.stride(2),
        G=G, NSPLIT=nsplit, NSPLIT_P2=triton.next_power_of_2(nsplit),
        D_TILE=d_tile, S_CHUNK=16,
        num_warps=4, num_stages=1,
    )
    return out


def sm90_kv_append_and_decode_fp8_vt(
    q: torch.Tensor,
    kc_hm: torch.Tensor,
    vt_hm: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    kv_seq: torch.Tensor,
    scale: float,
    nsplit: int = 33,
) -> torch.Tensor:
    """Append k_new/v_new into K_HM + V_T as FP8 and run wave-aligned decode attention."""
    sm90_kv_append_fp8_vt(kc_hm, vt_hm, k_new, v_new, kv_seq)
    return sm90_decode_attn_fp8_vt(q, kc_hm, vt_hm, kv_seq, scale, nsplit=nsplit)


# ---------------------------------------------------------------------------
# 4. Fast K_HM + V_T Turn-Span Eviction & Reverse M-RoPE Spin-Back (~2 TB/s!)
# ---------------------------------------------------------------------------
@triton.jit
def _vt_slide_1pass_kernel(
    V_PTRS, n, offset, drop, MAX_LEN,
    D: tl.constexpr, CHUNK_B: tl.constexpr,
):
    """1-pass 8,192-CTA coalesced V_T [1, KVH, D, max_len] slide (0 scratch, ~2.2 TB/s)."""
    li = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.program_id(2)
    ptr = tl.load(V_PTRS + li).to(tl.pointer_type(tl.float8e4nv))
    row_base = ((h * D + d).to(tl.int64)) * MAX_LEN
    offs = tl.arange(0, CHUNK_B)
    for start in range(0, n, CHUNK_B):
        idx = start + offs
        m = idx < n
        v = tl.load(ptr + row_base + offset + drop + idx, mask=m)
        tl.store(ptr + row_base + offset + idx, v, mask=m)
        tl.debug_barrier()


@triton.jit
def _k_hm_slide_to_buf_kernel(
    KC_HM, BUF, C, S,
    n_chunk, src_start, MAX_LEN, BUF_T,
    D: tl.constexpr, RD: tl.constexpr,
    BLOCK_T: tl.constexpr, ROTATE_K: tl.constexpr,
):
    """Pass 1: read K_HM[src_start : src_start+n_chunk], rotate 0..63 in BF16 if ROTATE_K, store to L2 buf."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m_t = t_offs < n_chunk
    src_t = (src_start + t_offs).to(tl.int64)
    src_base = KC_HM + h.to(tl.int64) * MAX_LEN * D + src_t[:, None] * D
    dst_base = BUF + h.to(tl.int64) * BUF_T * D + t_offs[:, None].to(tl.int64) * D

    if ROTATE_K:
        # Single-load paired-register RoPE spin-back over [0..63] (half the rotary loads).
        d_half = tl.arange(0, 32)
        cos = tl.load(C + d_half).to(tl.float32)
        sin = tl.load(S + d_half).to(tl.float32)
        x0 = tl.load(src_base + d_half[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(src_base + (d_half + 32)[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
        neg_x1 = (x1.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
        y0 = ((x0 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
              - (neg_x1 * sin[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.float8e4nv)
        y1 = ((x1 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
              - (x0 * sin[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.float8e4nv)
        tl.store(dst_base + d_half[None, :], y0, mask=m_t[:, None])
        tl.store(dst_base + (d_half + 32)[None, :], y1, mask=m_t[:, None])
        for c0 in tl.static_range(64, D, 64):
            dc = c0 + tl.arange(0, 64)
            raw = tl.load(src_base + dc[None, :], mask=m_t[:, None])
            tl.store(dst_base + dc[None, :], raw, mask=m_t[:, None])
    else:
        d_all = tl.arange(0, D)
        raw = tl.load(src_base + d_all[None, :], mask=m_t[:, None])
        tl.store(dst_base + d_all[None, :], raw, mask=m_t[:, None])


@triton.jit
def _k_hm_buf_to_dst_kernel(
    BUF, KC_HM, n_chunk, dst_start, MAX_LEN, BUF_T,
    D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """Pass 2: copy L2-resident buf -> K_HM[dst_start : dst_start+n_chunk]."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m_t = t_offs < n_chunk
    d_all = tl.arange(0, D)
    src_base = BUF + h.to(tl.int64) * BUF_T * D + t_offs[:, None].to(tl.int64) * D
    dst_base = KC_HM + h.to(tl.int64) * MAX_LEN * D + (dst_start + t_offs)[:, None].to(tl.int64) * D
    raw = tl.load(src_base + d_all[None, :], mask=m_t[:, None])
    tl.store(dst_base + d_all[None, :], raw, mask=m_t[:, None])


@triton.jit
def _k_hm_rotate_inplace_kernel(
    K_PTRS, C, S, n, offset, MAX_LEN,
    D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """1-pass in-place M-RoPE spin-back on K_HM[:, :, offset:offset+n, :64] when drop == 0.

    Uses same-thread half-dim paired registers (d_half, d_half+32) so each thread reads
    and writes its own pair privately with zero cross-warp synchronization barrier.
    """
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    li = tl.program_id(2)
    ptr = tl.load(K_PTRS + li).to(tl.pointer_type(tl.float8e4nv))
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m_t = t_offs < n
    d_half = tl.arange(0, 32)
    cos = tl.load(C + d_half).to(tl.float32)
    sin = tl.load(S + d_half).to(tl.float32)
    base = ptr + h.to(tl.int64) * MAX_LEN * D + (offset + t_offs)[:, None].to(tl.int64) * D
    x0 = tl.load(base + d_half[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(base + (d_half + 32)[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
    neg_x1 = (x1.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    y0 = ((x0 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
          - (neg_x1 * sin[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.float8e4nv)
    y1 = ((x1 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
          - (x0 * sin[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.float8e4nv)
    tl.store(base + d_half[None, :], y0, mask=m_t[:, None])
    tl.store(base + (d_half + 32)[None, :], y1, mask=m_t[:, None])


def sm90_contig_slide_all_fp8_vt(ex, offset: int, seq: int, drop: int, rope_count: int) -> None:
    """Fast in-place K_HM + V_T FP8 KV shift & exact BF16-rounded M-RoPE spin-back."""
    if drop < 0 or offset + drop > seq or (drop == 0 and not rope_count):
        return
    n = seq - drop - offset
    if n <= 0:
        return
    layers = [ex.kv[i] for i in sorted(ex.kv)]
    first_k, first_v = layers[0]
    _, KVH, max_len, D = first_k.shape
    assert first_k.dtype == torch.float8_e4m3fn and first_v.dtype == torch.float8_e4m3fn
    assert first_v.shape == (1, KVH, D, max_len)
    assert offset >= 0 and seq <= max_len

    cos, sin = ex._spinback_factors(rope_count)
    assert cos.numel() == 64 and sin.numel() == 64

    if not hasattr(ex, "_vt_slide_ptrs"):
        ex._k_hm_slide_ptrs = torch.tensor(
            [pair[0].data_ptr() for pair in layers], device=first_k.device, dtype=torch.int64
        )
        ex._vt_slide_ptrs = torch.tensor(
            [pair[1].data_ptr() for pair in layers], device=first_v.device, dtype=torch.int64
        )

    if drop == 0:
        # Pure in-place M-RoPE rotation on K_HM[:, :, offset:seq, :64].
        block_t = 64
        _k_hm_rotate_inplace_kernel[(triton.cdiv(n, block_t), KVH, len(layers))](
            ex._k_hm_slide_ptrs, cos, sin, n, offset, max_len,
            D=D, BLOCK_T=block_t, num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
        return

    # 1. V_T 1-pass coalesced 8,192-CTA slide (~2.2 TB/s).
    chunk_b = min(512, 2 ** (drop.bit_length() - 1))
    _vt_slide_1pass_kernel[(len(layers), KVH, D)](
        ex._vt_slide_ptrs, n, offset, drop, max_len,
        D=D, CHUNK_B=chunk_b, num_warps=4, num_stages=1,
    )

    # 2. K_HM 32 MB L2-resident chunked rotate+copy (overlap-safe for any drop >= 1).
    chunk_t = 32768
    buf_t = min(n, chunk_t)
    k_buf = getattr(ex, "_k_slide_l2_buf", None)
    if k_buf is None or k_buf.shape[2] < buf_t or k_buf.device != first_k.device:
        alloc_t = min(max_len, chunk_t)
        k_buf = torch.empty((1, KVH, alloc_t, D), dtype=torch.float8_e4m3fn, device=first_k.device)
        ex._k_slide_l2_buf = k_buf
    buf_cap = k_buf.shape[2]
    block_t = 32
    rot = bool(rope_count)
    for kc_hm, _ in layers:
        for t0 in range(0, n, buf_cap):
            nc = min(buf_cap, n - t0)
            grid = (triton.cdiv(nc, block_t), KVH)
            _k_hm_slide_to_buf_kernel[grid](
                kc_hm, k_buf, cos, sin,
                nc, offset + drop + t0, max_len, buf_cap,
                D=D, RD=64, BLOCK_T=block_t, ROTATE_K=rot,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
            _k_hm_buf_to_dst_kernel[grid](
                k_buf, kc_hm, nc, offset + t0, max_len, buf_cap,
                D=D, BLOCK_T=block_t, num_warps=4, num_stages=1,
            )
