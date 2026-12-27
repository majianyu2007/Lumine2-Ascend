"""Portable attention backend matching FlashAttention's entrypoints.

Provides ``flash_attn_func`` (prefill & ViT) and ``flash_attn_with_kvcache``
(MTP draft & BF16 KV decode) without requiring a compiled ``flash-attn`` wheel:

- ``flash_attn_func`` automatically uses PyTorch's built-in FlashAttention or
  cuDNN SDPA kernel when available for the requested head dimension (with an
  exact two-chunk log-sum-exp merge for bottom-right causal masks when
  ``Lq < Lk``), falling back to a fused Triton FlashAttention-2 kernel tuned
  within Ada/Blackwell GeForce's 99 KB shared-memory limit.
- ``flash_attn_with_kvcache`` uses a fused split-K GQA Triton kernel that reads
  ``cache_seqlens`` strictly on the device (CUDA-graph-safe) and only touches
  the active ``0..cache_seqlens + T`` prefix.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["seqlen_q", "seqlen_k", "s0"])
def _attn_fwd(
    Q, K, V, O, sm_scale,
    sqz, sqh, sqm, sqd,
    skz, skh, skn, skd,
    svz, svh, svn, svd,
    soz, soh, som, sod,
    seqlen_q, seqlen_k, G, s0,
    CAUSAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    dim_mask = offs_d[None, :] < DIM
    m_mask = offs_m[:, None] < seqlen_q

    q_ptrs = (
        Q + off_z.to(tl.int64) * sqz + off_h.to(tl.int64) * sqh
        + offs_m[:, None].to(tl.int64) * sqm + offs_d[None, :].to(tl.int64) * sqd
    )
    q = tl.load(q_ptrs, mask=m_mask & dim_mask, other=0.0)

    kv_h = (off_h // G).to(tl.int64)
    k_ptrs = (
        K + off_z.to(tl.int64) * skz + kv_h * skh
        + offs_n[:, None].to(tl.int64) * skn + offs_d[None, :].to(tl.int64) * skd
    )
    v_ptrs = (
        V + off_z.to(tl.int64) * svz + kv_h * svh
        + offs_n[:, None].to(tl.int64) * svn + offs_d[None, :].to(tl.int64) * svd
    )

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    hi = tl.minimum(s0 + (start_m + 1) * BLOCK_M, seqlen_k) if CAUSAL else seqlen_k
    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        n_pos = start_n + offs_n
        n_mask = n_pos < seqlen_k
        k = tl.load(k_ptrs, mask=n_mask[:, None] & dim_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        if CAUSAL:
            visible = (n_pos[None, :] <= (s0 + offs_m)[:, None]) & n_mask[None, :]
        else:
            visible = n_mask[None, :]
        qk = tl.where(visible, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(visible, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        alpha = tl.where(m_ij == float("-inf"), 1.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptrs, mask=n_mask[:, None] & dim_mask, other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij
        k_ptrs += BLOCK_N * skn
        v_ptrs += BLOCK_N * svn

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    acc = acc / l_safe[:, None]
    o_ptrs = (
        O + off_z.to(tl.int64) * soz + off_h.to(tl.int64) * soh
        + offs_m[:, None].to(tl.int64) * som + offs_d[None, :].to(tl.int64) * sod
    )
    tl.store(o_ptrs, acc.to(O.type.element_ty), mask=m_mask & dim_mask)


@triton.jit
def _kv_append_kernel(
    K, V, KC, VC, SEQLENS,
    skz, skt, skh, skd,
    svz, svt, svh, svd,
    skcz, skct, skch, skcd,
    svcz, svct, svch, svcd,
    L_MAX,
    HEAD_DIM: tl.constexpr,
    DIM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    seq = tl.load(SEQLENS + pid_b).to(tl.int64)
    dst_t = seq + pid_t
    if dst_t < 0 or dst_t >= L_MAX:
        return

    offs_d = tl.arange(0, HEAD_DIM)
    d_mask = offs_d < DIM

    k_ptrs = K + pid_b.to(tl.int64) * skz + pid_t.to(tl.int64) * skt + pid_h.to(tl.int64) * skh + offs_d * skd
    v_ptrs = V + pid_b.to(tl.int64) * svz + pid_t.to(tl.int64) * svt + pid_h.to(tl.int64) * svh + offs_d * svd
    kc_ptrs = KC + pid_b.to(tl.int64) * skcz + dst_t * skct + pid_h.to(tl.int64) * skch + offs_d * skcd
    vc_ptrs = VC + pid_b.to(tl.int64) * svcz + dst_t * svct + pid_h.to(tl.int64) * svch + offs_d * svcd

    k_val = tl.load(k_ptrs, mask=d_mask, other=0.0)
    v_val = tl.load(v_ptrs, mask=d_mask, other=0.0)
    tl.store(kc_ptrs, k_val, mask=d_mask)
    tl.store(vc_ptrs, v_val, mask=d_mask)


@triton.jit
def _kv_attn_split_kernel(
    Q, KC, VC, SEQLENS,
    PART_O, PART_M, PART_L,
    sm_scale,
    sqz, sqt, sqh, sqd,
    skcz, skct, skch, skcd,
    svcz, svct, svch, svcd,
    spoz, spot, spoh, spos, spod,
    spmz, spmt, spmh, spms,
    T_Q, L_MAX, G,
    CAUSAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DIM: tl.constexpr,
    G_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    # Each program handles (split_id, kv_head, batch * t_q), sharing K/V loads across all G query heads.
    pid_s = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_bt = tl.program_id(2)

    pid_b = pid_bt // T_Q
    pid_t = pid_bt % T_Q

    seq_before = tl.load(SEQLENS + pid_b).to(tl.int32)
    kv_len = seq_before + pid_t + 1 if CAUSAL else seq_before + T_Q
    kv_len = tl.minimum(kv_len, L_MAX)

    offs_g = tl.arange(0, G_PAD)
    g_mask = offs_g < G
    offs_d = tl.arange(0, HEAD_DIM)
    d_mask = offs_d < DIM

    num_blocks = tl.cdiv(kv_len, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    block_start = pid_s * blocks_per_split
    block_end = tl.minimum(block_start + blocks_per_split, num_blocks)

    h_idx = (pid_kh * G + offs_g).to(tl.int64)
    pm_ptrs = (
        PART_M + pid_b.to(tl.int64) * spmz + pid_t.to(tl.int64) * spmt
        + h_idx * spmh + pid_s.to(tl.int64) * spms
    )
    pl_ptrs = (
        PART_L + pid_b.to(tl.int64) * spmz + pid_t.to(tl.int64) * spmt
        + h_idx * spmh + pid_s.to(tl.int64) * spms
    )

    if block_start >= block_end:
        tl.store(pm_ptrs, tl.full([G_PAD], float("-inf"), tl.float32), mask=g_mask)
        tl.store(pl_ptrs, tl.zeros([G_PAD], tl.float32), mask=g_mask)
        return

    q_ptrs = (
        Q + pid_b.to(tl.int64) * sqz + pid_t.to(tl.int64) * sqt
        + h_idx[:, None] * sqh + offs_d[None, :].to(tl.int64) * sqd
    )
    q = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0)

    offs_n = tl.arange(0, BLOCK_N)
    kc_base = KC + pid_b.to(tl.int64) * skcz + pid_kh.to(tl.int64) * skch + offs_d[None, :].to(tl.int64) * skcd
    vc_base = VC + pid_b.to(tl.int64) * svcz + pid_kh.to(tl.int64) * svch + offs_d[None, :].to(tl.int64) * svcd

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    start_n = block_start * BLOCK_N
    end_n = block_end * BLOCK_N
    for cur_n in range(start_n, end_n, BLOCK_N):
        n_pos = cur_n + offs_n
        n_mask = n_pos < kv_len
        k = tl.load(kc_base + n_pos[:, None].to(tl.int64) * skct, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(n_mask[None, :], tl.math.exp2(qk - m_safe[:, None]), 0.0)
        alpha = tl.where(m_ij == float("-inf"), 1.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vc_base + n_pos[:, None].to(tl.int64) * svct, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    tl.store(pm_ptrs, m_i, mask=g_mask)
    tl.store(pl_ptrs, l_i, mask=g_mask)
    po_ptrs = (
        PART_O + pid_b.to(tl.int64) * spoz + pid_t.to(tl.int64) * spot
        + h_idx[:, None] * spoh + pid_s.to(tl.int64) * spos + offs_d[None, :].to(tl.int64) * spod
    )
    tl.store(po_ptrs, acc, mask=g_mask[:, None] & d_mask[None, :])


@triton.jit
def _kv_attn_reduce_kernel(
    PART_O, PART_M, PART_L, O,
    spoz, spot, spoh, spos, spod,
    spmz, spmt, spmh, spms,
    soz, sot, soh, sod,
    T_Q,
    HEAD_DIM: tl.constexpr,
    DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_bt = tl.program_id(1)
    pid_b = pid_bt // T_Q
    pid_t = pid_bt % T_Q

    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    d_mask = offs_d < DIM

    pm_base = PART_M + pid_b.to(tl.int64) * spmz + pid_t.to(tl.int64) * spmt + pid_h.to(tl.int64) * spmh
    pl_base = PART_L + pid_b.to(tl.int64) * spmz + pid_t.to(tl.int64) * spmt + pid_h.to(tl.int64) * spmh
    po_base = PART_O + pid_b.to(tl.int64) * spoz + pid_t.to(tl.int64) * spot + pid_h.to(tl.int64) * spoh

    m_s = tl.load(pm_base + offs_s.to(tl.int64) * spms)
    l_s = tl.load(pl_base + offs_s.to(tl.int64) * spms)

    m_max = tl.max(m_s, 0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    valid = (m_s != float("-inf")) & (l_s > 0.0)
    w_s = tl.where(valid, tl.math.exp2(m_s - m_safe), 0.0)
    l_total = tl.sum(w_s * l_s, 0)
    l_safe = tl.where(l_total > 0.0, l_total, 1.0)

    acc = tl.zeros([HEAD_DIM], tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        ms = tl.load(pm_base + s * spms)
        ls = tl.load(pl_base + s * spms)
        if ms != float("-inf") and ls > 0.0:
            ws = tl.math.exp2(ms - m_safe)
            part = tl.load(po_base + s * spos + offs_d.to(tl.int64) * spod, mask=d_mask, other=0.0)
            acc += part * ws

    out_val = acc / l_safe
    o_ptrs = (
        O + pid_b.to(tl.int64) * soz + pid_t.to(tl.int64) * sot
        + pid_h.to(tl.int64) * soh + offs_d.to(tl.int64) * sod
    )
    tl.store(o_ptrs, out_val.to(O.type.element_ty), mask=d_mask)


# Runtime probe cache: (device_index, dtype, head_dim, is_gqa) -> "flash" | "cudnn" | "triton"
_SDPA_PATH_CACHE: dict[tuple[int, torch.dtype, int, bool], str] = {}


def _probe_sdpa_path(device: torch.device, dtype: torch.dtype, dim: int, is_gqa: bool) -> str:
    key = (device.index or 0, dtype, dim, is_gqa)
    cached = _SDPA_PATH_CACHE.get(key)
    if cached is not None:
        return cached
    if dtype not in (torch.bfloat16, torch.float16) or not device.type == "cuda":
        _SDPA_PATH_CACHE[key] = "triton"
        return "triton"

    kh = 1 if is_gqa else 2
    q_p = torch.zeros(1, 2, 16, dim, dtype=dtype, device=device)
    k_p = torch.zeros(1, kh, 16, dim, dtype=dtype, device=device)
    v_p = torch.zeros(1, kh, 16, dim, dtype=dtype, device=device)

    # Tier 1: PyTorch built-in FlashAttention (matches standalone flash-attn speed for D=72 and D=256).
    try:
        o, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_p, k_p, v_p, dropout_p=0.0, is_causal=True
        )
        if o.shape == q_p.shape and lse.shape[:3] == (1, 2, 16):
            _SDPA_PATH_CACHE[key] = "flash"
            return "flash"
    except (RuntimeError, AttributeError, TypeError):
        pass

    # Tier 2: cuDNN FlashAttention (available on Windows PyTorch builds for D <= 128, e.g. ViT D=72).
    if dim <= 128 and not is_gqa:
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=False)
            _SDPA_PATH_CACHE[key] = "cudnn"
            return "cudnn"
        except (RuntimeError, AttributeError, TypeError):
            pass

    _SDPA_PATH_CACHE[key] = "triton"
    return "triton"


def _sdpa_flash_prefill(q, k, v, causal: bool):
    B, Lq, H, D = q.shape
    Lk, KH = k.shape[1], k.shape[2]
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    if not causal or Lq == Lk:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(
                qt, kt, vt, is_causal=causal, enable_gqa=(H != KH)
            ).transpose(1, 2)
    # Bottom-right causal mask when Lq < Lk: unmasked prefix [0, Lk-Lq) + causal tail [Lk-Lq, Lk).
    prefix = Lk - Lq
    o1, lse1, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        qt, kt[:, :, :prefix], vt[:, :, :prefix], dropout_p=0.0, is_causal=False
    )
    o2, lse2, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        qt, kt[:, :, prefix:], vt[:, :, prefix:], dropout_p=0.0, is_causal=True
    )
    m = torch.maximum(lse1, lse2)
    w1 = torch.exp(lse1 - m)
    w2 = torch.exp(lse2 - m)
    out = (o1.float() * w1.unsqueeze(-1) + o2.float() * w2.unsqueeze(-1)) / (w1 + w2).unsqueeze(-1)
    return out.to(q.dtype).transpose(1, 2)


_IS_ROCM = getattr(torch.version, "hip", None) is not None


def _launch_triton_prefill(q, k, v, causal: bool):
    B, Lq, H, D = q.shape
    Lk, KH = k.shape[1], k.shape[2]
    if _IS_ROCM:
        # AMD RDNA3 has 64 KB LDS/CU; keep tiles and pipeline depth within 64 KB.
        if D > 128:
            head_dim, block_m, block_n, warps, stages = 256, 32, 32, 4, 1
        else:
            head_dim = triton.next_power_of_2(D) if D >= 16 else 16
            block_m, block_n, warps, stages = 64, 64, 4, 1
    elif D > 128:
        # 32x64 with 2 stages fits Ada/Blackwell GeForce's 99 KB shared-memory limit,
        # doubles grid occupancy over 64x64, and pipelines K/V loads (~2x faster than 64x64x1).
        head_dim, block_m, block_n, warps, stages = 256, 32, 64, 4, 2
    else:
        head_dim = triton.next_power_of_2(D) if D >= 16 else 16
        block_m, block_n, warps, stages = 128, 64, 8, 2

    out = torch.empty((B, Lq, H, D), dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(Lq, block_m), B, H)
    _attn_fwd[grid](
        q, k, v, out, D ** -0.5,
        q.stride(0), q.stride(2), q.stride(1), q.stride(3),
        k.stride(0), k.stride(2), k.stride(1), k.stride(3),
        v.stride(0), v.stride(2), v.stride(1), v.stride(3),
        out.stride(0), out.stride(2), out.stride(1), out.stride(3),
        Lq, Lk, H // KH, Lk - Lq,
        CAUSAL=causal,
        HEAD_DIM=head_dim,
        DIM=D,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def flash_attn_func(q, k, v, causal=False, softcap=0.0, **_):
    """q [B, Lq, H, D]; k, v [B, Lk, KH, D] -> [B, Lq, H, D]."""
    B, Lq, H, D = q.shape
    Lk, KH = k.shape[1], k.shape[2]
    if H % KH:
        raise ValueError("query heads must be a multiple of KV heads")
    if softcap == 0.0 and Lk >= Lq:
        path = _probe_sdpa_path(q.device, q.dtype, D, H != KH)
        if path == "flash":
            return _sdpa_flash_prefill(q, k, v, causal)
        if path == "cudnn" and (not causal or Lq == Lk):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal
                ).transpose(1, 2)
    return _launch_triton_prefill(q, k, v, causal)


def flash_attn_with_kvcache(
    q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, causal=True, **_
):
    """Append k/v at ``cache_seqlens`` and attend over the active prefix in Triton.

    q: [B, T, H, D]; caches: [B, L, KH, D]; cache_seqlens: int32 device tensor [B].
    Reads ``cache_seqlens`` strictly on the device so it stays CUDA-graph-safe.
    """
    B, T, H, D = q.shape
    L, KH = k_cache.shape[1], k_cache.shape[2]
    if H % KH:
        raise ValueError("query heads must be a multiple of KV heads")
    G = H // KH
    head_dim = triton.next_power_of_2(D) if D >= 16 else 16
    seqlens = cache_seqlens.to(torch.int32).reshape(-1).contiguous()

    if k is not None:
        if v is None:
            raise ValueError("v must be provided when k is provided")
        _kv_append_kernel[(T, B, KH)](
            k, v, k_cache, v_cache, seqlens,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            L,
            HEAD_DIM=head_dim,
            DIM=D,
            num_warps=4,
        )

    num_splits = 16
    g_pad = max(16, triton.next_power_of_2(G))
    block_n = 32 if _IS_ROCM else 64
    num_stages = 1 if _IS_ROCM else 2
    part_o = torch.empty((B, T, H, num_splits, D), dtype=torch.float32, device=q.device)
    part_m = torch.empty((B, T, H, num_splits), dtype=torch.float32, device=q.device)
    part_l = torch.empty((B, T, H, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    _kv_attn_split_kernel[(num_splits, KH, B * T)](
        q, k_cache, v_cache, seqlens,
        part_o, part_m, part_l,
        D ** -0.5,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
        part_m.stride(0), part_m.stride(1), part_m.stride(2), part_m.stride(3),
        T, L, G,
        CAUSAL=causal,
        HEAD_DIM=head_dim,
        DIM=D,
        G_PAD=g_pad,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=num_stages,
    )

    _kv_attn_reduce_kernel[(H, B * T)](
        part_o, part_m, part_l, out,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
        part_m.stride(0), part_m.stride(1), part_m.stride(2), part_m.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        T,
        HEAD_DIM=head_dim,
        DIM=D,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out
