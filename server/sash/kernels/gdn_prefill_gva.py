"""Opt-in compact Q/K preprocessing for FLA grouped-value GDN prefill.

The local FLA chunk API accepts q/k with H heads and v/g/beta with HV heads,
mapping value head hv to key head hv // (HV // H). Keep the original BF16
normalization and gate rounding, but normalize each key head once, omit Q/K
duplication, and read projection/conv views directly using their strides.

Changing H can select different FLA autotune configurations. This module does
not promise bitwise equality of the downstream recurrence; benchmark both its
outputs and final states before enabling GDN_PREFILL_GVA=1.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _preprocess_gva(
    Q, K, B, A, ALOG, DT, QO, KO, G, BETA,
    T, HK: tl.constexpr, HV: tl.constexpr,
    D: tl.constexpr, RATIO: tl.constexpr, EPS: tl.constexpr,
    QS0, QS1: tl.constexpr, QS2: tl.constexpr, QS3: tl.constexpr,
    KS0, KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
    BS0, BS1: tl.constexpr, BS2: tl.constexpr,
    AS0, AS1: tl.constexpr, AS2: tl.constexpr,
    ALS: tl.constexpr, DTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1)
    t64 = tl.cast(T, tl.int64)
    batch, token = row // t64, row % t64
    d = tl.arange(0, D)
    q = tl.load(Q + batch * tl.cast(QS0, tl.int64) + token * QS1 + hk * QS2 + d * QS3).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q * q) + EPS)
    tl.store(QO + (row * HK + hk) * D + d, (q * q_inv).to(tl.bfloat16))
    k = tl.load(K + batch * tl.cast(KS0, tl.int64) + token * KS1 + hk * KS2 + d * KS3).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k * k) + EPS)
    tl.store(KO + (row * HK + hk) * D + d, (k * k_inv).to(tl.bfloat16))
    for offset in tl.static_range(RATIO):
        hv = hk * RATIO + offset
        b_f = tl.load(B + batch * tl.cast(BS0, tl.int64) + token * BS1 + hv * BS2).to(tl.float32)
        tl.store(BETA + row * HV + hv, (1.0 / (1.0 + tl.exp(-b_f))).to(tl.bfloat16))
        a_f = tl.load(A + batch * tl.cast(AS0, tl.int64) + token * AS1 + hv * AS2).to(tl.float32)
        alog_f = tl.load(ALOG + hv * ALS).to(tl.float32)
        dt_f = tl.load(DT + hv * DTS).to(tl.float32)
        x = a_f + dt_f
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        tl.store(G + row * HV + hv, (-tl.exp(alog_f) * sp).to(tl.bfloat16))


def validate_inputs(q, k, b, a, A_log, dt, ratio, eps):
    """Metadata-only checks, also usable in CPU regressions and graph capture."""
    if q.ndim != 4 or q.shape != k.shape:
        raise ValueError("q/k must have equal [B,T,H_KEY,D] shapes")
    batch, length, hk, dim = q.shape
    if min(batch, length, hk, dim) <= 0 or dim & (dim - 1):
        raise ValueError("Positive dimensions and a power-of-two key dimension are required")
    if not isinstance(ratio, int) or ratio <= 0:
        raise ValueError("GVA ratio must be a positive integer")
    hv = hk * ratio
    if b.shape != (batch, length, hv) or a.shape != b.shape:
        raise ValueError("a/b must have [B,T,H_KEY*ratio] shapes")
    if A_log.shape != (hv,) or dt.shape != (hv,):
        raise ValueError("A_log/dt must have [H_VAL] shapes")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError("This prefill path preserves the existing BF16 Q/K rounding")
    if any(t.device != q.device for t in (k, b, a, A_log, dt)):
        raise ValueError("All preprocessing inputs must use the same device")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    return batch, length, hk, hv, dim


def gdn_prefill_preprocess_gva(q, k, b, a, A_log, dt, ratio=2, eps=1e-6):
    batch, length, hk, hv, dim = validate_inputs(q, k, b, a, A_log, dt, ratio, eps)
    qo = torch.empty((batch, length, hk, dim), dtype=torch.bfloat16, device=q.device)
    ko = torch.empty_like(qo)
    g = torch.empty((batch, length, hv), dtype=torch.bfloat16, device=q.device)
    beta = torch.empty_like(g)
    _preprocess_gva[(batch * length, hk)](
        q, k, b, a, A_log, dt, qo, ko, g, beta,
        T=length, HK=hk, HV=hv, D=dim, RATIO=ratio, EPS=eps,
        QS0=q.stride(0), QS1=q.stride(1), QS2=q.stride(2), QS3=q.stride(3),
        KS0=k.stride(0), KS1=k.stride(1), KS2=k.stride(2), KS3=k.stride(3),
        BS0=b.stride(0), BS1=b.stride(1), BS2=b.stride(2),
        AS0=a.stride(0), AS1=a.stride(1), AS2=a.stride(2),
        ALS=A_log.stride(0), DTS=dt.stride(0), num_warps=4)
    return qo, ko, g, beta
