"""Experimental BF16 weighted-radix nucleus filtering, without full sorting.

Four 4-bit histogram passes locate a BF16 boundary value. A vocabulary-order
prefix count keeps ties stable. GPU phase=False skips all input loads/writes in
these kernels; the already-scaled action logits remain bit-for-bit unchanged.

The retained set is mathematically the same nucleus, but floating-point sums
have a different order from torch softmax/cumsum. Near a cutoff, masks can differ
by one or more tokens. This is a prototype, not a production replacement.
The raw BF16 values must order the scaled FP32 values monotonically (one finite,
positive temperature per row, without scaling underflow collapsing values).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_key(value):
    bits = value.to(tl.uint16, bitcast=True).to(tl.int32)
    # Numerically equal -0 and +0 share one stable-tie bucket.
    return tl.where(value == 0, 32768,
                    tl.where((bits & 32768) != 0, bits ^ 65535, bits ^ 32768))


@triton.jit
def _stats_parts(X, PHASE, PART, V: tl.constexpr, NB: tl.constexpr,
                 XS: tl.constexpr, B: tl.constexpr):
    block, row = tl.program_id(0), tl.program_id(1)
    if tl.load(PHASE + row):
        index = block * B + tl.arange(0, B)
        x = tl.load(X + row * XS + index, index < V, other=float('-inf'))
        invalid = tl.sum(((x != x) | (x == float('inf'))).to(tl.int32))
        maximum = tl.max(tl.where(x != x, float('-inf'), x))
        safe_max = tl.where((maximum == float('inf')) | (maximum == float('-inf')), 0., maximum)
        weights = tl.exp(x - safe_max)
        weights = tl.where((index < V) & (x != float('inf')) & (x == x), weights, 0.)
        tl.store(PART + (row * NB + block) * 3, maximum)
        tl.store(PART + (row * NB + block) * 3 + 1, tl.sum(weights))
        tl.store(PART + (row * NB + block) * 3 + 2, invalid.to(tl.float32))


@triton.jit
def _stats_reduce(PART, PHASE, ACTIVE, STATS, PREFIX, REMAIN, NB: tl.constexpr,
                  BNP: tl.constexpr, R_TOP_P: tl.constexpr, A_TOP_P: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(ACTIVE + row):
        is_reason = tl.load(PHASE + row).to(tl.int32) != 0
        row_top_p = tl.where(is_reason, R_TOP_P, A_TOP_P)
        blocks = tl.arange(0, BNP)
        m = tl.load(PART + (row * NB + blocks) * 3, blocks < NB, other=float('-inf'))
        s = tl.load(PART + (row * NB + blocks) * 3 + 1, blocks < NB, other=0.)
        invalid = tl.load(PART + (row * NB + blocks) * 3 + 2, blocks < NB, other=0.)
        maximum = tl.max(m)
        total = tl.sum(tl.where(m != float('-inf'), s * tl.exp(m - maximum), 0.))
        valid = (tl.sum(invalid) == 0) & (maximum != float('-inf')) & (maximum != float('inf')) & (total > 0)
        tl.store(STATS + row * 3, maximum)
        tl.store(STATS + row * 3 + 1, total)
        tl.store(STATS + row * 3 + 2, valid.to(tl.float32))
        tl.store(PREFIX + row, 0)
        tl.store(REMAIN + row, row_top_p * total)


@triton.jit
def _radix_parts(RAW, X, PHASE, STATS, PREFIX, MASS, COUNT, UNIT,
                 V: tl.constexpr, NB: tl.constexpr, RS: tl.constexpr,
                 XS: tl.constexpr, SHIFT: tl.constexpr, B: tl.constexpr):
    block, row = tl.program_id(0), tl.program_id(1)
    if tl.load(PHASE + row):
        if tl.load(STATS + row * 3 + 2) > 0:
            index = block * B + tl.arange(0, B)
            valid = index < V
            raw = tl.load(RAW + row * RS + index, valid, other=0.)
            key = _ordered_key(raw)
            x = tl.load(X + row * XS + index, valid, other=float('-inf'))
            weight = tl.exp(x - tl.load(STATS + row * 3))
            prefix = tl.load(PREFIX + row)
            in_prefix = valid & ((key >> (SHIFT + 4)) == (prefix >> (SHIFT + 4)))
            bucket = (key >> SHIFT) & 15
            for b in tl.static_range(16):
                selected = in_prefix & (bucket == b)
                offset = (row * 16 + b) * NB + block
                tl.store(MASS + offset, tl.sum(tl.where(selected, weight, 0.)))
                if SHIFT == 0:
                    tl.store(COUNT + offset, tl.sum(selected.to(tl.int32)))
                    # Every member of this final BF16 bucket has the same
                    # probability. Retain one exact exp result, not sum/count.
                    tl.store(UNIT + offset, tl.min(tl.where(selected, weight, float('inf'))))


@triton.jit
def _radix_reduce(MASS, COUNT, UNIT, PHASE, STATS, PREFIX, REMAIN, KEEP, TIE_PREFIX,
                  NB: tl.constexpr, BNP: tl.constexpr, SHIFT: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(PHASE + row):
        if tl.load(STATS + row * 3 + 2) > 0:
            descending = 15 - tl.arange(0, 16)
            order = tl.arange(0, 16)
            blocks = tl.arange(0, BNP)
            mass = tl.load(MASS + (row * 16 + descending[:, None]) * NB + blocks[None, :],
                           blocks[None, :] < NB, other=0.)
            masses = tl.sum(mass, 1)
            cumulative = tl.cumsum(masses, 0)
            remaining = tl.minimum(tl.load(REMAIN + row), tl.sum(masses))
            chosen_order = tl.min(tl.where((cumulative >= remaining) & (masses > 0), order, 16))
            # Sum and cumsum use different reduction orders. If they disagree
            # at the last ulp, select the last nonempty bin, never an empty tail.
            last_nonempty = tl.max(tl.where(masses > 0, order, 0))
            chosen_order = tl.minimum(chosen_order, last_nonempty)
            chosen_bucket = 15 - chosen_order
            above = tl.sum(tl.where(order < chosen_order, masses, 0.))
            remaining = tl.maximum(remaining - above, 0.)
            prefix = tl.load(PREFIX + row) | (chosen_bucket << SHIFT)
            tl.store(PREFIX + row, prefix)
            tl.store(REMAIN + row, remaining)
            if SHIFT == 0:
                offset = (row * 16 + chosen_bucket) * NB + blocks
                counts = tl.load(COUNT + offset, blocks < NB, other=0)
                unit = tl.min(tl.load(UNIT + offset, blocks < NB, other=float('inf')))
                total_count = tl.sum(counts)
                n_keep = tl.ceil(remaining / unit).to(tl.int32)
                n_keep = tl.minimum(total_count, tl.maximum(n_keep, 1))
                tl.store(KEEP + row, n_keep)
                before = tl.cumsum(counts, 0) - counts
                tl.store(TIE_PREFIX + row * NB + blocks, before, blocks < NB)


@triton.jit
def _apply_mask(RAW, X, PHASE, STATS, PREFIX, KEEP, TIE_PREFIX,
                V: tl.constexpr, NB: tl.constexpr, RS: tl.constexpr,
                XS: tl.constexpr, B: tl.constexpr):
    block, row = tl.program_id(0), tl.program_id(1)
    if tl.load(PHASE + row):
        if tl.load(STATS + row * 3 + 2) > 0:
            index = block * B + tl.arange(0, B)
            valid = index < V
            raw = tl.load(RAW + row * RS + index, valid, other=0.)
            key = _ordered_key(raw)
            boundary = tl.load(PREFIX + row)
            same = valid & (key == boundary)
            rank = tl.load(TIE_PREFIX + row * NB + block) + tl.cumsum(same.to(tl.int32), 0)
            remove = (key < boundary) | (same & (rank > tl.load(KEEP + row)))
            tl.store(X + row * XS + index, -1e30, valid & remove)


class Workspace:
    def __init__(self, rows, vocab, device, block=2048):
        if block not in (512, 1024, 2048, 4096):
            raise ValueError("block must be 512, 1024, 2048, or 4096")
        self.rows, self.vocab, self.block = int(rows), int(vocab), block
        self.device = torch.device(device)
        nb = self.blocks = triton.cdiv(vocab, block)
        def alloc(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=device)
        self.parts = alloc((rows, nb, 3))
        self.stats = alloc((rows, 3))
        self.mass = alloc((rows, 16, nb))
        self.count = alloc((rows, 16, nb), torch.int32)
        self.unit = alloc((rows, 16, nb))
        self.prefix = alloc((rows,), torch.int32)
        self.remaining = alloc((rows,))
        self.keep = alloc((rows,), torch.int32)
        self.tie_prefix = alloc((rows, nb), torch.int32)

    @property
    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in vars(self).values() if isinstance(x, torch.Tensor))


def filter_bf16_top_p_(scaled, raw, phases, top_p, workspace=None, action_top_p=1.0):
    """Filter scaled FP32 logits in place; raw BF16 order must match scaled order."""
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0,1]")
    if not math.isfinite(action_top_p) or not 0 < action_top_p <= 1:
        raise ValueError("action_top_p must be in (0,1]")
    if (raw.ndim != 2 or scaled.shape != raw.shape or raw.dtype != torch.bfloat16
            or scaled.dtype != torch.float32 or raw.stride(-1) != 1 or scaled.stride(-1) != 1):
        raise ValueError("Expected equal [rows,vocab] BF16 raw/FP32 scaled tensors with contiguous last dimensions")
    rows, vocab = raw.shape
    if min(rows, vocab) <= 0:
        raise ValueError("rows and vocabulary must be nonempty")
    if phases.shape != (rows,) or phases.dtype != torch.bool or not phases.is_contiguous():
        raise ValueError("phases must be contiguous bool [rows]")
    if raw.device != scaled.device or raw.device != phases.device:
        raise ValueError("All inputs must use one device")
    if top_p == 1 and action_top_p == 1:
        return scaled
    active = (phases if action_top_p >= 1.0
              else (~phases if top_p >= 1.0 else torch.ones_like(phases)))
    workspace = workspace or Workspace(rows, vocab, raw.device)
    w = workspace
    if (w.rows, w.vocab, w.device) != (rows, vocab, raw.device):
        raise ValueError("Workspace shape/device mismatch")
    nb, block = w.blocks, w.block
    _stats_parts[(nb, rows)](scaled, active, w.parts, V=vocab, NB=nb, XS=scaled.stride(0), B=block)
    _stats_reduce[(rows,)](w.parts, phases, active, w.stats, w.prefix, w.remaining,
                          NB=nb, BNP=triton.next_power_of_2(nb),
                          R_TOP_P=float(top_p), A_TOP_P=float(action_top_p))
    for shift in (12, 8, 4, 0):
        _radix_parts[(nb, rows)](raw, scaled, active, w.stats, w.prefix, w.mass, w.count, w.unit,
                                V=vocab, NB=nb, RS=raw.stride(0), XS=scaled.stride(0), SHIFT=shift, B=block)
        _radix_reduce[(rows,)](w.mass, w.count, w.unit, active, w.stats, w.prefix, w.remaining,
                               w.keep, w.tie_prefix, NB=nb, BNP=triton.next_power_of_2(nb), SHIFT=shift)
    _apply_mask[(nb, rows)](raw, scaled, active, w.stats, w.prefix, w.keep, w.tie_prefix,
                           V=vocab, NB=nb, RS=raw.stride(0), XS=scaled.stride(0), B=block)
    return scaled


def scale_target_bf16_histogram(raw, phases, reasoning_temperature=1., action_temperature=1.,
                                top_p=0.8, workspace=None, action_top_p=1.0):
    """Same Torch FP32 temperature division as scale_target, then radix filtering."""
    if any(not math.isfinite(t) or t <= 0 for t in (reasoning_temperature, action_temperature)):
        raise ValueError("Temperatures must be finite and positive")
    if (top_p < 1 or action_top_p < 1) and max(reasoning_temperature, action_temperature) > 32768:
        raise ValueError("Prototype temperature bound avoids collapsing distinct BF16 subnormals into FP32 ties")
    temperatures = torch.where(phases, reasoning_temperature, action_temperature)
    scaled = raw.float() / temperatures[:, None]
    return filter_bf16_top_p_(scaled, raw, phases, top_p, workspace, action_top_p=action_top_p)
