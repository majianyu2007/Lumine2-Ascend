"""Parallel chunk work, preserve the delivery sampler's sequential LSE arithmetic.

The per-chunk exponentials use the exact prefix maximum seen by the original
online recurrence, rather than locally normalizing and rescaling partial sums.
The final recurrence retains the original 4096-token chunk order.
"""
import torch
import triton
import triton.language as tl
from sash.kernels.speculative_rng import slot_uniform
@triton.jit
def _candidates(P, Q, L, S, I, SEED, COUNTER, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr, DYNAMIC_SEED: tl.constexpr, HAS_COUNTER: tl.constexpr):
    slot, block = tl.program_id(0), tl.program_id(1)
    ix = block * B + tl.arange(0, B)
    ok = ix < V
    p = tl.load(P + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    if slot < 3:
        q = tl.load(Q + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
        lp = tl.load(L + slot * 2)
        lq = tl.load(L + slot * 2 + 1)
        diff = tl.maximum(0.0, tl.exp(p - lp) - tl.exp(q - lq))
        score_base = tl.where(diff > 1e-30, tl.log(diff), float('-inf'))
    else:
        score_base = p
    uniform = slot_uniform(SEED, COUNTER, slot, ix, V, DYNAMIC_SEED, HAS_COUNTER)
    g = -tl.log(-tl.log(uniform))
    score = tl.where(ok, score_base + g, float('-inf'))
    best, at = tl.max(score, 0, return_indices=True)
    tl.store(S + slot * N + block, best)
    tl.store(I + slot * N + block, block * B + at)


@triton.jit
def _reduce(S, I, O, N: tl.constexpr, BN: tl.constexpr):
    slot = tl.program_id(0)
    ix = tl.arange(0, BN)
    s = tl.load(S + slot * N + ix, ix < N, other=float('-inf'))
    best, at = tl.max(s, 0, return_indices=True)
    token = tl.load(I + slot * N + at)
    # Original sequential reducer initializes best_score=-inf, best_v=0.
    token = tl.where(best == float('-inf'), 0, token)
    tl.store(O + slot, token)


@triton.jit
def _maxima(P, Q, MP, MQ, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    slot, block = tl.program_id(0), tl.program_id(1)
    ix = block * B + tl.arange(0, B)
    ok = ix < V
    p = tl.load(P + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    q = tl.load(Q + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    tl.store(MP + slot * N + block, tl.max(tl.where(ok, p, float('-inf'))))
    tl.store(MQ + slot * N + block, tl.max(tl.where(ok, q, float('-inf'))))


@triton.jit
def _partials(P, Q, MP, MQ, SP, SQ, EP, EQ,
              V: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, B: tl.constexpr):
    slot, block = tl.program_id(0), tl.program_id(1)
    chunks = tl.arange(0, BN)
    cp = tl.load(MP + slot * N + chunks, chunks < N, other=float('-inf'))
    cq = tl.load(MQ + slot * N + chunks, chunks < N, other=float('-inf'))
    np = tl.max(tl.where(chunks <= block, cp, float('-inf')))
    nq = tl.max(tl.where(chunks <= block, cq, float('-inf')))
    mp = tl.max(tl.where(chunks < block, cp, float('-inf')))
    mq = tl.max(tl.where(chunks < block, cq, float('-inf')))
    ix = block * B + tl.arange(0, B)
    ok = ix < V
    p = tl.load(P + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    q = tl.load(Q + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    sp = tl.sum(tl.where(ok, tl.exp(p - np), 0.0))
    sq = tl.sum(tl.where(ok, tl.exp(q - nq), 0.0))
    tl.store(SP + slot * N + block, sp)
    tl.store(SQ + slot * N + block, sq)
    tl.store(EP + slot * N + block, tl.exp(mp - np))
    tl.store(EQ + slot * N + block, tl.exp(mq - nq))


@triton.jit
def _final(P, Q, MP, MQ, SP, SQ, EP, EQ, D, R, L, A,
           V: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    slot = tl.program_id(0)
    sp = tl.full([1], 0.0, tl.float32)
    sq = tl.full([1], 0.0, tl.float32)
    for j in range(N):
        sp = sp * tl.load(EP + slot * N + j) + tl.load(SP + slot * N + j)
        sq = sq * tl.load(EQ + slot * N + j) + tl.load(SQ + slot * N + j)
    chunks = tl.arange(0, BN)
    mp = tl.max(tl.load(MP + slot * N + chunks, chunks < N, other=float('-inf')))
    mq = tl.max(tl.load(MQ + slot * N + chunks, chunks < N, other=float('-inf')))
    lp = tl.sum(mp + tl.log(sp))
    lq = tl.sum(mq + tl.log(sq))
    tl.store(L + slot * 2, lp)
    tl.store(L + slot * 2 + 1, lq)
    dk = tl.load(D + slot).to(tl.int32)
    pd = tl.load(P + slot * V + dk).to(tl.float32)
    qd = tl.load(Q + slot * V + dk).to(tl.float32)
    # The exact -1e30 sentinel means zero mass even when log(U) is -inf.
    # Reject impossible off-q-support drafts; do not threshold real logits.
    supported = ((pd != -1e30) & (pd != float('-inf'))
                 & (qd != -1e30) & (qd != float('-inf')))
    tl.store(A + slot, (supported & (tl.load(R + slot) < (pd - lp) - (qd - lq))).to(tl.int32))


def lse(p_f, q_f, draft_ids, log_rand_accept):
    v, b = p_f.shape[1], 4096
    n, bn = triton.cdiv(v, b), triton.next_power_of_2(triton.cdiv(v, b))
    mp, mq, sp, sq, ep, eq = [torch.empty((3,n), device=p_f.device, dtype=torch.float32) for _ in range(6)]
    l = torch.empty((3,2), device=p_f.device, dtype=torch.float32)
    a = torch.empty(3, device=p_f.device, dtype=torch.int32)
    _maxima[(3,n)](p_f,q_f,mp,mq,V=v,N=n,B=b,num_warps=4)
    _partials[(3,n)](p_f,q_f,mp,mq,sp,sq,ep,eq,V=v,N=n,BN=bn,B=b,num_warps=4)
    _final[(3,)](p_f,q_f,mp,mq,sp,sq,ep,eq,draft_ids,log_rand_accept,l,a,V=v,N=n,BN=bn,num_warps=4)
    return l,a


def spec_sample_t4(p_f, q_f, draft_ids, log_rand_accept, seed, counter=None):
    v, b = p_f.shape[1], 4096
    n = triton.cdiv(v,b)
    l,a = lse(p_f,q_f,draft_ids,log_rand_accept)
    o = torch.empty(4, device=p_f.device, dtype=torch.int32)
    scores = torch.empty((4,n), device=p_f.device, dtype=torch.float32)
    ids = torch.empty((4,n), device=p_f.device, dtype=torch.int32)
    _candidates[(4,n)](p_f,q_f,l,scores,ids,seed,counter,V=v,N=n,B=b,DYNAMIC_SEED=isinstance(seed,torch.Tensor),HAS_COUNTER=counter is not None,num_warps=4)
    _reduce[(4,)](scores,ids,o,N=n,BN=triton.next_power_of_2(n),num_warps=4)
    if counter is not None:
        counter.add_(1)
    return a,o
