"""Target temperatures for speculative decoding, independent of MTP proposals.

State describes the prefix BEFORE the confirm token. Only verified input rows
are committed, so a rejected draft containing a delimiter cannot change state.
All operations are CUDA-graph compatible.
"""
from sash import config
from sash import special_tokens as st
import torch
import triton
import triton.language as tl

# Triton kernels may read module globals only when they are constexpr.
_THOUGHT_START = tl.constexpr(st.THOUGHT_START_ID)
_THOUGHT_END = tl.constexpr(st.THOUGHT_END_ID)
_ACTION_START = tl.constexpr(st.ACTION_START_ID)
_ACTION_END = tl.constexpr(st.ACTION_END_ID)
_IM_END = tl.constexpr(st.IM_END_ID)


_TOP_P_IMPL = config.get_str('PHASE_TOP_P_IMPL')
if _TOP_P_IMPL not in ('auto', 'torch', 'segmented', 'bf16_histogram'):
    raise ValueError('PHASE_TOP_P_IMPL must be auto, torch, segmented, or bf16_histogram')

_BF16_HIST_WORKSPACES = {}


def _get_bf16_hist_workspace(rows: int, vocab: int, device):
    key = (int(rows), int(vocab), device)
    ws = _BF16_HIST_WORKSPACES.get(key)
    if ws is None:
        from sash.kernels.phase_bf16_top_p import Workspace
        ws = Workspace(rows, vocab, device)
        _BF16_HIST_WORKSPACES[key] = ws
    return ws


@triton.jit
def _phase_4_kernel(State_ptr, Tok_ptr, Phases_ptr):
    # State is prefix before confirm token; 4 tokens are [confirm, d0, d1, d2].
    # Use int8/int32 loads/stores so boolean buffers stay byte-addressed cleanly.
    p = tl.load(State_ptr).to(tl.int32) != 0
    for i in tl.static_range(4):
        t = tl.load(Tok_ptr + i)
        close = (t == _THOUGHT_END) | (t == _ACTION_START) | (t == _ACTION_END) | (t == _IM_END)
        p = (p | (t == _THOUGHT_START)) & (~close)
        tl.store(Phases_ptr + i, tl.where(p, 1, 0).to(tl.int8))


@triton.jit
def _scale_by_phase_kernel(
    Logits_ptr, Phases_ptr, Out_ptr,
    N_COLS,
    r_temp, a_temp,
    BLOCK: tl.constexpr,
    PRESERVE_ZERO_MASS: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N_COLS
    is_reason = tl.load(Phases_ptr + row).to(tl.int32) != 0
    temp = tl.where(is_reason, r_temp, a_temp).to(tl.float32)
    off = row * N_COLS + cols
    x = tl.load(Logits_ptr + off, mask=mask, other=0.0).to(tl.float32)
    y = x / temp
    if PRESERVE_ZERO_MASS:
        y = tl.where(x == -1e30, -1e30, y)
    tl.store(Out_ptr + off, y, mask=mask)


@triton.jit
def _commit_phase_4_kernel(State_ptr, Phases_ptr, Accepts_ptr):
    a0 = tl.load(Accepts_ptr + 0).to(tl.int32) != 0
    a1 = tl.load(Accepts_ptr + 1).to(tl.int32) != 0
    a2 = tl.load(Accepts_ptr + 2).to(tl.int32) != 0
    cnt = tl.where(a0, tl.where(a1, tl.where(a2, 3, 2), 1), 0)
    v = tl.load(Phases_ptr + cnt)
    tl.store(State_ptr, v)


@triton.jit
def _sparse_action_top_p_kernel(
    X_ptr, Phases_ptr, Ids_ptr,
    XS,
    U: tl.constexpr,
    BLOCK: tl.constexpr,
    TOP_P: tl.constexpr,
):
    """Exact FP32 top-p over a small sorted non-thought token union (<=4096) in registers.

    Skips reasoning rows (phase != 0) immediately and never touches tokens outside
    Ids_ptr, avoiding a full-vocabulary scan/sort on action decode steps.
    """
    row = tl.program_id(0)
    if tl.load(Phases_ptr + row).to(tl.int32) == 0:
        pos = tl.arange(0, BLOCK)
        valid = pos < U
        vocab_id = tl.load(Ids_ptr + pos, mask=valid, other=0)
        x = tl.load(X_ptr + row * XS + vocab_id, mask=valid, other=float('-inf')).to(tl.float32)
        x_norm = tl.where(x == 0.0, 0.0, x)
        bits = x_norm.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
        # Padding lanes get key 0 so they always sort after all real entries.
        ordered = tl.where(valid, ordered, tl.full([BLOCK], 0, dtype=tl.uint32))
        # Descending uint64 sort: higher FP32 logit first; ties break by smaller pos
        # (smaller vocab ID since Ids_ptr is sorted ascending).
        packed = (ordered.to(tl.uint64) << 32) | (BLOCK - 1 - pos).to(tl.uint64)
        sorted_packed = tl.sort(packed, descending=True)
        sorted_ordered = (sorted_packed >> 32).to(tl.uint32)
        sorted_pos = (BLOCK - 1 - (sorted_packed & 0xFFFFFFFF)).to(tl.int32)
        orig_bits = tl.where(
            (sorted_ordered & 0x80000000) != 0,
            sorted_ordered ^ 0x80000000,
            sorted_ordered ^ 0xFFFFFFFF,
        )
        sorted_x = orig_bits.to(tl.float32, bitcast=True)
        rank = tl.arange(0, BLOCK)
        valid_rank = rank < U
        sx = tl.where(valid_rank, sorted_x, float('-inf'))
        m = tl.max(sx, axis=0)
        safe_m = tl.where((m == float('-inf')) | (m == float('inf')), 0.0, m)
        w = tl.where(valid_rank & (sx > float('-inf')), tl.exp(sx - safe_m), 0.0)
        denom = tl.sum(w, axis=0)
        probs = tl.where(denom > 0.0, w / denom, 0.0)
        cum_before = tl.cumsum(probs, axis=0) - probs
        remove = valid_rank & (rank > 0) & (cum_before >= TOP_P)
        sorted_vocab_id = tl.load(Ids_ptr + sorted_pos, mask=valid_rank, other=0)
        tl.store(X_ptr + row * XS + sorted_vocab_id, -1e30, mask=remove)


def temperature_from_env(name):
    value = config.get_float(name)
    if value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


def top_p_from_env(name):
    value = temperature_from_env(name)
    if value > 1:
        raise ValueError(f'{name} must be in (0, 1]')
    return value


def phase_after_token(state, token):
    """Device-only phase after one conditioning token; does not commit state."""
    return (state | (token == st.THOUGHT_START_ID)) & ~(
        (token == st.THOUGHT_END_ID) | (token == st.ACTION_START_ID) |
        (token == st.ACTION_END_ID) | (token == st.IM_END_ID))


def _as_triton_ptr_arg(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int8) if t.dtype == torch.bool else t


def scale_target(logits, tokens, state, reasoning_temperature, action_temperature,
                 reasoning_top_p=1.0, action_top_p=1.0, preserve_zero_mass=False,
                 action_token_ids=None):
    if state.is_cuda and tokens.is_cuda and tokens.numel() == 4:
        tok_flat = tokens.reshape(4).contiguous()
        phases = torch.empty(4, dtype=torch.bool, device=tokens.device)
        _phase_4_kernel[(1,)](_as_triton_ptr_arg(state), tok_flat, phases.view(torch.int8))
    else:
        phase = state.reshape(())
        phases = []
        for token in tokens.reshape(-1).unbind():
            phase = phase_after_token(phase, token)
            phases.append(phase)
        phases = torch.stack(phases)

    if reasoning_temperature == 1.0 and action_temperature == 1.0:
        if logits.dtype == torch.float32 and reasoning_top_p >= 1.0 and action_top_p >= 1.0:
            return logits, phases
        scaled = logits.to(torch.float32, copy=True)
    elif logits.is_cuda and logits.is_contiguous() and logits.ndim == 2 and logits.shape[0] == 4:
        n_cols = logits.shape[1]
        scaled = torch.empty((4, n_cols), dtype=torch.float32, device=logits.device)
        BLOCK = 1024
        _scale_by_phase_kernel[(4, triton.cdiv(n_cols, BLOCK))](
            logits, phases.view(torch.int8), scaled,
            n_cols, float(reasoning_temperature), float(action_temperature),
            BLOCK=BLOCK, PRESERVE_ZERO_MASS=bool(preserve_zero_mass),
            num_warps=8,
        )
    else:
        temperatures = torch.where(phases, reasoning_temperature, action_temperature)
        scaled = logits / temperatures[:, None]
        if preserve_zero_mass:
            scaled = scaled.masked_fill(logits == -1e30, -1e30)
    if reasoning_top_p < 1.0 or action_top_p < 1.0:
        use_sparse_action = (
            action_top_p < 1.0
            and action_token_ids is not None
            and scaled.is_cuda
            and scaled.ndim == 2
            and 0 < int(action_token_ids.numel()) <= 4096
        )
        if use_sparse_action:
            # Handle reasoning rows with action_top_p=1.0 so the full-vocab radix
            # filter skips inactive action rows completely, then apply exact FP32
            # top-p in registers over only the <=475-token non-thought union.
            if reasoning_top_p < 1.0:
                use_bf16_hist = (
                    _TOP_P_IMPL == 'bf16_histogram'
                    or (_TOP_P_IMPL == 'auto' and scaled.shape[-1] > 4096)
                )
                if use_bf16_hist:
                    from sash.kernels.phase_bf16_top_p import filter_bf16_top_p_
                    ws = _get_bf16_hist_workspace(scaled.shape[0], scaled.shape[1], scaled.device)
                    filter_bf16_top_p_(scaled, logits.bfloat16(), phases, reasoning_top_p,
                                       workspace=ws, action_top_p=1.0)
                else:
                    if (_TOP_P_IMPL == 'segmented' and scaled.dtype == torch.float32
                            and scaled.shape[-1] > 4096):
                        from sash.kernels.phase_segmented_sort import sort_reasoning_rows
                        ordered, indices = sort_reasoning_rows(scaled, phases)
                    else:
                        ordered, indices = scaled.sort(dim=-1, descending=True)
                    probabilities = ordered.softmax(dim=-1)
                    remove_sorted = (probabilities.cumsum(dim=-1) - probabilities) >= float(reasoning_top_p)
                    remove_sorted[:, 0] = False
                    remove = torch.zeros_like(remove_sorted).scatter(1, indices, remove_sorted)
                    scaled = scaled.masked_fill(remove & phases[:, None], -1e30)
            u = int(action_token_ids.numel())
            block = max(2, triton.next_power_of_2(u))
            _sparse_action_top_p_kernel[(scaled.shape[0],)](
                scaled, phases.view(torch.int8), action_token_ids,
                scaled.stride(0),
                U=u, BLOCK=block, TOP_P=float(action_top_p),
                num_warps=4,
            )
            return scaled, phases
        use_bf16_hist = (
            _TOP_P_IMPL == 'bf16_histogram'
            or (_TOP_P_IMPL == 'auto' and scaled.is_cuda and scaled.ndim == 2
                and scaled.shape[-1] > 4096)
        )
        if use_bf16_hist:
            # Fast BF16 weighted-radix nucleus filtering: skips inactive rows
            # completely (0.025 ms on action vs 0.63 ms for full-vocab sort) and
            # runs in 0.08 ms on reasoning without a 248K sort.
            from sash.kernels.phase_bf16_top_p import filter_bf16_top_p_
            ws = _get_bf16_hist_workspace(scaled.shape[0], scaled.shape[1], scaled.device)
            filter_bf16_top_p_(scaled, logits.bfloat16(), phases, reasoning_top_p,
                               workspace=ws, action_top_p=action_top_p)
            return scaled, phases
        # Retain the first token crossing p, with at least one token per row.
        # Filter AFTER temperature scaling. Inactive phases (top_p >= 1.0) remain
        # bit-for-bit intact.
        # PyTorch's <=4096 CUDA small-sort path may use unstable tie ordering.
        # Keep that path unchanged; the full model vocabulary uses its stable
        # segmented sort, matching CUB's stable descending ordering.
        if (_TOP_P_IMPL == 'segmented' and action_top_p >= 1.0 and scaled.is_cuda
                and scaled.dtype == torch.float32 and scaled.shape[-1] > 4096):
            from sash.kernels.phase_segmented_sort import sort_reasoning_rows
            ordered, indices = sort_reasoning_rows(scaled, phases)
        else:
            ordered, indices = scaled.sort(dim=-1, descending=True)
        probabilities = ordered.softmax(dim=-1)
        row_top_p = torch.where(phases, float(reasoning_top_p), float(action_top_p)).to(probabilities.dtype)
        active = (phases if action_top_p >= 1.0
                  else (~phases if reasoning_top_p >= 1.0 else torch.ones_like(phases)))
        remove_sorted = (probabilities.cumsum(dim=-1) - probabilities) >= row_top_p[:, None]
        remove_sorted[:, 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(1, indices, remove_sorted)
        # Finite sentinel avoids all--inf chunks in the exact sampler's prefix
        # logsumexp. Its float32 probability underflows to exactly zero.
        scaled = scaled.masked_fill(remove & active[:, None], -1e30)
    return scaled, phases


def commit_verified_phase(state, phases, accepts):
    # Slot k follows confirm + k accepted drafts. The sampled correction/bonus
    # becomes next step's confirm and is processed exactly once on that step.
    if (state.is_cuda and phases.is_cuda and accepts.is_cuda
            and state.dtype == torch.bool and phases.dtype == torch.bool
            and accepts.numel() == 3 and phases.numel() == 4
            and accepts.is_contiguous() and phases.is_contiguous()):
        _commit_phase_4_kernel[(1,)](
            state.view(torch.int8), phases.view(torch.int8), _as_triton_ptr_arg(accepts)
        )
        return
    count = accepts.to(torch.int64).cumprod(0).sum().reshape(1)
    state.copy_(phases.gather(0, count).reshape_as(state))
