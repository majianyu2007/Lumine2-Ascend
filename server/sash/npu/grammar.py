"""NPU Action Grammar, Sparse Action Head, and Exact Speculative Sampling.

Reuses sash.protocol.action_grammar (the exact ByteLevel BPE DFA) while running
compact ~475-token sparse projection in FRACTAL_NZ FP16 during action decoding
(520x smaller than the full 248,320-row lm_head) and full-vocab sampling during
free-text reasoning.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch

from sash import config
from sash import special_tokens as st
from sash.protocol.action_grammar import INVALID, CompiledGrammar, build_from_tokenizer
from sash.npu.ops import to_nz_weight, nz_linear


def apply_top_p_probs_cpu(logits_f32_cpu: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Exact FP32 temperature + top-p on a small 1D CPU tensor (e.g. 475 action tokens).

    Zero NPU kernel launches and zero host-device sync stalls (~10 us on CPU).
    """
    x = logits_f32_cpu
    if temperature != 1.0:
        valid = x > -1e29
        x = torch.where(valid, x / float(temperature), x)
    mx = float(x.max().item())
    if not math.isfinite(mx) or mx <= -1e29:
        p = torch.zeros_like(x)
        p[0] = 1.0
        return p
    probs = torch.softmax(x - mx, dim=-1)
    if top_p < 1.0 and probs.numel() > 1:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        remove_sorted = (cdf - sorted_p) >= float(top_p)
        remove_sorted[0] = False
        if bool(remove_sorted.any()):
            sorted_p = sorted_p.masked_fill(remove_sorted, 0.0)
            s = float(sorted_p.sum().item())
            if s > 1e-30:
                sorted_p = sorted_p / s
            probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_p)
    return probs


def sample_from_probs_cpu(probs_cpu: torch.Tensor) -> int:
    """Sample a single index from a 1D FP32 CPU probability vector (~5 us)."""
    n = probs_cpu.numel()
    if n <= 1:
        return 0
    pc = probs_cpu.clamp(min=0.0)
    s = float(pc.sum().item())
    if not math.isfinite(s) or s <= 0.0:
        return int(pc.argmax().item())
    return int(torch.multinomial(pc, num_samples=1).item())


def apply_top_p_probs(logits_f32: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Convert FP32 1D logits -> exact FP32 probability vector with temperature & top-p."""
    x = logits_f32
    if temperature != 1.0:
        valid = x > -1e29
        x = torch.where(valid, x / float(temperature), x)
    # Guard against all -inf / -1e30 rows (single scalar sync)
    mx = x.max()
    mx_val = float(mx.item())
    if not math.isfinite(mx_val) or mx_val <= -1e29:
        p = torch.zeros_like(x)
        p[0] = 1.0
        return p
    probs = torch.softmax(x - mx, dim=-1)
    if top_p < 1.0 and probs.numel() > 1:
        # Exact fast-path for full 248K vocab: check top-512 first; if cumulative
        # probability already reaches top_p (almost always true), avoid sorting 248K elements!
        if probs.numel() > 4096:
            k_fast = min(512, probs.numel())
            top_vals, top_idx = torch.topk(probs, k=k_fast, sorted=True)
            cdf_fast = torch.cumsum(top_vals, dim=-1)
            if float(cdf_fast[-1].item()) >= float(top_p):
                remove_fast = (cdf_fast - top_vals) >= float(top_p)
                remove_fast[0] = False
                kept = top_vals.masked_fill(remove_fast, 0.0)
                kept = kept / kept.sum().clamp(min=1e-30)
                out_p = torch.zeros_like(probs)
                out_p.scatter_(0, top_idx, kept)
                return out_p
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        remove_sorted = (cdf - sorted_p) >= float(top_p)
        remove_sorted[0] = False
        if bool(remove_sorted.any().item()):
            sorted_p = sorted_p.masked_fill(remove_sorted, 0.0)
            sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-30)
            probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_p)
    return probs


def sample_from_probs(probs: torch.Tensor) -> int:
    """Sample a single index from a 1D FP32 probability vector.

    Uses exact 2-level hierarchical block sampling (block size 512; 248,320 = 485 * 512)
    on large vocabularies so Ascend 910 avoids the slow 6.5 ms aclnnMultinomial(248K)
    kernel while remaining 100% mathematically identical to torch.multinomial(probs, 1).
    """
    n = probs.numel()
    if n <= 1:
        return 0
    if n <= 4096:
        pc = probs.detach().cpu().clamp_(min=0.0)
        s = float(pc.sum().item())
        if not math.isfinite(s) or s <= 0.0:
            return int(pc.argmax().item())
        return int(torch.multinomial(pc, num_samples=1).item())
    blk = 512
    rem = n % blk
    if rem:
        p2 = torch.nn.functional.pad(probs, (0, blk - rem)).view(-1, blk)
    else:
        p2 = probs.view(-1, blk)
    bp = p2.sum(dim=-1).detach().cpu().clamp_(min=0.0)
    s = float(bp.sum().item())
    if not math.isfinite(s) or s <= 0.0:
        return int(probs.argmax().item())
    b = int(torch.multinomial(bp, num_samples=1).item())
    row = p2[b].detach().cpu().clamp_(min=0.0)
    rs = float(row.sum().item())
    if not math.isfinite(rs) or rs <= 0.0:
        return min(b * blk + int(row.argmax().item()), n - 1)
    j = int(torch.multinomial(row, num_samples=1).item())
    return min(b * blk + j, n - 1)


class NpuActionGrammar:
    """Ascend NPU action grammar with compact sparse lm_head for all non-thought states."""

    def __init__(self, compiled: CompiledGrammar, device: str | torch.device, lm_weight_cpu: torch.Tensor | None = None):
        self.compiled = compiled
        self.device = torch.device(device)
        self.vocab: int = compiled.vocab_size
        self.num_states: int = len(compiled.transitions)
        self.thought: int = compiled.thought_state
        self.initial_state_int: int = compiled.initial_state
        self.fallback: int = int(compiled.metadata["marker_ids"][st.ACTION_END])

        self._state_int: int = self.initial_state_int
        # Scalar telemetry tensors live on CPU (never consumed by NPU kernels) to avoid
        # NPU fill_ kernel launches and D2H .item() pipeline stalls on every decode step.
        self.state = torch.full((), self.initial_state_int, dtype=torch.int32)
        self.invalid_commit = torch.zeros((), dtype=torch.bool)
        self.initial = torch.full((1,), self.initial_state_int, dtype=torch.int32)

        # Complete sorted union of tokens legal from ANY non-thought state
        # (initial, expect_action, action, done, closed, tail, fallback).
        # Typically ~475 tokens out of 248,320!
        self.compact_ids_cpu = compiled.token_ids.astype("int64").copy()
        self.compact_k: int = int(len(self.compact_ids_cpu))
        self.non_thought_ids = torch.as_tensor(self.compact_ids_cpu, dtype=torch.long, device=self.device)
        self.ids = self.non_thought_ids

        # Map global vocab id -> compact index (-1 if not in non-thought union)
        self.vocab_to_compact_cpu = compiled.token_to_column.copy()
        self.fallback_compact_idx: int = int(self.vocab_to_compact_cpu[self.fallback])

        # Precompute legal boolean mask [num_states, compact_k] on both device & CPU (~40 KB)
        legal_compact = compiled.transitions >= 0  # [S, K] bool
        self.legal_compact_cpu = torch.as_tensor(legal_compact.copy(), dtype=torch.bool)
        self.legal_compact_dev = self.legal_compact_cpu.to(self.device)

        # Initial-state legal token IDs (typically 2: action_start, thought_start)
        init_cols = (compiled.transitions[self.initial_state_int] >= 0).nonzero()[0]
        self.initial_ids = torch.as_tensor(
            compiled.token_ids[init_cols].copy(), dtype=torch.long, device=self.device
        )

        # For thought state: ordinary tokens + thought_end are legal
        thought_legal = compiled.allowed_token_mask(self.thought)
        self.thought_legal_dev = torch.as_tensor(thought_legal.copy(), dtype=torch.bool, device=self.device)

        # Sparse FRACTAL_NZ lm_head for non-thought states (padded to multiple of 16)
        self.sparse_head: bool = bool(config.get_bool("GRAMMAR_SPARSE_HEAD")) and (lm_weight_cpu is not None)
        self.short_lm_nz: torch.Tensor | None = None
        if self.sparse_head and lm_weight_cpu is not None:
            idx_t = torch.as_tensor(self.compact_ids_cpu, dtype=torch.long)
            w_sub = lm_weight_cpu.index_select(0, idx_t).to(torch.float16)  # [K, H]
            pad_k = ((self.compact_k + 15) // 16) * 16 - self.compact_k
            if pad_k > 0:
                w_sub = torch.cat([w_sub, torch.zeros((pad_k, w_sub.shape[1]), dtype=torch.float16)], dim=0)
            self.short_lm_nz = to_nz_weight(w_sub, self.device)

    @property
    def state_int(self) -> int:
        return self._state_int

    def set_state_int(self, new_state: int) -> None:
        self._state_int = int(new_state)
        self.state.fill_(self._state_int)

    def reset(self) -> None:
        self._state_int = self.initial_state_int
        self.state.fill_(self.initial_state_int)
        self.invalid_commit.zero_()

    def next_state(self, state: int, token_id: int) -> int:
        return self.compiled.next_state(state, int(token_id))

    def scan_cpu(self, token_ids: list[int], start_state: int | None = None) -> list[int]:
        s = self._state_int if start_state is None else int(start_state)
        out = []
        for tid in token_ids:
            s = self.compiled.next_state(s, int(tid))
            out.append(s)
        return out

    def mask(self, logits: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """Full-vocab mask interface compatible with sash.server._sample_first_token."""
        orig_shape = logits.shape
        flat = logits.reshape(-1, self.vocab).float()
        state_list = [int(x) for x in states.reshape(-1).tolist()]
        out = torch.full_like(flat, -1e30)
        for r, s in enumerate(state_list):
            if s == self.thought:
                out[r] = torch.where(self.thought_legal_dev, flat[r], -1e30)
            elif 0 <= s < self.num_states:
                allowed = self.legal_compact_dev[s]
                valid_ids = self.non_thought_ids[allowed]
                if valid_ids.numel() > 0:
                    out[r, valid_ids] = flat[r, valid_ids]
                else:
                    out[r, self.fallback] = 0.0
            else:
                out[r, self.fallback] = 0.0
        return out.reshape(orig_shape)

    def project_compact(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden [..., H] -> compact non-thought logits [..., compact_k] FP32."""
        assert self.short_lm_nz is not None
        out = nz_linear(hidden, self.short_lm_nz)[..., : self.compact_k]
        return out.float()

    def mask_compact_row_cpu(self, compact_logits_cpu_f32: torch.Tensor, state: int) -> torch.Tensor:
        """Mask a 1D [compact_k] FP32 CPU logit row for a non-thought state (~2 us)."""
        if 0 <= state < self.num_states and state != self.thought:
            allowed = self.legal_compact_cpu[state]
            masked = torch.where(allowed, compact_logits_cpu_f32, -1e30)
            if not bool(allowed.any()):
                masked[self.fallback_compact_idx] = 0.0
            return masked
        out = torch.full_like(compact_logits_cpu_f32, -1e30)
        out[self.fallback_compact_idx] = 0.0
        return out

    def mask_compact_row(self, compact_logits_f32: torch.Tensor, state: int) -> torch.Tensor:
        """Mask a 1D [compact_k] FP32 logit row for a non-thought state."""
        if 0 <= state < self.num_states and state != self.thought:
            allowed = self.legal_compact_dev[state]
            masked = torch.where(allowed, compact_logits_f32, -1e30)
            if not allowed.any():
                masked[self.fallback_compact_idx] = 0.0
            return masked
        # Invalid/trap state -> deterministic fallback to action_end
        out = torch.full_like(compact_logits_f32, -1e30)
        out[self.fallback_compact_idx] = 0.0
        return out

    def mask_full_row(self, full_logits_f32: torch.Tensor, state: int) -> torch.Tensor:
        """Mask a 1D [vocab] FP32 logit row for any grammar state (including thought)."""
        if state == self.thought:
            return torch.where(self.thought_legal_dev, full_logits_f32, -1e30)
        out = torch.full_like(full_logits_f32, -1e30)
        if 0 <= state < self.num_states:
            allowed = self.legal_compact_dev[state]
            valid_ids = self.non_thought_ids[allowed]
            if valid_ids.numel() > 0:
                out[valid_ids] = full_logits_f32[valid_ids]
                return out
        out[self.fallback] = 0.0
        return out


def make_npu_grammar(model_path: str | Path, vocab: int, lm_weight_cpu: torch.Tensor | None, device: str | torch.device) -> NpuActionGrammar:
    from sash.npu.processor import Qwen35Tokenizer
    tokenizer = Qwen35Tokenizer(Path(model_path))
    table = build_from_tokenizer(tokenizer, vocab_size=vocab)
    print(
        "[NPU Action grammar] "
        + json.dumps(
            {k: table.metadata[k] for k in ("state_count", "column_count", "action_union_count", "policy", "tokenizer_sha256")}
        ),
        flush=True,
    )
    return NpuActionGrammar(table, device=device, lm_weight_cpu=lm_weight_cpu)
