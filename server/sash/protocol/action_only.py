"""Explicit action-only decoding policy; no model, process or HTTP side effects.

The tensor switch is read inside the captured CUDA graph. Only the verified
target distribution is constrained; draft-vocabulary selection and temperatures
remain unchanged. Draft proposals are not assistant output.
"""
from sash.special_tokens import (
    ACTION_END,
    ACTION_START,
    ACTION_START_ID,
    IM_END,
    THINK_END,
    THINK_END_ID,
    THINK_START,
    THINK_START_ID,
    THOUGHT_END,
    THOUGHT_END_ID,
    THOUGHT_START,
    THOUGHT_START_ID,
)

PROTOCOL_VERSION = "action_only_v1"
FORBIDDEN_MARKERS = (THINK_START, THINK_END, THOUGHT_START, THOUGHT_END)
FORBIDDEN_IDS = (THINK_START_ID, THINK_END_ID, THOUGHT_START_ID, THOUGHT_END_ID)
ZERO_MASS_LOGIT = -1e30


class ActionOnlyViolation(ValueError):
    pass


def parse_action_only(body):
    if not isinstance(body, dict):
        raise ValueError("Chat completion body must be an object")
    value = body.get("action_only", False)
    if type(value) is not bool:
        raise ValueError("action_only must be a JSON boolean")
    return value


def validate_clean_history(history):
    # Only assistant replies count: the system prompt describes both output
    # modes, and user screenshots/instructions are not assistant reasoning.
    for item in history:
        if item.get("role") != "assistant":
            continue
        content = item.get("content")
        if (not isinstance(content, str) or not content.startswith(ACTION_START)
                or any(marker in content for marker in FORBIDDEN_MARKERS)):
            raise ActionOnlyViolation("Reset is required before action-only decoding: assistant history is not action-only")


def validated_decoder_policy(requested, tokens, reply, *, allow_truncated: bool = False):
    if type(requested) is not bool:
        raise ValueError("Action-only policy selection must be boolean")
    if not requested:
        return None
    if (not tokens or tokens[0] != ACTION_START_ID
            or any(token in FORBIDDEN_IDS for token in tokens)
            or not isinstance(reply, str) or not reply.startswith(ACTION_START)
            or any(marker in reply for marker in FORBIDDEN_MARKERS)
            or reply.count(ACTION_START) != 1):
        raise ActionOnlyViolation("Action-only decode produced a forbidden marker or invalid action envelope")
    end_count = reply.count(ACTION_END)
    if allow_truncated:
        if end_count > 1:
            raise ActionOnlyViolation("Action-only decode produced a forbidden marker or invalid action envelope")
        if end_count == 1:
            tail = reply.split(ACTION_END, 1)[1].strip()
            if tail not in ("", IM_END):
                raise ActionOnlyViolation("Action-only decode produced text after its action envelope")
    else:
        if end_count != 1:
            raise ActionOnlyViolation("Action-only decode produced a forbidden marker or invalid action envelope")
        tail = reply.split(ACTION_END, 1)[1].strip()
        if tail not in ("", IM_END):
            raise ActionOnlyViolation("Action-only decode produced text after its action envelope")
    return {"protocol_version": PROTOCOL_VERSION, "action_only_requested": True,
            "action_only_effective": True, "opening_marker": ACTION_START,
            "reasoning_tokens_generated": 0}


def mask_reasoning_logits(logits, enabled, forbidden_ids):
    """In-place target mask with a graph-safe per-request scalar switch.

    Apply before nucleus/temperature transforms and again afterwards. The second
    mask preserves the sampler's finite exact-zero sentinel for any temperature.
    False writes the original values back bit-for-bit and consumes no RNG.
    """
    import torch
    if logits.dtype != torch.float32 or enabled.dtype != torch.bool or enabled.numel() != 1:
        raise ValueError("Action-only target masking requires float32 logits and one boolean device switch")
    values = logits.index_select(-1, forbidden_ids)
    masked = torch.where(enabled, torch.full_like(values, ZERO_MASS_LOGIT), values)
    logits.index_copy_(-1, forbidden_ids, masked)
    return logits
