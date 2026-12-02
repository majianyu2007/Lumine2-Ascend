"""Special tokens of the model's tokenizer: the one place their IDs are written.

Decoding, grammar, metrics and kernels compare raw token IDs on the hot path,
so the IDs are constants rather than tokenizer lookups. validate() checks them
against the loaded tokenizer at startup, so a mismatched checkpoint fails
before serving instead of producing wrong phase or stop decisions.
"""

IM_END = "<|im_end|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
THINK_START = "<think>"
THINK_END = "</think>"
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
ACTION_SEP = "<|action_sep|>"
THOUGHT_START = "<|thought_start|>"
THOUGHT_END = "<|thought_end|>"

NEWLINE_ID = 198
IM_END_ID = 248046
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
THINK_START_ID = 248068
THINK_END_ID = 248069
ACTION_START_ID = 248077
ACTION_END_ID = 248078
THOUGHT_START_ID = 248080
THOUGHT_END_ID = 248081

# Reasoning phase: <|thought_start|> opens it; any of these closes it.
PHASE_CLOSE_IDS = (THOUGHT_END_ID, ACTION_START_ID, ACTION_END_ID, IM_END_ID)
# A decode stops after either of these.
STOP_IDS = (ACTION_END_ID, IM_END_ID)

_EXPECTED = {
    "\n": NEWLINE_ID,
    IM_END: IM_END_ID,
    VISION_START: VISION_START_ID,
    VISION_END: VISION_END_ID,
    IMAGE_PAD: IMAGE_PAD_ID,
    THINK_START: THINK_START_ID,
    THINK_END: THINK_END_ID,
    ACTION_START: ACTION_START_ID,
    ACTION_END: ACTION_END_ID,
    THOUGHT_START: THOUGHT_START_ID,
    THOUGHT_END: THOUGHT_END_ID,
}


def validate(tokenizer) -> None:
    """Raise if any ID above differs from the loaded tokenizer."""
    wrong = []
    for text, token_id in _EXPECTED.items():
        if text == "\n":
            actual = tokenizer.encode(text, add_special_tokens=False)
            actual = actual[0] if len(actual) == 1 else actual
        else:
            actual = tokenizer.convert_tokens_to_ids(text)
        if actual != token_id:
            wrong.append(f"{text!r}: expected {token_id}, tokenizer has {actual}")
    if wrong:
        raise RuntimeError("Special token IDs differ from the loaded tokenizer: " + "; ".join(wrong))
