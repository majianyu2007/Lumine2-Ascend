"""Shared model action protocol for all game evaluators (no runtime dependencies)."""

import re

# Timing contract shared with every prompt in prompts: the model sees
# one frame every 1 / OBS_FPS seconds (200 ms) and answers with NUM_CHUNK action
# slices of 1 / ACTION_FPS seconds (33 ms) each. Change the prompts together
# with these values.
OBS_FPS = 5
ACTION_FPS = 30
NUM_CHUNK = ACTION_FPS // OBS_FPS


def empty_action_batch():
    """Return independent keyboard lists for every frame and every call."""
    return [((0, 0, 0), []) for _ in range(NUM_CHUNK)]


FORMAT_MAPPING = {
    'LB': 'LMB',
    'RB': 'RMB',
    'MB': 'MMB',
    'Zero': '0',
    'One': '1',
    'Two': '2',
    'Three': '3',
    'Four': '4',
    'Five': '5',
    'Six': '6',
    'Seven': '7',
    'Eight': '8',
    'Nine': '9',
    'A': 'a',
    'B': 'b',
    'C': 'c',
    'D': 'd',
    'E': 'e',
    'F': 'f',
    'G': 'g',
    'H': 'h',
    'I': 'i',
    'J': 'j',
    'K': 'k',
    'L': 'l',
    'M': 'm',
    'N': 'n',
    'O': 'o',
    'P': 'p',
    'Q': 'q',
    'R': 'r',
    'S': 's',
    'T': 't',
    'U': 'u',
    'V': 'v',
    'W': 'w',
    'X': 'x',
    'Y': 'y',
    'Z': 'z',
    'F1': 'f1',
    'F2': 'f2',
    'F3': 'f3',
    'F4': 'f4',
    'F5': 'f5',
    'F6': 'f6',
    'F7': 'f7',
    'F8': 'f8',
    'F9': 'f9',
    'F10': 'f10',
    'F11': 'f11',
    'F12': 'f12',
    'Caps': 'capslock',
    'Esc': 'esc',
    'Escape': 'esc',
    'Alt': 'alt',
    'Ctrl': 'ctrl',
    'Shift': 'shift',
    'LALT': 'alt',
    'LCTRL': 'ctrl',
    'LSHIFT': 'shift',
    'RAlt': 'altright',
    'RCtrl': 'ctrlright',
    'RShift': 'shiftright',
    'Space': 'space',
    'Tab': 'tab',
    'Backspace': 'backspace',
    'Enter': 'enter',
    'PrintScreen': 'printscreen',
    'Insert': 'insert',
    'Delete': 'delete',
    'PageUp': 'pageup',
    'PageDown': 'pagedown',
    'End': 'end',
    'Home': 'home',
    'Left': 'left',
    'Up': 'up',
    'Right': 'right',
    'Down': 'down',
    ';': ';',
    '=': '=',
    ',': ',',
    '-': '-',
    '.': '.',
    '/': '/',
    '`': '`',
    '[': '[',
    '\\': '\\',
    ']': ']',
    "'": "'",
}


def split_evenly(total, chunk_count):
    """Split a signed integer total into chunk_count parts that sum to it exactly.

    The remainder goes one unit at a time to the first slices, e.g. 100 over 6
    is [17, 17, 17, 17, 16, 16] and -5 over 6 is [-1, -1, -1, -1, -1, 0].
    """
    base, remainder = divmod(abs(total), chunk_count)
    direction = 1 if total >= 0 else -1
    return [direction * (base + (index < remainder)) for index in range(chunk_count)]


def _strip_qwen_thinking(text):
    """Remove Qwen's native thinking channel from a custom-protocol reply."""
    # A non-thinking Qwen chat template still prefills an empty think block.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Be defensive with replies produced by the old template, which can have
    # an opening tag without a closing tag before our action token.  Everything
    # after that tag is native Qwen reasoning, not a custom thought.
    if "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    return text.replace("</think>", "")


# Protocol values describe the total movement across a six-frame batch.
MAX_MOUSE_DELTA = 10_000
MAX_WHEEL_DELTA = 120

_START = "<|action_start|>"
_SEPARATOR = "<|action_sep|>"
_END = "<|action_end|>"
_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_KEY_NAMES = {name.casefold(): canonical for name, canonical in FORMAT_MAPPING.items()}
_KEY_NAMES.update({canonical.casefold(): canonical for canonical in FORMAT_MAPPING.values()})


def _mouse_components(text):
    tokens = text.split()
    if len(tokens) != 3 or any(_INTEGER.fullmatch(token) is None for token in tokens):
        raise ValueError("Mouse action must contain exactly three integers: dx dy wheel")
    try:
        values = tuple(int(token) for token in tokens)
    except ValueError as exc:
        raise ValueError("Mouse action contains an invalid integer") from exc
    for name, value, limit in zip(("dx", "dy", "wheel"), values,
                                  (MAX_MOUSE_DELTA, MAX_MOUSE_DELTA, MAX_WHEEL_DELTA)):
        if abs(value) > limit:
            raise ValueError(f"Mouse {name} must be between {-limit} and {limit}")
    return values


def _mouse_slices(values, scroll_chunks):
    """Spread dx/dy over all NUM_CHUNK slices and the wheel over the given slices.

    Both totals are preserved exactly. X/Y keep moving through slices the model
    left without keys, so the batch timing does not depend on the slice count.
    """
    dx, dy, wheel = values
    scrolls = split_evenly(wheel, scroll_chunks) + [0] * (NUM_CHUNK - scroll_chunks)
    return list(zip(split_evenly(dx, NUM_CHUNK), split_evenly(dy, NUM_CHUNK), scrolls))


def canonical_key(name):
    """Map a protocol key name (case-insensitive, e.g. "W" or "Shift") to its input name."""
    canonical = _KEY_NAMES.get(name.casefold())
    if canonical is None:
        raise ValueError(f"Unsupported action key: {name!r}")
    return canonical


def parse_keyboard(keyboard):
    return [canonical_key(name) for name in keyboard.split()]


def parse_output(raw_string):
    """Return a thought and six safe action slices, or raise ``ValueError``.

    Only <|action_sep|> separates slices; the old semicolon dialect is rejected.
    One through six keyboard slices are accepted; missing slices press no keys
    but still move the mouse, so dx/dy totals are executed exactly.
    Extra slices, multiple action blocks, incomplete blocks, and trailing text
    are rejected instead of being silently interpreted as keyboard input.
    """
    if not isinstance(raw_string, str):
        raise ValueError("Model output must be a string")
    if raw_string.count(_START) != 1 or raw_string.count(_END) != 1:
        raise ValueError("Model output must contain exactly one complete action block")
    thought, _, remainder = raw_string.partition(_START)
    body, end_marker, trailing = remainder.partition(_END)
    if not end_marker or trailing.strip():
        raise ValueError("Action block must end with <|action_end|> and no trailing text")
    parts = body.split(_SEPARATOR)
    slices = parts[1:]
    if not 1 <= len(slices) <= NUM_CHUNK:
        raise ValueError(f"Action block must contain between 1 and {NUM_CHUNK} keyboard slices")

    mouse_values = _mouse_components(parts[0])
    # Missing keyboard slices press nothing, but still carry their share of
    # the X/Y movement so the batch total is executed in full.
    keyboards = [parse_keyboard(keyboard) for keyboard in slices]
    keyboards.extend([] for _ in range(NUM_CHUNK - len(keyboards)))
    actions = list(zip(_mouse_slices(mouse_values, len(slices)), keyboards))

    thought = (_strip_qwen_thinking(thought)
               .replace("<|im_start|>", "")
               .replace("<|thought_start|>", "")
               .replace("<|thought_end|>", "")
               .strip())
    return thought, actions
