"""Shared action protocol validation (zero runtime dependencies)."""

import re

from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START, IM_END, THOUGHT_END, THOUGHT_START

NUM_CHUNK = 6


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


def split_scroll(wheel, chunk_count):
    """Distribute discrete wheel clicks without dropping fractional chunks."""
    clicks, remainder = divmod(abs(wheel), chunk_count)
    direction = 1 if wheel >= 0 else -1
    return [direction * (clicks + (index < remainder)) for index in range(chunk_count)]


def _strip_qwen_thinking(text):
    """Remove native thinking tags from a custom-protocol reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    return text.replace("</think>", "")


# Protocol values describe the total movement across a six-frame batch.
MAX_MOUSE_DELTA = 10_000
MAX_WHEEL_DELTA = 120

_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_KEY_NAMES = {name.casefold(): canonical for name, canonical in FORMAT_MAPPING.items()}
_KEY_NAMES.update({canonical.casefold(): canonical for canonical in FORMAT_MAPPING.values()})


def _mouse_components(text, *, max_mouse_delta=MAX_MOUSE_DELTA, max_wheel_delta=MAX_WHEEL_DELTA):
    tokens = text.split()
    if len(tokens) != 3 or any(_INTEGER.fullmatch(token) is None for token in tokens):
        raise ValueError("Mouse action must contain exactly three integers: dx dy wheel")
    try:
        values = tuple(int(token) for token in tokens)
    except ValueError as exc:
        raise ValueError("Mouse action contains an invalid integer") from exc
    for name, value, limit in zip(("dx", "dy", "wheel"), values,
                                  (max_mouse_delta, max_mouse_delta, max_wheel_delta)):
        if abs(value) > limit:
            raise ValueError(f"Mouse {name} must be between {-limit} and {limit}")
    return values


def _mouse_slices(values, movement_chunks, scroll_chunks):
    mouse_xy = tuple((1 if value >= 0 else -1) * (abs(value) // movement_chunks)
                     for value in values[:2])
    return [(*mouse_xy, scroll) for scroll in split_scroll(values[2], scroll_chunks)]


def parse_keyboard(keyboard):
    keys = []
    for name in keyboard.split():
        canonical = _KEY_NAMES.get(name.casefold())
        if canonical is None:
            raise ValueError(f"Unsupported action key: {name!r}")
        keys.append(canonical)
    return keys


def parse_output(raw_string, *, max_mouse_delta=MAX_MOUSE_DELTA, max_wheel_delta=MAX_WHEEL_DELTA):
    """Return a thought and six safe action slices, or raise ``ValueError``.

    Only <|action_sep|> separates slices. One through six keyboard slices are
    accepted; missing slices become no-ops. Extra slices, multiple action blocks,
    incomplete blocks, out-of-range deltas, unknown keys, and trailing text are
    rejected instead of being silently interpreted as keyboard input.
    """
    if not isinstance(raw_string, str):
        raise ValueError("Model output must be a string")
    if raw_string.count(ACTION_START) != 1 or raw_string.count(ACTION_END) != 1:
        raise ValueError("Model output must contain exactly one complete action block")
    thought, _, remainder = raw_string.partition(ACTION_START)
    body, end_marker, trailing = remainder.partition(ACTION_END)
    if not end_marker or trailing.strip():
        raise ValueError("Action block must end with <|action_end|> and no trailing text")
    parts = body.split(ACTION_SEP)
    slices = parts[1:]
    if not 1 <= len(slices) <= NUM_CHUNK:
        raise ValueError(f"Action block must contain between 1 and {NUM_CHUNK} keyboard slices")

    mouse_values = _mouse_components(
        parts[0], max_mouse_delta=max_mouse_delta, max_wheel_delta=max_wheel_delta,
    )
    mouse_slices = _mouse_slices(mouse_values, NUM_CHUNK, len(slices))
    actions = []
    for keyboard, mouse in zip(slices, mouse_slices):
        actions.append((mouse, parse_keyboard(keyboard)))
    actions.extend(((0, 0, 0), []) for _ in range(NUM_CHUNK - len(actions)))

    thought = (_strip_qwen_thinking(thought)
               .replace("<|im_start|>", "")
               .replace(THOUGHT_START, "")
               .replace(THOUGHT_END, "")
               .strip())
    return thought, actions


def validate_action_reply(reply, *, max_mouse_delta=MAX_MOUSE_DELTA, max_wheel_delta=MAX_WHEEL_DELTA):
    """Validate the action contract before publishing a reply.

    The server retains its final chat envelope token; clients receive content
    without that token. Do not repair or truncate malformed actions.
    """
    parse_output(
        reply.removesuffix(IM_END),
        max_mouse_delta=max_mouse_delta,
        max_wheel_delta=max_wheel_delta,
    )
