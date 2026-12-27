"""Pure-stdlib frame resolution parser shared by CLI and inference."""

MAX_FRAME_WIDTH = 1920
MAX_FRAME_HEIGHT = 1080
DEFAULT_FRAME_SIZE = "1280x720"


def parse_frame_size(spec):
    """Parse 'WxH' (e.g. '1280x720', '960x540') or 'auto', clamped to 1920x1080 max."""
    if not spec:
        return (1280, 720)
    raw = str(spec).strip().lower()
    if raw == "auto":
        return None
    if "x" not in raw:
        raise ValueError(f"Invalid frame size {spec!r}; expected WxH (e.g. 1280x720) or 'auto'")
    w_str, h_str = raw.split("x", 1)
    w, h = int(w_str), int(h_str)
    if w < 160 or h < 90:
        raise ValueError(f"Frame size {w}x{h} is too small (minimum 160x90)")
    return (min(w, MAX_FRAME_WIDTH), min(h, MAX_FRAME_HEIGHT))
