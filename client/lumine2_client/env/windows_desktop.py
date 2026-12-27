"""Windows desktop backend: capture, window focus and key state."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
import time

# Windows Graphics Capture needs no consent step, so it starts after the countdown.
CAPTURE_BEFORE_COUNTDOWN = False
# Cap background WGC copies at ~125 Hz (frame age <= 8 ms) to avoid redundant full-frame work
# on 240-360 Hz displays.
MIN_CAPTURE_INTERVAL = 0.008

_MONITOR_DEFAULTTONEAREST = 2
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_user32_pointer_api = None


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _pointer_user32():
    """Return user32 with explicit prototypes for x64-safe pointer confinement."""
    global _user32_pointer_api
    if _user32_pointer_api is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        for name, restype, argtypes in (
            ("IsWindow", wintypes.BOOL, [wintypes.HWND]),
            ("IsWindowVisible", wintypes.BOOL, [wintypes.HWND]),
            ("IsIconic", wintypes.BOOL, [wintypes.HWND]),
            ("GetForegroundWindow", wintypes.HWND, []),
            ("GetClientRect", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
            ("ClientToScreen", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]),
            ("MonitorFromWindow", wintypes.HMONITOR, [wintypes.HWND, wintypes.DWORD]),
            ("GetMonitorInfoW", wintypes.BOOL, [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]),
            ("GetCursorPos", wintypes.BOOL, [ctypes.POINTER(wintypes.POINT)]),
            ("SetCursorPos", wintypes.BOOL, [ctypes.c_int, ctypes.c_int]),
            ("GetClipCursor", wintypes.BOOL, [ctypes.POINTER(wintypes.RECT)]),
            ("ClipCursor", wintypes.BOOL, [ctypes.POINTER(wintypes.RECT)]),
            ("GetSystemMetrics", ctypes.c_int, [ctypes.c_int]),
        ):
            fn = getattr(user32, name)
            fn.restype = restype
            fn.argtypes = argtypes
        _user32_pointer_api = user32
    return _user32_pointer_api


def _rect_tuple(rect):
    return rect.left, rect.top, rect.right, rect.bottom


def _intersect_bounds(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if left >= right or top >= bottom:
        return None
    return left, top, right, bottom


def _rect_within(rect, bounds):
    return (rect.left >= bounds[0] and rect.top >= bounds[1]
            and rect.right <= bounds[2] and rect.bottom <= bounds[3])


def _rect_equals(rect, bounds):
    return _rect_tuple(rect) == bounds


def _inset_bounds(bounds):
    left, top, right, bottom = bounds
    margin = min(8, max(1, min(right - left, bottom - top) // 4))
    inner = (left + margin, top + margin, right - margin, bottom - margin)
    if inner[0] >= inner[2] or inner[1] >= inner[3]:
        return bounds
    return inner


def _client_rect(user32, hwnd):
    """Return visible screen-space (left, top, right, bottom) bounds of the game's client area."""
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        return None
    if (not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd)
            or user32.IsIconic(hwnd)):
        return None
    client = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(client)):
        return None
    if client.right <= client.left or client.bottom <= client.top:
        return None
    top_left = wintypes.POINT(client.left, client.top)
    bottom_right = wintypes.POINT(client.right, client.bottom)
    if (not user32.ClientToScreen(hwnd, ctypes.byref(top_left))
            or not user32.ClientToScreen(hwnd, ctypes.byref(bottom_right))):
        return None
    bounds = (top_left.x, top_left.y, bottom_right.x, bottom_right.y)
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return None
    monitor = user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
    if monitor:
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(_MonitorInfo)
        if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            bounds = _intersect_bounds(bounds, _rect_tuple(info.rcMonitor))
            if bounds is None:
                return None
    return bounds


def _clamp_cursor_to_bounds(user32, bounds, *, center=False):
    left, top, right_excl, bottom_excl = bounds
    right, bottom = right_excl - 1, bottom_excl - 1
    if center:
        return bool(user32.SetCursorPos((left + right) // 2, (top + bottom) // 2))
    pos = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pos)):
        return False
    if left <= pos.x <= right and top <= pos.y <= bottom:
        return False
    return bool(user32.SetCursorPos(min(max(pos.x, left), right), min(max(pos.y, top), bottom)))


def _is_full_virtual_screen(user32, rect):
    vx = user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)
    if vw <= 0 or vh <= 0:
        return False
    return (rect.left <= vx and rect.top <= vy
            and rect.right >= vx + vw and rect.bottom >= vy + vh)


def confine_pointer(hwnd, *, center=False):
    """Keep the Windows cursor inside the game window's visible client area.

    Best-effort protection using client coordinates (excluding title bar and
    borders) so windowed games on larger or multi-monitor setups are less
    likely to lose focus from injected clicks outside the window.
    Set POINTER_CONFINE=0 to disable.
    """
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        return False
    user32 = _pointer_user32()
    if user32.GetForegroundWindow() != hwnd:
        return False
    client_bounds = _client_rect(user32, hwnd)
    if client_bounds is None:
        return False
    if not center:
        current_clip = wintypes.RECT()
        if (user32.GetClipCursor(ctypes.byref(current_clip))
                and not _is_full_virtual_screen(user32, current_clip)
                and _rect_within(current_clip, client_bounds)):
            return False
    return _clamp_cursor_to_bounds(user32, _inset_bounds(client_bounds), center=center)


def center_pointer(hwnd):
    """Place the cursor at the center of the game's visible client area before the first action."""
    return confine_pointer(hwnd, center=True)


@contextmanager
def pointer_confinement(hwnd):
    """Temporarily apply Win32 ClipCursor to the game's client area during injected movement.

    Best-effort protection: Win32 SendInput is queued through the system input
    stream, so this narrows the confinement window during relative movement
    without holding a persistent global cursor lock. Restores any pre-existing
    clip (or releases ClipCursor(NULL) when unclipped) immediately afterwards,
    and leaves tighter, disjoint, or game-updated clips untouched.
    """
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        yield
        return
    user32 = _pointer_user32()
    if user32.GetForegroundWindow() != hwnd:
        yield
        return
    client_bounds = _client_rect(user32, hwnd)
    if client_bounds is None:
        yield
        return
    old_clip = wintypes.RECT()
    if not user32.GetClipCursor(ctypes.byref(old_clip)):
        yield
        return
    if _rect_within(old_clip, client_bounds):
        # The game itself already clips the cursor inside its visible client area.
        yield
        return
    target_bounds = _intersect_bounds(_rect_tuple(old_clip), _inset_bounds(client_bounds))
    if target_bounds is None or _rect_equals(old_clip, target_bounds):
        yield
        return
    _clamp_cursor_to_bounds(user32, target_bounds, center=False)
    release_to_null = _is_full_virtual_screen(user32, old_clip)
    target_rect = wintypes.RECT(*target_bounds)
    if not user32.ClipCursor(ctypes.byref(target_rect)):
        yield
        return
    applied_clip = wintypes.RECT()
    if not user32.GetClipCursor(ctypes.byref(applied_clip)):
        if release_to_null or user32.GetForegroundWindow() != hwnd:
            user32.ClipCursor(None)
        else:
            user32.ClipCursor(ctypes.byref(old_clip))
        yield
        return
    applied_bounds = _rect_tuple(applied_clip)
    try:
        yield
    finally:
        current_clip = wintypes.RECT()
        if (user32.GetClipCursor(ctypes.byref(current_clip))
                and _rect_equals(current_clip, applied_bounds)):
            still_focused = user32.GetForegroundWindow() == hwnd
            if still_focused:
                _clamp_cursor_to_bounds(user32, applied_bounds, center=False)
            if release_to_null or not still_focused:
                user32.ClipCursor(None)
            else:
                user32.ClipCursor(ctypes.byref(old_clip))


def open_input():
    """SendInput needs no device."""


def close_input():
    pass


def close_display():
    """Win32 window calls hold no connection."""


def start_capture(monitor_index, *, window=None, store_frame, capture_failed, capture_closed,
                  stop_event=None, min_capture_interval=MIN_CAPTURE_INTERVAL):
    from windows_capture import WindowsCapture, Frame, InternalCaptureControl
    try:
        capture = WindowsCapture(cursor_capture=True, draw_border=False, monitor_index=monitor_index)
    except Exception:
        capture = WindowsCapture(cursor_capture=True, monitor_index=monitor_index)

    last_capture_monotonic = None

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        nonlocal last_capture_monotonic
        try:
            now = time.monotonic()
            if (min_capture_interval > 0.0
                    and last_capture_monotonic is not None
                    and (now - last_capture_monotonic) < min_capture_interval):
                return
            last_capture_monotonic = now
            # Keep raw BGRA with a single contiguous memcpy instead of full-resolution
            # BGRA->BGR conversion + double copy; alpha is stripped after 720p downscale.
            store_frame(frame.frame_buffer)
        except Exception as exc:
            capture_failed(exc)

    @capture.event
    def on_closed():
        capture_closed()

    return capture.start_free_threaded()


def foreground_window():
    import win32gui
    return win32gui.GetForegroundWindow()


def foreground_game_window():
    """Adopt the foreground window as the game; return (window, pid)."""
    import win32gui
    import win32process
    hwnd = win32gui.GetForegroundWindow()
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    return hwnd, pid


def window_exists(hwnd):
    import win32gui
    return bool(win32gui.IsWindow(hwnd))


def window_title(hwnd):
    import win32gui
    return win32gui.GetWindowText(hwnd)


def activate_window(hwnd):
    """Request foreground activation; return the error if Windows denied it."""
    import pywintypes
    import win32gui
    if win32gui.IsIconic(hwnd):
        import win32con
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except pywintypes.error as exc:
        # Windows may deny foreground activation even for a valid HWND.
        return exc
    return None


def find_game_windows(process_name):
    """Return (pid, window) for the visible windows of processes with this name."""
    import psutil
    import win32gui
    import win32process

    processes = {}
    for process in psutil.process_iter(['name']):
        try:
            if (process.info['name'] or '').casefold() == process_name.casefold():
                processes[process.pid] = process
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    windows = []

    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in processes:
                windows.append((pid, hwnd))
        return True

    win32gui.EnumWindows(collect, None)
    return windows


def capslock_on():
    return bool(ctypes.windll.user32.GetKeyState(0x14) & 1)


def stop_chord_reader():
    """Return (pressed, close) for Ctrl+F12."""
    get_key_state = ctypes.windll.user32.GetAsyncKeyState

    def pressed():
        return bool(get_key_state(0x11) & 0x8000 and get_key_state(0x7B) & 0x8000)

    return pressed, lambda: None
