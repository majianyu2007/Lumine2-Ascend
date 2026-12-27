"""Linux desktop backend: capture, window focus and key state.

Wayland has no way to ask which window has focus, so focus is tracked through
X11: directly in an X11 session, and through XWayland, which hosts Proton/Wine
games, in a Wayland session.
"""

import glob
import os
from pathlib import Path
import re
import threading
import time

from lumine2_client.env import kwin_capture, linux_capture, linux_input, linux_x11

# The screen-sharing dialog and the new input device have to be settled before
# the start countdown, not while the operator switches to the game.
CAPTURE_BEFORE_COUNTDOWN = True
ALLOW_UNTRACKED_FOCUS = "LUMINE_ALLOW_UNTRACKED_FOCUS"

# A lost X server may come back (a compositor restarts XWayland on demand), but
# connecting must not be retried on every focus poll.
X11_RETRY_SECONDS = 2.0

_display = None
_display_retry_at = 0.0
_display_lock = threading.Lock()


def _x11():
    """The shared X connection, or None while no X server is reachable.

    A connection that was lost is closed and replaced, so one X server restart
    does not disable focus tracking for the rest of the process.
    """
    global _display, _display_retry_at
    with _display_lock:
        if _display is not None and not _display.connected:
            _display.close()
            _display = None
            _display_retry_at = 0.0
        if _display is None and time.monotonic() >= _display_retry_at:
            _display = linux_x11.open_display()
            _display_retry_at = time.monotonic() + X11_RETRY_SECONDS
        return _display


def close_display():
    """Close the shared X connection; a later call opens a new one."""
    global _display, _display_retry_at
    with _display_lock:
        display, _display = _display, None
        _display_retry_at = 0.0
    if display is not None:
        display.close()


def open_input():
    linux_input.open_device()


def close_input():
    linux_input.close_device()


_capture_control = None


def start_capture(monitor_index, *, window=None, **callbacks):
    """Start capture; on KDE use KWin directly, otherwise the portal/X11 path."""
    global _capture_control
    backend = os.environ.get("CAPTURE_BACKEND", "auto").casefold()
    if backend not in ("auto", "kwin", "portal"):
        raise RuntimeError("CAPTURE_BACKEND must be auto, kwin or portal")
    if backend == "kwin" or (backend == "auto" and kwin_capture.available()):
        if not kwin_capture.available():
            raise RuntimeError("CAPTURE_BACKEND=kwin needs KDE Plasma and org.kde.KWin.ScreenShot2")
        refusal = kwin_capture.refusal()
        if refusal is None:
            _capture_control = kwin_capture.KWinCapture(window, **callbacks)
            _capture_control.start()
            return _capture_control
        if backend == "kwin":
            raise RuntimeError(f"KWin does not hand out screenshots to this program: {refusal}")
        print(f"KWin does not hand out screenshots to this program ({refusal}); "
              "using the screen-sharing portal instead.", flush=True)
    _capture_control = linux_capture.start_capture(monitor_index, **callbacks)
    return _capture_control


def set_capture_window(window):
    """Point the KWin capture at the game window; no-op for other backends."""
    control = _capture_control
    if control is not None and hasattr(control, "set_window"):
        control.set_window(window)


def foreground_window():
    display = _x11()
    return display.active_window() if display is not None else None


def foreground_game_window():
    """Adopt the focused window as the game; return (window, pid)."""
    display = _x11()
    window = display.active_window() if display is not None else None
    if window and _identifies_app_window(display, window):
        return window, display.window_pid(window)
    if os.environ.get(ALLOW_UNTRACKED_FOCUS) == "1":
        print("WARNING: focus tracking is off. Input is NOT paused when another window comes "
              "to the front; keep the game focused and stay ready to stop.", flush=True)
        return None, None
    raise RuntimeError(
        "The focused window is not a usable X11/XWayland application window (no title, "
        "WM_CLASS or _NET_WM_PID), so its focus cannot be tracked. "
        "Switch to the game during the countdown. A native Wayland window (including a nested "
        "gamescope) cannot be tracked at all, and input would keep going to whatever window is "
        "in front: run the game through XWayland (the Proton default), or set "
        f"{ALLOW_UNTRACKED_FOCUS}=1 to continue without focus tracking under supervision.")


def _identifies_app_window(display, window):
    """Reject internal compositor windows (focus proxies) without any app identity.

    KWin can report a native Wayland window through an empty proxy window with
    no title, WM_CLASS or _NET_WM_PID. Adopting that proxy would disable the
    focus check without naming the window it really controls.
    """
    return bool(display.window_pid(window) or display.window_title(window)
                or display.window_class(window))


def window_exists(window):
    display = _x11()
    return display is not None and display.window_exists(window)


def window_title(window):
    display = _x11()
    return display.window_title(window) if display is not None and window else ""


def activate_window(window):
    """Request focus as a pager would; the caller polls for the outcome."""
    display = _x11()
    if display is not None:
        display.activate(window)
    return None


def confine_pointer(window, *, center=False):
    """Keep the pointer inside the game window to avoid screen-edge corners.

    Relative model movement can otherwise reach a KDE hot corner (the
    workspace overview) or another monitor. Returns whether it moved the
    pointer. Set POINTER_CONFINE=0 to disable.
    """
    if os.environ.get("POINTER_CONFINE") == "0":
        return False
    display = _x11()
    if display is None or not window:
        return False
    try:
        x, y, width, height = display.window_geometry(window)
        pointer_x, pointer_y = display.pointer_position()
    except RuntimeError:
        return False
    if width <= 0 or height <= 0:
        return False
    margin = min(8, max(1, min(width, height) // 4))
    left, right = x + margin, x + width - margin - 1
    top, bottom = y + margin, y + height - margin - 1
    if center:
        return _warp_checked(display, (left + right) // 2, (top + bottom) // 2)
    if left <= pointer_x <= right and top <= pointer_y <= bottom:
        return False
    return _warp_checked(display, min(max(pointer_x, left), right),
                         min(max(pointer_y, top), bottom))


_warp_warning = False


def _warp_checked(display, x, y):
    """Warp and verify it; Mutter/wlroots may ignore XWarpPointer."""
    global _warp_warning
    display.warp_pointer(x, y)
    try:
        actual = display.pointer_position()
    except RuntimeError:
        return False
    if (actual[0], actual[1]) != (x, y):
        if not _warp_warning:
            _warp_warning = True
            print("Warning: the desktop ignored XWarpPointer; pointer confinement is "
                  "unavailable. Set POINTER_CONFINE=0 to disable this check, or disable "
                  "screen-edge hot corners.", flush=True)
        return False
    return True


def center_pointer(window):
    """Place the pointer in the game window before the first action."""
    return confine_pointer(window, center=True)


def find_game_windows(process_name):
    """Return (pid, window) for the X11 windows of processes with this name."""
    import psutil

    display = _x11()
    if display is None:
        raise RuntimeError(
            "Finding the game window by process name needs X11 or XWayland, but no X server "
            "is reachable (DISPLAY). Remove process_name for this game from config.json to "
            "focus it manually.")
    wanted = process_name.casefold()
    pids = set()
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            if process_matches(process.info["name"], process.info["cmdline"], wanted):
                pids.add(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    windows = []
    for window in display.client_windows():
        pid = display.window_pid(window)
        if pid in pids:
            windows.append((pid, window))
    if not windows:
        # Minimal X11 clients and some wrappers do not set _NET_WM_PID. Fall
        # back to an exact (case- and punctuation-insensitive) match against
        # WM_CLASS and the title, which still names the executable for most
        # games; never guess from a partial name.
        wanted_name = _normalized_name(wanted)
        if len(wanted_name) >= 3:
            for window in display.client_windows():
                candidates = (display.window_title(window), *display.window_class(window))
                if any(_normalized_name(name) == wanted_name for name in candidates):
                    windows.append((None, window))
    if not windows:
        found = (f"Process {process_name!r} is running, but owns no X11/XWayland window; a native "
                 "Wayland window or another process namespace (Flatpak Steam) cannot be matched"
                 if pids else
                 f"No running process is named {process_name!r}; a Proton/Wine game keeps its "
                 "Windows executable name")
        print(f"{found}. To focus the game manually instead, remove process_name for this game "
              "from config.json.", flush=True)
    return windows


def _normalized_name(name):
    """Lowercase letters and digits only, without an .exe suffix."""
    name = (name or "").casefold().strip()
    if name.endswith(".exe"):
        name = name[:-4]
    return re.sub(r"[^a-z0-9]+", "", name)


def process_matches(name, cmdline, wanted):
    """Match a case-folded executable name, including Wine/Proton processes.

    The kernel cuts process names to 15 characters ("Cyberpunk2077.e"), and
    Wine's command line starts with a Windows path (Z:\\games\\Cyberpunk2077.exe).
    """
    name = (name or "").casefold()
    if name == wanted or (len(name) == 15 and wanted.startswith(name)):
        return True
    return bool(cmdline) and re.split(r"[\\/]", cmdline[0])[-1].casefold() == wanted


def capslock_on():
    """Caps Lock as shown by any keyboard LED; an unknown state reads as off."""
    for path in glob.glob("/sys/class/leds/*::capslock/brightness"):
        try:
            if int(Path(path).read_text().strip() or 0):
                return True
        except (OSError, ValueError):
            continue
    return False


def stop_chord_reader():
    """Return (pressed, close) for Ctrl+F12.

    Keyboards are read directly where the user may (the 'input' group), which
    works in every window. The X server's key state covers X11 sessions and,
    under Wayland, the time an XWayland window such as a Proton game has focus.
    """
    keyboards = linux_input.open_keyboards()
    display = linux_x11.open_display()  # a connection of its own for the watcher thread
    retry_at = 0.0
    if keyboards:
        print(f"Ctrl+F12 is read from {len(keyboards)} keyboard device(s) and works in "
              "every window.", flush=True)
    elif display is not None:
        print("Ctrl+F12 works while an X11/XWayland window (such as a Proton game) has focus; "
              "elsewhere, press Ctrl+C in this terminal.", flush=True)
    else:
        print("WARNING: Ctrl+F12 is unavailable (no readable keyboard device and no X server). "
              "Stop with Ctrl+C in this terminal.", flush=True)

    def pressed():
        nonlocal display, retry_at
        if keyboards and linux_input.stop_chord_pressed(keyboards):
            return True
        if display is None and time.monotonic() >= retry_at:
            retry_at = time.monotonic() + X11_RETRY_SECONDS
            display = linux_x11.open_display()
        if display is not None:
            try:
                return display.stop_chord_pressed()
            except RuntimeError:  # the X server went away; it is retried above
                display.close()
                display = None
                retry_at = time.monotonic() + X11_RETRY_SECONDS
        return False

    def close():
        nonlocal display, retry_at
        retry_at = float("inf")  # a later poll must not connect again
        while keyboards:
            os.close(keyboards.pop())
        if display is not None:
            display.close()
            display = None

    return pressed, close
