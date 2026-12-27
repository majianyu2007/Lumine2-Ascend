"""Minimal Xlib bindings for X11 and XWayland windows: focus, lookup, key state.

In a Wayland session these calls reach XWayland, which hosts Proton/Wine
games. A native Wayland window is invisible here and reads as "no active
window". libX11 is called through ctypes, so nothing has to be compiled.
"""

import ctypes
import os
import threading

from lumine2_client.env.linux_input import KEY_F12, KEY_LEFTCTRL, KEY_RIGHTCTRL

_CLIENT_MESSAGE = 33
_SUBSTRUCTURE_MASK = (1 << 19) | (1 << 20)  # SubstructureNotify | SubstructureRedirect
_SOURCE_PAGER = 2  # EWMH: a direct user request, exempt from focus-stealing prevention
_X_KEYCODE_OFFSET = 8  # X keycode = Linux key code + 8 with the evdev rules every server uses


class _ErrorEvent(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("display", ctypes.c_void_p),
                ("resourceid", ctypes.c_ulong), ("serial", ctypes.c_ulong),
                ("error_code", ctypes.c_ubyte), ("request_code", ctypes.c_ubyte),
                ("minor_code", ctypes.c_ubyte)]


class _ClientMessage(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong),
                ("send_event", ctypes.c_int), ("display", ctypes.c_void_p),
                ("window", ctypes.c_ulong), ("message_type", ctypes.c_ulong),
                ("format", ctypes.c_int), ("data", ctypes.c_long * 5)]


class _Monitor(ctypes.Structure):  # XRRMonitorInfo
    _fields_ = [("name", ctypes.c_ulong), ("primary", ctypes.c_int),
                ("automatic", ctypes.c_int), ("noutput", ctypes.c_int),
                ("x", ctypes.c_int), ("y", ctypes.c_int),
                ("width", ctypes.c_int), ("height", ctypes.c_int),
                ("mwidth", ctypes.c_int), ("mheight", ctypes.c_int),
                ("outputs", ctypes.c_void_p)]


_ERROR_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_ErrorEvent))
_IO_ERROR_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_IO_EXIT_HANDLER = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
_errors = threading.local()
_lost = set()  # Display pointers whose server connection broke
_lib = None
_lib_lock = threading.Lock()


@_ERROR_HANDLER
def _on_error(_display, event):
    # Xlib's default handler exits the process, e.g. for a window that just closed.
    _errors.code = event.contents.error_code
    return 0


@_IO_ERROR_HANDLER
def _on_io_error(display):
    _lost.add(display)
    return 0


@_IO_EXIT_HANDLER
def _on_io_exit(display, _data):
    # Returning keeps the process alive; Display._check() reports the loss.
    _lost.add(display)


def _xlib():
    global _lib
    with _lib_lock:
        if _lib is None:
            lib = ctypes.CDLL("libX11.so.6")
            pointer, window, atom = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong
            int_p, ulong_p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong)
            uint_p = ctypes.POINTER(ctypes.c_uint)
            for name, restype, argtypes in (
                ("XInitThreads", ctypes.c_int, []),
                ("XSetErrorHandler", ctypes.c_void_p, [_ERROR_HANDLER]),
                ("XOpenDisplay", pointer, [ctypes.c_char_p]),
                ("XCloseDisplay", ctypes.c_int, [pointer]),
                ("XDefaultRootWindow", window, [pointer]),
                ("XInternAtom", atom, [pointer, ctypes.c_char_p, ctypes.c_int]),
                ("XGetWindowProperty", ctypes.c_int,
                 [pointer, window, atom, ctypes.c_long, ctypes.c_long, ctypes.c_int, atom,
                  ulong_p, int_p, ulong_p, ulong_p, ctypes.POINTER(ctypes.c_void_p)]),
                ("XFree", ctypes.c_int, [pointer]),
                ("XGetWindowAttributes", ctypes.c_int, [pointer, window, pointer]),
                ("XGetGeometry", ctypes.c_int,
                 [pointer, window, ulong_p, int_p, int_p, uint_p, uint_p, uint_p, uint_p]),
                ("XSendEvent", ctypes.c_int,
                 [pointer, window, ctypes.c_int, ctypes.c_long, pointer]),
                ("XFlush", ctypes.c_int, [pointer]),
                ("XQueryKeymap", ctypes.c_int, [pointer, pointer]),
            ):
                function = getattr(lib, name)
                function.restype, function.argtypes = restype, argtypes
            lib.XInitThreads()
            lib.XSetErrorHandler(_on_error)
            if hasattr(lib, "XSetIOErrorExitHandler"):
                # libX11 >= 1.8 can survive a lost server: replace both the fatal
                # message handler and (per display) the exit handler. Older
                # versions exit the process, which also releases every input.
                lib.XSetIOErrorHandler.restype = ctypes.c_void_p
                lib.XSetIOErrorHandler.argtypes = [_IO_ERROR_HANDLER]
                lib.XSetIOErrorExitHandler.restype = None
                lib.XSetIOErrorExitHandler.argtypes = [pointer, _IO_EXIT_HANDLER, pointer]
                lib.XSetIOErrorHandler(_on_io_error)
            _lib = lib
        return _lib


def open_display():
    """Connect to $DISPLAY; return None where no X server is reachable."""
    name = os.environ.get("DISPLAY")
    if not name:
        return None
    try:
        lib = _xlib()
    except OSError:
        return None
    pointer = lib.XOpenDisplay(name.encode())
    return Display(lib, pointer) if pointer else None


class Display:
    """One server connection; calls are serialized so any thread may use it."""

    def __init__(self, lib, pointer):
        self._lib, self._dpy = lib, pointer
        self._lock = threading.RLock()
        self._atoms = {}
        self.root = lib.XDefaultRootWindow(pointer)
        if hasattr(lib, "XSetIOErrorExitHandler"):
            lib.XSetIOErrorExitHandler(pointer, _on_io_exit, None)

    @property
    def connected(self):
        """False once the connection was closed or the server went away."""
        return self._dpy is not None and self._dpy not in _lost

    def _check(self):
        if self._dpy is None:
            raise RuntimeError("The connection to the X server is closed")
        if self._dpy in _lost:
            raise RuntimeError("Lost the connection to the X server")

    def close(self):
        with self._lock:
            pointer, self._dpy = self._dpy, None
            if pointer is not None:
                # A lost connection is closed as well: that frees its socket,
                # and a later connection may then reuse the same address.
                self._lib.XCloseDisplay(pointer)
                _lost.discard(pointer)

    def _atom(self, name):
        """Intern an atom; the caller holds the lock and has checked the connection."""
        if name not in self._atoms:
            self._atoms[name] = self._lib.XInternAtom(self._dpy, name.encode(), False)
        return self._atoms[name]

    def _property(self, window, name):
        """Return a 32-bit property as a list, an 8-bit one as bytes, else None."""
        actual_type, actual_format = ctypes.c_ulong(), ctypes.c_int()
        count, remaining = ctypes.c_ulong(), ctypes.c_ulong()
        data = ctypes.c_void_p()
        with self._lock:
            self._check()
            _errors.code = 0
            status = self._lib.XGetWindowProperty(
                self._dpy, window, self._atom(name), 0, 4096, False, 0,
                ctypes.byref(actual_type), ctypes.byref(actual_format),
                ctypes.byref(count), ctypes.byref(remaining), ctypes.byref(data))
            self._check()
            try:
                if status != 0 or _errors.code or not data.value or not count.value:
                    return None
                if actual_format.value == 32:  # Xlib widens 32-bit items to C long
                    return list((ctypes.c_ulong * count.value).from_address(data.value))
                if actual_format.value == 8:
                    return ctypes.string_at(data.value, count.value)
                return None
            finally:
                if data.value:
                    self._lib.XFree(data)

    def _numbers(self, window, name):
        values = self._property(window, name)
        return values if isinstance(values, list) else []

    def active_window(self):
        """The focused X11 window, or None while a non-X11 window has focus."""
        values = self._numbers(self.root, "_NET_ACTIVE_WINDOW")
        return (values[0] or None) if values else None

    def client_windows(self):
        """Managed top-level windows, topmost first where the order is known."""
        return (self._numbers(self.root, "_NET_CLIENT_LIST_STACKING")[::-1]
                or self._numbers(self.root, "_NET_CLIENT_LIST"))

    def window_pid(self, window):
        values = self._numbers(window, "_NET_WM_PID")
        return values[0] if values else None

    def window_title(self, window):
        for name, encoding in (("_NET_WM_NAME", "utf-8"), ("WM_NAME", "latin-1")):
            value = self._property(window, name)
            if isinstance(value, bytes):
                return value.decode(encoding, "replace")
        return ""

    def window_class(self, window):
        """The WM_CLASS instance and class strings, when the client sets them."""
        value = self._property(window, "WM_CLASS")
        if isinstance(value, bytes):
            return tuple(part.decode("latin-1", "replace")
                         for part in value.split(b"\0") if part)
        return ()

    def window_exists(self, window):
        attributes = ctypes.create_string_buffer(512)  # XWindowAttributes, not inspected
        with self._lock:
            self._check()
            _errors.code = 0
            found = self._lib.XGetWindowAttributes(self._dpy, window, attributes)
            self._check()
            return bool(found) and not _errors.code

    def activate(self, window):
        """Ask the window manager to focus (and restore) a window, as a pager would."""
        storage = ctypes.create_string_buffer(192)  # sizeof(XEvent)
        event = _ClientMessage.from_buffer(storage)
        event.type = _CLIENT_MESSAGE
        event.window = window
        event.format = 32
        event.data[0] = _SOURCE_PAGER
        with self._lock:
            self._check()
            event.message_type = self._atom("_NET_ACTIVE_WINDOW")
            sent = self._lib.XSendEvent(self._dpy, self.root, False, _SUBSTRUCTURE_MASK, storage)
            self._lib.XFlush(self._dpy)
            self._check()
            return bool(sent)

    def stop_chord_pressed(self):
        """Ctrl+F12 as the X server sees it: globally on X11, and under XWayland
        only while an X11 window has keyboard focus."""
        keys = ctypes.create_string_buffer(32)
        with self._lock:
            self._check()
            self._lib.XQueryKeymap(self._dpy, keys)
            self._check()

        def down(code):
            keycode = code + _X_KEYCODE_OFFSET
            return keys.raw[keycode >> 3] & (1 << (keycode & 7))

        return bool((down(KEY_LEFTCTRL) or down(KEY_RIGHTCTRL)) and down(KEY_F12))

    def _atom_name(self, atom):
        """Resolve an X atom to text without leaking its allocation."""
        self._lib.XGetAtomName.restype = ctypes.c_void_p
        self._lib.XGetAtomName.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self._lib.XFree.argtypes = [ctypes.c_void_p]
        pointer = self._lib.XGetAtomName(self._dpy, atom)
        if not pointer:
            return ""
        try:
            return ctypes.string_at(pointer).decode("latin-1", "replace")
        finally:
            self._lib.XFree(pointer)

    def named_monitors(self):
        """Monitor (name, x, y, width, height) tuples, primary first."""
        monitors = []
        try:
            xrandr = ctypes.CDLL("libXrandr.so.2")
        except OSError:
            xrandr = None
        with self._lock:
            self._check()
            if xrandr is not None:
                xrandr.XRRGetMonitors.restype = ctypes.POINTER(_Monitor)
                xrandr.XRRGetMonitors.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_int)]
                xrandr.XRRFreeMonitors.restype = None
                xrandr.XRRFreeMonitors.argtypes = [ctypes.POINTER(_Monitor)]
                count = ctypes.c_int()
                found = xrandr.XRRGetMonitors(self._dpy, self.root, True, ctypes.byref(count))
                if found:
                    infos = [found[index] for index in range(max(0, count.value))]
                    monitors = [(self._atom_name(info.name), info.x, info.y,
                                 info.width, info.height)
                                for info in sorted(infos, key=lambda info: not info.primary)]
                    xrandr.XRRFreeMonitors(found)
            if not monitors:
                root, x, y = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int()
                width, height = ctypes.c_uint(), ctypes.c_uint()
                border, depth = ctypes.c_uint(), ctypes.c_uint()
                if self._lib.XGetGeometry(self._dpy, self.root, ctypes.byref(root),
                                          ctypes.byref(x), ctypes.byref(y), ctypes.byref(width),
                                          ctypes.byref(height), ctypes.byref(border),
                                          ctypes.byref(depth)):
                    monitors = [("", 0, 0, width.value, height.value)]
            self._check()
        return monitors

    def monitors(self):
        """Monitor rectangles (x, y, width, height), primary first."""
        return [(x, y, width, height)
                for _, x, y, width, height in self.named_monitors()]

    def pointer_position(self):
        """Root-relative pointer position through XWayland."""
        root_return, child = ctypes.c_ulong(), ctypes.c_ulong()
        root_x, root_y = ctypes.c_int(), ctypes.c_int()
        win_x, win_y, mask = ctypes.c_int(), ctypes.c_int(), ctypes.c_uint()
        with self._lock:
            self._check()
            self._lib.XQueryPointer.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint)]
            self._lib.XQueryPointer.restype = ctypes.c_int
            found = self._lib.XQueryPointer(
                self._dpy, self.root, ctypes.byref(root_return), ctypes.byref(child),
                ctypes.byref(root_x), ctypes.byref(root_y), ctypes.byref(win_x),
                ctypes.byref(win_y), ctypes.byref(mask))
            self._check()
        if not found:
            raise RuntimeError("Could not read the pointer position")
        return root_x.value, root_y.value

    def warp_pointer(self, x, y):
        """Move the pointer on the XWayland root; KWin applies it."""
        with self._lock:
            self._check()
            self._lib.XWarpPointer.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int,
                ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_int]
            self._lib.XWarpPointer.restype = ctypes.c_int
            self._lib.XWarpPointer(self._dpy, 0, self.root, 0, 0, 0, 0, x, y)
            self._lib.XFlush(self._dpy)
            self._check()

    def window_geometry(self, window):
        """Root-relative (x, y, width, height) of a window."""
        root, x, y = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int()
        width, height = ctypes.c_uint(), ctypes.c_uint()
        border, depth = ctypes.c_uint(), ctypes.c_uint()
        dest_x, dest_y, child = ctypes.c_int(), ctypes.c_int(), ctypes.c_ulong()
        with self._lock:
            self._check()
            self._lib.XGetGeometry.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
            self._lib.XGetGeometry.restype = ctypes.c_int
            found = self._lib.XGetGeometry(
                self._dpy, window, ctypes.byref(root), ctypes.byref(x), ctypes.byref(y),
                ctypes.byref(width), ctypes.byref(height), ctypes.byref(border),
                ctypes.byref(depth))
            self._check()
            if not found:
                raise RuntimeError("The game window has closed")
            self._lib.XTranslateCoordinates.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_ulong)]
            self._lib.XTranslateCoordinates.restype = ctypes.c_int
            self._lib.XTranslateCoordinates(
                self._dpy, window, self.root, 0, 0, ctypes.byref(dest_x),
                ctypes.byref(dest_y), ctypes.byref(child))
            self._check()
        return dest_x.value, dest_y.value, width.value, height.value
