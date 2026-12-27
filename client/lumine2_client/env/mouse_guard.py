"""Low-level Windows hook that detects physical user mouse input (ignoring injected SendInput).

When the user physically moves or clicks the mouse, the agent pauses for
`pause_seconds` (default 0.75s) after the last physical mouse event so the user
can take over smoothly without fighting the model.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time

WH_MOUSE_LL = 14
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_RBUTTONDOWN = 0x0204
WM_MBUTTONDOWN = 0x0207
WM_MOUSEWHEEL = 0x020A
WM_QUIT = 0x0012
LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002

_TRACKED_MSGS = {WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN, WM_MOUSEWHEEL}


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class UserMouseGuard:
    def __init__(self, pause_seconds: float = 0.75) -> None:
        self.pause_seconds = max(0.0, float(pause_seconds))
        self._pause_until = 0.0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._hook = None
        self._hook_proc = None
        self._user32 = None
        self._kernel32 = None

    def is_paused(self) -> bool:
        if self.pause_seconds <= 0:
            return False
        with self._lock:
            return time.monotonic() < self._pause_until

    def remaining(self) -> float:
        if self.pause_seconds <= 0:
            return 0.0
        with self._lock:
            return max(0.0, self._pause_until - time.monotonic())

    def trigger(self) -> None:
        if self.pause_seconds <= 0:
            return
        deadline = time.monotonic() + self.pause_seconds
        with self._lock:
            if deadline > self._pause_until:
                self._pause_until = deadline

    def __enter__(self) -> "UserMouseGuard":
        if self.pause_seconds <= 0 or sys.platform != "win32":
            return self

        user32 = ctypes.WinDLL("user32")
        kernel32 = ctypes.WinDLL("kernel32")
        self._user32 = user32
        self._kernel32 = kernel32

        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HANDLE
        user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostThreadMessageW.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        def _callback(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and wParam in _TRACKED_MSGS and lParam:
                info = ctypes.cast(lParam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                if (info.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)) == 0:
                    self.trigger()
            return user32.CallNextHookEx(self._hook, nCode, wParam, lParam)

        self._hook_proc = HOOKPROC(_callback)

        def _loop() -> None:
            self._thread_id = int(kernel32.GetCurrentThreadId())
            # Force message queue creation before signaling ready.
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            self._hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._hook_proc, None, 0)
            self._ready.set()
            if not self._hook:
                return
            try:
                while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
            finally:
                if self._hook:
                    user32.UnhookWindowsHookEx(self._hook)
                    self._hook = None

        self._thread = threading.Thread(target=_loop, name="user-mouse-guard", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.0)
        return self

    def __exit__(self, *_: object) -> None:
        if sys.platform == "win32" and self._thread_id is not None and self._user32 is not None:
            try:
                self._user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
