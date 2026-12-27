"""Gymnasium environment for controlling an already-running game.

The operator opens the game. Attach by process name for automatic focus, or
use the foreground window. Capture, window focus and input come from the
Windows or Linux backend modules.
"""

from contextlib import nullcontext
import ctypes
from ctypes import wintypes
import math
import sys
import warnings
from numbers import Integral
import threading
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from lumine2_client.env import platform_modules
from lumine2_client.env.action_continuity import Observation

desktop, inputs = platform_modules()
CAPTURE_BEFORE_COUNTDOWN = desktop.CAPTURE_BEFORE_COUNTDOWN


MOUSE_BUTTON_MAPPING = {"LMB": "left", "MMB": "middle", "RMB": "right"}
MAX_FRAME_AGE_SECONDS = 2


def _open_timer():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR,
                                             wintypes.DWORD, wintypes.DWORD]
    kernel.CreateWaitableTimerExW.restype = wintypes.HANDLE
    kernel.SetWaitableTimer.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
                                       wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p,
                                       wintypes.BOOL]
    kernel.SetWaitableTimer.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = kernel.CreateWaitableTimerExW(None, None, 0x2, 0x100002)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


class ActionTimer:
    """Event.wait-compatible, single-waiter timer owned by the environment.

    Native timed waits release the GIL. A 10ms timeout bounds checks of the
    existing Python stop Event; the timer itself wakes the thread at expiry.
    Timeout wakeups never re-arm the timer or extend its original deadline.
    close() serializes with a wait to avoid closing an in-use Windows handle.
    """

    def __init__(self):
        self._kernel = self._handle = None
        self._closed = False
        self._lock = threading.Lock()
        if sys.platform == "win32":
            try:
                self._kernel, self._handle = _open_timer()
            except OSError as exc:
                warnings.warn(f"High-resolution action timer unavailable; using Event.wait: {exc}",
                              RuntimeWarning, stacklevel=2)

    def wait(self, seconds, stop_event):
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            if stop_event.is_set() or seconds <= 0:
                return stop_event.is_set()
            if self._handle is None:
                return stop_event.wait(seconds)
            # Negative relative due time, in 100ns units; one-shot timer.
            due = ctypes.c_longlong(-max(1, math.ceil(seconds * 10_000_000)))
            if not self._kernel.SetWaitableTimer(self._handle, ctypes.byref(due), 0,
                                                None, None, False):
                raise ctypes.WinError(ctypes.get_last_error())
            while not stop_event.is_set():
                result = self._kernel.WaitForSingleObject(self._handle, 10)
                if result == 0:  # WAIT_OBJECT_0
                    return stop_event.is_set()
                if result != 258:  # WAIT_TIMEOUT
                    raise ctypes.WinError(ctypes.get_last_error())
            return True

    def close(self):
        with self._lock:
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None
            self._closed = True


class GeneralGameEnv(gym.Env):
    def __init__(self, obs_fps=5, action_fps=30, monitor_index=1,
                 *, stop_event=None, process_name=None, window_id=None, crop_to_window=True):
        super().__init__()
        if obs_fps <= 0 or action_fps < obs_fps:
            raise ValueError("Expected action_fps >= obs_fps > 0")
        self._enable_dpi_awareness()
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = 1 / action_fps
        self.max_frame_age_seconds = MAX_FRAME_AGE_SECONDS
        self._executing_realtime = False
        self._focus_wait_seconds = 0.0
        self._action_timer = None
        self.monitor_index = monitor_index
        self.crop_to_window = crop_to_window
        self._monitor_rect = self._get_monitor_rect(monitor_index)
        self._last_crop_size = None
        self.observation_space = spaces.Box(low=0, high=255, shape=(1080, 1920, 3), dtype=np.uint8)
        self.active_keys = set()
        self.frame_buffer = None
        self.frame_num = 0
        self.frame_captured_monotonic = None
        self.frame_captured_at_unix = None
        self.frame_lock = threading.Lock()
        self.running = True
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.capture_closed = threading.Event()
        self.capture_error = None
        self.capture_control = None
        self.game_hwnd = None
        self.game_pid = None
        self.process_name = process_name
        self.window_id = window_id
        try:
            desktop.open_input()
            self._init_capture()
        except BaseException:
            self.close()
            raise

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt
        if not self.running:
            raise RuntimeError("Environment is closed")

    def _wait(self, seconds):
        if self._executing_realtime and seconds > 0 and not self.stop_event.is_set():
            if self._action_timer is None:
                self._action_timer = ActionTimer()
            stopped = self._action_timer.wait(seconds, self.stop_event)
        else:
            stopped = self.stop_event.wait(max(0, seconds))
        if stopped:
            raise KeyboardInterrupt

    @staticmethod
    def _enable_dpi_awareness():
        if sys.platform != "win32":
            return
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass

    @staticmethod
    def _get_monitor_rect(monitor_index):
        if sys.platform != "win32":
            return (0, 0, 0, 0)
        try:
            import win32api
            monitors = win32api.EnumDisplayMonitors()
            if 1 <= monitor_index <= len(monitors):
                info = win32api.GetMonitorInfo(monitors[monitor_index - 1][0])
                return tuple(info["Monitor"])
        except Exception:
            pass
        return (0, 0, 0, 0)

    def _crop_frame_to_window(self, frame):
        if not self.crop_to_window or sys.platform != "win32":
            return frame
        try:
            import win32gui
            hwnd = (self.game_hwnd
                    if (self.game_hwnd and win32gui.IsWindow(self.game_hwnd))
                    else win32gui.GetForegroundWindow())
            if not hwnd or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
                return frame
            # Use client area (excludes title bar & window borders) in physical screen coords.
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
            if cw < 64 or ch < 64:
                return frame
            left, top = win32gui.ClientToScreen(hwnd, (0, 0))
            right, bottom = left + cw, top + ch
            mon_left, mon_top = self._monitor_rect[0], self._monitor_rect[1]
            try:
                import win32api
                hmon = win32api.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
                mon_rect = win32api.GetMonitorInfo(hmon)["Monitor"]
                mon_left, mon_top = mon_rect[0], mon_rect[1]
            except Exception:
                pass
            fh, fw = frame.shape[:2]
            x1 = max(0, min(fw, left - mon_left))
            y1 = max(0, min(fh, top - mon_top))
            x2 = max(0, min(fw, right - mon_left))
            y2 = max(0, min(fh, bottom - mon_top))
            if (x2 - x1) < 64 or (y2 - y1) < 64:
                return frame
            size = (x2 - x1, y2 - y1)
            if size != self._last_crop_size:
                self._last_crop_size = size
                print(f"Capture window crop updated: {size[0]}x{size[1]} "
                      f"(offset {x1},{y1} on {fw}x{fh} monitor)", flush=True)
            if x1 == 0 and y1 == 0 and x2 == fw and y2 == fh:
                return frame
            return frame[y1:y2, x1:x2].copy()
        except Exception:
            return frame

    def _init_capture(self):
        # KDE's direct backend captures the monitor of this window. Resolve it
        # now when the caller already knows it; reset() sets it after a manual
        # foreground-window attach.
        window = getattr(self, "window_id", None)
        find_game_windows = getattr(desktop, "find_game_windows", None)
        if not window and self.process_name and find_game_windows is not None:
            try:
                found = find_game_windows(self.process_name)
                if found:
                    window = found[0][1]
            except RuntimeError:
                window = None
        self.capture_control = desktop.start_capture(
            self.monitor_index, window=window, store_frame=self._store_frame,
            capture_failed=self._capture_failed, capture_closed=self.capture_closed.set,
            stop_event=self.stop_event)

    def _store_frame(self, frame, *, captured_monotonic=None):
        captured_monotonic = time.monotonic() if captured_monotonic is None else captured_monotonic
        captured_at_unix = time.time()
        snapshot = frame.copy()
        with self.frame_lock:
            self.frame_buffer = snapshot
            self.frame_num += 1
            self.frame_captured_monotonic = captured_monotonic
            self.frame_captured_at_unix = captured_at_unix

    def _capture_failed(self, error):
        self.capture_error = error
        self.capture_closed.set()


    def _get_obs(self):
        return self._read_observation()[0]

    def _read_observation(self, *, check_age=True, after_frame_id=None,
                          captured_after=None, on_stale=None):
        self._check_stop()
        timeout = 10 if after_frame_id is None else self.max_frame_age_seconds
        deadline = time.monotonic() + timeout
        stale_reported = False
        while True:
            self._check_stop()
            if self.capture_error is not None:
                raise RuntimeError(f"Screen capture failed: {self.capture_error}") from self.capture_error
            if self.capture_closed.is_set():
                raise RuntimeError("Screen capture closed")
            stale_age = None
            with self.frame_lock:
                if (self.frame_buffer is not None and
                        (after_frame_id is None or self.frame_num > after_frame_id) and
                        (captured_after is None or
                         (self.frame_captured_monotonic is not None and
                          self.frame_captured_monotonic >= captured_after))):
                    captured = self.frame_captured_monotonic
                    if captured is None or self.frame_captured_at_unix is None:
                        raise RuntimeError("Screen capture frame has no capture timestamp")
                    age = max(0, time.monotonic() - captured)
                    if check_age and age > self.max_frame_age_seconds:
                        stale_age = age
                    else:
                        # self.frame_buffer is replaced atomically with a new snapshot in
                        # _store_frame and never mutated in place; pass it directly without
                        # a redundant full-resolution copy before optional window cropping.
                        return self._crop_frame_to_window(self.frame_buffer), {
                            "observation_captured_at_unix": self.frame_captured_at_unix,
                            "observation_frame_id": self.frame_num,
                            "observation_age_ms": age * 1000,
                        }
            if stale_age is not None and not stale_reported:
                stale_reported = True
                if on_stale is not None:
                    on_stale()
                print(f"Screen capture frame is stale ({stale_age:.3f}s old); "
                      f"waiting up to {timeout:g}s for a fresh frame", flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No fresh screenshot received within {timeout:g} seconds")
            self._wait(0.01)

    def observe(self):
        """Return the newest healthy game frame and its capture timestamps."""
        self._check_stop()
        focus_changed = self.refocus_game_window() is True
        while True:
            focus_changed = (self._assert_game_focus() is True) or focus_changed
            after_frame_id = None
            captured_after = None
            if focus_changed:
                captured_after = time.monotonic()
                with self.frame_lock:
                    after_frame_id = self.frame_num
            observation = self._read_observation(after_frame_id=after_frame_id,
                                                 captured_after=captured_after,
                                                 on_stale=self._execute_no_op_action)
            if self._assert_game_focus() is not True:
                return observation
            # A frame taken before a manual switch back may show another app.
            focus_changed = True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._check_stop()
        self._execute_no_op_action()
        if self.window_id is not None:
            if not desktop.window_exists(self.window_id):
                raise RuntimeError(f"Window {self.window_id:#x} is not open; select the game window again")
            self.game_hwnd = self.window_id
            print(f"Attached to window {self.game_hwnd:#x} ({desktop.window_title(self.game_hwnd)!r})", flush=True)
            self.refocus_game_window()
        elif self.process_name:
            self._attach_game()
            self.refocus_game_window()
        else:
            self.game_hwnd, self.game_pid = desktop.foreground_game_window()
        set_capture_window = getattr(desktop, "set_capture_window", None)
        if set_capture_window is not None:
            set_capture_window(self.game_hwnd)
        center_pointer = getattr(desktop, "center_pointer", None)
        if center_pointer is not None:
            center_pointer(self.game_hwnd)
        if desktop.capslock_on():
            self.active_keys.add("capslock")
            try:
                self._set_key("capslock", True)
            finally:
                self._release_keys({"capslock"})
        self._set_key('shift', False)
        self._set_key('alt', False)
        if self.process_name or self.window_id is not None:
            # Discard the terminal frame captured before focusing the game.
            with self.frame_lock:
                self.frame_buffer = None
        return self._get_obs()


    def _attach_game(self):
        windows = desktop.find_game_windows(self.process_name)
        if not windows:
            raise RuntimeError(f"No visible window for running game process {self.process_name!r}")
        if len({pid for pid, _ in windows if pid is not None}) > 1:
            raise RuntimeError(f"Multiple games match {self.process_name!r}; keep only one instance open")
        self.game_pid, self.game_hwnd = windows[0]
        if self.game_pid is None:
            print(f"Attached to {self.process_name} (window {self.game_hwnd:#x}, matched by "
                  "class/title; no _NET_WM_PID)", flush=True)
        else:
            print(f"Attached to {self.process_name} (PID {self.game_pid})", flush=True)

    def refocus_game_window(self):
        self._check_stop()
        if self.game_hwnd:
            if not desktop.window_exists(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if desktop.foreground_window() != self.game_hwnd:
                # The desktop may deny activation even for a valid window.
                focus_error = desktop.activate_window(self.game_hwnd)
                # Activation of another thread's window is asynchronous. Do not
                # interpret an immediate foreground check as a failed request.
                if self._wait_for_game_focus(2):
                    return True
                print("Could not focus the game automatically; switch to it within 10s "
                      "with Alt+Tab or a click. (Ctrl+F12 stops)", flush=True)
                if self._wait_for_game_focus(10):
                    return True
                foreground = desktop.foreground_window()
                raise RuntimeError(
                    f"Unable to focus the game window: target HWND={self.game_hwnd}, "
                    f"title={desktop.window_title(self.game_hwnd)!r}; "
                    f"foreground HWND={foreground}, "
                    f"title={desktop.window_title(foreground)!r}. "
                    "Switch to the game when prompted, or rerun with --start-delay 5."
                ) from focus_error
        return False

    def _assert_game_focus(self):
        """Allow ten seconds to switch back, with held inputs released."""
        self._check_stop()
        if self.game_hwnd:
            if not desktop.window_exists(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if desktop.foreground_window() != self.game_hwnd:
                held_keys = self.active_keys.copy()
                started = time.monotonic()
                while True:
                    self._execute_no_op_action()
                    print("Game lost focus; input paused. Switch back within 10s. "
                          "(Ctrl+F12 stops)", flush=True)
                    if not self._wait_for_game_focus(10):
                        raise RuntimeError("Game focus was lost for 10 seconds; aborting input")
                    # Restore even a partly pressed slice before its caller
                    # resumes. Recheck each press in case focus is lost again.
                    for key in held_keys:
                        self._check_stop()
                        if (not desktop.window_exists(self.game_hwnd) or
                                desktop.foreground_window() != self.game_hwnd):
                            break
                        self.active_keys.add(key)
                        self._set_key(key, True)
                    else:
                        break
                self._focus_wait_seconds += time.monotonic() - started
                print("Game focus restored; resuming.", flush=True)
                return True
        return False

    def _wait_for_game_focus(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self._check_stop()
            if not desktop.window_exists(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if desktop.foreground_window() == self.game_hwnd:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._wait(min(0.05, remaining))

    def continuity_focus(self):
        """Identify the focused window without waiting or restoring any input."""
        hwnd = desktop.foreground_window()
        return hwnd if hwnd and (not self.game_hwnd or hwnd == self.game_hwnd) else None

    def continuity_observation(self, visual_feedback):
        """Read an immutable capture snapshot without refocusing or waiting."""
        if self.capture_closed.is_set() or self.capture_error is not None:
            return None
        with self.frame_lock:
            frame, frame_id, captured = self.frame_buffer, self.frame_num, self.frame_captured_monotonic
        if frame is None or captured is None:
            return None
        signature = ()
        if visual_feedback:
            import cv2

            thumb = cv2.resize(frame[:, :, :3], (20, 12), interpolation=cv2.INTER_AREA)
            signature = tuple(map(int, thumb.mean(axis=2).ravel()))
        return Observation(frame_id, captured, signature, frame.shape[:2])

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        """Execute every slice of one batch, optionally keeping inputs held.

        No observation is captured here; the coordinator in run.py takes its
        own frames. Only the action worker owns input state while a batch is
        executing. on_batch_complete runs after the last slice, before any
        handoff checks or waiting. The handoff callback handles focus checks
        while it owns the inputs. If absent or false, all inputs are released.
        """
        retain_inputs = False
        try:
            self._assert_game_focus()
            self._executing_realtime = True
            for slice_action in action:
                self._execute_one_step(slice_action)
                if on_slice is not None:
                    on_slice(slice_action)
            if on_batch_complete is not None:
                on_batch_complete()
            if keep_inputs is None:
                self._check_realtime_input()
            else:
                retain_inputs = bool(keep_inputs())
        finally:
            self._executing_realtime = False
            if not retain_inputs:
                self._execute_no_op_action()

    def _set_key(self, key, pressed):
        if key in MOUSE_BUTTON_MAPPING:
            if pressed:
                self._confine_pointer()
            result = inputs.set_mouse_button(MOUSE_BUTTON_MAPPING[key], pressed)
        else:
            result = inputs.set_key(key.lower(), pressed)
        if result is False or result is None:
            raise RuntimeError(f"Input {'press' if pressed else 'release'} failed for {key!r}")
        return result

    def _check_realtime_input(self):
        self._check_stop()
        if self._executing_realtime:
            self._assert_game_focus()

    def _confine_pointer(self):
        confine = getattr(desktop, "confine_pointer", None)
        if confine is not None and self.game_hwnd:
            confine(self.game_hwnd)

    def _pointer_confinement(self):
        confinement = getattr(desktop, "pointer_confinement", None)
        if confinement is not None and self.game_hwnd:
            return confinement(self.game_hwnd)
        return nullcontext()

    def _execute_one_step(self, action):
        self._check_realtime_input()
        self._confine_pointer()
        mouse, keys = action
        if (len(mouse) != 3 or any(isinstance(value, bool) or not isinstance(value, Integral)
                                   for value in mouse) or
                abs(mouse[0]) > 10_000 or abs(mouse[1]) > 10_000 or abs(mouse[2]) > 120):
            raise ValueError("Action mouse values must be bounded integers: dx/dy <= 10000, wheel <= 120")
        started = time.monotonic()
        focus_wait_before = self._focus_wait_seconds
        desired = {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}
        # Reserve the stop chord for the operator.
        if desired & {"ctrl", "ctrlleft", "ctrlright"}:
            desired.discard("f12")
        self._release_keys(self.active_keys - desired)
        # Real-time handoffs preserve held keys/buttons without sending a new
        # down event. Paused callers retain their existing repeat behavior.
        press_keys = desired - self.active_keys if self._executing_realtime else desired
        for key in press_keys:
            self._check_realtime_input()
            self.active_keys.add(key)
            self._set_key(key, True)
        x, y, wheel = mouse
        self._check_realtime_input()
        if x or y:
            with self._pointer_confinement():
                result = inputs.move_mouse(x, y)
            if result is False or result is None:
                raise RuntimeError("Input mouse movement failed")
            self._confine_pointer()
        if wheel:
            self._check_realtime_input()
            result = inputs.scroll(clicks=int(wheel))
            if result is False or result is None:
                raise RuntimeError("Input mouse wheel failed")
        # Each slice gets its own duration. Scheduler lateness must not abort
        # the batch or squeeze its remaining slices into an expired deadline.
        deadline = (started + self.action_duration
                    + self._focus_wait_seconds - focus_wait_before)
        self._wait(deadline - time.monotonic())

    def _release_keys(self, keys):
        failures = {}
        for key in list(keys):
            for _ in range(3):
                try:
                    if self._set_key(key, False) is False:
                        raise RuntimeError(f"Input release failed for {key!r}")
                except Exception as exc:
                    failures[key] = exc
                else:
                    self.active_keys.discard(key)
                    failures.pop(key, None)
                    break
        if failures:
            raise RuntimeError(f"Failed to release inputs: {', '.join(sorted(failures))}") from next(iter(failures.values()))

    def _execute_no_op_action(self):
        self._release_keys(self.active_keys)


    def close(self):
        self.running = False
        try:
            try:
                self._execute_no_op_action()
            finally:
                if self._action_timer is not None:
                    self._action_timer.close()
                    self._action_timer = None
        finally:
            try:
                if self.capture_control is not None:
                    self.capture_control.stop()
                    self.capture_control = None
            finally:
                try:
                    desktop.close_input()
                finally:
                    desktop.close_display()
