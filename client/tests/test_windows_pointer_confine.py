"""Unit tests for Windows client-area pointer confinement and scoped ClipCursor."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import importlib
import os
import sys
import threading
import unittest
from unittest.mock import patch

import lumine2_client.env as env_pkg
from lumine2_client.env import windows_desktop


class FakeUser32:
    """In-memory simulation of Win32 cursor, monitor, client rect, and ClipCursor APIs."""

    def __init__(self, *, client_origin=(760, 180), client_size=(1920, 1080),
                 virtual_screen=(0, 0, 3440, 1440), monitor_rect=None,
                 cursor=(1720, 720), initial_clip=None, is_window=True,
                 is_visible=True, is_iconic=False, foreground_hwnd=1234,
                 normalize_clip_to=None, fail_get_clip=False, fail_set_clip=False):
        self.client_origin = client_origin
        self.client_size = client_size
        self.virtual_screen = virtual_screen
        vx, vy, vw, vh = virtual_screen
        self.monitor_rect = monitor_rect if monitor_rect is not None else (vx, vy, vx + vw, vy + vh)
        self.cursor = list(cursor)
        self.clip = initial_clip if initial_clip is not None else (vx, vy, vx + vw, vy + vh)
        self.is_window = is_window
        self.is_visible = is_visible
        self.is_iconic = is_iconic
        self.foreground_hwnd = foreground_hwnd
        self.normalize_clip_to = normalize_clip_to
        self.fail_get_clip = fail_get_clip
        self.fail_set_clip = fail_set_clip
        self.set_cursor_calls = []
        self.clip_calls = []

    def IsWindow(self, hwnd):
        return int(bool(hwnd and self.is_window))

    def IsWindowVisible(self, hwnd):
        return int(bool(hwnd and self.is_visible))

    def IsIconic(self, hwnd):
        return int(bool(self.is_iconic))

    def GetForegroundWindow(self):
        return self.foreground_hwnd

    def GetClientRect(self, hwnd, rect_ptr):
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
        rect.left = 0
        rect.top = 0
        rect.right = self.client_size[0]
        rect.bottom = self.client_size[1]
        return 1

    def ClientToScreen(self, hwnd, pt_ptr):
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
        pt.x += self.client_origin[0]
        pt.y += self.client_origin[1]
        return 1

    def MonitorFromWindow(self, hwnd, flags):
        return 1 if self.monitor_rect is not None else 0

    def GetMonitorInfoW(self, monitor, info_ptr):
        if not monitor or self.monitor_rect is None:
            return 0
        info = ctypes.cast(info_ptr, ctypes.POINTER(windows_desktop._MonitorInfo)).contents
        info.rcMonitor.left, info.rcMonitor.top, info.rcMonitor.right, info.rcMonitor.bottom = self.monitor_rect
        info.rcWork.left, info.rcWork.top, info.rcWork.right, info.rcWork.bottom = self.monitor_rect
        return 1

    def GetCursorPos(self, pt_ptr):
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
        pt.x, pt.y = self.cursor
        return 1

    def SetCursorPos(self, x, y):
        self.set_cursor_calls.append((x, y))
        self.cursor = [x, y]
        return 1

    def GetClipCursor(self, rect_ptr):
        if self.fail_get_clip:
            return 0
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
        rect.left, rect.top, rect.right, rect.bottom = self.clip
        return 1

    def ClipCursor(self, rect_ptr):
        if self.fail_set_clip:
            return 0
        if rect_ptr is None:
            vx, vy, vw, vh = self.virtual_screen
            self.clip = (vx, vy, vx + vw, vy + vh)
            self.clip_calls.append(None)
        else:
            rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
            requested = (rect.left, rect.top, rect.right, rect.bottom)
            if self.normalize_clip_to is not None:
                nx1 = max(requested[0], self.normalize_clip_to[0])
                ny1 = max(requested[1], self.normalize_clip_to[1])
                nx2 = min(requested[2], self.normalize_clip_to[2])
                ny2 = min(requested[3], self.normalize_clip_to[3])
                self.clip = (nx1, ny1, nx2, ny2)
            else:
                self.clip = requested
            self.clip_calls.append(requested)
        return 1

    def GetSystemMetrics(self, index):
        mapping = {
            windows_desktop._SM_XVIRTUALSCREEN: self.virtual_screen[0],
            windows_desktop._SM_YVIRTUALSCREEN: self.virtual_screen[1],
            windows_desktop._SM_CXVIRTUALSCREEN: self.virtual_screen[2],
            windows_desktop._SM_CYVIRTUALSCREEN: self.virtual_screen[3],
        }
        return mapping.get(index, 0)

    def simulate_relative_move(self, dx, dy):
        """Simulate Windows SendInput relative movement constrained by active ClipCursor."""
        nx = self.cursor[0] + dx
        ny = self.cursor[1] + dy
        left, top, right, bottom = self.clip
        self.cursor = [min(max(nx, left), right - 1), min(max(ny, top), bottom - 1)]


class WindowsPointerConfineTests(unittest.TestCase):
    def setUp(self):
        env_patch = patch.dict(os.environ, {}, clear=False)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("POINTER_CONFINE", None)

    def test_confine_inside_client_area_is_noop(self):
        fake = FakeUser32(cursor=(1720, 720))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertEqual(fake.set_cursor_calls, [])

    def test_confine_clamps_out_of_window_and_titlebar_positions(self):
        # 1920x1080 client at (760, 180) on 3440x1440 monitor -> safe [768..2671] x [188..1251]
        cases = [
            ((3100, 500), (2671, 500)),  # overshot right edge onto desktop
            ((1200, 160), (1200, 188)),  # above client area (on window title bar)
            ((100, 1400), (768, 1251)),  # outside bottom-left
        ]
        for start, expected in cases:
            with self.subTest(start=start):
                fake = FakeUser32(cursor=start)
                with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
                    self.assertTrue(windows_desktop.confine_pointer(1234))
                    self.assertEqual(tuple(fake.cursor), expected)

    def test_confine_ignores_iconic_hidden_offscreen_or_invalid_windows(self):
        cases = (
            {"is_window": False},
            {"is_visible": False},
            {"is_iconic": True},
            {"client_size": (0, 0)},
            {"client_origin": (-2500, 100), "client_size": (1920, 1080)},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                fake = FakeUser32(cursor=(3100, 500), **kwargs)
                with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
                    self.assertFalse(windows_desktop.confine_pointer(1234))
                    self.assertEqual(fake.set_cursor_calls, [])

    def test_confine_clamps_partially_offscreen_window_to_monitor(self):
        # Window extends past the left monitor edge (-200..1720); visible client is [0..1720] x [180..1260].
        fake = FakeUser32(
            client_origin=(-200, 180),
            client_size=(1920, 1080),
            monitor_rect=(0, 0, 3440, 1440),
            cursor=(-150, 500),
        )
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertTrue(windows_desktop.confine_pointer(1234))
            self.assertEqual(tuple(fake.cursor), (8, 500))

    def test_confine_handles_tiny_client_area_without_empty_rect(self):
        fake = FakeUser32(client_origin=(100, 100), client_size=(2, 2), cursor=(500, 500))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertTrue(windows_desktop.confine_pointer(1234))
            self.assertEqual(tuple(fake.cursor), (101, 101))

    def test_center_pointer_places_cursor_in_client_center(self):
        fake = FakeUser32(cursor=(10, 10))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertTrue(windows_desktop.center_pointer(1234))
            self.assertEqual(tuple(fake.cursor), (1719, 719))

    def test_pointer_confinement_clips_large_relative_move_and_releases(self):
        fake = FakeUser32(cursor=(2600, 720))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                self.assertEqual(fake.clip, (768, 188, 2672, 1252))
                fake.simulate_relative_move(800, -900)
                self.assertEqual(tuple(fake.cursor), (2671, 188))
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), None])
            self.assertEqual(fake.clip, (0, 0, 3440, 1440))

    def test_pointer_confinement_releases_when_os_normalizes_clip_rect(self):
        # Simulate Windows clamping the requested clip rect slightly inward (e.g. display boundary).
        fake = FakeUser32(
            cursor=(1720, 720),
            normalize_clip_to=(780, 200, 2660, 1240),
        )
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                self.assertEqual(fake.clip, (780, 200, 2660, 1240))
                fake.simulate_relative_move(1000, 0)
                self.assertEqual(tuple(fake.cursor), (2659, 720))
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), None])
            self.assertEqual(fake.clip, (0, 0, 3440, 1440))

    def test_pointer_confinement_respects_game_client_and_tighter_clips(self):
        cases = (
            (1700, 700, 1740, 740),   # single-point / tight 3D lock
            (760, 180, 2680, 1260),   # full client-area lock without 8px inset
        )
        for game_clip in cases:
            with self.subTest(game_clip=game_clip):
                fake = FakeUser32(cursor=(1720, 720), initial_clip=game_clip)
                with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
                    with windows_desktop.pointer_confinement(1234):
                        fake.simulate_relative_move(100, -100)
                    self.assertEqual(fake.clip_calls, [])
                    self.assertEqual(fake.set_cursor_calls, [])
                    self.assertEqual(fake.clip, game_clip)

    def test_pointer_confinement_intersects_partial_overlap_and_skips_disjoint_clip(self):
        # Partial overlap: old clip (500, 300, 1200, 800) ∩ safe (768, 188, 2672, 1252)
        # must narrow to (768, 300, 1200, 800), never widen past x=1200.
        partial_clip = (500, 300, 1200, 800)
        fake = FakeUser32(cursor=(900, 500), initial_clip=partial_clip)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                self.assertEqual(fake.clip, (768, 300, 1200, 800))
                fake.simulate_relative_move(1000, 0)
                self.assertEqual(tuple(fake.cursor), (1199, 500))
            self.assertEqual(fake.clip_calls, [(768, 300, 1200, 800), partial_clip])
            self.assertEqual(fake.clip, partial_clip)

        # Disjoint clip: leave existing clip and cursor untouched.
        disjoint_clip = (0, 0, 400, 400)
        fake_disjoint = FakeUser32(cursor=(200, 200), initial_clip=disjoint_clip)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake_disjoint):
            with windows_desktop.pointer_confinement(1234):
                self.assertEqual(fake_disjoint.clip, disjoint_clip)
            self.assertEqual(fake_disjoint.clip_calls, [])
            self.assertEqual(fake_disjoint.set_cursor_calls, [])

    def test_pointer_confinement_skips_when_initial_get_clip_fails(self):
        fake = FakeUser32(cursor=(1720, 720), fail_get_clip=True)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                pass
            self.assertEqual(fake.clip_calls, [])
            self.assertEqual(fake.set_cursor_calls, [])

    def test_pointer_confinement_preserves_clip_installed_by_game_during_move(self):
        fake = FakeUser32(cursor=(1720, 720))
        game_lock_clip = (760, 180, 765, 185)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                fake.simulate_relative_move(50, 0)
                # Game engages its own pointer lock and places the cursor inside it
                # (outside our 8px inset) during the move.
                fake.clip = game_lock_clip
                fake.cursor = [762, 182]
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252)])
            self.assertEqual(fake.clip, game_lock_clip)
            self.assertEqual(fake.set_cursor_calls, [])
            self.assertEqual(tuple(fake.cursor), (762, 182))

    def test_pointer_confinement_restores_custom_wider_clip_even_on_exception(self):
        wider_clip = (500, 100, 3000, 1300)
        fake = FakeUser32(cursor=(1720, 720), initial_clip=wider_clip)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with self.assertRaises(RuntimeError):
                with windows_desktop.pointer_confinement(1234):
                    self.assertEqual(fake.clip, (768, 188, 2672, 1252))
                    raise RuntimeError("injected failure")
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), wider_clip])
            self.assertEqual(fake.clip, wider_clip)

    def test_pointer_confinement_releases_to_null_if_focus_lost_before_restoring_custom_clip(self):
        wider_clip = (500, 100, 3000, 1300)
        fake = FakeUser32(cursor=(1720, 720), initial_clip=wider_clip, foreground_hwnd=1234)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                # User Alt+Tabs to another window and cursor leaves our bounds before exit.
                fake.foreground_hwnd = 9999
                fake.cursor = [100, 100]
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), None])
            self.assertEqual(fake.clip, (0, 0, 3440, 1440))
            self.assertEqual(fake.set_cursor_calls, [])
            self.assertEqual(tuple(fake.cursor), (100, 100))

    def test_pointer_confinement_does_not_warp_cursor_if_focus_and_clip_lost_during_move(self):
        fake = FakeUser32(cursor=(1720, 720), foreground_hwnd=1234)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                # User Alt+Tabs away and Windows automatically clears ClipCursor.
                fake.foreground_hwnd = 9999
                fake.clip = (0, 0, 3440, 1440)
                fake.cursor = [100, 100]
            # Post-move confine_pointer() in _execute_one_step must also leave the cursor alone.
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252)])
            self.assertEqual(fake.clip, (0, 0, 3440, 1440))
            self.assertEqual(fake.set_cursor_calls, [])
            self.assertEqual(tuple(fake.cursor), (100, 100))

    def test_confine_and_pointer_confinement_skip_background_window_or_game_client_clip(self):
        fake_bg = FakeUser32(cursor=(100, 100), foreground_hwnd=9999)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake_bg):
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertFalse(windows_desktop.center_pointer(1234))
            with windows_desktop.pointer_confinement(1234):
                pass
            self.assertEqual(fake_bg.set_cursor_calls, [])
            self.assertEqual(fake_bg.clip_calls, [])

        # If the game already clips the cursor inside its client area (even outside our 8px inset),
        # confine_pointer must not push the cursor away from the game's lock.
        fake_game_clip = FakeUser32(cursor=(762, 182), initial_clip=(760, 180, 765, 185))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake_game_clip):
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertEqual(fake_game_clip.set_cursor_calls, [])
            self.assertEqual(tuple(fake_game_clip.cursor), (762, 182))

        # An unclipped borderless-fullscreen window (clip == full virtual screen) is not a game
        # lock, so confine_pointer still keeps the cursor off the outer 8px screen edge.
        fake_fullscreen = FakeUser32(
            client_origin=(0, 0),
            client_size=(1920, 1080),
            virtual_screen=(0, 0, 1920, 1080),
            cursor=(0, 0),
        )
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake_fullscreen):
            self.assertTrue(windows_desktop.confine_pointer(1234))
            self.assertEqual(tuple(fake_fullscreen.cursor), (8, 8))

    def test_pointer_confine_env_zero_disables_all_confinement(self):
        fake = FakeUser32(cursor=(3200, 1300))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.dict(os.environ, {"POINTER_CONFINE": "0"}):
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertFalse(windows_desktop.center_pointer(1234))
            with windows_desktop.pointer_confinement(1234):
                fake.simulate_relative_move(100, 0)
            self.assertEqual(fake.set_cursor_calls, [])
            self.assertEqual(fake.clip_calls, [])

    def _run_with_stub_env(self, callback, *, focus_sequence=None):
        events = []
        seq = list(focus_sequence) if focus_sequence is not None else []

        class StubDesktop:
            CAPTURE_BEFORE_COUNTDOWN = False

            def window_exists(self, hwnd):
                return True

            def foreground_window(self):
                return seq.pop(0) if seq else 99

            def confine_pointer(self, hwnd):
                events.append(("confine", hwnd))

            @contextmanager
            def pointer_confinement(self, hwnd):
                events.append(("clip_enter", hwnd))
                try:
                    yield
                finally:
                    events.append(("clip_exit", hwnd))

        class StubInputs:
            def set_mouse_button(self, button, pressed):
                events.append(("mouse_btn", button, pressed))
                return True

            def set_key(self, key, pressed):
                events.append(("key", key, pressed))
                return True

            def move_mouse(self, dx, dy):
                events.append(("move", dx, dy))
                return True

            def scroll(self, clicks):
                events.append(("scroll", clicks))
                return True

        stub_desktop = StubDesktop()
        stub_inputs = StubInputs()
        saved_mod = sys.modules.pop("lumine2_client.env.game_env", None)
        had_attr = hasattr(env_pkg, "game_env")
        saved_attr = getattr(env_pkg, "game_env", None)
        try:
            with patch("lumine2_client.env.platform_modules", return_value=(stub_desktop, stub_inputs)):
                game_env = importlib.import_module("lumine2_client.env.game_env")
            env = game_env.GeneralGameEnv.__new__(game_env.GeneralGameEnv)
            env.running = True
            env.stop_event = threading.Event()
            env._executing_realtime = True
            env._focus_wait_seconds = 0.0
            env.action_duration = 0.0
            env.active_keys = set()
            env.game_hwnd = 99
            env._wait = lambda seconds: None

            with patch.object(game_env, "desktop", stub_desktop), \
                 patch.object(game_env, "inputs", stub_inputs):
                result = callback(env)
        finally:
            if saved_mod is not None:
                sys.modules["lumine2_client.env.game_env"] = saved_mod
            else:
                sys.modules.pop("lumine2_client.env.game_env", None)
            if had_attr:
                setattr(env_pkg, "game_env", saved_attr)
            elif hasattr(env_pkg, "game_env"):
                delattr(env_pkg, "game_env")
        return result, events

    def test_game_env_execute_one_step_sequence(self):
        _, events = self._run_with_stub_env(
            lambda env: env._execute_one_step(((300, -120, 2), ["LMB"]))
        )
        self.assertEqual(
            events,
            [
                ("confine", 99),
                ("confine", 99),
                ("mouse_btn", "left", True),
                ("clip_enter", 99),
                ("move", 300, -120),
                ("clip_exit", 99),
                ("confine", 99),
                ("scroll", 2),
            ],
        )

    def test_game_env_confines_only_when_restoring_mouse_buttons_after_focus_loss(self):
        def restore_mouse(env):
            env.active_keys = {"LMB"}
            return env._assert_game_focus()

        restored, events = self._run_with_stub_env(restore_mouse, focus_sequence=[12, 99, 99])
        self.assertTrue(restored)
        self.assertEqual(
            events,
            [
                ("mouse_btn", "left", False),
                ("confine", 99),
                ("mouse_btn", "left", True),
            ],
        )

        def restore_keyboard(env):
            env.active_keys = {"w"}
            return env._assert_game_focus()

        restored_kb, events_kb = self._run_with_stub_env(restore_keyboard, focus_sequence=[12, 99, 99])
        self.assertTrue(restored_kb)
        self.assertEqual(
            events_kb,
            [
                ("key", "w", False),
                ("key", "w", True),
            ],
        )

    def test_stub_env_helper_does_not_leak_parent_package_attribute(self):
        had_attr_before = hasattr(env_pkg, "game_env")
        attr_before = getattr(env_pkg, "game_env", None)
        self._run_with_stub_env(lambda env: None)
        self.assertEqual(hasattr(env_pkg, "game_env"), had_attr_before)
        if had_attr_before:
            self.assertIs(getattr(env_pkg, "game_env"), attr_before)


if __name__ == "__main__":
    unittest.main()
