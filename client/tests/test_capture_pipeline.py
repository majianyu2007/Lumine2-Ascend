"""Tests for zero-extra-copy BGRA capture storage and post-resize alpha stripping."""

from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client.model import inference


def _load_game_env_class():
    from lumine2_client.env.game_env import GeneralGameEnv
    return GeneralGameEnv


class CapturePipelineTests(unittest.TestCase):
    def test_read_observation_returns_immutable_snapshot_without_extra_copy(self):
        GeneralGameEnv = _load_game_env_class()

        class _StubEnv:
            def __init__(self):
                self.frame_lock = threading.Lock()
                self.frame_buffer = None
                self.frame_num = 0
                self.frame_captured_monotonic = None
                self.frame_captured_at_unix = None
                self.capture_error = None
                self.capture_closed = threading.Event()
                self.max_frame_age_seconds = 10.0
                self.crop_to_window = False

            _store_frame = GeneralGameEnv._store_frame
            _crop_frame_to_window = GeneralGameEnv._crop_frame_to_window
            _read_observation = GeneralGameEnv._read_observation

            def _check_stop(self):
                pass

            def _wait(self, seconds):
                pass

        env = _StubEnv()
        src = np.full((64, 96, 4), 77, dtype=np.uint8)
        env._store_frame(src)
        # Mutating caller's staging buffer after _store_frame must not corrupt stored snapshot.
        src.fill(0)
        obs, meta = env._read_observation()
        self.assertIs(obs, env.frame_buffer)
        self.assertEqual(int(obs[0, 0, 0]), 77)
        self.assertEqual(meta["observation_frame_id"], 1)

        # Next frame replaces self.frame_buffer atomically without mutating previously returned obs.
        src2 = np.full((64, 96, 4), 200, dtype=np.uint8)
        env._store_frame(src2)
        self.assertIsNot(obs, env.frame_buffer)
        self.assertEqual(int(obs[0, 0, 0]), 77)
        self.assertEqual(int(env.frame_buffer[0, 0, 0]), 200)

    def test_process_frame_bgra_matches_bgr_identically(self):
        # Cover both the non-resized path (small cropped window) and the downscaled path (>720p).
        for h, w in ((16, 32), (1080, 1920)):
            with self.subTest(shape=(h, w)):
                bgra = np.zeros((h, w, 4), dtype=np.uint8)
                bgra[:, :, 0] = 10
                bgra[:, :, 1] = 20
                bgra[:, :, 2] = 30
                bgra[:, :, 3] = 255
                bgr = bgra[:, :, :3].copy()

                encoded_bgra = inference.process_frame(bgra)
                encoded_bgr = inference.process_frame(bgr)
                self.assertEqual(encoded_bgra, encoded_bgr)

    def test_windows_start_capture_passes_raw_bgra_and_rate_limits(self):
        from lumine2_client.env import windows_desktop

        callbacks = {}

        class _FakeCapture:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def event(self, fn):
                callbacks[fn.__name__] = fn
                return fn

            def start_free_threaded(self):
                return "control"

        class _FakeFrame:
            def __init__(self, buf):
                self.frame_buffer = buf

            def convert_to_bgr(self):
                raise AssertionError("convert_to_bgr must not be called on full-resolution WGC frames")

        fake_mod = types.ModuleType("windows_capture")
        fake_mod.WindowsCapture = _FakeCapture
        fake_mod.Frame = _FakeFrame
        fake_mod.InternalCaptureControl = object

        stored = []
        errors = []
        with (
            patch.dict(sys.modules, {"windows_capture": fake_mod}),
            patch.object(windows_desktop.time, "monotonic", side_effect=[1.000, 1.002, 1.010]),
        ):
            ctrl = windows_desktop.start_capture(
                1,
                store_frame=stored.append,
                capture_failed=errors.append,
                capture_closed=lambda: None,
                min_capture_interval=0.008,
            )
            self.assertEqual(ctrl, "control")
            f1 = np.full((4, 4, 4), 1, dtype=np.uint8)
            f2 = np.full((4, 4, 4), 2, dtype=np.uint8)
            f3 = np.full((4, 4, 4), 3, dtype=np.uint8)
            callbacks["on_frame_arrived"](_FakeFrame(f1), None)
            callbacks["on_frame_arrived"](_FakeFrame(f2), None)  # within 8ms -> dropped
            callbacks["on_frame_arrived"](_FakeFrame(f3), None)  # after 10ms -> kept

        self.assertEqual(errors, [])
        self.assertEqual(len(stored), 2)
        self.assertIs(stored[0], f1)
        self.assertIs(stored[1], f3)


if __name__ == "__main__":
    unittest.main()
