"""Unit tests for configurable --frame-size and game-window capture cropping."""

import base64
import unittest

import cv2
import numpy as np

from lumine2_client.cli import parse_args
from lumine2_client.model import inference


def _decode_b64_jpeg_shape(b64_str: str) -> tuple[int, int]:
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]  # (width, height)


class FrameSizeAndCropTests(unittest.TestCase):
    def tearDown(self):
        inference.set_target_frame_size("1280x720")

    def test_parse_frame_size_valid_and_clamped(self):
        self.assertEqual(inference.parse_frame_size("1280x720"), (1280, 720))
        self.assertEqual(inference.parse_frame_size("960x540"), (960, 540))
        self.assertEqual(inference.parse_frame_size("2560x1440"), (1920, 1080))
        self.assertIsNone(inference.parse_frame_size("auto"))

    def test_parse_frame_size_rejects_invalid(self):
        for bad in ("720p", "100x50", "0x0", "abcxdef"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    inference.parse_frame_size(bad)

    def test_process_frame_respects_target_and_never_upscales(self):
        frame_1440p = np.zeros((1440, 2560, 3), dtype=np.uint8)
        inference.set_target_frame_size("1280x720")
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_1440p)), (1280, 720))

        # Smaller cropped windows stay at their native resolution (no upscaling)
        frame_small = np.zeros((480, 864, 3), dtype=np.uint8)
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_small)), (864, 480))

        inference.set_target_frame_size("960x540")
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_1440p)), (960, 540))
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_small)), (864, 480))

        inference.set_target_frame_size("auto")
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_1440p)), (1920, 1080))
        self.assertEqual(_decode_b64_jpeg_shape(inference.process_frame(frame_small)), (864, 480))

    def test_cli_parses_frame_size_and_no_crop_window(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("LUMINE_FRAME_SIZE", None)
            args = parse_args(["--game", "cyberpunk_2077_en"])
            self.assertEqual(args.frame_size, "1280x720")
            self.assertFalse(args.no_crop_window)

        with patch.dict("os.environ", {"LUMINE_FRAME_SIZE": "864x480"}):
            from_env = parse_args(["--game", "cyberpunk_2077_en"])
            self.assertEqual(from_env.frame_size, "864x480")

            cli_wins = parse_args(["--game", "cyberpunk_2077_en", "--frame-size", "960x540", "--no-crop-window"])
            self.assertEqual(cli_wins.frame_size, "960x540")
            self.assertTrue(cli_wins.no_crop_window)

        with self.assertRaises(SystemExit):
            parse_args(["--game", "cyberpunk_2077_en", "--frame-size", "bad"])


if __name__ == "__main__":
    unittest.main()
