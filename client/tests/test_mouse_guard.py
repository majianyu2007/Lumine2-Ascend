"""Unit tests for UserMouseGuard physical mouse takeover pause."""

import time
import unittest
from unittest.mock import patch

from lumine2_client.cli import parse_args
from lumine2_client.env.mouse_guard import UserMouseGuard


class UserMouseGuardTests(unittest.TestCase):
    def test_disabled_when_pause_is_zero(self):
        with UserMouseGuard(pause_seconds=0.0) as guard:
            self.assertFalse(guard.is_paused())
            self.assertEqual(guard.remaining(), 0.0)
            guard.trigger()
            self.assertFalse(guard.is_paused())
            self.assertEqual(guard.remaining(), 0.0)
            self.assertIsNone(guard._thread)

    def test_trigger_pauses_and_expires(self):
        guard = UserMouseGuard(pause_seconds=0.08)
        self.assertFalse(guard.is_paused())
        guard.trigger()
        self.assertTrue(guard.is_paused())
        self.assertGreater(guard.remaining(), 0.0)
        time.sleep(0.10)
        self.assertFalse(guard.is_paused())
        self.assertEqual(guard.remaining(), 0.0)

    def test_non_win32_context_manager_is_safe_noop(self):
        with patch("lumine2_client.env.mouse_guard.sys.platform", "linux"):
            with UserMouseGuard(pause_seconds=0.5) as guard:
                self.assertIsNone(guard._thread)
                self.assertFalse(guard.is_paused())

    def test_cli_parses_and_validates_user_mouse_pause_ms(self):
        default_args = parse_args(["--game", "cyberpunk_2077_en"])
        self.assertEqual(default_args.user_mouse_pause_ms, 0.0)

        custom_args = parse_args(["--game", "cyberpunk_2077_en", "--user-mouse-pause-ms", "750"])
        self.assertEqual(custom_args.user_mouse_pause_ms, 750.0)

        with self.assertRaises(SystemExit):
            parse_args(["--game", "cyberpunk_2077_en", "--user-mouse-pause-ms", "-1"])


if __name__ == "__main__":
    unittest.main()
