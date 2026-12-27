"""Options for programs that start the client: --window-id and --stop-on-stdin-close."""

from contextlib import redirect_stderr
import io
import os
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from lumine2_client import cli, config

GAME = ["--game", "genshin_impact_cn"]  # config.json names a process for this game


class WindowIdTests(unittest.TestCase):
    def refused(self, *arguments):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            cli.parse_args([*GAME, *arguments])
        return errors.getvalue()

    def test_a_window_id_is_decimal_or_hexadecimal(self):
        self.assertEqual(cli.parse_args([*GAME, "--window-id", "0x3600007"]).window_id, 0x3600007)
        self.assertEqual(cli.parse_args([*GAME, "--window-id", "1234"]).window_id, 1234)
        self.assertIsNone(cli.parse_args(GAME).window_id)

    def test_other_values_are_refused(self):
        for value in ("0", "-5", "game", "0x", "1.5", ""):
            with self.subTest(value=value):
                self.assertIn("--window-id", self.refused(f"--window-id={value}"))

    def test_a_window_id_and_a_process_name_exclude_each_other(self):
        self.assertIn("not allowed with", self.refused("--window-id", "7", "--process-name", "G.exe"))

    def test_a_window_id_overrides_the_process_name_in_the_config(self):
        args = cli.parse_args(GAME)
        config.apply_config(args, cli.list_games())
        self.assertTrue(args.process_name)
        args = cli.parse_args([*GAME, "--window-id", "7"])
        config.apply_config(args, cli.list_games())
        self.assertIsNone(args.process_name)


class StopOnStdinCloseTests(unittest.TestCase):
    def test_the_option_needs_a_game_and_an_open_input(self):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            cli.parse_args(["--stop-on-stdin-close"])
        self.assertIn("needs --game", errors.getvalue())
        with patch.object(sys, "stdin", None), redirect_stderr(io.StringIO()) as errors, \
                self.assertRaises(SystemExit):
            cli.parse_args([*GAME, "--stop-on-stdin-close"])
        self.assertIn("needs an open standard input", errors.getvalue())

    def test_the_stop_event_is_set_when_the_other_end_closes(self):
        for close in (True, False):  # closed properly, or sent data first
            with self.subTest(close=close):
                read_end, write_end = os.pipe()
                self.addCleanup(os.close, read_end)
                stop = threading.Event()
                cli.stop_when_closed(read_end, stop)
                if not close:
                    os.write(write_end, b"ignored\n")
                self.assertFalse(stop.wait(0.2))
                os.close(write_end)
                self.assertTrue(stop.wait(5))

    def test_a_broken_descriptor_counts_as_closed(self):
        read_end, write_end = os.pipe()
        os.close(write_end)
        os.close(read_end)
        stop = threading.Event()
        cli.stop_when_closed(read_end, stop)
        self.assertTrue(stop.wait(5))

    def test_a_client_waiting_for_its_input_still_exits_on_its_own(self):
        # A reader blocked on the inherited input must not keep or crash the interpreter.
        code = ("import sys, threading; from lumine2_client import cli; "
                "cli.stop_when_closed(sys.stdin.fileno(), threading.Event()); print('done')")
        process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        try:
            output, errors = process.communicate(timeout=30)
        finally:
            process.kill()
        self.assertEqual((process.returncode, output.strip(), errors), (0, "done", ""))


if __name__ == "__main__":
    unittest.main()
