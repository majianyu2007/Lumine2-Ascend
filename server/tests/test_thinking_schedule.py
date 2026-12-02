"""CPU-only scheduling regressions; no model loading or GPU dependencies."""
from types import SimpleNamespace
import unittest

from tests.server_harness import load_server


class ThinkingScheduleTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(steps_since_thinking=0, history=[])
        self.ns = load_server()
        self.ns.update(_state=self.state, _force_thinking_steps=135,
                       _reasoning=True)

    def turn(self, voluntary=False):
        forced = self.ns["_should_force_thinking"]()
        self.ns["_record_thinking_result"](forced or voluntary)
        return forced

    def test_forces_135th_turn_and_repeats(self):
        self.assertEqual([i for i in range(1, 271) if self.turn()], [135, 270])

    def test_voluntary_thought_restarts_interval(self):
        for _ in range(100):
            self.assertFalse(self.turn())
        self.assertFalse(self.turn(voluntary=True))
        self.assertEqual([i for i in range(1, 136) if self.turn()], [135])

    def test_one_forces_every_turn(self):
        self.ns["_force_thinking_steps"] = 1
        self.assertTrue(all(self.turn() for _ in range(5)))

    def test_session_reset_restarts_interval(self):
        self.state = self.ns["SessionState"]()
        self.ns["_state"] = self.state
        for _ in range(134):
            self.assertFalse(self.turn())
        self.state.reset()
        self.assertEqual([i for i in range(1, 136) if self.turn()], [135])

    def test_nonpositive_disables_forcing(self):
        for limit in (0, -1, -10):
            with self.subTest(limit=limit):
                self.ns["_force_thinking_steps"] = limit
                self.state.steps_since_thinking = 1000
                self.assertFalse(self.turn())

    def test_history_trim_preserves_schedule(self):
        self.ns.update(_reasoning=False, _action_window_frames=135)
        for _ in range(134):
            self.assertFalse(self.turn())
            self.state.history.extend([{}, {}])
            self.ns["_advance_context_window"]()
        self.assertEqual(len(self.state.history), 268)
        self.assertTrue(self.turn())
        self.state.history.extend([{}, {}])
        self.ns["_advance_context_window"]()
        self.assertEqual(len(self.state.history), 268)
        self.assertEqual([i for i in range(1, 136) if self.turn()], [135])


if __name__ == "__main__":
    unittest.main()
