"""CPU checks for the reasoning history and the --reasoning / --no-reasoning startup arguments."""
import argparse
import copy
import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

from tests.server_harness import load_server
from sash.protocol.reasoning_history import ReasoningHistory

_SERVER_NS = load_server()


def user(frame):
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "frame:" + str(frame)}},
        {"type": "text", "text": "next action"},
    ]}


def action(frame):
    return "<|action_start|>W " + str(frame) + "<|action_end|>"


def thought(frame, text=None):
    return ("<|thought_start|>" + (str(frame) if text is None else text)
            + "<|thought_end|>" + action(frame))


def pair(frame, reply=None):
    return [user(frame), {"role": "assistant", "content":
                         action(frame) if reply is None else reply}]


class ReasoningHistoryTests(unittest.TestCase):
    def test_new_thought_keeps_only_its_frame_and_clears_execution_segment(self):
        history = ReasoningHistory()
        self.assertEqual(history.append_turn(user(0), thought(0)),
                         "reasoning_new_thought")
        for frame in range(1, 4):
            self.assertIsNone(history.append_turn(user(frame), action(frame)))
        self.assertEqual(history.messages,
                         pair(0, thought(0)) + pair(1) + pair(2) + pair(3))
        self.assertEqual(history.append_turn(user(4), thought(4)),
                         "reasoning_new_thought")
        self.assertEqual(history.continuous, [])
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(4, thought(4)))
        self.assertEqual(len(history.reasoning[1]), 2)
        # A new history turn must never recursively include the earlier prefix.
        self.assertEqual(history.reasoning[0], pair(0, thought(0)))
        self.assertEqual(history.reasoning[1], pair(4, thought(4)))

    def test_reasoning_round_limit_is_configurable_and_evicts_oldest(self):
        for capacity in (1, 15, 19):
            with self.subTest(history_rounds=capacity):
                history = ReasoningHistory(history_rounds=capacity)
                for frame in range(capacity + 3):
                    history.append_turn(user(frame), thought(frame))
                self.assertEqual(len(history.reasoning), capacity)
                expected = [message for frame in range(3, capacity + 3)
                            for message in pair(frame, thought(frame))]
                self.assertEqual(history.messages, expected)

    def test_zero_history_disables_retention_but_preserves_new_thought_boundary(self):
        history = ReasoningHistory(history_rounds=0)
        history.append_turn(user(0), action(0))
        self.assertEqual(history.append_turn(user(1), thought(1)),
                         "reasoning_new_thought")
        self.assertEqual(history.messages, [])
        self.assertEqual(history.reasoning, [])
        self.assertEqual(history.append_turn(user(2), thought(2, text="1")),
                         "reasoning_new_thought")
        self.assertEqual(history.messages, [])

    def test_repeated_thought_is_a_new_round_and_clears_actions(self):
        history = ReasoningHistory()
        history.append_turn(user(0), thought(0, text="move forward"))
        history.append_turn(user(1), action(1))
        repeated = thought(2, text="move forward")
        self.assertEqual(history.append_turn(user(2), repeated), "reasoning_new_thought")
        self.assertEqual(history.reasoning,
                         [pair(0, thought(0, text="move forward")), pair(2, repeated)])
        self.assertEqual(history.continuous, [])

    def test_action_frames_accumulate_until_the_next_thought(self):
        history = ReasoningHistory()
        history.append_turn(user(0), thought(0))
        for frame in range(1, 151):
            self.assertIsNone(history.append_turn(user(frame), action(frame)))
        self.assertEqual(history.action_frames, 150)
        self.assertEqual(history.append_turn(user(151), thought(151)), "reasoning_new_thought")
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(151, thought(151)))

    def test_drop_oldest_actions_keeps_reasoning_and_newest_frames(self):
        history = ReasoningHistory()
        history.append_turn(user(0), thought(0))
        for frame in range(1, 6):
            history.append_turn(user(frame), action(frame))
        history.drop_oldest_actions(3)
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(4) + pair(5))
        self.assertEqual(history.action_frames, 2)

    def test_empty_and_incomplete_thought_do_not_trigger_a_boundary(self):
        history = ReasoningHistory()
        history.append_turn(user(0), thought(0))
        replies = [thought(1, text=" \n "),
                   "<|thought_start|>unfinished" + action(2),
                   "<|thought_end|>orphan" + action(3)]
        for frame, reply in enumerate(replies, 1):
            self.assertIsNone(history.append_turn(user(frame), reply))
        self.assertEqual(history.reasoning, [pair(0, thought(0))])
        self.assertEqual(history.continuous,
                         [message for frame, reply in enumerate(replies, 1)
                          for message in pair(frame, reply)])

    def test_copied_image_message_cannot_be_changed_by_the_caller(self):
        history = ReasoningHistory()
        message = user(0)
        before = copy.deepcopy(message)
        reply = thought(0) + "<|im_end|>"
        history.append_turn(message, reply)
        message["content"][0]["image_url"]["url"] = "mutated"
        message["content"].append({"type": "text", "text": "late addition"})
        self.assertEqual(history.reasoning[0][0], before)
        self.assertEqual(history.reasoning[0][1]["content"], thought(0))

    def test_explicit_continuous_clear_keeps_reasoning(self):
        history = ReasoningHistory()
        history.append_turn(user(0), thought(0))
        history.append_turn(user(1), action(1))
        history.clear_continuous()
        self.assertEqual(history.messages, pair(0, thought(0)))

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            ReasoningHistory(history_rounds=-1)


class StartupArgumentsTests(unittest.TestCase):
    """Run the actual argument parser with model, logging and serving calls replaced."""

    def run_main(self, arguments=(), environment=None):
        events = []
        serve_calls = []
        task_environment = {"MAX_LEN": "4096"}
        task_environment.update(environment or {})
        _SERVER_NS.update(
            argparse=argparse,
            os=SimpleNamespace(getpid=lambda: 1),
            _JsonlHandler=lambda path: None,
            _log=SimpleNamespace(addHandler=lambda handler: None),
            _emit=events.append,
            engine=SimpleNamespace(ATTENTION_BACKEND="fake",
                                  MTP_ROLLBACK=False, FUSED_DECODE_NSPLIT=1),
            MODEL_PATH="fake-model", DEVICE="cpu", DTYPE="float",
            _executor=SimpleNamespace(max_len=4096, mtp_max_len=512),
            _git_commit=lambda: "test",
            init_engine=lambda: None,
            uvicorn=SimpleNamespace(run=lambda *args, **kwargs: serve_calls.append(kwargs)),
            app=object(),
        )
        with patch("sys.argv", ["sash.server", *arguments]), patch.dict(
                "sys.modules", {"sash.cpu_layout": SimpleNamespace(install=lambda engine: None)}),                 patch.dict("os.environ", task_environment):
            _SERVER_NS["main"]()
        self.assertEqual(len(serve_calls), 1)
        return events[-1]

    def test_reasoning_is_the_default(self):
        startup = self.run_main()
        self.assertIs(startup["reasoning"], True)
        self.assertEqual(startup["reasoning_history_rounds"], 15)
        self.assertEqual(startup["action_window_frames"], 120)
        self.assertEqual(startup["force_thinking_steps"], 120)
        self.assertIs(self.run_main(["--reasoning"])["reasoning"], True)

    def test_no_reasoning_keeps_135_frames_by_default(self):
        startup = self.run_main(["--no-reasoning"])
        self.assertIs(startup["reasoning"], False)
        self.assertEqual(startup["action_window_frames"], 135)
        self.assertEqual(startup["force_thinking_steps"], -1)
        self.assertEqual(self.run_main(["--no-reasoning", "--action-window-frames", "9"])
                         ["action_window_frames"], 9)
        self.assertEqual(self.run_main(["--no-reasoning"], {"ACTION_WINDOW_FRAMES": "60"})
                         ["action_window_frames"], 60)

    def test_force_thinking_steps_and_action_window_are_independent(self):
        for steps, window in ((-1, 120), (7, 120), (7, 3), (200, 1)):
            with self.subTest(steps=steps, window=window):
                startup = self.run_main(["--force-thinking-steps", str(steps),
                                         "--action-window-frames", str(window)])
                self.assertEqual(startup["force_thinking_steps"], steps)
                self.assertEqual(startup["action_window_frames"], window)

    def test_explicit_arguments_override_environment_including_zero_rounds(self):
        for rounds in (0, 23):
            with self.subTest(rounds=rounds):
                startup = self.run_main(
                    ["--reasoning-history-rounds", str(rounds), "--action-window-frames", "30"],
                    {"REASONING_HISTORY_ROUNDS": "7", "ACTION_WINDOW_FRAMES": "60"})
                self.assertEqual(startup["reasoning_history_rounds"], rounds)
                self.assertEqual(startup["action_window_frames"], 30)

    def test_environment_defaults(self):
        startup = self.run_main(
            [],
            {"REASONING_HISTORY_ROUNDS": "7", "ACTION_WINDOW_FRAMES": "60", "FORCE_THINKING_STEPS": "45"},
        )
        self.assertEqual(startup["reasoning_history_rounds"], 7)
        self.assertEqual(startup["action_window_frames"], 60)
        self.assertEqual(startup["force_thinking_steps"], 45)

    def assertRejected(self, arguments):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_main(arguments)
        self.assertEqual(caught.exception.code, 2)

    def test_removed_context_scheme_flags_are_rejected(self):
        for arguments in (["--context-scheme", "sash"], ["--context-scheme", "action_sliding"],
                          ["--max-context-images", "135"]):
            with self.subTest(arguments=arguments):
                self.assertRejected(arguments)

    def test_thinking_options_are_rejected_without_reasoning(self):
        for arguments in (["--force-thinking-steps", "6"], ["--reasoning-history-rounds", "3"]):
            with self.subTest(arguments=arguments):
                self.assertRejected(["--no-reasoning", *arguments])

    def test_nonpositive_action_window_is_rejected(self):
        for window in ("0", "-1"):
            for mode in ("--reasoning", "--no-reasoning"):
                with self.subTest(window=window, mode=mode):
                    self.assertRejected([mode, "--action-window-frames", window])

    def test_negative_history_round_count_is_rejected_before_serving(self):
        self.assertRejected(["--reasoning-history-rounds", "-1"])

    def test_reasoning_rejects_stateless(self):
        self.assertRejected(["--stateless"])
        self.assertIs(self.run_main(["--no-reasoning", "--stateless"])["stateless"], True)

if __name__ == "__main__":
    unittest.main()
