"""CPU-only checks for the thought format check used by the decode guard."""
from pathlib import Path
import sys
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.protocol.reasoning_history import check_thought_format


def thought(text):
    return "<|thought_start|>" + text + "<|thought_end|>"


class ThoughtFormatTests(unittest.TestCase):
    def test_reply_without_thought_markers_is_not_checked(self):
        for reply in ("", "<|action_start|>W<|action_end|>",
                      "普通文字", "<|thought_unknown|>"):
            with self.subTest(reply=reply):
                self.assertIsNone(check_thought_format(reply))

    def test_closed_nonempty_thoughts_are_accepted_in_any_language(self):
        for reply in (thought("向前走"), thought("move forward"),
                      thought("a") + "<|action_start|>W<|action_end|>",
                      thought("一") + thought("two")):
            with self.subTest(reply=reply):
                self.assertEqual(check_thought_format(reply),
                                 {"accepted": True, "reason": "accepted",
                                  "thought_count": reply.count("<|thought_start|>")})

    def test_empty_thought_is_rejected(self):
        for text in ("", " \n\t　"):
            for reply in (thought(text), thought("abc") + thought(text),
                          thought(text) + thought("abc")):
                with self.subTest(reply=reply):
                    result = check_thought_format(reply)
                    self.assertFalse(result["accepted"])
                    self.assertEqual(result["reason"], "empty_thought")

    def test_missing_nested_and_orphan_markers_are_rejected(self):
        malformed = (
            ("<|thought_start|>中文", 1),
            ("中文<|thought_end|>", 0),
            ("<|thought_start|>" + thought("中文") + "<|thought_end|>", 2),
            ("<|thought_end|><|thought_start|>中文", 1),
            (thought("中文") + "<|thought_start|>中文", 2),
            (thought("中文") + "<|thought_end|>", 1),
            (thought("中文") + "<|thought_end|><|thought_start|>", 2),
        )
        for reply, count in malformed:
            with self.subTest(reply=reply):
                result = check_thought_format(reply)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["reason"], "incomplete_thought")
                self.assertEqual(result["thought_count"], count)


if __name__ == "__main__":
    unittest.main()
