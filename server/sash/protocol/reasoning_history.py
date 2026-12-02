"""Reasoning history for the server's reasoning mode, and the thought format check."""
import copy
import re


class ReasoningHistory:
    """Thought rounds plus the current segment of action frames.

    Every turn with a nonempty thought starts a new round; identical thoughts are
    not deduplicated. That turn's user/assistant pair joins the reasoning history
    (keeping the newest ``history_rounds``) and the action segment is cleared,
    including the frames before it. Every other turn appends to the action
    segment; the server slides it to --action-window-frames.
    """

    def __init__(self, history_rounds: int = 15):
        if history_rounds < 0:
            raise ValueError("history_rounds must be >= 0")
        self.history_rounds = history_rounds
        self.reasoning: list[list[dict]] = []
        self.continuous: list[dict] = []

    @property
    def messages(self) -> list[dict]:
        return [message for pair in self.reasoning for message in pair] + self.continuous

    @property
    def action_frames(self) -> int:
        return len(self.continuous) // 2

    def clear_continuous(self) -> None:
        self.continuous = []

    def drop_oldest_actions(self, count: int) -> None:
        del self.continuous[:2 * count]

    def append_turn(self, user_message: dict, reply: str) -> str | None:
        """Record a completed turn; return "reasoning_new_thought" when it starts a round."""
        content = reply.removesuffix("<|im_end|>")
        pair = [copy.deepcopy(user_message), {"role": "assistant", "content": content}]
        match = re.search(r"<\|thought_start\|>(.*?)<\|thought_end\|>", content, re.DOTALL)
        if match and match.group(1).strip():
            if self.history_rounds:
                self.reasoning.append(pair)
                self.reasoning = self.reasoning[-self.history_rounds:]
            self.clear_continuous()
            return "reasoning_new_thought"
        self.continuous.extend(pair)
        return None


_THOUGHT_MARKER = re.compile(r"<\|thought_(start|end)\|>")


def check_thought_format(reply: str) -> dict | None:
    """Check that every thought block in a reply is closed and non-empty.

    Returns None for a reply without thought markers (an action-only reply).
    Otherwise returns ``{"accepted", "reason", "thought_count"}`` where reason is
    "accepted", "incomplete_thought" (unbalanced, nested or orphan markers) or
    "empty_thought" (a block holding only whitespace). ``thought_count`` counts
    start markers, including malformed ones.
    """
    markers = list(_THOUGHT_MARKER.finditer(reply))
    if not markers:
        return None
    thought_count = sum(marker.group(1) == "start" for marker in markers)
    starts, ends = markers[::2], markers[1::2]
    if len(markers) != 2 * thought_count or any(
        start.group(1) != "start" or end.group(1) != "end"
        for start, end in zip(starts, ends)
    ):
        reason = "incomplete_thought"
    elif any(not reply[start.end():end.start()].strip() for start, end in zip(starts, ends)):
        reason = "empty_thought"
    else:
        reason = "accepted"
    return {"accepted": reason == "accepted", "reason": reason, "thought_count": thought_count}
