"""sash/protocol/action_grammar.py: the action DFA, its compiled token table, and the key list."""
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sash.protocol.action_grammar import (
    ALLOWED_KEYS, AE, AS, IM_END, INVALID, MARKERS, SEP, TE, TS, ActionDFA, compile_token_table,
)

KEY_SECTION = "**合法按键名称**"  # "legal key names" heading in sash/assets/default_prompt.txt


def prompt_keys(prompt):
    """Key names listed as '- <group>: KEY KEY ...' lines under the key-name heading."""
    lines = prompt.splitlines()
    start = lines.index(KEY_SECTION) + 1
    keys = []
    for line in lines[start:]:
        line = line.strip()
        if line.startswith("**"):
            break
        if line.startswith("- ") and ":" in line:
            keys.extend(line.split(":", 1)[1].split())
    return keys


class AllowedKeysTests(unittest.TestCase):
    def test_default_prompt_lists_exactly_the_grammar_keys(self):
        prompt = (REPO / "sash" / "assets" / "default_prompt.txt").read_text(encoding="utf-8")
        keys = prompt_keys(prompt)
        self.assertEqual(len(keys), len(set(keys)), "duplicate key in prompt")
        self.assertEqual(set(keys), set(ALLOWED_KEYS))


# A small synthetic vocabulary: every printable ASCII byte as its own token, a few
# multi-byte tokens that cross field boundaries, and the markers as reserved IDs.
_PIECES = [chr(c) for c in range(32, 127)] + ["\n", "Shift", "Space", " 0", "0 ", "12", "hello"]
_TOKENS = {i: piece.encode() for i, piece in enumerate(_PIECES)}
_MARKER_IDS = {marker: len(_PIECES) + i for i, marker in enumerate(MARKERS)}
_TOKENS.update({token_id: marker.encode() for marker, token_id in _MARKER_IDS.items()})
_BY_PIECE = {piece: i for i, piece in enumerate(_PIECES)}


def tokens(*parts):
    """Marker strings map to their reserved ID; other strings split greedily into pieces."""
    ids = []
    for part in parts:
        if part in _MARKER_IDS:
            ids.append(_MARKER_IDS[part])
            continue
        i = 0
        while i < len(part):
            piece = max((p for p in _BY_PIECE if part.startswith(p, i)), key=len)
            ids.append(_BY_PIECE[piece])
            i += len(piece)
    return ids


def action(mouse, *slots):
    parts = [AS, mouse]
    for slot in slots:
        parts += [SEP, slot]
    return parts + [AE]


class CompiledGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dfa = ActionDFA(ALLOWED_KEYS)
        cls.table = compile_token_table(cls.dfa, _TOKENS, set(_MARKER_IDS.values()), _MARKER_IDS,
                                        vocab_size=len(_TOKENS) + 3)

    def walk(self, ids):
        state = self.table.initial_state
        for token_id in ids:
            state = self.table.next_state(state, token_id)
        return state

    def assertComplete(self, *parts):
        state = self.walk(tokens(*parts))
        self.assertNotEqual(state, INVALID, parts)
        self.assertTrue(self.table.complete_states[state], parts)

    def assertRejected(self, *parts):
        self.assertEqual(self.walk(tokens(*parts)), INVALID, parts)

    def test_action_with_and_without_thought(self):
        reply = action("12 -3 +0", "W", "W Shift", "", "", "", "Space")
        self.assertComplete(*reply, IM_END)
        self.assertComplete(TS, "hello, any <|text|> at all", TE, *reply, IM_END)
        self.assertComplete(*reply, IM_END, "\n")
        # "0 " and " 0" are single tokens that span a number and its separator.
        self.assertEqual(tokens("0 0 0"), [_BY_PIECE["0 "], _BY_PIECE["0 "], _BY_PIECE["0"]])
        self.assertComplete(*action("0 0 0", "", "", "", "", "", ""), IM_END)
        self.assertEqual(tokens(" 0 0 0"), [_BY_PIECE[" 0"]] * 3)
        self.assertComplete(*action(" 0 0 0", "", "", "", "", "", ""), IM_END)

    def test_malformed_actions_are_rejected(self):
        self.assertRejected(*action("0 0 0", "Foo", "", "", "", "", ""))      # unknown key
        self.assertRejected(*action("0 0 0", "", "", "", "", ""))             # five slots
        self.assertRejected(*action("0 0", "", "", "", "", "", ""))           # two mouse fields
        self.assertRejected(*action("0 0 0 0", "", "", "", "", "", ""))       # four mouse fields
        self.assertRejected(*action("0 0 0", "WShift", "", "", "", "", ""))   # keys need a space
        self.assertRejected(TS, "hello", AS)                                  # thought must close first
        self.assertRejected(TS, "hello", TE, "hello")                         # no prose after a thought

    def test_initial_state_allows_only_the_two_openers(self):
        allowed = self.table.allowed_token_mask(self.table.initial_state)
        self.assertEqual(set(allowed.nonzero()[0].tolist()), {_MARKER_IDS[AS], _MARKER_IDS[TS]})

    def test_table_matches_the_byte_dfa_for_every_state_and_token(self):
        markers = {token_id: marker for marker, token_id in _MARKER_IDS.items()}
        for state in range(len(self.dfa.states)):
            for token_id, piece in _TOKENS.items():
                if token_id in markers:
                    expected = self.dfa.step_marker(state, markers[token_id])
                else:
                    expected = self.dfa.step_bytes(state, piece)
                self.assertEqual(self.table.next_state(state, token_id), expected,
                                 (self.dfa.states[state], piece))

    def test_commit_keeps_the_state_after_the_last_accepted_draft(self):
        start = self.walk(tokens(AS, "1"))
        inputs = tokens("2", " ", "3", " ")
        states = self.table.state_after_each_input(start, inputs)
        for accepts, index in (((0, 0, 0), 0), ((1, 0, 1), 1), ((1, 1, 0), 2), ((1, 1, 1), 3)):
            self.assertEqual(self.table.commit_verified_state(states, accepts), states[index])
        invalid = self.table.state_after_each_input(start, tokens("x", "1", "1", "1"))
        with self.assertRaisesRegex(ValueError, "invalid grammar transition"):
            self.table.commit_verified_state(invalid, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
