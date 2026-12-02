"""special_tokens.py is the only place special token IDs are written."""
from pathlib import Path
import re
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sash import special_tokens as st


class _Tokenizer:
    def __init__(self, overrides=None):
        self.ids = dict(st._EXPECTED)
        self.ids.update(overrides or {})

    def convert_tokens_to_ids(self, text):
        return self.ids[text]

    def encode(self, text, add_special_tokens=False):
        return [self.ids[text]]


class ValidateTests(unittest.TestCase):
    def test_matching_tokenizer_passes(self):
        st.validate(_Tokenizer())

    def test_mismatch_names_every_wrong_token(self):
        with self.assertRaises(RuntimeError) as cm:
            st.validate(_Tokenizer({st.THOUGHT_START: 1, "\n": 2}))
        message = str(cm.exception)
        self.assertIn(st.THOUGHT_START, message)
        self.assertIn("'\\n'", message)
        self.assertNotIn(st.ACTION_START, message)

    def test_phase_and_stop_sets(self):
        self.assertNotIn(st.THOUGHT_START_ID, st.PHASE_CLOSE_IDS)
        self.assertTrue(set(st.STOP_IDS) <= set(st.PHASE_CLOSE_IDS))


class NoLiteralIdsTests(unittest.TestCase):
    def test_special_ids_are_written_only_in_special_tokens(self):
        ids = {v for k, v in vars(st).items() if k.endswith("_ID") and v != st.NEWLINE_ID}
        pattern = re.compile(r"\b(" + "|".join(str(i) for i in sorted(ids)) + r")\b")
        offenders = []
        for path in REPO.rglob("*.py"):
            rel = path.relative_to(REPO).as_posix()
            if rel == "sash/special_tokens.py" or rel.startswith((".", "venv/")):
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{rel}:{lineno}: {line.strip()}")
        self.assertEqual(offenders, [], "import these IDs from special_tokens instead")


if __name__ == "__main__":
    unittest.main()
