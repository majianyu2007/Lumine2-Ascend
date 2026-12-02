"""Action grammar tables (used when ACTION_GRAMMAR=1, the default); building one changes nothing.

Qwen's action/thought markers are atomic special tokens. Ordinary tokens are
walked as their original ByteLevel bytes and can span numbers, spaces and key
names. Ordinary spelling of a marker never acts as a control signal. Thought
body permits every registered non-special token; reserved special tokens only
take their explicitly allowed boundary transitions.

GPU integration: copy ``transitions``, ``token_to_column`` and
``ordinary_token_mask`` to the device once. A thought-state ordinary token stays
in thought; every other transition is ``transitions[state, token_to_column[id]]``
when the column exists. INVALID is a trap, never a committed state. Unreachable
verification rows need the caller's finite fallback distribution, not an
all-minus-infinity softmax. ``action_token_ids`` is the complete union of tokens
legal from any action state, suitable for a gathered main-model action head;
each row still needs its state-dependent mask.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sash import special_tokens as st


INVALID = -1
MARKERS = (st.ACTION_START, st.ACTION_END, st.ACTION_SEP,
           st.THOUGHT_START, st.THOUGHT_END, st.IM_END)
AS, AE, SEP, TS, TE, IM_END = MARKERS

# Key names the model was trained to emit; sash/assets/default_prompt.txt lists the same set.
ALLOWED_KEYS = (
    "LB", "RB", "MB",
    "Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    "Caps", "Esc", "Alt", "Ctrl", "Shift", "RAlt", "RCtrl", "RShift",
    "Space", "Tab", "Backspace", "Enter",
    "PrintScreen", "Insert", "Delete",
    "Home", "End", "PageUp", "PageDown", "Left", "Up", "Right", "Down",
    ";", "=", ",", "-", ".", "/", "`", "[", "\\", "]", "'",
)


@dataclass(frozen=True)
class GrammarPolicy:
    # None preserves arbitrary signed integer magnitudes and space runs. A digit
    # cap is a representation-length policy, NOT a verified mouse range. It also
    # limits leading zeros; keep it disabled unless the consumer contract agrees.
    max_integer_digits: int | None = None
    max_space_run: int | None = None

    def __post_init__(self):
        for name in ("max_integer_digits", "max_space_run"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be None or a positive integer")


class ActionDFA:
    """Byte reference DFA plus atomic-marker transitions, independent of tokenizer."""

    def __init__(self, allowed_keys, policy=GrammarPolicy()):
        self.policy = policy
        self.allowed_keys = tuple(sorted(set(allowed_keys)))
        if not self.allowed_keys or any(not key or not key.isascii() or any(c.isspace() for c in key)
                                        for key in self.allowed_keys):
            raise ValueError("Keys must be nonempty ASCII strings without whitespace")
        self.key_children, self.key_terminal = [{}], [False]
        for key in self.allowed_keys:
            node = 0
            for byte in key.encode("ascii"):
                child = self.key_children[node].get(byte)
                if child is None:
                    child = len(self.key_children)
                    self.key_children[node][byte] = child
                    self.key_children.append({})
                    self.key_terminal.append(False)
                node = child
            self.key_terminal[node] = True
        self.states, self._ids = [], {}
        self.initial_state = self._intern(("initial",))
        self.thought_state = self._intern(("thought",))
        self.expect_action_state = self._intern(("expect_action",))
        alphabet = set(b"0123456789+- \r\n")
        for key in self.allowed_keys:
            alphabet.update(key.encode("ascii"))
        self.alphabet = frozenset(alphabet)
        self.byte_edges, self.marker_edges = [], []
        index = 0
        while index < len(self.states):
            state = self.states[index]
            byte_edges = {}
            for byte in sorted(alphabet):
                target = self._next_byte_state(state, byte)
                if target is not None:
                    byte_edges[byte] = self._intern(target)
            marker_edges = {marker: self._intern(target)
                            for marker, target in self._next_marker_states(state).items()}
            self.byte_edges.append(byte_edges)
            self.marker_edges.append(marker_edges)
            index += 1
        self.reasoning_states = np.array([s[0] == "thought" for s in self.states], dtype=np.bool_)
        self.action_states = np.array([s[0] not in ("initial", "thought") for s in self.states], dtype=np.bool_)
        self.complete_states = np.array([s[0] in ("done", "closed", "tail") for s in self.states], dtype=np.bool_)

    def _intern(self, state):
        if state not in self._ids:
            self._ids[state] = len(self.states)
            self.states.append(state)
        return self._ids[state]

    def _space(self, previous):
        if self.policy.max_space_run is None:
            return 0
        return previous + 1 if previous < self.policy.max_space_run else None

    def _digits(self, previous):
        if self.policy.max_integer_digits is None:
            return 0
        return previous + 1 if previous < self.policy.max_integer_digits else None

    def _next_byte_state(self, state, byte):
        kind = state[0]
        digit = 48 <= byte <= 57
        if kind == "number_start":
            _, field, run = state
            if digit:
                return ("number_digits", field, self._digits(0))
            if byte in (43, 45):
                return ("number_sign", field)
            if byte == 32 and (run := self._space(run)) is not None:
                return ("number_start", field, run)
        elif kind == "number_sign":
            if digit:
                return ("number_digits", state[1], self._digits(0))
        elif kind == "number_digits":
            _, field, count = state
            if digit and (count := self._digits(count)) is not None:
                return ("number_digits", field, count)
            if byte == 32:
                return (("number_start", field + 1, self._space(0)) if field < 2
                        else ("header_done", self._space(0)))
        elif kind == "header_done":
            if byte == 32 and (run := self._space(state[1])) is not None:
                return ("header_done", run)
        elif kind == "slot":
            _, slot, node, run = state
            if byte == 32 and (node == 0 or self.key_terminal[node]):
                run = self._space(run if node == 0 else 0)
                if run is not None:
                    return ("slot", slot, 0, run)
            child = self.key_children[node].get(byte)
            if child is not None:
                return ("slot", slot, child, 0)
        elif kind in ("done", "closed", "tail") and byte in (10, 13):
            run = self._space(state[1] if kind == "tail" else 0)
            if run is not None:
                return ("tail", run)
        return None

    def _next_marker_states(self, state):
        kind = state[0]
        if kind == "initial":
            return {AS: ("number_start", 0, 0), TS: ("thought",)}
        if kind == "thought":
            return {TE: ("expect_action",)}
        if kind == "expect_action":
            return {AS: ("number_start", 0, 0)}
        if kind == "header_done" or (kind == "number_digits" and state[1] == 2):
            return {SEP: ("slot", 0, 0, 0)}
        if kind == "slot" and (state[2] == 0 or self.key_terminal[state[2]]):
            return ({SEP: ("slot", state[1] + 1, 0, 0)} if state[1] < 5 else {AE: ("done",)})
        if kind == "done":
            return {IM_END: ("closed",)}
        return {}

    def step_bytes(self, state, token_bytes):
        if state == INVALID or not token_bytes:
            return INVALID
        if state == self.thought_state:
            return state
        for byte in token_bytes:
            state = self.byte_edges[state].get(byte, INVALID)
            if state == INVALID:
                break
        return state

    def step_marker(self, state, marker):
        return INVALID if state == INVALID else self.marker_edges[state].get(marker, INVALID)


def _bytelevel_decoder():
    values = list(range(ord("!"), ord("~") + 1)) + list(range(161, 173)) + list(range(174, 256))
    characters = values.copy()
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): byte for byte, character in zip(values, characters)}


def tokenizer_token_bytes(tokenizer):
    """Read original BPE bytes; decoding tokens one by one would lose UTF-8 parts."""
    backend_text = tokenizer.backend_tokenizer.to_str()
    backend = json.loads(backend_text)
    if backend.get("model", {}).get("type") != "BPE" or backend.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("Only the validated Qwen ByteLevel BPE tokenizer is supported")
    reverse = _bytelevel_decoder()
    tokens = {int(token_id): bytes(reverse[char] for char in spelling)
              for spelling, token_id in backend["model"]["vocab"].items()}
    reserved = set(tokenizer.all_special_ids)
    for added in backend["added_tokens"]:
        tokens[added["id"]] = added["content"].encode("utf-8")
        if added["special"]:
            reserved.add(added["id"])
    markers = {}
    for marker in MARKERS:
        encoded = tokenizer.encode(marker, add_special_tokens=False)
        if len(encoded) != 1 or encoded[0] not in reserved or tokens[encoded[0]] != marker.encode():
            raise ValueError(f"Grammar marker must be one reserved special token: {marker}")
        markers[marker] = encoded[0]
    return tokens, reserved, markers, hashlib.sha256(backend_text.encode()).hexdigest()


def commit_index(accepts):
    """Index of the last verified input in [confirm,d0,d1,d2], not sum(accepts)."""
    if len(accepts) != 3:
        raise ValueError("Three speculative acceptance flags required")
    count = 0
    for accepted in accepts:
        if not accepted:
            break
        count += 1
    return count


@dataclass
class CompiledGrammar:
    transitions: np.ndarray
    token_ids: np.ndarray
    token_to_column: np.ndarray
    ordinary_token_mask: np.ndarray
    action_token_ids: np.ndarray
    reasoning_states: np.ndarray
    action_states: np.ndarray
    complete_states: np.ndarray
    metadata: dict

    @property
    def initial_state(self):
        return self.metadata["initial_state"]

    @property
    def thought_state(self):
        return self.metadata["thought_state"]

    @property
    def vocab_size(self):
        return len(self.token_to_column)

    def next_state(self, state, token_id):
        if state == INVALID or not 0 <= state < len(self.transitions) or not 0 <= token_id < self.vocab_size:
            return INVALID
        if state == self.thought_state and self.ordinary_token_mask[token_id]:
            return state
        column = self.token_to_column[token_id]
        return INVALID if column < 0 else int(self.transitions[state, column])

    def allowed_token_mask(self, state):
        result = np.zeros(self.vocab_size, dtype=np.bool_)
        if 0 <= state < len(self.transitions):
            if state == self.thought_state:
                result[:] = self.ordinary_token_mask
            result[self.token_ids[self.transitions[state] >= 0]] = True
        return result

    def state_after_each_input(self, state, input_ids):
        states = []
        for token_id in input_ids:
            state = self.next_state(state, int(token_id))
            states.append(state)
        return states

    def commit_verified_state(self, states_after_inputs, accepts):
        if len(states_after_inputs) != 4:
            raise ValueError("Expected four states after [confirm,d0,d1,d2]")
        state = int(states_after_inputs[commit_index(accepts)])
        if state == INVALID:
            raise ValueError("Cannot commit an invalid grammar transition")
        return state

    def save(self, path):
        arrays = {name: getattr(self, name) for name in self.__dataclass_fields__ if name != "metadata"}
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, **arrays, metadata=json.dumps(self.metadata, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name].copy() for name in cls.__dataclass_fields__ if name != "metadata"}
            return cls(**arrays, metadata=json.loads(str(data["metadata"])))


def compile_token_table(dfa, token_bytes, reserved_ids, marker_ids, vocab_size=None, tokenizer_sha256=None):
    """Build sparse valid edges through a token-byte trie, then compact columns.

    Full-vocabulary dense [states,V] storage is never constructed. The union is
    derived by successful DFA transitions, not corpus frequency or a fixed list
    of token IDs. Tokenization alternatives and multi-character tokens survive.
    """
    started = time.perf_counter()
    vocab_size = max(token_bytes) + 1 if vocab_size is None else vocab_size
    if vocab_size <= max(token_bytes) or any(i not in token_bytes for i in reserved_ids):
        raise ValueError("Vocabulary size/reserved IDs do not match registered tokens")
    if set(marker_ids) != set(MARKERS) or any(marker_ids[m] not in reserved_ids or token_bytes[marker_ids[m]] != m.encode()
                                             for m in MARKERS):
        raise ValueError("All grammar markers must have matching reserved-token bytes")
    ordinary = np.zeros(vocab_size, dtype=np.bool_)
    children, leaves = [{}], [[]]
    candidates = 0
    for token_id, piece in token_bytes.items():
        if token_id in reserved_ids:
            continue
        ordinary[token_id] = True
        if not piece or any(byte not in dfa.alphabet for byte in piece):
            continue
        candidates += 1
        node = 0
        for byte in piece:
            child = children[node].get(byte)
            if child is None:
                child = len(children)
                children[node][byte] = child
                children.append({})
                leaves.append([])
            node = child
        leaves[node].append(token_id)
    rows = []
    for origin in range(len(dfa.states)):
        row = {marker_ids[marker]: state for marker, state in dfa.marker_edges[origin].items()}
        if origin != dfa.thought_state:
            pending = [(0, origin)]
            while pending:
                node, state = pending.pop()
                for token_id in leaves[node]:
                    row[token_id] = state
                for byte, child in children[node].items():
                    target = dfa.byte_edges[state].get(byte)
                    if target is not None:
                        pending.append((child, target))
        rows.append(row)
    union = sorted({token_id for row in rows for token_id in row})
    action_union = sorted({token_id for state, row in enumerate(rows) if dfa.action_states[state]
                           for token_id in row})
    token_ids = np.array(union, dtype=np.int32)
    token_to_column = np.full(vocab_size, INVALID, dtype=np.int32)
    token_to_column[token_ids] = np.arange(len(union), dtype=np.int32)
    dtype = np.int16 if len(dfa.states) <= np.iinfo(np.int16).max else np.int32
    transitions = np.full((len(rows), len(union)), INVALID, dtype=dtype)
    for state, row in enumerate(rows):
        for token_id, target in row.items():
            transitions[state, token_to_column[token_id]] = target
    metadata = {
        "schema_version": 1, "enabled_by_default": False,
        "marker_semantics": "atomic reserved special IDs; ordinary marker spellings are text, never control",
        "thought_semantics": "every registered non-special token is free text; only thought_end is a legal reserved special",
        "policy": vars(dfa.policy), "allowed_keys": list(dfa.allowed_keys),
        "initial_state": dfa.initial_state, "thought_state": dfa.thought_state,
        "marker_ids": marker_ids, "reserved_ids": sorted(reserved_ids),
        "states": [list(state) for state in dfa.states],
        "vocab_size": vocab_size, "registered_token_count": len(token_bytes),
        "unregistered_rows_blocked": vocab_size - len(token_bytes),
        "tokenizer_sha256": tokenizer_sha256,
        "state_count": len(rows), "column_count": len(union),
        "action_union_count": len(action_union), "candidate_ascii_tokens": candidates,
        "token_trie_nodes": len(children), "valid_table_edges": sum(map(len, rows)),
        "transition_bytes": transitions.nbytes,
        "dense_int32_bytes_avoided": len(rows) * vocab_size * 4,
        "build_seconds": time.perf_counter() - started,
    }
    return CompiledGrammar(transitions, token_ids, token_to_column, ordinary,
                           np.array(action_union, dtype=np.int32), dfa.reasoning_states,
                           dfa.action_states, dfa.complete_states, metadata)


def build_from_tokenizer(tokenizer, allowed_keys=ALLOWED_KEYS, policy=GrammarPolicy(), vocab_size=None):
    tokens, reserved, markers, digest = tokenizer_token_bytes(tokenizer)
    return compile_token_table(ActionDFA(allowed_keys, policy), tokens, reserved, markers,
                               vocab_size=vocab_size, tokenizer_sha256=digest)


def main():
    import argparse
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--max-integer-digits", type=int)
    parser.add_argument("--max-space-run", type=int)
    args = parser.parse_args()
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    table = build_from_tokenizer(tokenizer, ALLOWED_KEYS,
                                 GrammarPolicy(args.max_integer_digits, args.max_space_run), args.vocab_size)
    table.metadata["total_build_seconds_including_tokenizer"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.save(args.output)
    metadata = {key: value for key, value in table.metadata.items() if key != "states"}
    metadata["artifact_bytes"] = args.output.stat().st_size
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
