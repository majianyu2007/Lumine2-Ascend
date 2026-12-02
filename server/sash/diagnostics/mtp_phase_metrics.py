"""CPU-only counters over metadata already transferred by speculative decode.

The primary acceptance denominator is the actual two or three draft proposals per step,
matching GraphExecutor.run. Reached-only counts also expose sequential rejection.
No extra device reads, logits, RNG calls, or changes to generated tokens.
"""

from sash.special_tokens import (
    ACTION_END_ID, ACTION_START_ID, IM_END_ID, PHASE_CLOSE_IDS,
    THOUGHT_END_ID, THOUGHT_START_ID,
)


def phase_after(phase, token):
    if token == THOUGHT_START_ID:
        return True
    if token in PHASE_CLOSE_IDS:
        return False
    return phase


def bucket():
    return dict(proposed=0, accepted=0, reached=0,
                hop_proposed=[0, 0, 0], hop_accepted=[0, 0, 0], hop_reached=[0, 0, 0])


class PhaseMetrics:
    def __init__(self, first_token):
        self.phase = False
        self.section = None
        self.steps = 0
        self.steps_by_draft_count = {2: 0, 3: 0}
        self.counts = {'reasoning': bucket(), 'action': bucket()}
        self.tokens = dict(total=0, reasoning_body=0, reasoning_with_delimiters=0,
                           action_body=0, action_with_delimiters=0, other=0,
                           reasoning_segments=0, action_segments=0)
        self.observe(first_token)

    def record_step(self, drafts, accepted):
        assert len(drafts) in (2, 3) and 0 <= accepted <= len(drafts)
        phase = self.phase
        self.steps += 1
        self.steps_by_draft_count[len(drafts)] += 1
        for hop, token in enumerate(drafts):
            row = self.counts['reasoning' if phase else 'action']
            row['proposed'] += 1
            row['hop_proposed'][hop] += 1
            if hop <= accepted:  # Includes first rejected proposal, if any.
                row['reached'] += 1
                row['hop_reached'][hop] += 1
            if hop < accepted:
                row['accepted'] += 1
                row['hop_accepted'][hop] += 1
            # Later speculative slots are conditioned on the draft prefix.
            # Only observe() can change the verified phase across steps.
            phase = phase_after(phase, token)

    def observe(self, token):
        self.tokens['total'] += 1
        if token == THOUGHT_START_ID:
            self.tokens['reasoning_segments'] += 1
            self.tokens['reasoning_with_delimiters'] += 1
            self.section = 'reasoning'
        elif token == THOUGHT_END_ID:
            self.tokens['reasoning_with_delimiters'] += 1
            self.section = None
        elif token == ACTION_START_ID:
            self.tokens['action_segments'] += 1
            self.tokens['action_with_delimiters'] += 1
            self.section = 'action'
        elif token == ACTION_END_ID:
            self.tokens['action_with_delimiters'] += 1
            self.section = None
        elif token == IM_END_ID:
            self.tokens['other'] += 1
            self.section = None
        elif self.section is not None:
            self.tokens[self.section + '_body'] += 1
            self.tokens[self.section + '_with_delimiters'] += 1
        else:
            self.tokens['other'] += 1
        self.phase = phase_after(self.phase, token)

    def snapshot(self):
        return dict(schema='mtp_phase_metrics_v2', steps=self.steps,
                    steps_by_draft_count=self.steps_by_draft_count,
                    phase_counts=self.counts, token_counts=self.tokens)
