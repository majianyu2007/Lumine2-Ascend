"""CUDA event spans resolved only after the server's existing synchronization.

Pure reasoning steps start inside thought text and emit only thought body tokens.
Any step emitting a delimiter or mixing phases is reported separately. No time
is apportioned across tokens generated together by the speculative graph.
"""
import torch

from sash.special_tokens import ACTION_START_ID, PHASE_CLOSE_IDS, STOP_IDS, THOUGHT_START_ID

SPECIAL = {THOUGHT_START_ID, *PHASE_CLOSE_IDS}


def make_event_pool(size=513):
    pool = {
        'start': torch.cuda.Event(enable_timing=True),
        'end': torch.cuda.Event(enable_timing=True),
        'steps': [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(size)
        ],
    }
    # Create CUDA handles once at model startup, outside all measured requests.
    for event in [pool['start'], pool['end']] + [e for pair in pool['steps'] for e in pair]:
        event.record()
    torch.cuda.synchronize()
    return pool


class DecodePhaseTimer:
    def __init__(self, pool):
        self.pool = pool
        self.records = []
        pool['start'].record()

    def begin_step(self, section):
        self.section = section
        idx = len(self.records)
        if idx < len(self.pool['steps']):
            self.pair = self.pool['steps'][idx]
            self.pair[0].record()
        else:
            self.pair = None

    def finish_step(self, emitted, remaining, drafts, accepted):
        if self.pair is not None:
            self.pair[1].record()
        tokens = []
        labels = []
        section = self.section
        for token in emitted[:remaining]:
            tokens.append(int(token))
            if token in SPECIAL:
                labels.append('delimiter')
                section = (
                    'reasoning' if token == THOUGHT_START_ID
                    else ('action' if token == ACTION_START_ID else None)
                )
            else:
                labels.append(section + '_body' if section else 'other')
            if token in STOP_IDS:
                break
        category = 'boundary'
        if self.section == 'reasoning' and labels and all(l == 'reasoning_body' for l in labels):
            category = 'pure_reasoning'
        elif self.section == 'action' and labels and all(l == 'action_body' for l in labels):
            category = 'pure_action'
        elif labels and all(l == 'other' for l in labels):
            category = 'other'
        self.records.append({
            'step': len(self.records),
            'category': category,
            'start_section': self.section,
            'token_ids': tokens,
            'token_labels': labels,
            'drafts': drafts,
            'accepted': accepted,
        })

    def finish(self):
        self.pool['end'].record()

    def snapshot(self):
        # Caller has already executed the server's one existing end-of-turn sync.
        start = self.pool['start']
        rows = []
        for record, (a, b) in zip(self.records, self.pool['steps']):
            row = dict(record)
            row.update(
                start_ms=start.elapsed_time(a),
                end_ms=start.elapsed_time(b),
                step_ms=a.elapsed_time(b),
            )
            rows.append(row)
        return {
            'schema': 'decode_phase_timing_v1',
            'unit': 'ms',
            'run_ms': start.elapsed_time(self.pool['end']),
            'scope': (
                'decode steps only, CUDA event elapsed incl scheduling gaps; '
                'excludes prompt prefill, initial seed work, and mixed/delimiter '
                'steps from pure-step averages'
            ),
            'startup_ms': rows[0]['start_ms'] if rows else None,
            'steps': rows,
        }
