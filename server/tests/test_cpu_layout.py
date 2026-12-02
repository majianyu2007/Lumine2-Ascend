"""sash/cpu_layout.py: M-RoPE prefill positions computed on CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash import cpu_layout
from sash.special_tokens import IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID


class PositionIdTests(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace()
        cpu_layout.install(self.engine)

    def positions(self, tokens, grid=None, start=0):
        ids = torch.tensor([tokens])
        grid_thw = torch.tensor(grid) if grid is not None else None
        return self.engine.compute_prefill_position_ids(ids, grid_thw, start)

    def test_text_positions_count_up_from_start(self):
        pos = self.positions([10, 11, 12], start=5)
        self.assertEqual(pos.tolist(), [[5, 6, 7]] * 3)
        self.assertEqual(pos._next_rope, 8)

    def test_image_span_uses_temporal_row_column_positions(self):
        # One 1x4x4 patch grid merges 2x2 into a 2x2 block of image pads.
        tokens = [10, VISION_START_ID] + [IMAGE_PAD_ID] * 4 + [VISION_END_ID, 11]
        pos = self.positions(tokens, grid=[[1, 4, 4]])
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 2, 2, 2, 4, 5])
        self.assertEqual(pos[1].tolist(), [0, 1, 2, 2, 3, 3, 4, 5])
        self.assertEqual(pos[2].tolist(), [0, 1, 2, 3, 2, 3, 4, 5])
        self.assertEqual(pos._next_rope, 6)


if __name__ == "__main__":
    unittest.main()
