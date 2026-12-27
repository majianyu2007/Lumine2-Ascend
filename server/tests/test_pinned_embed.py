"""Unit tests for zero-copy pinned host BF16 embed_tokens."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from sash import config
from sash.kernels.pinned_embed import PinnedBF16Embedding, embed_lookup_pinned_bf16


def _cuda_zero_copy_available() -> bool:
    return torch.cuda.is_available() and getattr(torch.version, "hip", None) is None


class PinnedEmbedTests(unittest.TestCase):
    def test_config_setting_defaults_off(self):
        self.assertFalse(config.get_bool("PINNED_EMBED_OFFLOAD", environ={}))
        self.assertTrue(config.get_bool("PINNED_EMBED_OFFLOAD", environ={"PINNED_EMBED_OFFLOAD": "1"}))

    def test_rejects_non_2d_weight(self):
        with self.assertRaises(ValueError):
            PinnedBF16Embedding(torch.zeros(4, dtype=torch.bfloat16))

    @unittest.skipUnless(_cuda_zero_copy_available(), "CUDA GPU required")
    def test_pinned_lookup_matches_gpu_embedding_bit_identically(self):
        torch.manual_seed(0)
        vocab, hidden = 2048, 1536  # non-power-of-two hidden dim exercises tail mask
        weight_cpu = torch.randn(vocab, hidden, dtype=torch.bfloat16)
        weight_gpu = weight_cpu.cuda()
        pinned = PinnedBF16Embedding(weight_cpu)
        self.assertEqual(pinned.nbytes, vocab * hidden * 2)

        for shape in ((1, 1), (1, 4), (2, 17)):
            ids = torch.randint(0, vocab, shape, device="cuda", dtype=torch.long)
            ref = F.embedding(ids, weight_gpu)
            out = embed_lookup_pinned_bf16(ids, pinned)
            self.assertEqual(out.shape, ref.shape)
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(out, ref))

    @unittest.skipUnless(_cuda_zero_copy_available(), "CUDA GPU required")
    def test_pinned_lookup_cuda_graph_compatible(self):
        torch.manual_seed(1)
        vocab, hidden = 512, 1024
        weight_cpu = torch.randn(vocab, hidden, dtype=torch.bfloat16)
        weight_gpu = weight_cpu.cuda()
        pinned = PinnedBF16Embedding(weight_cpu)

        ids = torch.tensor([[3, 17, 129, 511]], device="cuda", dtype=torch.long)
        # Warmup before capture
        _ = embed_lookup_pinned_bf16(ids, pinned)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = embed_lookup_pinned_bf16(ids, pinned)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, F.embedding(ids, weight_gpu)))

        # Mutate input ids in-place and replay graph
        ids.copy_(torch.tensor([[500, 42, 0, 255]], device="cuda", dtype=torch.long))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, F.embedding(ids, weight_gpu)))


if __name__ == "__main__":
    unittest.main()
