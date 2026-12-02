"""kernels/gdn_prefill_gva.py: one Triton compile for every prefill length, matching a torch reference."""
from pathlib import Path
import sys
import unittest

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class GdnPrefillGvaTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_single_compile_across_lengths_and_matches_reference(self):
        from sash.kernels.gdn_prefill_gva import _preprocess_gva, gdn_prefill_preprocess_gva

        dev = torch.device("cuda")
        torch.manual_seed(7)
        initial_entries = None
        for T in (17, 63, 970, 983, 996):
            q = torch.randn(1, T, 16, 128, dtype=torch.bfloat16, device=dev)
            k = torch.randn(1, T, 16, 128, dtype=torch.bfloat16, device=dev)
            b = torch.randn(1, T, 32, dtype=torch.bfloat16, device=dev)
            a = torch.randn(1, T, 32, dtype=torch.bfloat16, device=dev)
            A = torch.randn(32, dtype=torch.float32, device=dev)
            dt = torch.randn(32, dtype=torch.float32, device=dev)
            qo, ko, g, beta = gdn_prefill_preprocess_gva(q, k, b, a, A, dt, ratio=2, eps=1e-6)
            cache_map = _preprocess_gva.device_caches[torch.cuda.current_device()][0]
            if initial_entries is None:
                initial_entries = len(cache_map)
            else:
                self.assertEqual(len(cache_map), initial_entries)
            qf = q.float()
            kf = k.float()
            q_ref = (qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
            k_ref = (kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
            b_ref = torch.sigmoid(b.float()).bfloat16()
            g_ref = (-A.float().exp() * torch.nn.functional.softplus(a.float() + dt.float())).bfloat16()
            torch.testing.assert_close(qo, q_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(ko, k_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(beta, b_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(g, g_ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
