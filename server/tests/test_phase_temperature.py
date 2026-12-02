from pathlib import Path
import sys
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sash.kernels.phase_temperature import scale_target, commit_verified_phase
from sash.special_tokens import ACTION_START_ID, THOUGHT_END_ID, THOUGHT_START_ID


class PhaseTemperatureTests(unittest.TestCase):
    def test_boundaries_in_every_slot(self):
        for initial in (False, True):
            for boundary in (THOUGHT_START_ID, THOUGHT_END_ID, ACTION_START_ID):
                for slot in range(4):
                    tokens = [42] * 4
                    tokens[slot] = boundary
                    expected = [initial] * slot + [boundary == THOUGHT_START_ID] * (4-slot)
                    logits = torch.arange(28, dtype=torch.float32).reshape(4, 7)
                    scaled, phases = scale_target(logits, torch.tensor(tokens), torch.tensor(initial), .6, 1.)
                    self.assertEqual(phases.tolist(), expected)
                    for i, phase in enumerate(expected):
                        torch.testing.assert_close(scaled[i], logits[i] / (.6 if phase else 1.))

    def test_rejected_delimiters_do_not_commit(self):
        for tokens in ([42, THOUGHT_START_ID, 42, THOUGHT_END_ID], [THOUGHT_START_ID, THOUGHT_END_ID, THOUGHT_START_ID, 42]):
            _, phases = scale_target(torch.zeros(4, 5), torch.tensor(tokens), torch.tensor(False), .6, 1.)
            for accepts, count in (([0,1,1],0),([1,0,1],1),([1,1,0],2),([1,1,1],3)):
                state = torch.tensor(False)
                commit_verified_phase(state, phases, torch.tensor(accepts))
                self.assertEqual(state.item(), phases[count].item())

    def test_action_restored_and_default_unchanged(self):
        logits = torch.randn(4, 17)
        tokens = torch.tensor([THOUGHT_START_ID, 12, THOUGHT_END_ID, ACTION_START_ID])
        result, phases = scale_target(logits, tokens, torch.tensor(False), .6, 1.)
        torch.testing.assert_close(result[2:], logits[2:])
        default, _ = scale_target(logits, tokens, torch.tensor(True), 1., 1.)
        torch.testing.assert_close(default, logits)

    def test_reasoning_top_p_only_and_after_temperature(self):
        logits = torch.tensor([[4., 3., 2., 1., 0.]]).repeat(4, 1)
        tokens = torch.tensor([THOUGHT_START_ID, 42, THOUGHT_END_ID, ACTION_START_ID])
        result, phases = scale_target(logits, tokens, torch.tensor(False), .6, 1., .95)
        # T=.6 probabilities: .811, .153, .029, .0055, .001; keep first two.
        self.assertEqual((result[:2] > -1e29).tolist(), [[True, True, False, False, False]] * 2)
        torch.testing.assert_close(result[:2, :2], logits[:2, :2] / .6)
        torch.testing.assert_close(result[2:], logits[2:], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result.softmax(-1)[0, 2:].sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_exact_sampler_with_masked_vocabulary_chunks(self):
        from sash.kernels.spec_sampler_exact_parallel import lse, spec_sample_t4
        logits = torch.full((4, 248320), -30., device='cuda')
        logits[:, 245000] = 4.
        logits[:, 245001] = 3.
        tokens = torch.tensor([THOUGHT_START_ID, 42, 42, 42], device='cuda')
        p, _ = scale_target(logits, tokens, torch.tensor(False, device='cuda'), .6, 1., .95)
        q = torch.zeros((3, 248320), device='cuda')
        drafts = torch.tensor([0, 1, 2], device='cuda')
        rand = torch.full((3,), -.5, device='cuda')
        normalizers, accepts = lse(p, q, drafts, rand)
        torch.testing.assert_close(normalizers[:, 0], torch.logsumexp(p[:3], -1))
        self.assertEqual(accepts.tolist(), [0, 0, 0])
        for seed in range(8):
            _, sampled = spec_sample_t4(p, q, drafts, rand, seed)
            self.assertTrue(all(x in (245000, 245001) for x in sampled.tolist()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_graph_replay_and_rejection(self):
        logits = torch.randn(4, 17, device='cuda')
        tokens = torch.tensor([42, THOUGHT_START_ID, 42, THOUGHT_END_ID], device='cuda')
        accepts = torch.tensor([0,1,1], device='cuda')
        state = torch.tensor(False, device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result, phases = scale_target(logits, tokens, state, .6, 1., .95)
                commit_verified_phase(state, phases, accepts)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result, phases = scale_target(logits, tokens, state, .6, 1., .95)
            commit_verified_phase(state, phases, accepts)
        for initial in (False, True):
            for count in range(4):
                state.fill_(initial)
                accepts.copy_(torch.tensor([int(i<count) for i in range(3)], device='cuda'))
                expected, expected_phases = scale_target(logits, tokens, state, .6, 1., .95)
                graph.replay()
                torch.testing.assert_close(result, expected)
                self.assertEqual(state.item(), expected_phases[count].item())

    def test_action_top_p_filters_action_rows_and_respects_cuda_and_bf16_histogram(self):
        logits = torch.tensor([[4., 3., 2., 1., 0.]]).repeat(4, 1)
        tokens = torch.tensor([THOUGHT_START_ID, 42, THOUGHT_END_ID, ACTION_START_ID])
        # Reasoning rows (0..1) use reasoning_top_p=0.90; action rows (2..3) use action_top_p=0.90.
        result, phases = scale_target(
            logits, tokens, torch.tensor(False), 1.0, 1.0,
            reasoning_top_p=0.90, action_top_p=0.90,
        )
        self.assertEqual(phases.tolist(), [True, True, False, False])
        # exp([4,3,2,1,0]) softmax ~ [0.636, 0.234, 0.086, 0.032, 0.012]:
        # cumulative before idx 2 is 0.870 < 0.90 (keep idx 2), before idx 3 is 0.956 >= 0.90 (drop 3..4).
        self.assertEqual((result > -1e29).tolist(), [[True, True, True, False, False]] * 4)

        # Verify reasoning_top_p=1.0 with action_top_p < 1.0 filters ONLY action rows.
        action_only, _ = scale_target(
            logits, tokens, torch.tensor(False), 1.0, 1.0,
            reasoning_top_p=1.0, action_top_p=0.90,
        )
        self.assertEqual((action_only[:2] > -1e29).tolist(), [[True, True, True, True, True]] * 2)
        self.assertEqual((action_only[2:] > -1e29).tolist(), [[True, True, True, False, False]] * 2)

        if torch.cuda.is_available():
            from sash.kernels.phase_bf16_top_p import scale_target_bf16_histogram
            hist_res = scale_target_bf16_histogram(
                logits.bfloat16().cuda(), phases.cuda(),
                reasoning_temperature=1.0, action_temperature=1.0,
                top_p=1.0, action_top_p=0.90,
            ).cpu()
            self.assertEqual((hist_res[:2] > -1e29).tolist(), [[True, True, True, True, True]] * 2)
            self.assertEqual((hist_res[2:] > -1e29).tolist(), [[True, True, True, False, False]] * 2)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_action_top_p_one_zero_sort_fast_path(self):
        """ACTION_TOP_P=1.0 must never invoke torch.Tensor.sort on full-vocab action/target rows."""
        from unittest.mock import patch

        logits = torch.randn((4, 248320), dtype=torch.float32, device='cuda')
        action_tokens = torch.tensor([ACTION_START_ID, 15, 220, 15], dtype=torch.long, device='cuda')
        state = torch.tensor(False, dtype=torch.bool, device='cuda')

        def _forbid_sort(*args, **kwargs):
            raise AssertionError("torch.Tensor.sort must not be called when ACTION_TOP_P=1.0")

        with patch.object(torch.Tensor, "sort", side_effect=_forbid_sort):
            # Case 1: Both top_p == 1.0 -> returns exact input tensor with zero sort/filter
            out_both, ph_both = scale_target(
                logits, action_tokens, state, 1.0, 1.0,
                reasoning_top_p=1.0, action_top_p=1.0,
            )
            self.assertEqual(ph_both.tolist(), [False, False, False, False])
            self.assertTrue(torch.equal(out_both, logits))

            # Case 2: REASONING_TOP_P=0.95 with ACTION_TOP_P=1.0 ->
            # BF16 histogram skips inactive action rows completely with zero torch.sort.
            out_prod, ph_prod = scale_target(
                logits, action_tokens, state, 1.0, 1.0,
                reasoning_top_p=0.95, action_top_p=1.0,
            )
            self.assertEqual(ph_prod.tolist(), [False, False, False, False])
            self.assertTrue(torch.equal(out_prod, logits))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_sparse_action_top_p_matches_exact_torch_without_full_sort(self):
        """ACTION_TOP_P=0.99 with action_token_ids matches exact FP32 sort without full-vocab sort."""
        from unittest.mock import patch

        vocab = 248320
        action_ids = torch.sort(torch.randperm(vocab, device='cuda')[:475]).values
        # Construct grammar-masked logits: legal values inside action_ids (with ties), -1e30 elsewhere.
        logits = torch.full((4, vocab), -1e30, dtype=torch.float32, device='cuda')
        gen = torch.Generator(device='cuda').manual_seed(17)
        vals = torch.randn((4, action_ids.numel()), generator=gen, device='cuda') * 3.0
        vals[:, 10:15] = vals[:, 10:11]  # deliberate ties to test stable vocab-ID tie-breaking
        logits[:, action_ids] = vals
        # Row 0-1 reasoning (dense logits), Row 2-3 action (sparse grammar-masked logits).
        logits[:2] = torch.randn((2, vocab), generator=gen, device='cuda')
        tokens = torch.tensor([THOUGHT_START_ID, 42, THOUGHT_END_ID, ACTION_START_ID], device='cuda')
        state = torch.tensor(False, device='cuda')

        # Exact reference on action rows (rows 2-3) via torch.sort over the 475-token union.
        ref_action = logits[2:].clone()
        sub = ref_action[:, action_ids]
        ordered, indices = sub.sort(dim=-1, descending=True, stable=True)
        probs = ordered.softmax(dim=-1)
        remove_sorted = (probs.cumsum(dim=-1) - probs) >= 0.99
        remove_sorted[:, 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(1, indices, remove_sorted)
        sub = sub.masked_fill(remove, -1e30)
        ref_action[:, action_ids] = sub

        def _forbid_sort(*args, **kwargs):
            raise AssertionError("torch.Tensor.sort must not be called on sparse action top-p fast path")

        with patch.object(torch.Tensor, "sort", side_effect=_forbid_sort):
            out, phases = scale_target(
                logits, tokens, state, 1.0, 1.0,
                reasoning_top_p=0.95, action_top_p=0.99,
                preserve_zero_mass=True, action_token_ids=action_ids,
            )
        self.assertEqual(phases.tolist(), [True, True, False, False])
        torch.testing.assert_close(out[2:], ref_action, rtol=0, atol=0)
        # Non-action tokens outside action_ids must remain -1e30 on action rows.
        self.assertEqual((out[2:] > -1e29).sum().item(), (ref_action > -1e29).sum().item())


if __name__ == '__main__':
    unittest.main()
