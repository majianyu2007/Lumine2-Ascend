"""Unit tests for SM90 (Hopper) optimizations and image-predecode lock routing."""
import asyncio
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sash.kernels.arch_profile import is_sm90_gpu
from sash import config
from sash.special_tokens import ACTION_END_ID, ACTION_START_ID, THOUGHT_END_ID, THOUGHT_START_ID


class SM90OptTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_decode_gemm_sm90_splitk_matches_reference(self):
        from sash.kernels.decode_gemm_bk import fp8w_bf16a_gemm

        torch.manual_seed(17)
        dev = torch.device("cuda")
        for m, n, k in ((4, 4096, 12288), (4, 4096, 4096), (4, 12352, 4096), (4, 10240, 4096), (1, 4096, 8192)):
            x = torch.randn(1, m, k, device=dev, dtype=torch.bfloat16) * 0.2
            w_f8 = (torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
            w_s = torch.full((1, n), 0.125, device=dev, dtype=torch.float32)
            got = fp8w_bf16a_gemm(x, w_f8, w_s)
            ref = ((x.reshape(m, k).float() @ w_f8.float().t()) * w_s).to(torch.bfloat16).reshape(1, m, n)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_phase_draft_head_with_reasoning_shortlist(self):
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head

        torch.manual_seed(23)
        dev = torch.device("cuda")
        vocab, hidden, k_reason, k_short = 16384, 512, 2048, 256
        x = torch.randn(1, 1, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        full_w = (torch.randn(vocab, hidden, device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
        full_s = torch.full((1, vocab), 0.25, device=dev, dtype=torch.float32)
        reason_ids = torch.randperm(vocab, device=dev)[:k_reason].sort().values
        short_ids = reason_ids[:k_short].contiguous()
        reason_w, reason_s = full_w[reason_ids].contiguous(), full_s[:, reason_ids].contiguous()
        short_w, short_s = full_w[short_ids].contiguous(), full_s[:, short_ids].contiguous()

        phase = torch.tensor(True, device=dev)
        out_r = phase_adaptive_draft_head(
            x, full_w, full_s, short_w, short_s, short_ids, phase,
            reason_w=reason_w, reason_scale=reason_s, reason_ids=reason_ids,
        )
        out_full = phase_adaptive_draft_head(x, full_w, full_s, short_w, short_s, short_ids, phase)
        torch.testing.assert_close(out_r[..., reason_ids], out_full[..., reason_ids], rtol=2e-2, atol=0.125)
        mask_r = torch.ones(vocab, dtype=torch.bool, device=dev)
        mask_r[reason_ids] = False
        self.assertTrue((out_r[..., mask_r] == -1e30).all())

        phase.fill_(False)
        out_a = phase_adaptive_draft_head(
            x, full_w, full_s, short_w, short_s, short_ids, phase,
            reason_w=reason_w, reason_scale=reason_s, reason_ids=reason_ids,
        )
        torch.testing.assert_close(out_a[..., short_ids], out_full[..., short_ids], rtol=2e-2, atol=0.125)
        mask_a = torch.ones(vocab, dtype=torch.bool, device=dev)
        mask_a[short_ids] = False
        self.assertTrue((out_a[..., mask_a] == -1e30).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_auto_bf16_histogram_top_p_with_grammar_sentinel(self):
        from sash.kernels.phase_temperature import scale_target

        dev = torch.device("cuda")
        vocab = 16384
        logits = torch.full((4, vocab), -1e30, device=dev, dtype=torch.float32)
        logits[:, 100] = 5.0
        logits[:, 101] = 4.0
        logits[:, 102] = 1.0
        tokens = torch.tensor([THOUGHT_START_ID, 42, THOUGHT_END_ID, ACTION_START_ID], device=dev)
        res, phases = scale_target(
            logits, tokens, torch.tensor(False, device=dev),
            1.0, 1.0, reasoning_top_p=0.95, action_top_p=1.0, preserve_zero_mass=True,
        )
        self.assertEqual(phases.tolist(), [True, True, False, False])
        # Action rows must remain bitwise identical when action_top_p == 1.0.
        self.assertTrue(torch.equal(res[2:], logits[2:]))
        # Reasoning rows keep tokens 100 & 101 (>98% mass) and mask token 102.
        self.assertTrue((res[:2, 100] > 4.0).all())
        self.assertTrue((res[:2, 101] > 3.0).all())
        self.assertTrue((res[:2, 102] == -1e30).all())

    def test_predecode_inline_when_uncontended_and_offload_when_locked(self):
        from tests.server_harness import load_server

        lock = threading.RLock()
        threads_seen = []

        def fake_predecode(msg):
            threads_seen.append(threading.get_ident())
            return {"ok": msg}

        ns = load_server()
        ns.update(_inference_lock=lock, _predecode_user_image_cpu=fake_predecode)

        main_tid = threading.get_ident()
        res1 = asyncio.run(ns["_predecode_user_image_maybe_async"]({"a": 1}))
        self.assertEqual(res1, {"ok": {"a": 1}})
        self.assertEqual(threads_seen[-1], main_tid)

        # Hold _inference_lock on a background thread -> must offload via asyncio.to_thread.
        entered = threading.Event()
        release = threading.Event()

        def holder():
            with lock:
                entered.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=holder)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        try:
            res2 = asyncio.run(ns["_predecode_user_image_maybe_async"]({"a": 2}))
            self.assertEqual(res2, {"ok": {"a": 2}})
            self.assertNotEqual(threads_seen[-1], main_tid)
        finally:
            release.set()
            t.join(timeout=2.0)

    def test_mtp_phase_metrics_v2_two_and_three_hops(self):
        from sash.diagnostics.mtp_phase_metrics import PhaseMetrics

        pm = PhaseMetrics(THOUGHT_START_ID)
        pm.record_step([10, 20], 1)
        pm.observe(10)
        pm.observe(THOUGHT_END_ID)
        pm.observe(ACTION_START_ID)
        pm.record_step([15, 220, 15], 3)
        for t in (15, 220, 15, ACTION_END_ID):
            pm.observe(t)
        snap = pm.snapshot()
        self.assertEqual(snap["schema"], "mtp_phase_metrics_v2")
        self.assertEqual(snap["steps_by_draft_count"], {2: 1, 3: 1})
        self.assertEqual(snap["phase_counts"]["reasoning"]["proposed"], 2)
        self.assertEqual(snap["phase_counts"]["reasoning"]["accepted"], 1)
        self.assertEqual(snap["phase_counts"]["action"]["proposed"], 3)
        self.assertEqual(snap["phase_counts"]["action"]["accepted"], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @unittest.skipUnless(is_sm90_gpu(), "Requires SM90 Hopper >101KB SMEM / WGMMA")
    def test_sm90_fp8_vt_prefill_wgmma_parity_and_ptx(self):
        import math
        from sash.kernels.sm90_fp8_kv import (
            _wgmma_prefill_gqa_kernel,
            sm90_kv_append_fp8_vt,
            sm90_prefill_attn_fp8_wgmma,
        )

        torch.manual_seed(29)
        dev = torch.device("cuda")
        max_len, qh, kvh, d = 4096, 16, 4, 256
        scale = 1.0 / math.sqrt(d)
        kc_hm = torch.zeros(1, kvh, max_len, d, device=dev, dtype=torch.float8_e4m3fn)
        vt_hm = torch.zeros(1, kvh, d, max_len, device=dev, dtype=torch.float8_e4m3fn)

        def _ref_attn(q4, kc_t, vt_t, kv0):
            _, T, QH, D = q4.shape
            G = QH // kc_t.shape[1]
            kf = kc_t[0, :, :kv0 + T, :].repeat_interleave(G, dim=0).float()       # [QH, kv0+T, D]
            vf = vt_t[0, :, :, :kv0 + T].transpose(1, 2).repeat_interleave(G, dim=0).float()
            qf = q4[0].transpose(0, 1).float()                                    # [QH, T, D]
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            t_idx = torch.arange(T, device=dev)[:, None]
            k_idx = torch.arange(kv0 + T, device=dev)[None, :]
            scores = scores.masked_fill(k_idx > (kv0 + t_idx), float("-inf"))
            p = torch.softmax(scores, dim=-1)
            return torch.matmul(p, vf).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)

        # Seed 2500 tokens first for testing long-context short-query split-KV too
        k_seed = torch.randn(1, 2500, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        v_seed = torch.randn(1, 2500, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        sm90_kv_append_fp8_vt(kc_hm, vt_hm, k_seed, v_seed, 0)

        for kv0, T in ((0, 16), (0, 128), (127, 7), (128, 300), (2048, 12)):
            with self.subTest(kv0=kv0, T=T):
                q4 = torch.randn(1, T, qh, d, device=dev, dtype=torch.bfloat16) * 0.5
                kn = torch.randn(1, T, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
                vn = torch.randn(1, T, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
                sm90_kv_append_fp8_vt(kc_hm, vt_hm, kn, vn, kv0)
                got = sm90_prefill_attn_fp8_wgmma(q4, kc_hm, vt_hm, kv0, scale)
                self.assertTrue(torch.isfinite(got).all())
                ref = _ref_attn(q4, kc_hm, vt_hm, kv0)
                cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.999)

        # On SM90, verify PTX emits native Hopper FP8 WGMMA with zero local-memory spills.
        if torch.cuda.get_device_capability(dev) == (9, 0):
            dev_idx = dev.index or 0
            dc = _wgmma_prefill_gqa_kernel.device_caches[dev_idx]
            cache_dict = dc[0] if isinstance(dc, tuple) else dc
            cache_entries = list(cache_dict.values())
            self.assertGreater(len(cache_entries), 0)
            ptx_all = "\n".join(c.asm.get("ptx", "") for c in cache_entries)
            self.assertIn("wgmma.mma_async.sync.aligned", ptx_all)
            self.assertIn(".e4m3.e4m3", ptx_all)
            self.assertNotIn("st.local", ptx_all)
            self.assertNotIn("ld.local", ptx_all)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @unittest.skipUnless(is_sm90_gpu(), "Requires SM90 Hopper >101KB SMEM / WGMMA")
    def test_sm90_fp8_kv_decode_parity_and_cuda_graph(self):
        import math
        from sash.kernels.sm90_fp8_kv import (
            sm90_kv_append_and_decode_fp8_vt,
            sm90_kv_append_fp8_vt,
        )

        torch.manual_seed(31)
        dev = torch.device("cuda")
        max_len, qh, kvh, d = 4096, 16, 4, 256
        scale = 1.0 / math.sqrt(d)
        kc_hm = torch.zeros(1, kvh, max_len, d, device=dev, dtype=torch.float8_e4m3fn)
        vt_hm = torch.zeros(1, kvh, d, max_len, device=dev, dtype=torch.float8_e4m3fn)

        # Prefill append exactness check into K_HM and transposed V_T
        k_pf = torch.randn(1, 300, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        v_pf = torch.randn(1, 300, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        sm90_kv_append_fp8_vt(kc_hm, vt_hm, k_pf, v_pf, 0)
        self.assertTrue(torch.equal(
            kc_hm[0, :, :300, :].view(torch.uint8),
            k_pf[0].transpose(0, 1).to(torch.float8_e4m3fn).contiguous().view(torch.uint8),
        ))
        self.assertTrue(torch.equal(
            vt_hm[0, :, :, :300].view(torch.uint8),
            v_pf[0].permute(1, 2, 0).to(torch.float8_e4m3fn).contiguous().view(torch.uint8),
        ))

        # Decode parity across T=1, 3, 4 and BLOCK_N=128 straddling boundaries against exact FP32 reference
        def _ref_attn(q4, kc_t, vt_t, kv0):
            _, T, QH, D = q4.shape
            G = QH // kc_t.shape[1]
            kf = kc_t[0, :, :kv0 + T, :].repeat_interleave(G, dim=0).float()
            vf = vt_t[0, :, :, :kv0 + T].transpose(1, 2).repeat_interleave(G, dim=0).float()
            qf = q4[0].transpose(0, 1).float()
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            t_idx = torch.arange(T, device=dev)[:, None]
            k_idx = torch.arange(kv0 + T, device=dev)[None, :]
            scores = scores.masked_fill(k_idx > (kv0 + t_idx), float("-inf"))
            p = torch.softmax(scores, dim=-1)
            return torch.matmul(p, vf).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)

        for kv0, T in ((0, 4), (125, 4), (126, 4), (127, 3), (128, 4), (300, 4), (300, 1)):
            with self.subTest(kv0=kv0, T=T):
                q4 = torch.randn(1, T, qh, d, device=dev, dtype=torch.bfloat16) * 0.5
                kn = torch.randn(1, T, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
                vn = torch.randn(1, T, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
                kv_t = torch.tensor([kv0], device=dev, dtype=torch.int32)
                # Poison cached OPART with NaNs to verify inactive splits never leak 0 * NaN.
                from sash.kernels import sm90_fp8_kv as _sf8
                for part_buf, _ in _sf8._SM90_SPLIT_WS.values():
                    part_buf.fill_(float("nan"))
                got = sm90_kv_append_and_decode_fp8_vt(q4, kc_hm, vt_hm, kn, vn, kv_t, scale, nsplit=33)
                self.assertTrue(torch.isfinite(got).all())
                ref = _ref_attn(q4, kc_hm, vt_hm, kv0)
                cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.9999)

        # CUDA graph capture + dynamic kv_seq replay safety
        q_g = torch.randn(1, 4, qh, d, device=dev, dtype=torch.bfloat16) * 0.5
        kn_g = torch.randn(1, 4, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        vn_g = torch.randn(1, 4, kvh, d, device=dev, dtype=torch.bfloat16) * 0.5
        kv_g = torch.tensor([200], device=dev, dtype=torch.int32)
        for _ in range(2):
            sm90_kv_append_and_decode_fp8_vt(q_g, kc_hm, vt_hm, kn_g, vn_g, kv_g, scale, nsplit=33)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = sm90_kv_append_and_decode_fp8_vt(q_g, kc_hm, vt_hm, kn_g, vn_g, kv_g, scale, nsplit=33)
        kv_g.fill_(300)
        g.replay()
        torch.cuda.synchronize()
        ref_g = _ref_attn(q_g, kc_hm, vt_hm, 300)
        cos_g = torch.nn.functional.cosine_similarity(out_g.float().flatten(), ref_g.float().flatten(), dim=0).item()
        self.assertGreater(cos_g, 0.9999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_contig_slide_all_fp8_vt_bit_exact_and_20_slide_drift(self):
        import math
        from sash.kernels.sm90_fp8_kv import sm90_contig_slide_all_fp8_vt

        torch.manual_seed(37)
        dev = torch.device("cuda")
        kvh, dim = 4, 256
        half = 32
        inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, half, device=dev, dtype=torch.float32) / half))

        def spin_factors(rc):
            ang = rc * inv_freq
            return ang.cos().to(torch.bfloat16).repeat(2), ang.sin().to(torch.bfloat16).repeat(2)

        # 1. Bit-exact single slide across drop/rc/multi-chunk (>32768) overlap cases
        for max_len, offset, seq, drop, rc in (
            (512, 0, 512, 130, 37),
            (512, 17, 512, 130, 41),
            (512, 17, 512, 0, 41),
            (512, 17, 512, 100, 0),
            (40960, 17, 40000, 893, 41),
        ):
            with self.subTest(max_len=max_len, offset=offset, drop=drop, rc=rc):
                k_hm = (torch.randn(1, kvh, max_len, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
                v_t = (torch.randn(1, kvh, dim, max_len, device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
                k_orig = k_hm.clone()
                v_orig = v_t.clone()
                ex = SimpleNamespace(kv={0: [k_hm, v_t]}, _spinback_factors=spin_factors)
                sm90_contig_slide_all_fp8_vt(ex, offset, seq, drop, rc)
                new_seq = seq - drop
                self.assertTrue(torch.equal(
                    v_t[:, :, :, offset:new_seq].contiguous().view(torch.uint8),
                    v_orig[:, :, :, offset + drop:seq].contiguous().view(torch.uint8),
                ))
                self.assertTrue(torch.equal(
                    k_hm[:, :, offset:new_seq, 64:].contiguous().view(torch.uint8),
                    k_orig[:, :, offset + drop:seq, 64:].contiguous().view(torch.uint8),
                ))
                if rc:
                    cos_c, sin_c = spin_factors(rc)
                    cos_f, sin_f = cos_c.float().reshape(1, 1, 64), sin_c.float().reshape(1, 1, 64)
                    k64 = k_orig[0, :, offset + drop:seq, :64].float()
                    other = torch.cat([-k64[..., 32:], k64[..., :32]], dim=-1)
                    rot_ref = ((k64 * cos_f).to(torch.bfloat16).float() - (other * sin_f).to(torch.bfloat16).float()).to(torch.float8_e4m3fn)
                    self.assertTrue(torch.equal(k_hm[0, :, offset:new_seq, :64].contiguous().view(torch.uint8), rot_ref.contiguous().view(torch.uint8)))
                else:
                    self.assertTrue(torch.equal(
                        k_hm[:, :, offset:new_seq, :64].contiguous().view(torch.uint8),
                        k_orig[:, :, offset + drop:seq, :64].contiguous().view(torch.uint8),
                    ))

        # 2. 20-slide cumulative M-RoPE spin-back KL drift check (< 5e-4)
        max_len = 2048
        k_bf = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        v_bf = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        k_hm_20 = k_bf.transpose(1, 2).to(torch.float8_e4m3fn).contiguous()
        v_t_20 = v_bf.permute(0, 2, 3, 1).to(torch.float8_e4m3fn).contiguous()
        ex_f8 = SimpleNamespace(kv={0: [k_hm_20, v_t_20]}, _spinback_factors=spin_factors)
        cur_seq = 1800
        cos_37, sin_37 = spin_factors(37)
        cos_f, sin_f = cos_37.float().reshape(1, 1, 64), sin_37.float().reshape(1, 1, 64)
        for _ in range(20):
            shifted = k_bf[0, 64:cur_seq].clone()
            k64 = shifted[..., :64].float()
            other = torch.cat([-k64[..., 32:], k64[..., :32]], dim=-1)
            shifted[..., :64] = (
                (k64 * cos_f).to(torch.bfloat16).float()
                - (other * sin_f).to(torch.bfloat16).float()
            ).to(torch.bfloat16)
            k_bf[0, :cur_seq - 64].copy_(shifted)
            v_bf[0, :cur_seq - 64].copy_(v_bf[0, 64:cur_seq].clone())
            sm90_contig_slide_all_fp8_vt(ex_f8, 0, cur_seq, 64, 37)
            cur_seq -= 64
        q = torch.randn(1, 1, 16, dim, device=dev, dtype=torch.float32) * 0.5
        scale = 1.0 / math.sqrt(dim)
        p_bf = torch.softmax(torch.matmul(q.transpose(1, 2), k_bf[:, :cur_seq].repeat_interleave(4, dim=2).transpose(1, 2).float().transpose(-2, -1)) * scale, dim=-1)
        p_f8 = torch.softmax(torch.matmul(q.transpose(1, 2), k_hm_20[:, :, :cur_seq, :].repeat_interleave(4, dim=1).float().transpose(-2, -1)) * scale, dim=-1)
        kl = (p_bf * (torch.log(p_bf.clamp(min=1e-12)) - torch.log(p_f8.clamp(min=1e-12)))).sum(dim=-1).mean().item()
        self.assertLess(kl, 5e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sm90_vit_blocks_forward_parity_and_cuda_graph(self):
        patcher = patch.dict("os.environ", {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        config.apply_defaults()
        from sash.kernels.vit_fp8 import vit_blocks_forward_fp8

        torch.manual_seed(43)
        dev = torch.device("cuda")
        D, H, HD, D_IN, D_PAD = 1152, 16, 72, 4304, 4352

        def _q_w(rows, cols, scale_v=0.05):
            w_bf = torch.randn(rows, cols, device=dev, dtype=torch.bfloat16) * scale_v
            amax = w_bf.abs().max().float().clamp(min=1e-6)
            w_s = (amax / 448.0).reshape(1)
            w_f8 = (w_bf.float() / w_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return w_f8, w_s

        blocks = []
        for _ in range(2):
            qkv_f8, qkv_s = _q_w(3 * D, D)
            proj_f8, proj_s = _q_w(D, D)
            fc1_f8, fc1_s = _q_w(D_IN, D)
            fc2_raw_f8, fc2_s = _q_w(D, D_IN)
            fc2_f8 = torch.zeros(D, D_PAD, device=dev, dtype=torch.float8_e4m3fn)
            fc2_f8[:, :D_IN] = fc2_raw_f8
            blocks.append(SimpleNamespace(
                n1w=torch.ones(D, device=dev, dtype=torch.bfloat16),
                n1b=torch.zeros(D, device=dev, dtype=torch.bfloat16),
                qkv_fp8=qkv_f8, qkv_s=qkv_s, qkv_b=torch.randn(3 * D, device=dev, dtype=torch.bfloat16) * 0.02,
                proj_fp8=proj_f8, proj_s=proj_s, proj_b=torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.02,
                n2w=torch.ones(D, device=dev, dtype=torch.bfloat16),
                n2b=torch.zeros(D, device=dev, dtype=torch.bfloat16),
                fc1_fp8=fc1_f8, fc1_s=fc1_s, fc1_b=torch.randn(D_IN, device=dev, dtype=torch.bfloat16) * 0.02,
                fc2_fp8=fc2_f8, fc2_s=fc2_s, fc2_b=torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.02,
            ))
        vit_w = SimpleNamespace(hidden=D, heads=H, blocks=blocks)

        def _ref_vit(x_in, cos, sin):
            x = x_in.clone()
            c = cos.unsqueeze(1).float()
            s = sin.unsqueeze(1).float()
            for vb in blocks:
                h1 = torch.nn.functional.layer_norm(x, [D], vb.n1w, vb.n1b)
                qkv = torch.nn.functional.linear(h1, (vb.qkv_fp8.float() * vb.qkv_s).to(torch.bfloat16), vb.qkv_b)
                q, k, v = qkv.view(x.shape[0], 3, H, HD).unbind(dim=1)
                half = HD // 2
                qf = torch.cat([q[..., :half].float() * c - q[..., half:].float() * s,
                                q[..., half:].float() * c + q[..., :half].float() * s], dim=-1)
                kf = torch.cat([k[..., :half].float() * c - k[..., half:].float() * s,
                                k[..., half:].float() * c + k[..., :half].float() * s], dim=-1)
                att = torch.nn.functional.scaled_dot_product_attention(
                    qf.transpose(0, 1).unsqueeze(0),
                    kf.transpose(0, 1).unsqueeze(0),
                    v.float().transpose(0, 1).unsqueeze(0),
                )[0].transpose(0, 1).reshape(x.shape[0], D).to(torch.bfloat16)
                x = x + torch.nn.functional.linear(att, (vb.proj_fp8.float() * vb.proj_s).to(torch.bfloat16), vb.proj_b)
                h2 = torch.nn.functional.layer_norm(x, [D], vb.n2w, vb.n2b)
                fc1 = torch.nn.functional.gelu(
                    torch.nn.functional.linear(h2, (vb.fc1_fp8.float() * vb.fc1_s).to(torch.bfloat16), vb.fc1_b),
                    approximate="tanh",
                )
                x = x + torch.nn.functional.linear(fc1, (vb.fc2_fp8[:, :D_IN].float() * vb.fc2_s).to(torch.bfloat16), vb.fc2_b)
            return x

        for N in (64, 448, 3520):
            with self.subTest(N=N):
                x0 = torch.randn(N, D, device=dev, dtype=torch.bfloat16) * 0.5
                ang = torch.randn(N, HD // 2, device=dev, dtype=torch.float32)
                cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
                ref = _ref_vit(x0, cos, sin)
                got = vit_blocks_forward_fp8(x0.clone(), vit_w, cos, sin)
                self.assertTrue(torch.isfinite(got).all())
                cos_sim = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos_sim, 0.99)

        # CUDA graph capture/replay safety on N=448 (matches test_server 456x256 grid)
        x_s = torch.randn(448, D, device=dev, dtype=torch.bfloat16) * 0.5
        ang = torch.randn(448, HD // 2, device=dev, dtype=torch.float32)
        cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
        eager_out = vit_blocks_forward_fp8(x_s.clone(), vit_w, cos, sin)
        x_in = x_s.clone()
        for _ in range(2):
            x_in.copy_(x_s)
            vit_blocks_forward_fp8(x_in, vit_w, cos, sin)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_out = vit_blocks_forward_fp8(x_in, vit_w, cos, sin)
        x_in.copy_(x_s)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(g_out, eager_out))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sm90_fused_fp8_decode_epilogues_and_m3_gemm_parity(self):
        from sash.kernels.decode_gemm_bk import (
            _SM90_SHAPE_CONFIGS,
            fp8w_bf16a_gemm,
            fp8a_decode_gemm_part,
            gdn_norm4_fp8_row,
            gemma_rms_norm_fp8_row,
            sigmoid_mul_fp8_row,
            silu_mul_fp8_row,
            splitk_add_gemma_rms_norm_bf16,
            splitk_add_rms_norm_fp8,
        )
        from sash.kernels.gdn_t4 import fused_rms_norm_gated_t4
        from sash.kernels.kernels import (
            fused_add_gemma_rms_norm,
            fused_sigmoid_mul_bf16,
            fused_silu_mul_bf16,
            gemma_rms_norm,
        )

        # Track 2: every decode trunk shape has a tuned config; it applies to all M=1..4 (fixes M=3 cliff)
        for shape in ((4096, 12288), (4096, 4096), (24576, 4096), (12352, 4096), (10240, 4096), (65536, 4096)):
            self.assertIn(shape, _SM90_SHAPE_CONFIGS)

        torch.manual_seed(43)
        dev = torch.device("cuda")
        for m in (3, 4):
            x = torch.randn(m, 4096, device=dev, dtype=torch.bfloat16) * 0.5
            w_bf = torch.randn(10240, 4096, device=dev, dtype=torch.bfloat16) * 0.05
            ws = (w_bf.float().abs().amax(dim=1) / 448.0).clamp(min=1e-12)
            w_fp8 = (w_bf.float() / ws[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            ref = torch.nn.functional.linear(x.float(), w_fp8.float() * ws[:, None]).to(torch.bfloat16)
            got = fp8w_bf16a_gemm(x, w_fp8, ws.view(1, -1))
            cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.9995)

        if torch.cuda.get_device_capability()[0] != 9:
            return

        # Track 3: fused norm+fp8, silu+fp8, sigmoid+fp8, gdn_norm4+fp8, and splitk_add_norm_fp8
        x = torch.randn(4, 4096, device=dev, dtype=torch.bfloat16) * 0.5
        nw = torch.randn(4096, device=dev, dtype=torch.bfloat16) * 0.1
        ref_n = gemma_rms_norm(x, nw)
        q_n, s_n = gemma_rms_norm_fp8_row(x, nw)
        cos_n = torch.nn.functional.cosine_similarity((q_n.float() * s_n[:, None]).flatten(), ref_n.float().flatten(), dim=0).item()
        self.assertGreater(cos_n, 0.999)

        # Split-K FP8xFP8 + fused splitk_add_rms_norm_fp8 & bf16
        w_o = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16) * 0.05
        ws_o = (w_o.float().abs().amax(dim=1) / 448.0).clamp(min=1e-12)
        w_o_fp8 = (w_o.float() / ws_o[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        res_ref = x.clone()
        res_got = x.clone()
        ref_o = fp8w_bf16a_gemm(ref_n, w_o_fp8, ws_o.view(1, -1))
        ref_h2 = fused_add_gemma_rms_norm(res_ref, ref_o, nw)
        part, sk = fp8a_decode_gemm_part(q_n, s_n, w_o_fp8, ws_o.view(1, -1))
        got_q2, got_s2 = splitk_add_rms_norm_fp8(part, ws_o.view(1, -1), res_got, nw, sk)
        cos_res = torch.nn.functional.cosine_similarity(res_got.float().flatten(), res_ref.float().flatten(), dim=0).item()
        cos_h2 = torch.nn.functional.cosine_similarity((got_q2.float() * got_s2[:, None]).flatten(), ref_h2.float().flatten(), dim=0).item()
        self.assertGreater(cos_res, 0.9995)
        self.assertGreater(cos_h2, 0.9985)

        res_bf = x.clone()
        got_bf = splitk_add_gemma_rms_norm_bf16(part, ws_o.view(1, -1), res_bf, nw, sk)
        cos_bf = torch.nn.functional.cosine_similarity(got_bf.float().flatten(), ref_h2.float().flatten(), dim=0).item()
        self.assertGreater(cos_bf, 0.999)

        # SiLU + FP8
        gu = torch.randn(4, 24576, device=dev, dtype=torch.bfloat16) * 0.5
        g_ref, u_ref = gu.chunk(2, dim=-1)
        ref_act = fused_silu_mul_bf16(g_ref, u_ref)
        q_act, s_act = silu_mul_fp8_row(gu)
        cos_act = torch.nn.functional.cosine_similarity((q_act.float() * s_act[:, None]).flatten(), ref_act.float().flatten(), dim=0).item()
        self.assertGreater(cos_act, 0.999)

        # Sigmoid + FP8
        o_a = torch.randn(4, 4096, device=dev, dtype=torch.bfloat16) * 0.5
        g_a = torch.randn(4, 4096, device=dev, dtype=torch.bfloat16) * 0.5
        ref_sig = fused_sigmoid_mul_bf16(o_a, g_a)
        q_sig, s_sig = sigmoid_mul_fp8_row(o_a, g_a)
        cos_sig = torch.nn.functional.cosine_similarity((q_sig.float() * s_sig[:, None]).flatten(), ref_sig.float().flatten(), dim=0).item()
        self.assertGreater(cos_sig, 0.999)

        # GDN norm4 + FP8 (including non-contiguous z stride matching split() output!)
        out4 = torch.randn(1, 4, 32, 128, device=dev, dtype=torch.bfloat16) * 0.5
        in_big = torch.randn(1, 4, 12352, device=dev, dtype=torch.bfloat16) * 0.5
        _, z_nc, _, _ = in_big.split([8192, 4096, 32, 32], dim=-1)
        gnw = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.5
        ref_gdn = fused_rms_norm_gated_t4(out4, z_nc, gnw)
        q_gdn, s_gdn = gdn_norm4_fp8_row(out4, z_nc, gnw)
        cos_gdn = torch.nn.functional.cosine_similarity((q_gdn.float() * s_gdn[:, None]).flatten(), ref_gdn.float().flatten(), dim=0).item()
        self.assertGreater(cos_gdn, 0.999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sm90_unified_post_verify_transition_and_gdn_rollback(self):
        from sash.kernels.decode_preamble_graph import (
            _conditional_gdn_rollback_layer_kernel,
            _post_verify_transition_kernel,
            _step_setup_kernel,
        )

        dev = torch.device("cuda")
        torch.manual_seed(51)
        ring_len, rot_half, hidden = 128, 64, 4096
        rope_cos = torch.randn(ring_len, rot_half, device=dev, dtype=torch.bfloat16)
        rope_sin = torch.randn(ring_len, rot_half, device=dev, dtype=torch.bfloat16)
        cos_out = torch.zeros(4, rot_half, device=dev, dtype=torch.bfloat16)
        sin_out = torch.zeros(4, rot_half, device=dev, dtype=torch.bfloat16)
        tok = torch.zeros(1, 4, device=dev, dtype=torch.long)
        d0 = torch.zeros(1, 1, device=dev, dtype=torch.long)

        # Ring wrap test + int32 confirm -> int64 tok conversion
        confirm_i32 = torch.tensor([[12345]], device=dev, dtype=torch.int32)
        draft_i64 = torch.tensor([[67890]], device=dev, dtype=torch.long)
        _step_setup_kernel[(1,)](
            rope_cos, rope_sin, cos_out, sin_out,
            confirm_i32, draft_i64, tok, d0,
            126, ring_len, ROT_HALF=rot_half, CONFIRM_I32=True, DRAFT_I32=False, num_warps=4,
        )
        expected_rows = [126, 127, 0, 1]
        self.assertTrue(torch.equal(cos_out, rope_cos[expected_rows]))
        self.assertTrue(torch.equal(sin_out, rope_sin[expected_rows]))
        self.assertEqual(tok[0, 0].item(), 12345)
        self.assertEqual(d0[0, 0].item(), 67890)

        # Post-verify transition + conditional GDN rollback across all k in {0, 1, 2, 3}
        for max_acc, chain_entries, acc_list, expected_k in (
            (3, 2, [0, 1, 1], 0),
            (3, 2, [1, 0, 1], 1),
            (3, 2, [1, 1, 0], 2),
            (3, 2, [1, 1, 1], 3),
            (2, 1, [0, 1, 0], 0),
            (2, 1, [1, 0, 0], 1),
            (2, 1, [1, 1, 0], 2),
        ):
            with self.subTest(max_acc=max_acc, expected_k=expected_k):
                accepts = torch.tensor(acc_list, device=dev, dtype=torch.int32)
                sampled = torch.tensor([101, 202, 303, 404], device=dev, dtype=torch.int32)
                drafts = torch.tensor([11, 22, 33], device=dev, dtype=torch.long)
                inv = torch.tensor(expected_k == 1, device=dev, dtype=torch.bool)
                meta = torch.zeros(11, device=dev, dtype=torch.int32)
                kv_seq = torch.tensor([100], device=dev, dtype=torch.int32)
                mtp_seq = torch.tensor([50], device=dev, dtype=torch.int32)
                hid = torch.randn(1, 4, hidden, device=dev, dtype=torch.bfloat16)
                mtp_hid = torch.zeros(1, 1, hidden, device=dev, dtype=torch.bfloat16)
                mtp_cos = torch.zeros(1, rot_half, device=dev, dtype=torch.bfloat16)
                mtp_sin = torch.zeros(1, rot_half, device=dev, dtype=torch.bfloat16)
                mtp_tok = torch.zeros(1, 1, device=dev, dtype=torch.long)
                p_src = torch.tensor(expected_k % 2 == 0, device=dev, dtype=torch.bool)
                p_dst = torch.zeros((), device=dev, dtype=torch.bool)
                g_src = torch.tensor(77, device=dev, dtype=torch.int32)
                g_dst = torch.zeros((), device=dev, dtype=torch.int32)

                _post_verify_transition_kernel[(1,)](
                    accepts, sampled, drafts, inv.view(torch.int8), meta,
                    kv_seq, mtp_seq,
                    hid, mtp_hid,
                    cos_out, sin_out, mtp_cos, mtp_sin,
                    mtp_tok,
                    p_src.view(torch.int8), p_dst.view(torch.int8),
                    g_src, g_dst,
                    MAX_ACC=max_acc, CHAIN_ENTRIES=chain_entries,
                    MTP_ROLLBACK=True, HAS_GRAMMAR=True,
                    MTP_PHASE_AWARE=True, MTP_GRAMMAR=True,
                    HIDDEN=hidden, ROT_HALF=rot_half, num_warps=8,
                )
                self.assertEqual(kv_seq.item(), 100 - (3 - expected_k))
                self.assertEqual(mtp_seq.item(), 50 - max(chain_entries - expected_k, 0))
                self.assertEqual(meta.tolist(), acc_list + [101, 202, 303, 404, 11, 22, 33, int(expected_k == 1)])
                self.assertEqual(mtp_tok.item(), [101, 202, 303, 404][expected_k])
                self.assertTrue(torch.equal(mtp_hid[0, 0], hid[0, expected_k]))
                self.assertTrue(torch.equal(mtp_cos[0], cos_out[expected_k]))
                self.assertTrue(torch.equal(mtp_sin[0], sin_out[expected_k]))
                self.assertEqual(p_dst.item(), p_src.item())
                self.assertEqual(g_dst.item(), 77)

                # Conditional GDN rollback check (k==3 leaves rec_in & conv untouched; k<3 restores slot k)
                rec_in = torch.full((1, 32, 128, 128), 9.0, device=dev, dtype=torch.float32)
                rec0 = torch.full_like(rec_in, 1.0)
                rec1 = torch.full_like(rec_in, 2.0)
                rec2 = torch.full_like(rec_in, 3.0)
                conv = torch.full((1, 3, 8192), 9.0, device=dev, dtype=torch.bfloat16).permute(0, 2, 1)
                mid0 = torch.full_like(conv, 1.0)
                mid1 = torch.full_like(conv, 2.0)
                mid2 = torch.full_like(conv, 3.0)
                _conditional_gdn_rollback_layer_kernel[(32,)](
                    accepts, rec_in, rec0, rec1, rec2, conv, mid0, mid1, mid2,
                    MAX_ACC=max_acc, REC_NUMEL=rec_in.numel(), CONV_NUMEL=conv.numel(),
                    REC_PER_CTA=rec_in.numel() // 32, BLOCK=4096, num_warps=8,
                )
                expected_val = 9.0 if expected_k == 3 else float(expected_k + 1)
                self.assertTrue(torch.all(rec_in == expected_val))
                self.assertTrue(torch.all(conv == expected_val))
                # Snapshots must remain untouched for truncate_step safety
                self.assertTrue(torch.all(rec0 == 1.0) and torch.all(rec1 == 2.0) and torch.all(rec2 == 3.0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_phase_draft_head_fused_proposal_temperature_parity(self):
        from sash.kernels.mtp_temperature import scale_proposal
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head

        torch.manual_seed(61)
        dev = torch.device("cuda")
        V, H, Kr, Ka = 1024, 256, 256, 64
        x = torch.randn(1, 1, H, device=dev, dtype=torch.bfloat16) * 0.5
        w_full = (torch.randn(V, H, device=dev, dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn).contiguous()
        s_full = torch.ones(1, V, device=dev, dtype=torch.float32) * 0.25
        r_ids = torch.randperm(V, device=dev)[:Kr].contiguous()
        a_ids = torch.randperm(V, device=dev)[:Ka].contiguous()
        w_r, s_r = w_full[r_ids].contiguous(), s_full[:, r_ids].contiguous()
        w_a, s_a = w_full[a_ids].contiguous(), s_full[:, a_ids].contiguous()

        for is_reason in (True, False):
            phase = torch.tensor(is_reason, device=dev, dtype=torch.bool)
            raw = phase_adaptive_draft_head(
                x, w_full, s_full, w_a, s_a, a_ids, phase,
                reason_w=w_r, reason_scale=s_r, reason_ids=r_ids,
            )
            ref = scale_proposal(raw, phase, 0.75, 1.0, preserve_zero_mass=True)
            got = phase_adaptive_draft_head(
                x, w_full, s_full, w_a, s_a, a_ids, phase,
                reason_w=w_r, reason_scale=s_r, reason_ids=r_ids,
                reason_temp=0.75, action_temp=1.0,
            )
            self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))
            # Verify off-shortlist -1e30 sentinel is strictly preserved
            self.assertTrue(torch.equal(got == -1e30, ref == -1e30))


if __name__ == "__main__":
    unittest.main()
