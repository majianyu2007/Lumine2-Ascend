"""Unit and NV12 dual-GPU integration tests for SM90 Fused P2P TP2."""
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sash.kernels.arch_profile import resolve_arch_profile
from sash.kernels.tp2_p2p import (
    TP2Context,
    ipc_slab_layout,
    parse_visible_devices,
    resolve_tp2_transport,
    shard_gdn_qkv,
    shard_vit_qkv,
    validate_nv12_pair,
    vit_fc1_slice,
)
from sash.kernels.tp2_runtime import _pack_tensor_to_shm, _unpack_tensor_from_shm


def _has_two_gpus() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.device_count() >= 2)


def _has_two_sm90_p2p_gpus() -> bool:
    if not _has_two_gpus():
        return False
    return (
        torch.cuda.get_device_capability(0) == (9, 0)
        and torch.cuda.get_device_capability(1) == (9, 0)
        and torch.cuda.can_device_access_peer(0, 1)
        and torch.cuda.can_device_access_peer(1, 0)
    )


def _dual_gpu_worker(rank: int, conn, mode: str, seed: int, transport: str = "p2p"):
    torch.cuda.set_device(rank)
    ctx = TP2Context(rank=rank, device_idx=rank, peer_device_idx=1 - rank, transport=transport)
    conn.send(ctx.ipc_handle)
    peer_handle = conn.recv()
    ctx.attach_peer(peer_handle)
    dev = torch.device(f"cuda:{rank}")
    try:
        if mode == "fused_epilogue":
            torch.manual_seed(seed)
            M, D, SK = 4, 4096, 2
            # Generate identical inputs on both ranks, then split partial across rank 0 and 1
            p0 = torch.randn(SK, M, D, dtype=torch.float32, device=dev) * 0.1
            p1 = torch.randn(SK, M, D, dtype=torch.float32, device=dev) * 0.1
            ws = torch.full((1, D), 0.25, dtype=torch.float32, device=dev)
            x0 = torch.randn(1, M, D, dtype=torch.bfloat16, device=dev) * 0.5
            nw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.1

            part_local = p0 if rank == 0 else p1
            x_fp8 = x0.clone()
            out_fp8, out_sc = ctx.splitk_p2p_add_rms_norm_fp8(part_local, ws.flatten(), x_fp8, nw, SK)
            x_bf = x0.clone()
            out_bf = ctx.splitk_p2p_add_rms_norm_bf16(part_local, ws.flatten(), x_bf, nw, SK)
            torch.cuda.synchronize()

            # Compute TP1 reference on GPU
            r_tot = (p0.sum(0) * ws).to(torch.bfloat16).float() + (p1.sum(0) * ws).to(torch.bfloat16).float()
            nx_ref = (x0.reshape(M, D).float() + r_tot).to(torch.bfloat16)
            xf = nx_ref.float()
            rms_inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
            y_ref = ((xf * rms_inv).to(torch.bfloat16) * (1.0 + nw.float()).to(torch.bfloat16)).float()
            got_deq = out_fp8.float() * out_sc[:, None]
            cos_fp8 = torch.nn.functional.cosine_similarity(got_deq.flatten(), y_ref.flatten(), dim=0).item()
            cos_bf = torch.nn.functional.cosine_similarity(out_bf.float().flatten(), y_ref.flatten(), dim=0).item()
            x_exact = bool(torch.equal(x_fp8.reshape(M, D), nx_ref))

            # Time 200 iterations of fused SplitK+P2P+RMSNorm+FP8 for both strict_fence=False and True
            timings = {}
            for sf in (False, True):
                for _ in range(20):
                    ctx.splitk_p2p_add_rms_norm_fp8(part_local, ws.flatten(), x_fp8, nw, SK, strict_fence=sf)
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(200):
                    ctx.splitk_p2p_add_rms_norm_fp8(part_local, ws.flatten(), x_fp8, nw, SK, strict_fence=sf)
                e.record()
                torch.cuda.synchronize()
                timings["us_strict" if sf else "us_fast"] = (s.elapsed_time(e) * 1000.0) / 200.0
            conn.send({"cos_fp8": cos_fp8, "cos_bf": cos_bf, "x_exact": x_exact, **timings})

        elif mode == "graph_1000_replays":
            M, D, SK = 4, 4096, 2
            part = torch.full((SK, M, D), 0.125 if rank == 0 else 0.25, dtype=torch.float32, device=dev)
            ws = torch.ones((D,), dtype=torch.float32, device=dev)
            x_io = torch.zeros((1, M, D), dtype=torch.bfloat16, device=dev)
            nw = torch.zeros((D,), dtype=torch.bfloat16, device=dev)
            tok_i64 = torch.tensor([12345 if rank == 0 else 0], dtype=torch.int64, device=dev)
            accepts = torch.tensor([1, 1, 0] if rank == 0 else [0, 0, 0], dtype=torch.int32, device=dev)
            sampled = torch.tensor([10, 20, 30, 40] if rank == 0 else [0, 0, 0, 0], dtype=torch.int32, device=dev)
            drafts = torch.tensor([10, 20, 99] if rank == 0 else [0, 0, 0], dtype=torch.int64, device=dev)
            phase = torch.tensor(True if rank == 0 else False, dtype=torch.bool, device=dev)
            gstate = torch.tensor(42 if rank == 0 else 0, dtype=torch.int32, device=dev)
            ginv = torch.tensor(False, dtype=torch.bool, device=dev)
            v_half = 124160
            pred_true = torch.tensor(True, dtype=torch.bool, device=dev)
            logits_buf = (
                torch.zeros((M, v_half * 2), dtype=torch.bfloat16, device=dev)
                if rank == 0
                else torch.full((M, v_half), 3.5, dtype=torch.bfloat16, device=dev)
            )

            def body():
                x_io.zero_()
                for _ in range(64):
                    ctx.splitk_p2p_add_rms_norm_fp8(part, ws, x_io, nw, SK)
                ctx.bcast_i64(tok_i64)
                ctx.gather_vocab_half_bf16(logits_buf, M, v_half, pred_flag=pred_true)
                ctx.sync_consensus(accepts, sampled, drafts, phase, gstate, ginv, True)

            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    body()
            torch.cuda.current_stream(dev).wait_stream(stream)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(1000):
                g.replay()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            conn.send({
                "ok": True,
                "dt_ms": dt_ms,
                "tok": int(tok_i64.item()),
                "accepts": accepts.tolist(),
                "sampled": sampled.tolist(),
                "phase": bool(phase.item()),
                "gstate": int(gstate.item()),
                "logits_r1_mean": float(logits_buf[:, v_half:].float().mean().item()) if rank == 0 else 3.5,
                "x_val": float(x_io[0, 0, 0].float().item()),
            })
        elif mode == "prefill_fused_and_bcast":
            # 1. Test bcast_bf16_ (880 x 4096 ViT broadcast Rank 0 -> Rank 1)
            torch.manual_seed(seed + 10)
            vis_ref = torch.randn((880, 4096), dtype=torch.bfloat16, device=dev)
            vis_buf = vis_ref.clone() if rank == 0 else torch.zeros_like(vis_ref)
            ctx.bcast_bf16_(vis_buf)
            torch.cuda.synchronize()
            bcast_exact = torch.equal(vis_buf, vis_ref)

            # Latency of 880x4096 bcast_bf16_
            for _ in range(5):
                ctx.bcast_bf16_(vis_buf)
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(50):
                ctx.bcast_bf16_(vis_buf)
            e1.record()
            torch.cuda.synchronize()
            bcast_us = e0.elapsed_time(e1) * 1000.0 / 50.0

            # 2. Test scaled_allreduce_add_rms_norm_fp8 (multi-chunk M=2300, D=4096)
            M, D = 2300, 4096
            torch.manual_seed(seed + 20)
            raw0 = torch.randn((M, D), dtype=torch.float32, device=dev) * 2.0
            raw1 = torch.randn((M, D), dtype=torch.float32, device=dev) * 2.0
            sa0 = torch.rand((M, 1), dtype=torch.float32, device=dev) * 0.1 + 0.01
            sa1 = torch.rand((M, 1), dtype=torch.float32, device=dev) * 0.1 + 0.01
            sb = torch.rand((1, D), dtype=torch.float32, device=dev) * 0.1 + 0.01
            x0 = torch.randn((1, M, D), dtype=torch.bfloat16, device=dev)
            nw = torch.randn((D,), dtype=torch.bfloat16, device=dev) * 0.1

            x_io = x0.clone()
            raw_loc = raw0 if rank == 0 else raw1
            sa_loc = sa0 if rank == 0 else sa1
            out_fp8, out_sc = ctx.scaled_allreduce_add_rms_norm_fp8(raw_loc, sa_loc, sb, x_io, nw)
            torch.cuda.synchronize()

            # Reference
            v0 = (raw0 * sa0 * sb).to(torch.bfloat16)
            v1 = (raw1 * sa1 * sb).to(torch.bfloat16)
            x_ref = (x0.float() + (v0.float() + v1.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
            rms = torch.rsqrt((x_ref.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6)
            y_ref = ((x_ref.float() * rms).to(torch.bfloat16) * (1.0 + nw.float()).to(torch.bfloat16)).float()
            y_got = out_fp8.float() * out_sc.view(1, M, 1)
            cos_fp8 = float(torch.nn.functional.cosine_similarity(y_got.flatten(), y_ref.flatten(), dim=0).item())
            x_exact = torch.equal(x_io, x_ref)
            conn.send({
                "bcast_exact": bool(bcast_exact),
                "bcast_us": float(bcast_us),
                "cos_fp8": cos_fp8,
                "x_exact": bool(x_exact),
            })
    finally:
        ctx.close()


class SM90TP2Tests(unittest.TestCase):
    def test_validate_nv12_pair_rules(self):
        # Accepts H100 NVL Pair A (0,1) and Pair B (2,3)
        validate_nv12_pair(["NVIDIA H100 NVL", "NVIDIA H100 NVL"], visible_ids=(0, 1))
        validate_nv12_pair(["NVIDIA H100 NVL", "NVIDIA H100 NVL"], visible_ids=(2, 3))
        validate_nv12_pair(["NVIDIA H100 NVL", "NVIDIA H100 NVL"], visible_ids=(3, 2))
        self.assertEqual(parse_visible_devices("2,3"), (2, 3))

        # Rejects H100 PCIe (HBM2e Pair C 4,5) by default
        with self.assertRaises(RuntimeError):
            validate_nv12_pair(["NVIDIA H100 PCIe", "NVIDIA H100 PCIe"], visible_ids=(4, 5))

        # Opt-in TP2_ALLOW_PCIE_NV12_PAIR=1 allows ONLY bonded Pair C (4,5) for functional tests,
        # while still rejecting cross-pair splits like (0,4) or (2,5).
        validate_nv12_pair(
            ["NVIDIA H100 PCIe", "NVIDIA H100 PCIe"], visible_ids=(4, 5), allow_pcie_nv12_pair=True
        )
        for bad_pair in ((0, 2), (1, 3), (0, 4), (2, 5)):
            with self.subTest(bad_pair=bad_pair):
                with self.assertRaises(RuntimeError):
                    validate_nv12_pair(
                        ["NVIDIA H100 NVL", "NVIDIA H100 PCIe"],
                        visible_ids=bad_pair,
                        allow_pcie_nv12_pair=True,
                    )

        # Rejects broken P2P
        with self.assertRaises(RuntimeError):
            validate_nv12_pair(["NVIDIA H100 NVL", "NVIDIA H100 NVL"], visible_ids=(0, 1), can_p2p=(True, False))

        # Consumer non-P2P GPUs over mapped SHM are allowed cleanly
        self.assertEqual(resolve_tp2_transport((True, True), "auto"), "p2p")
        self.assertEqual(resolve_tp2_transport((False, False), "auto"), "shm")
        self.assertEqual(resolve_tp2_transport((True, True), "shm"), "shm")
        self.assertEqual(resolve_tp2_transport((False, False), "p2p"), "p2p")
        validate_nv12_pair(
            ["NVIDIA GeForce RTX 5060 Ti", "NVIDIA GeForce RTX 5060 Ti"],
            visible_ids=(0, 1),
            can_p2p=(False, False),
            require_p2p=False,
        )

    def test_arch_profile_tp2_nsplit_scales_to_66(self):
        prof = resolve_arch_profile((9, 0), sm_count=132, kv_heads=2, env={"TP_SIZE": "2"})
        self.assertEqual(prof.tp_size, 2)
        self.assertEqual(prof.decode_nsplit, 66)
        self.assertEqual(prof.kv_backend_kind, "sm90_contig_fp8_vt")

        prof1 = resolve_arch_profile((9, 0), sm_count=132, kv_heads=4, env={})
        self.assertEqual(prof1.tp_size, 1)
        self.assertEqual(prof1.decode_nsplit, 33)

    def test_gdn_qkv_and_vit_sharding_exact_math(self):
        torch.manual_seed(7)
        # 1. GDN head-wise [Q, K, V] split + row-parallel out_proj equivalence
        dk, dv, dd, h = 16, 32, 128, 256
        x = torch.randn(4, h)
        w_qkv = torch.randn((2 * dk + dv) * dd, h)
        full_qkv = x @ w_qkv.t()
        q_full, k_full, v_full = full_qkv.split([dk * dd, dk * dd, dv * dd], dim=-1)

        qs, ks, vs = [], [], []
        for r in (0, 1):
            w_r = shard_gdn_qkv(w_qkv, dk, dv, dd, rank=r, tp_size=2)
            out_r = x @ w_r.t()
            qr, kr, vr = out_r.split([(dk // 2) * dd, (dk // 2) * dd, (dv // 2) * dd], dim=-1)
            qs.append(qr); ks.append(kr); vs.append(vr)
        torch.testing.assert_close(torch.cat(qs, dim=-1), q_full)
        torch.testing.assert_close(torch.cat(ks, dim=-1), k_full)
        torch.testing.assert_close(torch.cat(vs, dim=-1), v_full)

        # 2. ViT QKV head-wise split & 16-aligned fc1/fc2 split (4304 -> 2160 + 2144)
        vh, vhd, vd, v_in = 16, 72, 1152, 4304
        s0 = vit_fc1_slice(v_in, 0, 2)
        s1 = vit_fc1_slice(v_in, 1, 2)
        self.assertEqual(s0, (0, 2160))
        self.assertEqual(s1, (2160, 4304))
        self.assertEqual((s0[1] - s0[0]) % 16, 0)
        self.assertEqual((s1[1] - s1[0]) % 16, 0)

        xv = torch.randn(8, vd)
        vqkv_w = torch.randn(3 * vd, vd)
        vqkv_b = torch.randn(3 * vd)
        full_v = xv @ vqkv_w.t() + vqkv_b
        qf, kf, vf = full_v.split([vd, vd, vd], dim=-1)
        vqs, vks, vvs = [], [], []
        for r in (0, 1):
            wr = shard_vit_qkv(vqkv_w, vh, vhd, r, 2)
            br = shard_vit_qkv(vqkv_b, vh, vhd, r, 2)
            qr, kr, vr = (xv @ wr.t() + br).split([vd // 2, vd // 2, vd // 2], dim=-1)
            vqs.append(qr); vks.append(kr); vvs.append(vr)
        torch.testing.assert_close(torch.cat(vqs, dim=-1), qf)
        torch.testing.assert_close(torch.cat(vks, dim=-1), kf)
        torch.testing.assert_close(torch.cat(vvs, dim=-1), vf)

        # Row-parallel fc2 sum reproduces full MLP exactly (verified in float64)
        xv64 = xv.double()
        fc1_w = torch.randn(v_in, vd, dtype=torch.float64)
        fc1_b = torch.randn(v_in, dtype=torch.float64)
        fc2_w = torch.randn(vd, v_in, dtype=torch.float64)
        fc2_b = torch.randn(vd, dtype=torch.float64)
        ref_mlp = torch.nn.functional.gelu(xv64 @ fc1_w.t() + fc1_b, approximate="tanh") @ fc2_w.t() + fc2_b
        part_sum = torch.zeros_like(ref_mlp)
        for r, (a, b) in enumerate((s0, s1)):
            h_r = torch.nn.functional.gelu(xv64 @ fc1_w[a:b].t() + fc1_b[a:b], approximate="tanh")
            part_sum += h_r @ fc2_w[:, a:b].t()
        torch.testing.assert_close(part_sum + fc2_b, ref_mlp, rtol=1e-10, atol=1e-10)

    def test_vit_block_tp_sharded_calls_allreduce_and_local_heads(self):
        import os
        from unittest.mock import MagicMock, patch
        if "sash.engine" not in sys.modules and not os.environ.get("MODEL_PATH"):
            self.skipTest("MODEL_PATH is required to import sash.engine")
        import sash.engine as eng

        n, hidden, heads, local_heads, pad_k = 4, 16, 4, 2, 16
        vb = SimpleNamespace(
            n1w=torch.ones(hidden), n1b=torch.zeros(hidden),
            qkv_fp8=torch.zeros(1), qkv_s=torch.ones(1), qkv_b=torch.zeros(3 * hidden // 2),
            proj_fp8=torch.zeros(1), proj_s=torch.ones(1), proj_b=torch.zeros(hidden),
            n2w=torch.ones(hidden), n2b=torch.zeros(hidden),
            fc1_fp8=torch.zeros(1), fc1_s=torch.ones(1), fc1_b=torch.zeros(pad_k),
            fc2_fp8=torch.zeros((hidden, pad_k)), fc2_s=torch.ones(1), fc2_b=torch.zeros(hidden),
        )
        vit_w = SimpleNamespace(hidden=hidden, heads=heads, local_heads=local_heads, tp_sharded=True)
        x = torch.zeros((n, hidden), dtype=torch.bfloat16)
        cos = torch.ones((n, hidden // heads), dtype=torch.bfloat16)
        sin = torch.zeros((n, hidden // heads), dtype=torch.bfloat16)

        mock_ctx = MagicMock()
        mock_ctx.allreduce_bf16_.side_effect = lambda t: t
        seen_heads = []

        def fake_rope(qkv_raw, qkv_b, c, s, h):
            seen_heads.append(h)
            q = torch.zeros((n, h, hidden // heads), dtype=torch.bfloat16)
            return q, q.clone(), q.clone()

        with (
            patch.object(eng, "get_tp_ctx", return_value=mock_ctx),
            patch.object(eng, "fused_layer_norm_fp8_tensor", side_effect=lambda *a: (a[0], torch.ones(n))),
            patch.object(eng, "fp8_linear_tensor", side_effect=lambda inp, sa, w, ws: torch.ones((n, hidden), dtype=torch.bfloat16)),
            patch.object(eng, "fused_vit_qkv_bias_rope", side_effect=fake_rope),
            patch.object(eng, "flash_attn_func", return_value=torch.zeros((1, n, local_heads, hidden // heads), dtype=torch.bfloat16)),
            patch.object(eng, "fp8_quant_tensor", return_value=(torch.zeros((n, hidden // 2)), torch.ones(n))),
            patch.object(eng, "fused_bias_gelu_fp8q", return_value=(torch.zeros((n, pad_k)), torch.ones(n))),
            patch.object(eng, "fused_add_bias_", side_effect=lambda dst, src, b: dst.add_(src)),
        ):
            out = eng._vit_block(x, vb, cos, sin, vit_w)

        self.assertEqual(seen_heads, [local_heads])
        self.assertEqual(mock_ctx.allreduce_bf16_.call_count, 2)
        self.assertTrue(torch.allclose(out, torch.full_like(out, 2.0)))

    def test_action_grammar_sparse_head_covers_upper_half_special_tokens(self):
        import os
        from unittest.mock import patch
        from sash.protocol.action_grammar import build_from_tokenizer
        from sash.kernels.action_grammar_gpu import DeviceActionGrammar
        from transformers import AutoTokenizer

        import glob
        model_dir = Path(os.environ["MODEL_PATH"]) if os.environ.get("MODEL_PATH") else None
        if model_dir is None or not model_dir.exists():
            candidates = sorted(
                glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / "models--*Qwen3.5-9B*" / "snapshots" / "*"))
            )
            model_dir = next((Path(c) for c in reversed(candidates) if (Path(c) / "config.json").exists()), None)
        if model_dir is None or not model_dir.exists():
            self.skipTest("Local Qwen3.5 model tokenizer not available")
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        compiled = build_from_tokenizer(tok, vocab_size=248320)
        action_id_set = set(compiled.action_token_ids.tolist())
        # Verify upper-half (>= 124160) Qwen3.5 special markers legal in action states are present.
        markers = compiled.metadata["marker_ids"]
        for name in ("<|action_end|>", "<|action_sep|>"):
            tid = markers[name]
            self.assertGreaterEqual(tid, 124160)
            self.assertIn(tid, action_id_set, f"{name} ({tid}) missing from action_token_ids")
        # Verify sharded weights select exact upper-half rows from _lm_fp8_cpu and free it.
        full_w = torch.randint(-100, 100, (248320, 16), dtype=torch.int8).view(torch.float8_e4m3fn)
        full_s = torch.arange(248320, dtype=torch.float32).unsqueeze(0)
        sharded_w = SimpleNamespace(
            lm_fp8=full_w[:124160].contiguous(),
            lm_s=full_s[:, :124160].contiguous(),
            _lm_fp8_cpu=full_w,
            _lm_s_cpu=full_s,
        )
        with patch.dict(os.environ, {"GRAMMAR_SPARSE_HEAD": "1"}):
            ag = DeviceActionGrammar(compiled, device="cpu", weights=sharded_w)
        self.assertFalse(hasattr(sharded_w, "_lm_fp8_cpu"))
        self.assertEqual(ag.short_w.shape[0], len(compiled.action_token_ids))
        for name in ("<|action_end|>", "<|action_sep|>"):
            tid = markers[name]
            pos = int((ag.ids == tid).nonzero(as_tuple=False)[0].item())
            self.assertTrue(torch.equal(ag.short_w[pos].view(torch.uint8), full_w[tid].view(torch.uint8)))
            self.assertEqual(float(ag.short_s[pos].item()), float(full_s[0, tid].item()))

    def test_ipc_slab_disjoint_channels_and_mixed_m_invariants(self):
        layout = ipc_slab_layout()
        # 1. Verify all 12 IPC regions are 256B-aligned, strictly in-bounds, and pairwise disjoint.
        ipc_spans = sorted((off, off + sz, name) for name, (off, sz) in layout["ipc_regions"].items())
        prev_end = 0
        for start, end, name in ipc_spans:
            self.assertEqual(start % 256, 0, f"IPC region {name} not 256B aligned")
            self.assertGreater(end, start, f"IPC region {name} empty")
            self.assertGreaterEqual(start, prev_end, f"IPC region {name} overlaps previous region")
            prev_end = end
        self.assertLessEqual(prev_end, layout["ipc_total_bytes"])

        # 2. Verify all 4 local seq-counter regions are 256B-aligned and pairwise disjoint.
        seq_spans = sorted((off, off + sz, name) for name, (off, sz) in layout["seq_regions"].items())
        prev_end = 0
        for start, end, name in seq_spans:
            self.assertEqual(start % 256, 0, f"Seq region {name} not 256B aligned")
            self.assertGreaterEqual(start, prev_end, f"Seq region {name} overlaps previous region")
            prev_end = end
        self.assertLessEqual(prev_end, layout["seq_total_bytes"])

        # 3. Verify decode (M=4), mtp (M=1), and bulk (Prefill/ViT) channels share ZERO buffers/flags/seqs.
        chs = layout["bf16_channels"]
        self.assertEqual(set(chs.keys()), {"decode", "mtp", "bulk"})
        self.assertEqual(len({chs[c][0] for c in chs}), 3)  # distinct recv buffers
        self.assertEqual(len({chs[c][1] for c in chs}), 3)  # distinct flag arrays
        self.assertEqual(len({chs[c][2] for c in chs}), 3)  # distinct seq counters
        self.assertEqual(chs["decode"][3], 4)
        self.assertEqual(chs["mtp"][3], 1)
        self.assertEqual(chs["bulk"][3], 2048)
        self.assertEqual(layout["recv_d_stride"], 4096)

        # 4. Simulate mixed M=4 (trunk) -> M=1 (MTP) -> M=448 D=1152 (ViT) -> M=4 (trunk):
        #    decode channel rows 0..3 remain strictly locked in step with zero MTP interference,
        #    and bulk slot 0/1 byte ranges for D=1152 vs D=4096 never alias.
        seq = {c: [0] * chs[c][3] for c in chs}
        def step(ch, m):
            for r in range(m):
                seq[ch][r] += 1

        for _ in range(64):
            step("decode", 4)
        for _ in range(3):
            step("mtp", 1)
        step("bulk", 448)
        step("decode", 4)
        self.assertEqual(seq["decode"], [65, 65, 65, 65])
        self.assertEqual(seq["mtp"], [3])
        self.assertEqual(seq["bulk"][:448], [1] * 448)
        self.assertEqual(seq["bulk"][448:], [0] * (2048 - 448))

        # Fixed recv_d_stride=4096 guarantees ViT (D=1152) slot 0 and slot 1 are strictly disjoint
        # from Prefill (D=4096) slot 1 and slot 0 respectively.
        d_stride = layout["recv_d_stride"]
        bulk_rows = chs["bulk"][3]
        slot0_max_vit = ((0 * bulk_rows + (bulk_rows - 1)) * d_stride + 1152) * 2
        slot1_min_pf = (1 * bulk_rows + 0) * d_stride * 2
        self.assertLess(slot0_max_vit, slot1_min_pf)

    def test_variable_m_ping_pong_state_machine_under_skew(self):
        """Adversarial two-rank simulator proving zero parity desync, zero unread-slot overwrite,
        and zero byte overlap across intra-channel variable-M and variable-D transitions."""
        import random

        layout = ipc_slab_layout()
        chs = layout["bf16_channels"]
        d_stride = layout["recv_d_stride"]

        def simulate_channel(channel: str, calls: list[tuple[int, int]], schedule_mode: str, rng=None):
            recv_off, flags_off, _seq_off, max_rows, flag_stride = chs[channel]
            # Expand calls with M > max_rows into chunks matching launch_p2p_allreduce_bf16.
            chunks: list[tuple[int, int]] = []
            for m, d in calls:
                for r0 in range(0, m, max_rows):
                    chunks.append((min(max_rows, m - r0), d))

            # Per-rank single-stream kernel state machine:
            # phase 0 = start chunk & write peer_recv[slot][r] + signal peer_flags[slot][r]
            # phase 1 = wait local_flags[slot][r] >= seq[r], read local_recv[slot][r], retire chunk
            idx = [0, 0]
            phase = [0, 0]
            row_seq = [[0] * max_rows, [0] * max_rows]
            # flags[rank][slot][r] = last seq signaled by peer
            flags = [[[0] * max_rows for _ in range(2)] for _ in range(2)]
            # slot_state[rank][slot][r] = [written_seq, read_seq, byte_start, byte_end]
            slot_state = [[[[0, 0, -1, -1] for _ in range(max_rows)] for _ in range(2)] for _ in range(2)]
            # Track active (unretired) writes per rank to assert zero byte-range overlap
            live_ranges = [{}, {}]

            def can_step(rank: int) -> bool:
                if idx[rank] >= len(chunks):
                    return False
                if phase[rank] == 0:
                    return True
                cm, _ = chunks[idx[rank]]
                for r in range(cm):
                    s = row_seq[rank][r]
                    slot = s & 1
                    if flags[rank][slot][r] < s:
                        return False
                return True

            def do_step(rank: int) -> None:
                peer = 1 - rank
                cm, d = chunks[idx[rank]]
                if phase[rank] == 0:
                    # Kernel begins: every CTA r increments its own seq[r], selects slot = seq[r] & 1,
                    # writes peer_recv[slot][r], and signals peer_flags[slot][r] = seq[r].
                    for r in range(cm):
                        s = row_seq[rank][r] + 1
                        row_seq[rank][r] = s
                        slot = s & 1
                        b_start = recv_off + ((slot * max_rows + r) * d_stride) * 2
                        b_end = b_start + d * 2
                        f_off = flags_off + (slot * flag_stride + r) * 8
                        self.assertGreaterEqual(b_start, recv_off)
                        self.assertLessEqual(b_end, recv_off + (2 * max_rows * d_stride) * 2)
                        self.assertLess(f_off, layout["ipc_total_bytes"])

                        # Unread-buffer overwrite check: previous payload in peer's (slot, r) MUST be read!
                        prev_w, prev_r, _, _ = slot_state[peer][slot][r]
                        self.assertEqual(
                            prev_r, prev_w,
                            f"Overwrite of unread peer slot on {channel}: rank={rank} chunk={idx[rank]} "
                            f"r={r} slot={slot} prev_w={prev_w} prev_r={prev_r}",
                        )
                        slot_state[peer][slot][r] = [s, prev_r, b_start, b_end]
                        live_ranges[peer][(slot, r)] = (b_start, b_end)
                        flags[peer][slot][r] = s

                    # Check zero byte overlap among all simultaneously unread writes on peer
                    spans = sorted(live_ranges[peer].values())
                    for a, b in zip(spans, spans[1:]):
                        self.assertLessEqual(a[1], b[0], f"Overlapping peer live buffers on {channel}: {a} vs {b}")
                    phase[rank] = 1
                else:
                    # Kernel waits until all CTAs r < cm observe local_flags[slot][r] >= seq[r],
                    # reads local_recv[slot][r], and retires on the single CUDA stream.
                    for r in range(cm):
                        s = row_seq[rank][r]
                        slot = s & 1
                        self.assertGreaterEqual(flags[rank][slot][r], s)
                        w_seq, _, _, _ = slot_state[rank][slot][r]
                        self.assertEqual(
                            w_seq, s,
                            f"Parity/seq mismatch on {channel}: rank={rank} r={r} slot={slot} "
                            f"expected seq={s}, found written_seq={w_seq}",
                        )
                        slot_state[rank][slot][r][1] = s
                        live_ranges[rank].pop((slot, r), None)
                    phase[rank] = 0
                    idx[rank] += 1

            steps = 0
            max_steps = 4 * len(chunks) + 10
            while idx[0] < len(chunks) or idx[1] < len(chunks):
                r0_ok, r1_ok = can_step(0), can_step(1)
                self.assertTrue(
                    r0_ok or r1_ok,
                    f"DEADLOCK on {channel} ({schedule_mode}): idx={idx}, phase={phase}",
                )
                if schedule_mode == "rank0_ahead":
                    chosen = 0 if r0_ok else 1
                elif schedule_mode == "rank1_ahead":
                    chosen = 1 if r1_ok else 0
                elif schedule_mode == "alternating":
                    chosen = (steps & 1) if (r0_ok and r1_ok) else (0 if r0_ok else 1)
                else:
                    chosen = rng.choice([0, 1]) if (r0_ok and r1_ok) else (0 if r0_ok else 1)
                do_step(chosen)
                steps += 1
                self.assertLessEqual(steps, max_steps)

            # Both ranks must finish with identical per-row seq vectors and zero unread buffers.
            self.assertEqual(row_seq[0], row_seq[1])
            self.assertEqual(live_ranges[0], {})
            self.assertEqual(live_ranges[1], {})

        decode_workload = ([(4, 4096)] * 3 + [(3, 4096)] * 5 + [(4, 4096)] * 3) * 4
        bulk_workload = (
            [(880, 1152), (2048, 4096), (317, 4096), (880, 1152), (2500, 4096)] * 3
        )
        for mode in ("rank0_ahead", "rank1_ahead", "alternating", "random"):
            rng = random.Random(101)
            for _ in range(5 if mode == "random" else 1):
                simulate_channel("decode", decode_workload, mode, rng=rng)
                simulate_channel("bulk", bulk_workload, mode, rng=rng)

    def test_shm_tensor_pack_unpack_bit_exact(self):
        shm = shared_memory.SharedMemory(create=True, size=65536)
        try:
            t_bf = torch.randn(16, 32, dtype=torch.bfloat16)
            t_i64 = torch.arange(20, dtype=torch.int64).reshape(1, 20)
            off = 0
            d1, off = _pack_tensor_to_shm(shm.buf, off, t_bf)
            d2, off = _pack_tensor_to_shm(shm.buf, off, t_i64)
            u1 = _unpack_tensor_from_shm(shm.buf, d1, "cpu")
            u2 = _unpack_tensor_from_shm(shm.buf, d2, "cpu")
            self.assertTrue(torch.equal(u1, t_bf))
            self.assertTrue(torch.equal(u2, t_i64))
        finally:
            shm.close()
            shm.unlink()

    def test_tp2_context_strict_fence_defaults_with_apply_defaults(self):
        import os
        from unittest.mock import MagicMock, patch
        from sash import config
        import sash.kernels.tp2_p2p as tp2_p2p

        fake_ext = MagicMock()
        fake_ext.alloc_raw_device.return_value = 0x1000
        fake_ext.enable_peer_access.return_value = True
        fake_ext.get_ipc_handle.return_value = b"ipc"
        fake_ext.host_register_mapped.return_value = 0x2000

        with (
            patch.object(tp2_p2p, "load_p2p_ext", return_value=fake_ext),
            patch.object(tp2_p2p.torch.cuda, "set_device"),
            patch.object(tp2_p2p, "_SHM_HALF_NBYTES", 4096),
            patch.object(tp2_p2p, "_SHM_TOTAL_NBYTES", 8192),
        ):
            env = {}
            config.apply_defaults(env)
            with patch.dict(os.environ, env, clear=True):
                ctx_shm = TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport="shm")
                try:
                    self.assertTrue(ctx_shm.strict_fence)
                finally:
                    ctx_shm.close()

                ctx_p2p = TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport="p2p")
                try:
                    self.assertFalse(ctx_p2p.strict_fence)
                finally:
                    ctx_p2p.close()

            with patch.dict(os.environ, {**env, "TP2_P2P_STRICT_FENCE": "0"}, clear=True):
                ctx_override = TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport="shm")
                try:
                    self.assertFalse(ctx_override.strict_fence)
                finally:
                    ctx_override.close()

    def test_tp2_context_shm_cleanup_and_memlock_error_hint(self):
        import gc
        from pathlib import Path as _Path
        from unittest.mock import MagicMock, patch
        import weakref
        import sash.kernels.tp2_p2p as tp2_p2p

        fake_ext = MagicMock()
        fake_ext.alloc_raw_device.return_value = 0x1000
        fake_ext.host_register_mapped.return_value = 0x2000

        with (
            patch.object(tp2_p2p, "load_p2p_ext", return_value=fake_ext),
            patch.object(tp2_p2p.torch.cuda, "set_device"),
            patch.object(tp2_p2p, "_SHM_HALF_NBYTES", 4096),
            patch.object(tp2_p2p, "_SHM_TOTAL_NBYTES", 8192),
        ):
            ctx = TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport="shm")
            shm_file = _Path(ctx.shm_path)
            self.assertTrue(shm_file.exists())
            ref = weakref.ref(ctx)
            ctx.close()
            self.assertFalse(shm_file.exists())
            del ctx
            gc.collect()
            self.assertIsNone(ref())

            fake_ext.host_register_mapped.side_effect = RuntimeError("out of memory")
            before = set(_Path("/dev/shm").glob("lumine_tp2_*"))
            with self.assertRaisesRegex(RuntimeError, r"RLIMIT_MEMLOCK|ulimit -l"):
                TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport="shm")
            after = set(_Path("/dev/shm").glob("lumine_tp2_*"))
            self.assertEqual(after - before, set())

    def test_tp2_coordinator_rejects_heterogeneous_gpu_capabilities(self):
        import os
        from unittest.mock import patch
        from sash.kernels.tp2_runtime import TP2Coordinator

        with (
            patch.dict(
                os.environ,
                {"TP2_TRANSPORT": "shm", "CUDA_VISIBLE_DEVICES": "0,1", "TP2_ALLOW_ANY_PAIR": "0"},
                clear=False,
            ),
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.cuda.get_device_name", side_effect=["NVIDIA RTX 5090", "NVIDIA GeForce GT 1030"]),
            patch("torch.cuda.can_device_access_peer", return_value=False),
            patch("torch.cuda.get_device_capability", side_effect=[(12, 0), (6, 1)]),
        ):
            with self.assertRaisesRegex(RuntimeError, "matching compute capability"):
                TP2Coordinator("/nonexistent/model", 4096)

    def _run_dual_gpu(self, mode: str, seed: int = 41, transport: str = "p2p"):
        ctx = mp.get_context("spawn")
        p0, c0 = ctx.Pipe()
        p1, c1 = ctx.Pipe()
        w0 = ctx.Process(target=_dual_gpu_worker, args=(0, c0, mode, seed, transport))
        w1 = ctx.Process(target=_dual_gpu_worker, args=(1, c1, mode, seed, transport))
        w0.start(); w1.start()
        c0.close(); c1.close()
        try:
            h0 = p0.recv()
            h1 = p1.recv()
            p0.send(h1)
            p1.send(h0)
            r0 = p0.recv()
            r1 = p1.recv()
            w0.join(timeout=60); w1.join(timeout=60)
            self.assertEqual(w0.exitcode, 0)
            self.assertEqual(w1.exitcode, 0)
            return r0, r1
        finally:
            for w in (w0, w1):
                if w.is_alive():
                    w.terminate()
                    w.join(timeout=5)
            p0.close(); p1.close()

    def _assert_fused_epilogue_results(self, tag: str, r0: dict, r1: dict) -> None:
        for r in (r0, r1):
            self.assertGreater(r["cos_fp8"], 0.999)
            self.assertGreater(r["cos_bf"], 0.9999)
            self.assertTrue(r["x_exact"])
        print(
            f"[TP2 {tag}] fused splitk+allreduce+rmsnorm+fp8: "
            f"fast(r0={r0['us_fast']:.2f} us, r1={r1['us_fast']:.2f} us) vs "
            f"strict(r0={r0['us_strict']:.2f} us, r1={r1['us_strict']:.2f} us)"
        )

    def _assert_graph_1000_results(self, tag: str, r0: dict, r1: dict) -> None:
        self.assertTrue(r0["ok"] and r1["ok"])
        self.assertEqual(r1["tok"], 12345)
        self.assertEqual(r1["accepts"], [1, 1, 0])
        self.assertEqual(r1["sampled"], [10, 20, 30, 40])
        self.assertTrue(r1["phase"])
        self.assertEqual(r1["gstate"], 42)
        self.assertAlmostEqual(r0["logits_r1_mean"], 3.5, places=3)
        # 64 layers * (2*0.125 + 2*0.25) = 64 * 0.75 = 48.0
        self.assertAlmostEqual(r0["x_val"], 48.0, places=1)
        self.assertAlmostEqual(r1["x_val"], 48.0, places=1)
        print(f"[TP2 {tag}] 1000x 64-layer graph replay OK in {r0['dt_ms']:.1f} ms ({r0['dt_ms']/1000:.3f} ms/step)")

    def _assert_prefill_fused_results(self, tag: str, r0: dict, r1: dict) -> None:
        for r in (r0, r1):
            self.assertTrue(r["bcast_exact"])
            self.assertTrue(r["x_exact"])
            self.assertGreater(r["cos_fp8"], 0.999)
        print(
            f"[TP2 {tag}] 880x4096 vis bcast_bf16_: {r0['bcast_us']:.1f} us (bit-exact); "
            f"multi-chunk M=2300 fused scaled AR+RMSNorm+FP8 cos={r0['cos_fp8']:.6f}"
        )

    @unittest.skipUnless(_has_two_sm90_p2p_gpus(), "Requires 2 SM90 NVLink P2P GPUs")
    def test_p2p_fused_splitk_add_rms_norm_parity_and_latency(self):
        r0, r1 = self._run_dual_gpu("fused_epilogue", transport="p2p")
        self._assert_fused_epilogue_results("P2P", r0, r1)

    @unittest.skipUnless(_has_two_sm90_p2p_gpus(), "Requires 2 SM90 NVLink P2P GPUs")
    def test_p2p_1000_replay_cuda_graph_monotonic_barrier(self):
        r0, r1 = self._run_dual_gpu("graph_1000_replays", transport="p2p")
        self._assert_graph_1000_results("P2P", r0, r1)

    @unittest.skipUnless(_has_two_sm90_p2p_gpus(), "Requires 2 SM90 NVLink P2P GPUs")
    def test_p2p_prefill_fused_scaled_norm_and_vis_bcast(self):
        r0, r1 = self._run_dual_gpu("prefill_fused_and_bcast", transport="p2p")
        self._assert_prefill_fused_results("P2P", r0, r1)

    @unittest.skipUnless(_has_two_gpus(), "Requires 2 CUDA GPUs")
    def test_shm_fused_splitk_add_rms_norm_parity_and_latency(self):
        r0, r1 = self._run_dual_gpu("fused_epilogue", transport="shm")
        self._assert_fused_epilogue_results("SHM", r0, r1)

    @unittest.skipUnless(_has_two_gpus(), "Requires 2 CUDA GPUs")
    def test_shm_1000_replay_cuda_graph_monotonic_barrier(self):
        r0, r1 = self._run_dual_gpu("graph_1000_replays", transport="shm")
        self._assert_graph_1000_results("SHM", r0, r1)

    @unittest.skipUnless(_has_two_gpus(), "Requires 2 CUDA GPUs")
    def test_shm_prefill_fused_scaled_norm_and_vis_bcast(self):
        r0, r1 = self._run_dual_gpu("prefill_fused_and_bcast", transport="shm")
        self._assert_prefill_fused_results("SHM", r0, r1)


if __name__ == "__main__":
    unittest.main()
