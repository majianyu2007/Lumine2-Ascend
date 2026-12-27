"""Dependency and Hopper/SM120 smoke checks without loading model weights.

Run with ``python -m sash.check_install [--imports-only | --smoke | --verify-warmup]``.
"""
import argparse
import glob
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

from sash import config
from sash import special_tokens as st


def _resolve_verify_model_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_p = config.get_str("MODEL_PATH") or ""
    if env_p:
        return env_p
    candidates = sorted(
        glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / "models--*Qwen3.5-9B*" / "snapshots" / "*"))
    )
    for cand in reversed(candidates):
        if Path(cand, "config.json").exists():
            return cand
    raise RuntimeError(
        "MODEL_PATH (or --model-path) must point to a local Qwen3.5-9B model directory for --verify-warmup"
    )


def _run_verify_warmup(model_path: str) -> dict:
    from sash.kernels import triton_jit_guard
    triton_jit_guard.install_hooks()
    os.environ["MODEL_PATH"] = model_path

    import torch
    from sash import engine

    w = engine.load_weights(model_path)
    ex = engine.GraphExecutor(w)
    tp2_coord = getattr(ex, "_tp2_coord", None)
    try:
        ex.warmup()
        ex.reset()
        torch.cuda.synchronize()
        arm_snap = triton_jit_guard.arm_guard(strict=True)
        r1_arm = tp2_coord.arm_jit_guard(strict=True) if tp2_coord is not None else None

        with torch.inference_mode():
            req = engine.Req()

            def _pf(kv_pos: int, t_len: int, *, skip_lm: bool = False, mtp_cap: int | None = None):
                if kv_pos + t_len > ex.max_len:
                    return None
                ex.kv_seq.fill_(kv_pos)
                req.pos = kv_pos
                req.rope_pos = kv_pos
                ex._next_prefill_mtp_cap = mtp_cap
                ex._next_prefill_skip_lm_head = skip_lm
                try:
                    ids = torch.randint(100, 2000, (1, t_len), dtype=torch.long, device=engine.DEVICE)
                    logits, _ = ex.prefill(req, ids)
                    return logits
                finally:
                    ex._next_prefill_mtp_cap = None
                    ex._next_prefill_skip_lm_head = False

            # 1. ViT grids: 1280x720 (% 16 == 0), 456x256 (aligned), and odd (% 16 != 0)
            if w.vit is not None and not getattr(w.vit, "tp_sharded", False):
                patch_dim = int(w.vit.patch_w.shape[1])
                for g_t, g_h, g_w in ((1, 44, 80), (1, 16, 28)):
                    pv = torch.zeros((g_h * g_w, patch_dim), dtype=engine.DTYPE, device=engine.DEVICE)
                    thw = torch.tensor([[g_t, g_h, g_w]], dtype=torch.long)
                    thw._cpu_grid = [[g_t, g_h, g_w]]
                    engine.vit_forward(pv, thw, w.vit)
                pv_u = torch.zeros((14 * 26, patch_dim), dtype=engine.DTYPE, device=engine.DEVICE)
                thw_u = torch.tensor([[1, 14, 26]], dtype=torch.long)
                thw_u._cpu_grid = [[1, 14, 26]]
                engine._vit_forward_eager(pv_u, thw_u, w.vit)

            # 2. Prefill matrix: kv_start == 0, kv_start > 0 aligned/unaligned, M-RoPE vis_override, multi-chunk, short T
            _pf(0, 893, skip_lm=False)
            _pf(0, 896, skip_lm=True)
            _pf(0, 65, skip_lm=True, mtp_cap=0)
            _pf(0, 64, skip_lm=True, mtp_cap=0)
            _pf(64, 320, skip_lm=True, mtp_cap=256)
            _pf(64, 319, skip_lm=True, mtp_cap=255)
            if ex.max_len >= 1024 and w.vit is not None:
                n_vis = 880
                vis_ids = torch.full((1, n_vis + 13), 128, dtype=torch.long, device=engine.DEVICE)
                vis_ids[0, 5] = st.VISION_START_ID
                vis_ids[0, 6 : 6 + n_vis] = st.IMAGE_PAD_ID
                vis_thw = torch.tensor([[1, 44, 80]], dtype=torch.long)
                vis_thw._cpu_grid = [[1, 44, 80]]
                ex.kv_seq.fill_(0)
                req.pos = 0
                req.rope_pos = 0
                ex._next_prefill_vision_embeds = torch.zeros((n_vis, engine.HIDDEN), dtype=engine.DTYPE, device=engine.DEVICE)
                ex._next_prefill_skip_lm_head = True
                ex.prefill(req, vis_ids, grid_thw=vis_thw)

            for kv_pos, t_len in (
                (1024, 896),
                (1024, 893),
                (1027, 896),
                (1027, 893),
                (2048, 897),
                (16384, 893),
                (16384, 896),
                (3104, 19),
                (3140, 2),
            ):
                _pf(kv_pos, t_len, skip_lm=(kv_pos != 1027))
            if ex.max_len >= 6144:
                _pf(1024, engine.PREFILL_CHUNK + 317, skip_lm=True)

            # 3. reasoning_slide + orthogonal evict_turn_span (% 16 == 0 and != 0 offsets/drops/keeps)
            if ex.max_len >= 6144:
                ex._apply_rope_shift(41, 64, 4160)
                ex._apply_rope_shift(41, 67, 4166)
                for off in (64, 67):
                    for drop, keep in ((1024, 4096), (1024, 4099), (913, 4096), (913, 4099), (144, 1500), (35, 900)):
                        tot = off + drop + keep
                        ex.kv_seq.fill_(tot)
                        req.pos = tot
                        req.rope_pos = tot
                        mtp_fill = min(128, ex.mtp_max_len)
                        ex.mtp_seq.fill_(mtp_fill)
                        ex._mtp_seq_cpu = mtp_fill
                        ex.evict_turn_span(req, drop, off, rope_count=41, mtp_count=17, mtp_offset=off % 5)

            # 4. Action + <|thought_start|> / <|thought_end|> transitions + forced acc < 3 rollback
            _pf(0, min(128, ex.max_len - 64), skip_lm=False)
            if ex.action_grammar is not None:
                ex.action_grammar.reset()
            ex.run(req, torch.tensor([[st.ACTION_START_ID]], dtype=torch.long, device=engine.DEVICE), None, max_new_tokens=6)
            if ex._step_kv_rows >= 2:
                ex.truncate_step(req, 1)

            _pf(0, min(128, ex.max_len - 64), skip_lm=False)
            ex.temperature_phase.zero_()
            ex._phase_cpu = False
            if ex.action_grammar is not None:
                ex.action_grammar.reset()
            t_start = torch.tensor([[st.THOUGHT_START_ID]], dtype=torch.long, device=engine.DEVICE)
            d = ex._ensure_mtp_prefill(req, t_start, None)
            emitted, _, d = ex.decode_step_spec4(req, t_start, d)
            bad_draft = torch.tensor([[st.IM_END_ID]], dtype=torch.long, device=engine.DEVICE)
            if ex._phase_cpu and emitted:
                conf = int(emitted[-1].item())
                if conf not in (st.THOUGHT_END_ID, st.IM_END_ID, st.ACTION_END_ID):
                    ex.decode_step_spec4(req, torch.tensor([[conf]], dtype=torch.long, device=engine.DEVICE), bad_draft)
            if ex._phase_cpu:
                ex.decode_step_spec4(req, torch.tensor([[st.THOUGHT_END_ID]], dtype=torch.long, device=engine.DEVICE), bad_draft)
            ex._restore_slot(0)
            ex.reset()
            torch.cuda.synchronize()

        final_snap = triton_jit_guard.snapshot()
        r1_snap = tp2_coord.get_jit_stats() if tp2_coord is not None else None
        assert final_snap["post_warmup_new_specializations"] == 0, (
            f"Expected 0 post-warmup specializations on rank 0, got {final_snap}"
        )
        assert final_snap["post_warmup_jit_compiles"] == 0, (
            f"Expected 0 post-warmup compiles on rank 0, got {final_snap}"
        )
        if r1_snap is not None:
            assert r1_snap["post_warmup_new_specializations"] == 0, (
                f"Expected 0 post-warmup specializations on rank 1, got {r1_snap}"
            )
            assert r1_snap["post_warmup_jit_compiles"] == 0, (
                f"Expected 0 post-warmup compiles on rank 1, got {r1_snap}"
            )
        out = {
            "model_path": model_path,
            "tp_size": int(getattr(ex, "tp_size", 1)),
            "armed_at": {
                "warmup_specializations": arm_snap["warmup_specializations"],
                "warmup_jit_compiles": arm_snap["warmup_jit_compiles"],
                "strict": arm_snap["strict"],
            },
            **final_snap,
        }
        if r1_snap is not None:
            out["rank1_jit"] = {
                "armed_at": {
                    "warmup_specializations": r1_arm["warmup_specializations"],
                    "warmup_jit_compiles": r1_arm["warmup_jit_compiles"],
                    "strict": r1_arm["strict"],
                },
                **r1_snap,
            }
        return out
    finally:
        if tp2_coord is not None:
            tp2_coord.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imports-only', action='store_true', help='No CUDA device required; for image builds')
    parser.add_argument('--smoke', action='store_true', help='Execute attention, FP8/paged KV, and causal-conv smoke checks on Hopper/SM120 GPUs')
    parser.add_argument('--verify-warmup', action='store_true', help='Run Engine warmup(), arm strict JIT guard, and assert 0 post-warmup Triton specializations/compiles across a multi-regime stress trajectory')
    parser.add_argument('--model-path', default=None, help='Model directory for --verify-warmup (defaults to MODEL_PATH or cached HF snapshot)')
    args = parser.parse_args()
    if args.imports_only and (args.smoke or args.verify_warmup):
        parser.error('--imports-only cannot be combined with --smoke or --verify-warmup')
    if args.verify_warmup:
        from sash.kernels import triton_jit_guard
        triton_jit_guard.install_hooks()
    config.apply_defaults()
    import torch
    from sash.kernels.attention_backend import (
        ATTENTION_BACKEND,
        flash_attn_func,
        flash_attn_with_kvcache,
    )
    is_rocm = getattr(torch.version, "hip", None) is not None
    for name in ('torchvision', 'transformers', 'fla', 'fastapi', 'uvicorn'):
        importlib.import_module(name)
    # The third-party symbols the server imports; fail here rather than at model load.
    from transformers import AutoProcessor, AutoTokenizer  # noqa: F401
    from transformers.image_processing_utils_fast import SizeDict  # noqa: F401
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    try:
        from causal_conv1d import causal_conv1d_fn  # noqa: F401
        has_causal_conv1d = True
    except ImportError:
        from sash.kernels.causal_conv1d_triton import causal_conv1d_fn  # noqa: F401
        has_causal_conv1d = False
    packages = ('torch', 'torchvision', 'triton', 'triton-windows', 'transformers',
                'flash-linear-attention', 'causal-conv1d', 'nvidia-cutlass-dsl',
                'apache-tvm-ffi', 'cuda-bindings', 'flash_attn_3')
    versions = {}
    for p in packages:
        if p == 'flash_attn_3' and ATTENTION_BACKEND != 'fa3':
            continue
        if p == 'causal-conv1d' and not has_causal_conv1d:
            continue
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    result = dict(python=sys.version.split()[0], machine=platform.machine(), packages=versions,
                  rocm_hip=getattr(torch.version, "hip", None),
                  attention_backend=ATTENTION_BACKEND, attention_module=flash_attn_func.__module__,
                  causal_conv1d_module=causal_conv1d_fn.__module__, defaults=config.snapshot())
    sm120_ready = False
    if not args.imports_only:
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU visible. Run on a GPU node; --imports-only is build-time validation only.')
        capability = torch.cuda.get_device_capability()
        if is_rocm:
            try:
                gcn = (getattr(torch.cuda.get_device_properties(), 'gcnArchName', '') or '').split(':', 1)[0]
            except Exception:
                gcn = ''
            rocm_tag = f'ROCm {gcn}' if gcn else f'ROCm {capability}'
        else:
            rocm_tag = ''
        if ATTENTION_BACKEND == 'fa3' and (is_rocm or capability != (9, 0)):
            found_tag = rocm_tag if is_rocm else str(capability)
            raise RuntimeError(f'This FA3 build requires Hopper SM90; found {found_tag}. RTX 5090/SM120 and ROCm GPUs need a different backend/build; no silent fallback.')
        result.update(gpu=torch.cuda.get_device_name(), capability=capability)
        for name in ('sash.kernels.arch_profile', 'sash.kernels.kv_backend', 'sash.kernels.decode_dequant',
                     'sash.kernels.gdn_t4', 'sash.kernels.decode_gemm_bk',
                     'sash.kernels.spec_sampler_exact_parallel', 'sash.kernels.paged_kv', 'sash.kernels.sm90_fp8_kv',
                     'sash.kernels.vit_fp8', 'sash.kernels.sm120_fmha'):
            importlib.import_module(name)
        from sash.kernels.arch_profile import get_arch_profile
        arch = get_arch_profile()
        result['arch_profile'] = {
            'arch_name': arch.arch_name,
            'sm_count': arch.sm_count,
            'is_rocm': arch.is_rocm,
            'supports_fp8_mm': arch.supports_fp8_mm,
            'kv_backend_kind': arch.kv_backend_kind,
            'decode_nsplit': arch.decode_nsplit,
            'unified_decode_graph': arch.unified_decode_graph,
            'fused_fp8_decode': arch.fused_fp8_decode,
            'vit_fp8_opt': arch.vit_fp8_opt,
        }
        from sash.kernels import sm120_fmha
        if arch.is_sm120:
            if sm120_fmha.is_available():
                sm120_ready = True
            else:
                result['sm120_fmha'] = 'unavailable (falling back to paged_fp8 Triton prefill)'
        else:
            gpu_tag = rocm_tag if is_rocm else f'SM{capability[0]}{capability[1]}'
            result['sm120_fmha'] = f'skipped (requires SM120; found {gpu_tag})'
    if args.smoke:
        with torch.inference_mode():
            for dim in (72, 256):
                q, k, v = [torch.randn(1, 16, 4, dim, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
                actual = flash_attn_func(q, k, v, causal=False)
                reference = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2)
                torch.testing.assert_close(actual.float(), reference, atol=0.01, rtol=0.02)
            q, k, v = [torch.randn(1, 2, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
            kc, vc = [torch.zeros(1, 64, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
            length = torch.tensor([8], device='cuda', dtype=torch.int32)
            output = flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=length, causal=True)
            assert torch.isfinite(output).all()
            assert torch.equal(kc[:, 8:10], k) and torch.equal(vc[:, 8:10], v)
            from sash.kernels import paged_kv as pkv
            kp = pkv.alloc_paged_pool(512, 4, 256, torch.float8_e4m3fn, 'cuda')
            vp = pkv.alloc_paged_pool(512, 4, 256, torch.float8_e4m3fn, 'cuda')
            pos0 = torch.tensor(0, device='cuda', dtype=torch.int32)
            kf = torch.randn(512, 4, 256, device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            vf = torch.randn(512, 4, 256, device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            pkv.paged_append(kp, pos0, kf)
            pkv.paged_append(vp, pos0, vf)
            if sm120_ready:
                sm120_mod = sm120_fmha
                qf = torch.randn(16, 16, 256, device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                bt = torch.arange(pkv.num_pages(512), dtype=torch.int32, device='cuda').unsqueeze(0)
                sl = torch.tensor([512], dtype=torch.int32, device='cuda')
                cu = torch.tensor([0, 16], device='cuda', dtype=torch.int32)
                sm_count = torch.cuda.get_device_properties('cuda').multi_processor_count
                b = sm120_mod._paged_kv_split_bounds(
                    [16], [512], 16, True, pkv.PAGE_SIZE, sm_count,
                    0, 1 << 30, sm120_mod._gqa_pack_size(16, 4, 128),
                )
                pts = b[0] if b is not None else [0, pkv.num_pages(512)]
                ranges = torch.tensor([[pts[c], pts[c + 1]] for c in range(len(pts) - 1)],
                                      dtype=torch.int32, device='cuda')
                nc = ranges.shape[0]
                op = torch.empty(16 * nc, 16, 256, device='cuda', dtype=torch.bfloat16)
                lse = torch.empty(16 * nc, 16, device='cuda', dtype=torch.float32)
                sm120_mod.sm120_fmha_fp8_paged_prefill(
                    qf, kp, vp, op, block_tables=bt, seqlens_kv=sl,
                    cu_seqlens_q=cu, is_causal=True, sm_scale=256 ** -0.5,
                    max_seqlen_q=16, kv_tile_ranges=ranges, lse=lse)
                out_split = op.unsqueeze(0) if nc == 1 else pkv.merge_split_kv(op, lse, 16, nc)
                assert torch.isfinite(out_split).all()
                result['sm120_fmha_smoke'] = 'passed'
            else:
                result['sm120_fmha_smoke'] = result['sm120_fmha']
                if arch.is_rocm or capability >= (8, 9):
                    q_pf8 = torch.randn(1, 16, 16, 256, device='cuda', dtype=torch.bfloat16)
                    for ns in (1, 2):
                        out_triton = pkv.fused_prefill_attn_fp8_paged(
                            q_pf8, kp, vp, 512, 256 ** -0.5,
                            nsplit=ns, use_fp8_dot=arch.supports_fp8_mm,
                        )
                        assert torch.isfinite(out_triton).all()
                    result['paged_fp8_triton_prefill_smoke'] = 'passed'
            qd_p = torch.randn(1, 4, 16, 256, device='cuda', dtype=torch.bfloat16)
            assert torch.isfinite(pkv.fused_decode_attn_fp8_paged(
                qd_p, kp, vp, torch.tensor([12], dtype=torch.int32, device='cuda'), 4, 256 ** -0.5)).all()
            if (not is_rocm) and capability == (9, 0) and ATTENTION_BACKEND == 'fa3':
                kc_bf = torch.zeros(1, 512, 4, 256, device='cuda', dtype=torch.bfloat16)
                vc_bf = torch.zeros(1, 512, 4, 256, device='cuda', dtype=torch.bfloat16)
                k_new = torch.randn(1, 16, 4, 256, device='cuda', dtype=torch.bfloat16)
                v_new = torch.randn(1, 16, 4, 256, device='cuda', dtype=torch.bfloat16)
                q_pf = torch.randn(1, 16, 16, 256, device='cuda', dtype=torch.bfloat16)
                l0 = torch.tensor([0], device='cuda', dtype=torch.int32)
                out_pf = flash_attn_with_kvcache(q_pf, kc_bf, vc_bf, k=k_new, v=v_new, cache_seqlens=l0, causal=True)
                assert torch.isfinite(out_pf).all()
                l16 = torch.tensor([16], device='cuda', dtype=torch.int32)
                k_dec = torch.randn(1, 4, 4, 256, device='cuda', dtype=torch.bfloat16)
                v_dec = torch.randn(1, 4, 4, 256, device='cuda', dtype=torch.bfloat16)
                out_dec = flash_attn_with_kvcache(qd_p, kc_bf, vc_bf, k=k_dec, v=v_dec, cache_seqlens=l16, causal=True)
                assert torch.isfinite(out_dec).all()
                from sash.kernels.sm90_fp8_kv import (
                    sm90_kv_append_and_decode_fp8_vt,
                    sm90_kv_append_fp8_vt,
                    sm90_prefill_attn_fp8_wgmma,
                )
                kc_hm = torch.zeros(1, 4, 512, 256, device='cuda', dtype=torch.float8_e4m3fn)
                vt_hm = torch.zeros(1, 4, 256, 512, device='cuda', dtype=torch.float8_e4m3fn)
                sm90_kv_append_fp8_vt(kc_hm, vt_hm, k_new, v_new, 0)
                out_f8_pf = sm90_prefill_attn_fp8_wgmma(q_pf, kc_hm, vt_hm, 0, 256 ** -0.5)
                assert torch.isfinite(out_f8_pf).all()
                cos_pf = torch.nn.functional.cosine_similarity(
                    out_f8_pf.float().flatten(), out_pf.float().flatten(), dim=0
                ).item()
                assert cos_pf > 0.995, f'SM90 FP8 WGMMA prefill cosine similarity too low: {cos_pf}'
                out_f8_dec = sm90_kv_append_and_decode_fp8_vt(
                    qd_p, kc_hm, vt_hm, k_dec, v_dec, l16, 256 ** -0.5, nsplit=33,
                )
                assert torch.isfinite(out_f8_dec).all()
                cos_f8 = torch.nn.functional.cosine_similarity(
                    out_f8_dec.float().flatten(), out_dec.float().flatten(), dim=0
                ).item()
                assert cos_f8 > 0.995, f'SM90 FP8 V_T decode cosine similarity too low: {cos_f8}'
                result['sm90_fa3_kv_smoke'] = 'passed'
                result['sm90_fp8_kv_smoke'] = f'passed (prefill_cos={cos_pf:.6f}, decode_cos={cos_f8:.6f})'
            x = torch.randn(1, 16, 8, device='cuda', dtype=torch.bfloat16)
            weight = torch.randn(16, 4, device='cuda', dtype=torch.bfloat16)
            assert torch.isfinite(causal_conv1d_fn(x, weight, activation='silu')).all()
            torch.cuda.synchronize()
        result['gpu_smoke'] = 'passed'
    if args.verify_warmup:
        result['verify_warmup'] = _run_verify_warmup(_resolve_verify_model_path(args.model_path))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
