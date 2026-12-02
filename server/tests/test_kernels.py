"""Numerical self-tests for the Triton kernels in sash/kernels/ (CUDA + Triton required).

Each test compares a fused kernel against an eager PyTorch reference.
test_gdn_prefill_oracle also loads the real checkpoint from MODEL_PATH.
"""
import os
from pathlib import Path
import sys
import unittest

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import triton  # noqa: F401
except ImportError:
    triton = None

if triton is not None and torch.cuda.is_available():
    from sash.kernels.kernels import (
        _DEVICE,
        fp8_quant_tensor,
        fp8w_bf16a_gemm,
        fused_add_rms_norm_fp8,
        fused_layer_norm_fp8_tensor,
        fused_qk_norm_rope,
        fused_rms_norm_fp8,
        fused_rms_norm_gated_fp8,
        fused_sigmoid_mul_fp8,
        fused_silu_mul_fp8,
        gdn_prefill_preprocess,
        gemma_rms_norm,
    )
    from sash.kernels.spec_sampler_exact_parallel import spec_sample_t4


@unittest.skipUnless(triton is not None and torch.cuda.is_available(), "CUDA and Triton required")
class KernelSelfTests(unittest.TestCase):
    @torch.inference_mode()
    def test_gemma_rms_norm(self):
        torch.manual_seed(42)
        for D in (256, 1024):
            w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
            x = torch.randn(4, 1, D, dtype=torch.bfloat16, device=_DEVICE)
            xf  = x.float()
            rms = xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
            ref = (xf * rms).to(torch.bfloat16) * (1.0 + w)
            out  = gemma_rms_norm(x, w)
            diff = (ref - out).abs().max().item()
            assert diff == 0.0, f"D={D}: max diff {diff:.2e}"
        D = 256
        w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        base = torch.randn(8, 512, dtype=torch.bfloat16, device=_DEVICE)
        x_nc = base[:, :256]
        assert not x_nc.is_contiguous()
        xf   = x_nc.float()
        rms  = xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        ref  = (xf * rms).to(torch.bfloat16) * (1.0 + w)
        out  = gemma_rms_norm(x_nc, w)
        diff = (ref - out).abs().max().item()
        assert diff == 0.0, f"non-contiguous: max diff {diff:.2e}"

    @torch.inference_mode()
    def test_fused_rms_norm_fp8(self):
        torch.manual_seed(42)
        _FP8MAX = 448.0
        for D in (1024, 4096):
            x = torch.randn(1, D, dtype=torch.bfloat16, device=_DEVICE)
            w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
            xf = x.float()
            rms_inv = (xf.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
            normed = (xf * rms_inv).to(torch.bfloat16) * (1.0 + w)
            amax = normed.abs().max().clamp(min=1e-12)
            ref_fp8   = (normed.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            ref_scale = (amax / _FP8MAX).to(torch.float32)
            fp8_out, scale_a = fused_rms_norm_fp8(x, w)
            assert scale_a.shape == (1, 1), f"D={D}: scale shape {scale_a.shape}"
            scale_diff = (scale_a[0, 0] - ref_scale).abs().item()
            fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
            n_wrong    = (fp8_diff > 32.0).sum().item()
            assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
            assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"

    @torch.inference_mode()
    def test_fused_add_rms_norm_fp8(self):
        torch.manual_seed(19)
        _FP8MAX = 448.0
        for D in (1024, 3584):
            rows = 2
            x   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            r   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            w   = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
            # Reference: x += r, then GemmaRMSNorm, then FP8 quant
            x_ref = (x + r)
            xf = x_ref.float()
            rms_inv = (xf.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
            normed = (xf * rms_inv).to(torch.bfloat16) * (1.0 + w)
            amax = normed.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            ref_fp8   = (normed.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            ref_scale = (amax / _FP8MAX).to(torch.float32)
            # x is modified in-place by the kernel
            x_copy = x.clone()
            fp8_out, scale_a = fused_add_rms_norm_fp8(x_copy, r, w)
            # x_copy should now equal x + r
            add_diff   = (x_copy - x_ref).abs().max().item()
            scale_diff = (scale_a - ref_scale).abs().max().item()
            fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
            n_wrong    = (fp8_diff > 32.0).sum().item()
            assert add_diff == 0.0, f"D={D}: in-place add diff {add_diff:.2e}"
            assert n_wrong == 0,    f"D={D}: {n_wrong} elements off by >1 ULP"
            assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"

    @torch.inference_mode()
    def test_fused_silu_mul_fp8(self):
        torch.manual_seed(11)
        _FP8MAX = 448.0
        for D in (3584, 2048):
            rows = 2
            gate = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            up   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            act  = torch.nn.functional.silu(gate.float()) * up.float()
            amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            ref_fp8   = (act * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            ref_scale = (amax / _FP8MAX).to(torch.float32)
            fp8_out, scale_a = fused_silu_mul_fp8(gate, up)
            assert scale_a.shape == (rows, 1)
            scale_diff = (scale_a - ref_scale).abs().max().item()
            fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
            n_wrong    = (fp8_diff > 32.0).sum().item()
            assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
            assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"

    @torch.inference_mode()
    def test_fused_sigmoid_mul_fp8(self):
        torch.manual_seed(13)
        _FP8MAX = 448.0
        for D in (2048, 4096):
            rows = 2
            out  = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            gate = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
            act  = out.float() * torch.sigmoid(gate.float())
            amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            ref_fp8   = (act * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            ref_scale = (amax / _FP8MAX).to(torch.float32)
            fp8_out, scale_a = fused_sigmoid_mul_fp8(out, gate)
            assert scale_a.shape == (rows, 1)
            scale_diff = (scale_a - ref_scale).abs().max().item()
            fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
            n_wrong    = (fp8_diff > 32.0).sum().item()
            assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
            assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"

    @torch.inference_mode()
    def test_fused_rms_norm_gated_fp8(self):
        torch.manual_seed(17)
        _FP8MAX = 448.0
        H, D = 16, 128
        for tokens in (1, 2):
            out = torch.randn(tokens, H, D, dtype=torch.bfloat16, device=_DEVICE).contiguous()
            z   = torch.randn(tokens, H, D, dtype=torch.bfloat16, device=_DEVICE).contiguous()
            w   = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
            inner = H * D
            ref_vals = torch.zeros(tokens, inner, dtype=torch.float32, device=_DEVICE)
            for t in range(tokens):
                for h in range(H):
                    x_h = out[t, h].float()
                    z_h = z[t, h].float()
                    rms_inv = (x_h.pow(2).mean() + 1e-6).rsqrt()
                    normed  = (x_h * rms_inv).to(torch.bfloat16) * w
                    sg_z    = torch.nn.functional.silu(z_h.to(torch.bfloat16).float())
                    ref_vals[t, h*D:(h+1)*D] = normed.float() * sg_z
            amax      = ref_vals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            ref_fp8   = (ref_vals * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            ref_scale = (amax / _FP8MAX).to(torch.float32)
            fp8_out, scale_a = fused_rms_norm_gated_fp8(out, z, w)
            assert fp8_out.shape == (tokens, inner)
            assert scale_a.shape == (tokens, 1)
            scale_diff = (scale_a - ref_scale).abs().max().item()
            fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
            n_wrong    = (fp8_diff > 32.0).sum().item()
            assert n_wrong == 0, f"tokens={tokens}: {n_wrong} elements off by >1 ULP"
            assert scale_diff < 1e-4, f"tokens={tokens}: scale diff {scale_diff:.2e}"

    @torch.inference_mode()
    def test_fused_qk_norm_rope(self):
        torch.manual_seed(42)
        Q_HEADS = 8; KV_HEADS = 2; HEAD_DIM = 256; ROT_HALF = 32; ROT_DIMS = 64
        for B, T in [(1, 1), (1, 2)]:
            qkv = torch.randn(B, T, Q_HEADS*2*HEAD_DIM + 2*KV_HEADS*HEAD_DIM,
                              dtype=torch.bfloat16, device=_DEVICE)
            qn  = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=_DEVICE) * 0.1
            kn  = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=_DEVICE) * 0.1
            # Build symmetric cos/sin: kernel reads [0:ROT_HALF], apply_rope uses both halves
            half = torch.randn(T, ROT_HALF, dtype=torch.bfloat16, device=_DEVICE)
            cos_full = torch.cat([half, half], dim=-1)  # [T, ROT_DIMS]
            sin_full = torch.cat([half * 0.5, half * 0.5], dim=-1)
            cos_half = cos_full[:, :ROT_HALF]            # [T, ROT_HALF] — what kernel reads

            # Reference: gemma_rms_norm + apply_rope
            q_raw = qkv[..., :Q_HEADS*2*HEAD_DIM].view(B*T, Q_HEADS, 2*HEAD_DIM)[..., :HEAD_DIM].reshape(-1, HEAD_DIM)
            k_raw = qkv[..., Q_HEADS*2*HEAD_DIM:(Q_HEADS*2+KV_HEADS)*HEAD_DIM].reshape(-1, HEAD_DIM)
            q_n = gemma_rms_norm(q_raw, qn).view(B*T, Q_HEADS, HEAD_DIM)
            k_n = gemma_rms_norm(k_raw, kn).view(B*T, KV_HEADS, HEAD_DIM)
            def _rot(x):  # x: [B*T, H, HEAD_DIM]
                lo_f = x[..., :ROT_HALF].float()
                hi_f = x[..., ROT_HALF:ROT_DIMS].float()
                c = cos_full.unsqueeze(1).float()   # [T, 1, ROT_DIMS]
                s = sin_full.unsqueeze(1).float()
                r_lo = (lo_f * c[..., :ROT_HALF] - hi_f * s[..., :ROT_HALF]).to(torch.bfloat16)
                r_hi = (hi_f * c[..., ROT_HALF:] + lo_f * s[..., ROT_HALF:]).to(torch.bfloat16)
                return torch.cat([r_lo, r_hi, x[..., ROT_DIMS:]], dim=-1)
            q_ref = _rot(q_n)
            k_ref = _rot(k_n)

            # Fused (kernel reads cos/sin[:, :ROT_HALF])
            q_out, k_out = fused_qk_norm_rope(qkv, qn, kn, cos_half, sin_full[:, :ROT_HALF])
            err_q = (q_out - q_ref).abs().max().item()
            err_k = (k_out - k_ref).abs().max().item()
            assert err_q < 0.01 and err_k < 0.01, f"B={B},T={T}: q_err={err_q:.4f}, k_err={err_k:.4f}"

    @torch.inference_mode()
    def test_fused_layer_norm_fp8_tensor(self):
        torch.manual_seed(3)
        for D in [768, 1152]:
            N = 3520
            x = torch.randn(N, D, dtype=torch.bfloat16, device=_DEVICE)
            w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
            b = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
            import torch.nn.functional as F
            ref_bf16 = F.layer_norm(x, [D], w, b)
            amax_ref  = ref_bf16.float().abs().max().clamp(1e-12)
            ref_fp8   = (ref_bf16.float() * (448.0 / amax_ref)).clamp(-448, 448).to(torch.float8_e4m3fn)
            scale_ref = (amax_ref / 448.0).to(torch.float32)
            fp8_out, scale = fused_layer_norm_fp8_tensor(x, w, b)
            # FP8 error: allow 1 step at max (step size at fp8 max ~32); BF16 rounding
            # in the kernel causes at most 1 FP8 boundary crossing
            err_fp8 = (fp8_out.float() - ref_fp8.float()).abs().max().item()
            err_s   = (scale - scale_ref).abs().item()
            assert err_fp8 <= 33.0, f"D={D} fp8 err={err_fp8}"  # 1 FP8 step at max
            assert err_s < 1e-4,    f"D={D} scale err={err_s}"

    @torch.inference_mode()
    def test_fp8_quant_tensor(self):
        torch.manual_seed(42)
        x = torch.randn(3520, 768, dtype=torch.bfloat16, device=_DEVICE)
        fp8_out, scale = fp8_quant_tensor(x)
        # reference: per-tensor eager
        amax_ref = x.float().abs().max().clamp(1e-12)
        x_ref = (x.float() * (448.0 / amax_ref)).clamp(-448, 448).to(torch.float8_e4m3fn)
        scale_ref = (amax_ref / 448.0).to(torch.float32)
        err = (fp8_out.float() - x_ref.float()).abs().max().item()
        err_s = (scale - scale_ref).abs().item()
        assert err <= 1.0, f"fp8 err={err}"   # quantisation rounding ≤ 1 ULP
        assert err_s < 1e-5, f"scale err={err_s}"

    @torch.inference_mode()
    def test_fp8w_bf16a_gemm(self):
        """Numerical correctness: fp8w_bf16a_gemm vs reference BF16 GEMM."""
        torch.manual_seed(0)
        _FP8MAX = 448.0

        for M, N, K, desc in [
            (2, 4096,  4096,  "o_proj / GDN-out [4096×4096]  T=2"),
            (2, 4096,  12288, "FFN-down         [4096×12288] T=2"),
            (2, 24576, 4096,  "FFN-gateup       [24576×4096] T=2"),
            (2, 10240, 4096,  "attn-qkv         [10240×4096] T=2"),
            (1, 4096,  4096,  "single-token     [4096×4096]  T=1"),
        ]:
            x_bf  = torch.randn(M, K, dtype=torch.bfloat16, device=_DEVICE) * 0.1

            # build FP8 weight with per-row (= per-output-column) scale
            w_raw = torch.randn(N, K, dtype=torch.float32, device=_DEVICE) * 0.1
            amax  = w_raw.abs().max().clamp(min=1e-12)
            w_fp8 = (w_raw * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
            w_s   = (amax / _FP8MAX).to(torch.float32).view(1, 1).expand(1, N).contiguous()
            # effective weight in BF16: w_fp8.float() * w_s[0,n] per row n
            w_eff = w_fp8.float() * w_s.squeeze(0)[:, None]  # [N, K]

            # reference: plain BF16 GEMM + scale already baked into w_eff
            ref = (x_bf.float() @ w_eff.T).to(torch.bfloat16)

            out = fp8w_bf16a_gemm(x_bf, w_fp8, w_s)

            # FP8 quantisation error is ~1/448; BF16 has 7 mantissa bits → tol ~1%
            atol = ref.abs().max().item() * 0.02
            diff = (out - ref).abs().max().item()
            assert diff <= atol, f"{desc}: max_diff={diff:.3e} > tol={atol:.3e}"

    @torch.inference_mode()
    def test_gdn_prefill_preprocess(self):
        """Compare kernel outputs against eager PyTorch reference for each sub-op."""
        import torch.nn.functional as F
        torch.manual_seed(7)
        T, H_KEY, H_VAL, D, RATIO = 880, 16, 32, 128, 2
        q_raw = torch.randn(1, T, H_KEY, D,  dtype=torch.bfloat16, device=_DEVICE)
        k_raw = torch.randn(1, T, H_KEY, D,  dtype=torch.bfloat16, device=_DEVICE)
        b     = torch.randn(1, T, H_VAL,     dtype=torch.bfloat16, device=_DEVICE)
        a     = torch.randn(1, T, H_VAL,     dtype=torch.bfloat16, device=_DEVICE)
        A_log = torch.randn(H_VAL,           dtype=torch.float32,  device=_DEVICE)
        dt    = torch.randn(H_VAL,           dtype=torch.float32,  device=_DEVICE)

        # ── eager reference ────────────────────────────────────────────────────────
        q_f  = q_raw.float()
        k_f  = k_raw.float()
        q_n  = (q_f / (q_f.norm(dim=-1, keepdim=True) + 1e-6)).bfloat16()
        k_n  = (k_f / (k_f.norm(dim=-1, keepdim=True) + 1e-6)).bfloat16()
        q_ref   = q_n.repeat_interleave(RATIO, dim=2)
        k_ref   = k_n.repeat_interleave(RATIO, dim=2)
        beta_ref = torch.sigmoid(b)
        g_ref    = (-A_log.exp() * F.softplus(a.float() + dt)).bfloat16()

        # ── fused kernel ───────────────────────────────────────────────────────────
        q_out, k_out, g_out, beta_out = gdn_prefill_preprocess(
            q_raw, k_raw, b, a, A_log, dt, ratio=RATIO)

        def check(name, got, ref, atol=2e-2):
            diff = (got.float() - ref.float()).abs()
            assert diff.max().item() < atol, \
                f"{name}: max_diff={diff.max().item():.3e} (atol={atol})"

        check("q_out",   q_out,   q_ref)
        check("k_out",   k_out,   k_ref)
        check("beta_out", beta_out, beta_ref)
        check("g_out",   g_out,   g_ref)

    @unittest.skipUnless(os.environ.get("MODEL_PATH"), "needs MODEL_PATH (loads real weights)")
    @torch.inference_mode()
    def test_gdn_prefill_oracle(self):
        """Compare full dn_prefill output: original eager path vs fused-preprocess path."""
        import torch.nn.functional as F
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from sash.engine import (load_weights, MODEL_PATH,
                           N_LAYERS, ATTN_LAYERS, HIDDEN, DTYPE, DN_KEY_HEADS,
                           DN_VAL_HEADS, DN_DIM, DN_CONV, fp8_linear)
        from causal_conv1d import causal_conv1d_fn

        w  = load_weights(MODEL_PATH)
        gdn_idx = [i for i in range(N_LAYERS) if i not in ATTN_LAYERS][0]
        lw = w.layers[gdn_idx]

        torch.manual_seed(3)
        T    = 880
        h_fp8 = torch.randn(1, T, HIDDEN, dtype=DTYPE, device=_DEVICE).to(torch.float8_e4m3fn)
        sa    = torch.ones(T, 1, dtype=torch.float32, device=_DEVICE)

        # Both paths share the same in_proj + conv output; only the preprocess differs.
        out_proj = fp8_linear(h_fp8, sa, lw.in_fp8, lw.in_s)
        iqkv, iz, ib = lw.in_split
        qkv, z, b, a = out_proj.split([iqkv, iz, ib, ib], dim=-1)
        qkv_inner = (DN_KEY_HEADS * 2 + DN_VAL_HEADS) * DN_DIM
        conv_st   = torch.zeros(1, DN_CONV - 1, qkv_inner, dtype=DTYPE, device=_DEVICE).permute(0, 2, 1)
        qkv_conv  = causal_conv1d_fn(qkv.transpose(1, 2), lw.conv_w, bias=None, activation="silu",
                                      initial_states=conv_st).transpose(1, 2)
        qk_inner  = DN_KEY_HEADS * DN_DIM
        v_inner   = DN_VAL_HEADS * DN_DIM
        q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
        v = v_raw.view(1, T, DN_VAL_HEADS, DN_DIM)
        ratio = DN_VAL_HEADS // DN_KEY_HEADS

        # ── original path ─────────────────────────────────────────────────────────
        rec_ref = torch.zeros(1, DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=_DEVICE)
        q1 = q_raw.view(1, T, DN_KEY_HEADS, DN_DIM).repeat_interleave(ratio, dim=2)
        k1 = k_raw.view(1, T, DN_KEY_HEADS, DN_DIM).repeat_interleave(ratio, dim=2)
        beta1 = torch.sigmoid(b)
        g1    = (-lw.A_log.float().exp() * F.softplus(a.float() + lw.dt.float())).to(DTYPE)
        out_ref, state_ref = chunk_gated_delta_rule(
            q1, k1, v.clone(), g=g1, beta=beta1,
            use_qk_l2norm_in_kernel=True, output_final_state=True, initial_state=rec_ref)

        # ── fused path ────────────────────────────────────────────────────────────
        rec_fus = torch.zeros(1, DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=_DEVICE)
        q2, k2, g2, beta2 = gdn_prefill_preprocess(
            q_raw.reshape(1, T, DN_KEY_HEADS, DN_DIM),
            k_raw.reshape(1, T, DN_KEY_HEADS, DN_DIM),
            b, a, lw.A_log, lw.dt, ratio=ratio)
        out_fus, state_fus = chunk_gated_delta_rule(
            q2, k2, v.clone(), g=g2, beta=beta2,
            use_qk_l2norm_in_kernel=False, output_final_state=True, initial_state=rec_fus)

        # Compare recurrence output (BF16) — before fp8 quant, so no rounding noise
        out_diff   = (out_fus.float() - out_ref.float()).abs()
        state_diff = (state_fus - state_ref).abs()
        assert out_diff.max().item()   < 1e-2, f"recurrence diff: {out_diff.max().item():.3e}"
        assert state_diff.max().item() < 1e-2, f"state diff: {state_diff.max().item():.3e}"

    def test_spec_sample_t4(self):
        torch.manual_seed(0)
        VOCAB = 150528
        p_f = torch.randn(4, VOCAB, device=_DEVICE)
        q_f = torch.randn(3, VOCAB, device=_DEVICE)
        # Reference: greedy (seed 0 makes gumbel deterministic enough for a sanity check)
        draft_ids = torch.randint(0, VOCAB, (3,), device=_DEVICE)

        # Reference accept decisions
        p_lse = torch.logsumexp(p_f[:3], dim=-1)  # [3]
        q_lse = torch.logsumexp(q_f,     dim=-1)  # [3]
        idx   = torch.arange(3, device=_DEVICE)
        log_ratios = (p_f[idx, draft_ids] - p_lse) - (q_f[idx, draft_ids] - q_lse)

        # Accept test with fixed randoms
        log_rand = torch.full((3,), -0.1, device=_DEVICE)  # log(~0.905) → accept when ratio > -0.1
        ref_accept = (log_rand < log_ratios).to(torch.int32)

        accept, sampled_ids = spec_sample_t4(p_f, q_f, draft_ids, log_rand, seed=42)
        assert (accept == ref_accept).all(), f"accept mismatch: {accept} vs {ref_accept}"

        # Sampled ids should be valid token indices
        assert sampled_ids.shape == (4,)
        assert (sampled_ids >= 0).all() and (sampled_ids < VOCAB).all()

        # Statistical test: sampled bonus (slot 3) should be ~argmax(p[3]) under low-temp
        # Use very peaked logits and verify high-prob token is returned most of the time
        p_peaked = torch.full((4, VOCAB), -1e6, device=_DEVICE)
        argmax_tok = 12345
        p_peaked[:, argmax_tok] = 0.0
        q_peaked = torch.full((3, VOCAB), -1e6, device=_DEVICE)
        q_peaked[:, draft_ids] = torch.zeros(3, device=_DEVICE)  # draft is very likely under q
        log_rand_accept = torch.full((3,), 0.0, device=_DEVICE)  # always accept
        _, sids = spec_sample_t4(p_peaked, q_peaked, draft_ids, log_rand_accept, seed=1)
        assert sids[3].item() == argmax_tok, f"bonus token wrong: {sids[3].item()} != {argmax_tok}"


if __name__ == "__main__":
    unittest.main()
