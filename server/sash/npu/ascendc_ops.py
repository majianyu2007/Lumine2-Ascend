"""Python interface for Lumine2-Ascend TaskQueue-safe Ascend C fused kernels (dav-c100).

Loads the unified PyTorch C++ extension `csrc/_lumine_ascendc*.so` (built via
`csrc/build_ascendc.sh` with `at_npu::native::OpCommand::RunOpApi`), guaranteeing
strict FIFO stream ordering inside torch_npu's async TaskQueue with zero host syncs.

Fused kernels provided:
  - `gdn_step_t4`           : 4-token Gated DeltaNet FP32 recurrence + 3 rollback snapshots
  - `causal_conv1d_step_t4` : 4-token depthwise causal conv1d + SiLU + conv_buf update
  - `plain_rms_norm_gated`  : Per-head plain RMSNorm (D=128) * SiLU(z) (decode fast path)
  - `swiglu`                : Fused SiLU(g) * u (decode fast path)
  - `w8a8_linear`           : Dynamic per-token INT8 x per-channel INT8 Cube GEMM
                              (Mmad<int32_t, int8_t, int8_t>, 512 TOPS unit on dav-c100)

Falls back transparently to PyTorch reference implementations in `ops.py` when the
extension is not built or disabled via `ASCEND_USE_ASCENDC=0` / `ASCEND_W8A8=0`.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import logging
import os
from pathlib import Path
from types import ModuleType
from typing import Optional

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_USE_ASCENDC_ENV = os.environ.get(
    "ASCEND_USE_ASCENDC", os.environ.get("LUMINE_USE_ASCENDC", "1")
).strip().lower() not in ("0", "false", "off", "no")

_USE_W8A8_ENV = os.environ.get("ASCEND_W8A8", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "no",
)

_ALIGN_BYTES = 32

_ext: Optional[ModuleType] = None
_ext_attempted: bool = False
_ext_error: Optional[str] = None

# Reusable per-device workspace for W8A8 prefill activation quantization (zero per-call alloc)
_W8A8_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
# Reusable per-device workspace for FP16 Cube prefill activation packing
_FP16_WS_CACHE: dict[int, torch.Tensor] = {}
# Reusable per-device workspace for ViT FlashAttention-2 (Q_zz, K_blk, V_blk)
_VIT_FA_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
# Reusable per-device workspace for GQA Split-KV FlashDecoding (part_o, part_m, part_l)
_GQA_DEC_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
# Reusable per-device workspace for GDN Prefill chunked Ascend C kernels
_GDN_PRE_WS_CACHE: dict[tuple[int, int, int, int], tuple[torch.Tensor, ...]] = {}


def _find_ext_path() -> Optional[Path]:
    override = os.environ.get("LUMINE_ASCENDC_LIB")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    candidates = sorted(_CSRC_DIR.glob("_lumine_ascendc*.so"))
    return candidates[0] if candidates else None


def _get_ext() -> Optional[ModuleType]:
    global _ext, _ext_attempted, _ext_error
    if _ext_attempted:
        return _ext
    _ext_attempted = True

    if not _USE_ASCENDC_ENV:
        _ext_error = "Disabled via ASCEND_USE_ASCENDC=0"
        return None

    ext_path = _find_ext_path()
    if ext_path is None:
        _ext_error = f"Extension not found under {_CSRC_DIR} (run csrc/build_ascendc.sh)"
        return None

    try:
        spec = importlib.util.spec_from_file_location("_lumine_ascendc", str(ext_path))
        if spec is None or spec.loader is None:
            raise OSError(f"Failed to create module spec for {ext_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ext = mod
        log.info("Loaded TaskQueue-safe Ascend C extension: %s", ext_path)
    except Exception as exc:
        _ext_error = str(exc)
        log.warning("Failed to load Ascend C extension %s (%s); using PyTorch fallback.", ext_path, exc)
        _ext = None
    return _ext


def is_available() -> bool:
    """Return True if the unified TaskQueue-safe Ascend C extension is loaded."""
    return _get_ext() is not None


def w8a8_available() -> bool:
    """Return True if W8A8 INT8 Cube GEMM is enabled and loaded."""
    return _USE_W8A8_ENV and (_get_ext() is not None)


def load_error() -> Optional[str]:
    """Return the reason the Ascend C extension is unavailable, or None if loaded."""
    _get_ext()
    return _ext_error


def get_ai_core_count() -> int:
    ext = _get_ext()
    return int(ext.get_ai_core_count()) if ext is not None else 0


def _is_aligned(t: torch.Tensor, stride_elems: int = 0) -> bool:
    elem_bytes = t.element_size()
    if (t.data_ptr() % _ALIGN_BYTES) != 0:
        return False
    if stride_elems and ((stride_elems * elem_bytes) % _ALIGN_BYTES) != 0:
        return False
    return True


def _prepare_t4_2d(t: torch.Tensor, width: int) -> tuple[torch.Tensor, int]:
    """Prepare [1, 4, W] or [4, W] FP16 tensor without copying if T-strided & 32B-aligned."""
    t2 = t.squeeze(0) if t.ndim == 3 else t
    if (
        t2.ndim == 2
        and t2.shape == (4, width)
        and t2.stride(1) == 1
        and _is_aligned(t2, t2.stride(0))
    ):
        return t2, int(t2.stride(0))
    tc = t2.contiguous()
    return tc, int(tc.stride(0))


def _prepare_t4_3d(t: torch.Tensor, heads: int, dim: int) -> tuple[torch.Tensor, int]:
    """Prepare [1, 4, H, D] or [4, H, D] FP16 tensor without copying if inner [H, D] is contiguous & 32B-aligned."""
    t3 = t.squeeze(0) if t.ndim == 4 else t
    if (
        t3.ndim == 3
        and t3.shape == (4, heads, dim)
        and t3.stride(2) == 1
        and t3.stride(1) == dim
        and _is_aligned(t3, t3.stride(0))
    ):
        return t3, int(t3.stride(0))
    tc = t3.contiguous()
    return tc, int(tc.stride(0))


# ── W8A8 INT8 Cube Linear (dav-c100 Mmad<int32_t, int8_t, int8_t>) ───────────

@dataclass(frozen=True)
class W8A8Weight:
    """Offline per-output-channel INT8 weight packed in dav-c100 Cube fractal layout."""
    w_packed: torch.Tensor  # int8 contiguous [pad_n // 128, k // 32, 8, 16, 32]
    w_scale: torch.Tensor   # float32 contiguous [pad_n]
    orig_n: int
    pad_n: int
    k: int


def can_quantize_w8a8(w_out_in: torch.Tensor) -> bool:
    """Return True if [out_features, in_features] weight meets W8A8 Cube alignment (K % 256 == 0)."""
    return (
        w8a8_available()
        and w_out_in.ndim == 2
        and (w_out_in.shape[1] % 256 == 0)
        and w_out_in.shape[0] > 0
    )


def pack_w8a8_weight(w_out_in: torch.Tensor, device: str | torch.device) -> W8A8Weight:
    """Quantize [N, K] weight per-output-channel to INT8 and pack into [N_pad/128, K/32, 8, 16, 32]."""
    orig_n, k = int(w_out_in.shape[0]), int(w_out_in.shape[1])
    assert k % 256 == 0, f"W8A8 requires K % 256 == 0, got K={k}"
    pad_n = ((orig_n + 127) // 128) * 128

    # Quantize on CPU in FP32 to avoid peak NPU HBM spikes during checkpoint loading
    w_f32 = w_out_in.detach().to(device="cpu", dtype=torch.float32)
    if pad_n > orig_n:
        w_f32 = F.pad(w_f32, (0, 0, 0, pad_n - orig_n))
    w_scale = (w_f32.abs().amax(dim=1).clamp(min=1e-7) / 127.0).contiguous()
    w_i8 = torch.round(w_f32 / w_scale[:, None]).clamp(-127, 127).to(torch.int8)
    w_packed = (
        w_i8.view(pad_n // 128, 8, 16, k // 32, 32)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )
    return W8A8Weight(
        w_packed=w_packed.to(device, non_blocking=False),
        w_scale=w_scale.to(device, non_blocking=False),
        orig_n=orig_n,
        pad_n=pad_n,
        k=k,
    )


def _get_w8a8_workspace(device: torch.device, m_pad16: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    need_a = max(m_pad16 * k, 16 * 4096)
    need_xs = max(m_pad16 * 16, 16 * 16)
    hit = _W8A8_WS_CACHE.get(dev_idx)
    if hit is None or hit[0].numel() < need_a or hit[1].numel() < need_xs:
        ws_a = torch.empty((need_a,), dtype=torch.int8, device=device)
        ws_xs = torch.empty((need_xs,), dtype=torch.float32, device=device)
        hit = (ws_a, ws_xs)
        _W8A8_WS_CACHE[dev_idx] = hit
    return hit


def w8a8_linear(
    x: torch.Tensor,
    w: W8A8Weight,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute W8A8 dynamic per-token INT8 x per-channel INT8 Cube GEMM on dav-c100."""
    ext = _get_ext()
    assert ext is not None, "Ascend C extension required for W8A8Weight"
    orig_shape = x.shape
    k = w.k
    m = x.numel() // k
    if m == 0:
        out = torch.empty((*orig_shape[:-1], w.orig_n), dtype=torch.float16, device=x.device)
        return out

    x2d = x.reshape(m, k)
    if not (x2d.is_contiguous() and _is_aligned(x2d)):
        x2d = x2d.contiguous()

    out2d = torch.empty((m, w.pad_n), dtype=torch.float16, device=x.device)
    m_pad16 = ((m + 15) // 16) * 16
    ws_a, ws_xs = _get_w8a8_workspace(x.device, m_pad16, k)

    ext.w8a8_linear(
        x2d, w.w_packed, w.w_scale, out2d, ws_a, ws_xs, m, k, w.pad_n
    )
    if w.pad_n > w.orig_n:
        out2d = out2d[:, : w.orig_n]
    out = out2d.view(*orig_shape[:-1], w.orig_n)
    if bias is not None:
        out = out + bias
    return out


# ── Native Ascend C FP16 Cube Linear (dav-c100 Mmad<float, half, half>) ──────

@dataclass(frozen=True)
class Fp16CubeWeight:
    """Offline FP16 weight packed in dav-c100 Cube fractal layout [pad_n/128, k/16, 8, 16, 16]."""
    w_packed: torch.Tensor
    orig_n: int
    pad_n: int
    k: int


def can_pack_fp16_cube(w_out_in: torch.Tensor) -> bool:
    """Return True if [out_features, in_features] weight meets FP16 Cube alignment (K % 128 == 0)."""
    return (
        is_available()
        and w_out_in.ndim == 2
        and (w_out_in.shape[1] % 128 == 0)
        and w_out_in.shape[0] > 0
    )


def pack_fp16_cube_weight(w_out_in: torch.Tensor, device: str | torch.device) -> Fp16CubeWeight:
    """Pack [N, K] FP16 weight into [N_pad/128, K/16, 8, 16, 16] for native Ascend C FP16 Cube GEMM."""
    orig_n, k = int(w_out_in.shape[0]), int(w_out_in.shape[1])
    assert k % 128 == 0, f"FP16 Cube GEMM requires K % 128 == 0, got K={k}"
    pad_n = ((orig_n + 127) // 128) * 128

    w_h = w_out_in.detach().to(device="cpu", dtype=torch.float16)
    if pad_n > orig_n:
        w_h = F.pad(w_h, (0, 0, 0, pad_n - orig_n))
    w_packed = (
        w_h.view(pad_n // 128, 8, 16, k // 16, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )
    return Fp16CubeWeight(
        w_packed=w_packed.to(device, non_blocking=False),
        orig_n=orig_n,
        pad_n=pad_n,
        k=k,
    )


def fp16_cube_linear(
    x: torch.Tensor,
    w: Fp16CubeWeight,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute native Ascend C FP16 Cube GEMM on dav-c100."""
    ext = _get_ext()
    assert ext is not None, "Ascend C extension required for Fp16CubeWeight"
    orig_shape = x.shape
    k = w.k
    m = x.numel() // k
    if m == 0:
        return torch.empty((*orig_shape[:-1], w.orig_n), dtype=torch.float16, device=x.device)

    x2d = x.reshape(m, k)
    if not (x2d.is_contiguous() and _is_aligned(x2d)):
        x2d = x2d.contiguous()

    out2d = torch.empty((m, w.pad_n), dtype=torch.float16, device=x.device)
    m_pad16 = ((m + 15) // 16) * 16
    dev_idx = x.device.index if x.device.index is not None else 0
    need_a = max(m_pad16 * k, 16 * 4096)
    ws_a = _FP16_WS_CACHE.get(dev_idx)
    if ws_a is None or ws_a.numel() < need_a:
        ws_a = torch.empty((need_a,), dtype=torch.float16, device=x.device)
        _FP16_WS_CACHE[dev_idx] = ws_a

    ext.fp16_linear(x2d, w.w_packed, out2d, ws_a, m, k, w.pad_n)
    if w.pad_n > w.orig_n:
        out2d = out2d[:, : w.orig_n]
    out = out2d.view(*orig_shape[:-1], w.orig_n)
    if bias is not None:
        out = out + bias
    return out


# ── GDN / Conv1d / RMSNormGated / SwiGLU Fused Kernels ───────────────────────

def gdn_step_t4(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    rec0: torch.Tensor,
    rec1: torch.Tensor,
    rec2: torch.Tensor,
    scale: float = 128 ** -0.5,
) -> torch.Tensor:
    """Fused Ascend C 4-token GDN decode recurrence in FP32 with 3 rollback snapshots."""
    ext = _get_ext()
    if (
        ext is not None
        and v.device.type == "npu"
        and v.ndim == 4
        and v.shape[0] == 1
        and v.shape[1] == 4
        and v.shape[3] == 128
        and q.shape[3] == 128
        and k.shape[3] == 128
        and v.dtype == torch.float16
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and a.dtype == torch.float16
        and b.dtype == torch.float16
        and A_log.dtype == torch.float16
        and dt_bias.dtype == torch.float16
        and state.dtype == torch.float32
        and rec0.dtype == torch.float32
        and rec1.dtype == torch.float32
        and rec2.dtype == torch.float32
        and state.is_contiguous()
        and rec0.is_contiguous()
        and rec1.is_contiguous()
        and rec2.is_contiguous()
    ):
        hv = int(v.shape[2])
        h = int(q.shape[2])
        if hv in (8, 16, 32, 64) and h > 0 and (hv % h == 0):
            ratio = hv // h
            A_log_c = A_log if (A_log.is_contiguous() and _is_aligned(A_log)) else A_log.contiguous()
            dt_bias_c = dt_bias if (dt_bias.is_contiguous() and _is_aligned(dt_bias)) else dt_bias.contiguous()
            a_t, a_stride = _prepare_t4_2d(a, hv)
            b_t, b_stride = _prepare_t4_2d(b, hv)
            q_t, q_stride = _prepare_t4_3d(q, h, 128)
            k_t, k_stride = _prepare_t4_3d(k, h, 128)
            v_t, v_stride = _prepare_t4_3d(v, hv, 128)

            out = torch.empty((1, 4, hv, 128), dtype=torch.float16, device=v.device)
            ext.gdn_step_t4(
                A_log_c, dt_bias_c, a_t, b_t, q_t, k_t, v_t,
                state, rec0, rec1, rec2, out,
                hv, ratio, a_stride, b_stride, q_stride, k_stride, v_stride, float(scale),
            )
            return out

    from . import ops as _ops

    return _ops.gdn_step_t4(
        A_log, a, b, dt_bias, q, k, v, state, rec0, rec1, rec2, scale=scale
    )


def causal_conv1d_step_t4(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_buf: torch.Tensor,
    conv_w_taps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Fused Ascend C T=4 depthwise causal conv1d (width=4) + SiLU."""
    ext = _get_ext()
    if (
        ext is not None
        and qkv.device.type == "npu"
        and qkv.ndim == 3
        and qkv.shape[0] == 1
        and qkv.shape[1] == 4
        and (qkv.shape[2] % 16 == 0)
        and qkv.dtype == torch.float16
        and conv_state.dtype == torch.float16
        and conv_buf.dtype == torch.float16
        and conv_state.is_contiguous()
        and conv_buf.is_contiguous()
        and len(conv_w_taps) == 4
    ):
        dim = int(qkv.shape[2])
        w0, w1, w2, w3 = conv_w_taps
        if (
            w0.dtype == torch.float16
            and w1.dtype == torch.float16
            and w2.dtype == torch.float16
            and w3.dtype == torch.float16
        ):
            w0_c = w0 if (w0.is_contiguous() and _is_aligned(w0)) else w0.contiguous()
            w1_c = w1 if (w1.is_contiguous() and _is_aligned(w1)) else w1.contiguous()
            w2_c = w2 if (w2.is_contiguous() and _is_aligned(w2)) else w2.contiguous()
            w3_c = w3 if (w3.is_contiguous() and _is_aligned(w3)) else w3.contiguous()
            qkv_t, qkv_stride = _prepare_t4_2d(qkv, dim)

            out = torch.empty((1, 4, dim), dtype=torch.float16, device=qkv.device)
            ext.causal_conv1d_step_t4(
                qkv_t, conv_state, conv_buf, w0_c, w1_c, w2_c, w3_c, out, dim, qkv_stride
            )
            return out

    from . import ops as _ops

    return _ops.causal_conv1d_step_t4(qkv, conv_state, conv_buf, conv_w_taps)


def plain_rms_norm_gated(
    o: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Ascend C per-head plain RMSNorm (weight w, D=128) * SiLU(z) for decode."""
    ext = _get_ext()
    if (
        ext is not None
        and o.device.type == "npu"
        and o.shape == z.shape
        and o.shape[-1] == 128
        and o.dtype == torch.float16
        and z.dtype == torch.float16
        and w.dtype == torch.float16
        and w.numel() == 128
    ):
        M = o.numel() // 128
        # Fused single-row-per-iteration kernel excels for decode (M <= 512, 2.4x faster);
        # for large prefill (T=893 -> M=28576), PyTorch vectorized ops are faster on d801.
        if 0 < M <= 512:
            o_c = o if (o.is_contiguous() and _is_aligned(o)) else o.contiguous()
            w_c = w if (w.is_contiguous() and _is_aligned(w)) else w.contiguous()

            if (
                z.ndim == 4
                and z.shape[0] == 1
                and z.stride(3) == 1
                and z.stride(2) == 128
                and _is_aligned(z, z.stride(1))
            ):
                hv = int(z.shape[2])
                z_tok_stride = int(z.stride(1))
                z_buf = z
            elif z.is_contiguous() and _is_aligned(z):
                hv = 1
                z_tok_stride = 128
                z_buf = z
            else:
                z_buf = z.contiguous()
                hv = 1
                z_tok_stride = 128

            out = torch.empty_like(o_c)
            ext.plain_rms_norm_gated(o_c, z_buf, w_c, out, M, hv, z_tok_stride, float(eps))
            return out

    from . import ops as _ops

    return _ops.plain_rms_norm_gated(o, z, w, eps=eps)


def swiglu(gu: torch.Tensor) -> torch.Tensor:
    """Fused Ascend C SwiGLU: silu(gu[..., :H]) * gu[..., H:] for FP16 decode & prefill."""
    ext = _get_ext()
    if (
        ext is not None
        and gu.device.type == "npu"
        and gu.dtype == torch.float16
        and gu.ndim >= 2
        and (gu.shape[-1] % 32 == 0)
    ):
        H = gu.shape[-1] // 2
        M = gu.numel() // (2 * H)
        if M > 0 and H > 0:
            gu_c = gu if (gu.is_contiguous() and _is_aligned(gu)) else gu.contiguous()
            out = torch.empty((*gu.shape[:-1], H), dtype=torch.float16, device=gu.device)
            if M <= 16:
                ext.swiglu(gu_c, out, M, H)
            else:
                ext.swiglu_wide(gu_c, out, M, H)
            return out

    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


# ── ViT FlashAttention-2 (dav-c100 FP16 Cube, D_qk=96, D_v=80) ──────────────

def _get_vit_fa_workspace(
    device: torch.device, N: int, H: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    num_m1 = (N + 15) // 16
    num_kv_blks = (N + 127) // 128
    need_q = H * num_m1 * 16 * 96
    need_k = H * num_kv_blks * 128 * 96
    need_v = H * num_kv_blks * 128 * 80
    hit = _VIT_FA_WS_CACHE.get(dev_idx)
    if (
        hit is None
        or hit[0].numel() < need_q
        or hit[1].numel() < need_k
        or hit[2].numel() < need_v
    ):
        ws_q = torch.empty((need_q,), dtype=torch.float16, device=device)
        ws_k = torch.empty((need_k,), dtype=torch.float16, device=device)
        ws_v = torch.empty((need_v,), dtype=torch.float16, device=device)
        hit = (ws_q, ws_k, ws_v)
        _VIT_FA_WS_CACHE[dev_idx] = hit
    return hit


def vit_flash_attn(
    qkv_pad: torch.Tensor,
    cos48: torch.Tensor,
    sin48: torch.Tensor,
    H: int,
    scale: float = 72 ** -0.5,
) -> torch.Tensor:
    """Fused Ascend C ViT 2D RoPE + FlashAttention-2 on dav-c100.

    qkv_pad : [N, H * 272] FP16 (Q: H*96, K: H*96, V: H*80)
    cos48   : [N, 48] FP16 ([cos(0..35), 0(12)])
    sin48   : [N, 48] FP16 ([sin(0..35), 0(12)])
    Returns : [N, H * 80] FP16 (ready directly for padded attn.proj)
    """
    ext = _get_ext()
    assert ext is not None, "Ascend C extension required for vit_flash_attn"
    N = int(qkv_pad.shape[0])
    qkv_c = qkv_pad if (qkv_pad.is_contiguous() and _is_aligned(qkv_pad)) else qkv_pad.contiguous()
    cos_c = cos48 if (cos48.is_contiguous() and _is_aligned(cos48)) else cos48.contiguous()
    sin_c = sin48 if (sin48.is_contiguous() and _is_aligned(sin48)) else sin48.contiguous()
    ws_q, ws_k, ws_v = _get_vit_fa_workspace(qkv_c.device, N, H)
    out = torch.empty((N, H * 80), dtype=torch.float16, device=qkv_c.device)
    ext.vit_flash_attn(qkv_c, cos_c, sin_c, ws_q, ws_k, ws_v, out, N, H, float(scale))
    return out


# ── GQA FlashAttention (Prefill + Split-KV FlashDecoding, D=256) ────────────

def _get_gqa_dec_workspace(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    hit = _GQA_DEC_WS_CACHE.get(dev_idx)
    if hit is None:
        # Sized for up to 30 total KV-head x split tiles (TP1: 4x7=28, TP2: 2x15=30, TP4: 1x30=30)
        part_o = torch.empty((30, 16, 256), dtype=torch.float32, device=device)
        part_m = torch.empty((30, 16), dtype=torch.float32, device=device)
        part_l = torch.empty((30, 16), dtype=torch.float32, device=device)
        hit = (part_o, part_m, part_l)
        _GQA_DEC_WS_CACHE[dev_idx] = hit
    return hit


def gqa_flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_seq: int,
    *,
    gate: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Split-KV FlashDecoding for Q [1, T, kv_h*4, 256] (T <= 4) on BNSD KV cache [1, kv_h, MAX_LEN, 256]."""
    ext = _get_ext()
    if (
        ext is None
        or q.device.type != "npu"
        or q.dtype != torch.float16
        or q.ndim != 4
        or q.shape[0] != 1
        or not (1 <= q.shape[1] <= 4)
        or q.shape[3] != 256
        or k_cache.shape[1] not in (1, 2, 4)
        or q.shape[2] != k_cache.shape[1] * 4
        or k_cache.shape[3] != 256
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    T = int(q.shape[1])
    kv_h = int(k_cache.shape[1])
    q_h = kv_h * 4
    max_len = int(k_cache.shape[2])
    q_c = q if (q.is_contiguous() and _is_aligned(q)) else q.contiguous()
    gate_c = None
    if gate is not None:
        gate_c = gate if (gate.is_contiguous() and _is_aligned(gate)) else gate.contiguous()
    ws_o, ws_m, ws_l = _get_gqa_dec_workspace(q_c.device)
    out = torch.empty((1, T, q_h, 256), dtype=torch.float16, device=q_c.device)
    ext.gqa_flash_decode(
        q_c, k_cache, v_cache, ws_o, ws_m, ws_l, out, T, int(kv_seq), max_len, 256 ** -0.5, kv_h, gate_c
    )
    return out


def gqa_flash_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_start: int,
    *,
    gate: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Causal GQA FlashAttention-2 for Q [1, T, kv_h*4, 256] on BNSD KV cache [1, kv_h, MAX_LEN, 256]."""
    ext = _get_ext()
    if (
        ext is None
        or q.device.type != "npu"
        or q.dtype != torch.float16
        or q.ndim != 4
        or q.shape[0] != 1
        or q.shape[1] < 1
        or q.shape[3] != 256
        or k_cache.shape[1] not in (1, 2, 4)
        or q.shape[2] != k_cache.shape[1] * 4
        or k_cache.shape[3] != 256
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    T = int(q.shape[1])
    kv_h = int(k_cache.shape[1])
    q_h = kv_h * 4
    max_len = int(k_cache.shape[2])
    q_c = q if (q.is_contiguous() and _is_aligned(q)) else q.contiguous()
    gate_c = None
    if gate is not None:
        gate_c = gate if (gate.is_contiguous() and _is_aligned(gate)) else gate.contiguous()
    out = torch.empty((1, T, q_h, 256), dtype=torch.float16, device=q_c.device)
    ext.gqa_flash_prefill(q_c, k_cache, v_cache, out, T, int(kv_start), max_len, 256 ** -0.5, kv_h, gate_c)
    return out


# ── GDN Prefill Fused Chunked WY Recurrence (dav-c100) ───────────────────────

def _prepare_t_2d(t: torch.Tensor, T: int, width: int) -> tuple[torch.Tensor, int]:
    t2 = t.squeeze(0) if t.ndim == 3 else t
    if (
        t2.ndim == 2
        and t2.shape == (T, width)
        and t2.stride(1) == 1
        and _is_aligned(t2, t2.stride(0))
    ):
        return t2, int(t2.stride(0))
    tc = t2.contiguous()
    return tc, int(tc.stride(0))


def _prepare_t_3d(t: torch.Tensor, T: int, heads: int, dim: int) -> tuple[torch.Tensor, int]:
    t3 = t.squeeze(0) if t.ndim == 4 else t
    if (
        t3.ndim == 3
        and t3.shape == (T, heads, dim)
        and t3.stride(2) == 1
        and t3.stride(1) == dim
        and _is_aligned(t3, t3.stride(0))
    ):
        return t3, int(t3.stride(0))
    tc = t3.contiguous()
    return tc, int(tc.stride(0))


def _get_gdn_prefill_workspace(
    device: torch.device, HV: int, nc: int, C: int
) -> tuple[torch.Tensor, ...]:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, HV, nc, C)
    hit = _GDN_PRE_WS_CACHE.get(key)
    if hit is None:
        if len(_GDN_PRE_WS_CACHE) >= 8:
            _GDN_PRE_WS_CACHE.clear()
        M = HV * nc
        qc16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        kc16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        vb16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        kbg16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        qge16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        kdec16 = torch.empty((M, C, 128), dtype=torch.float16, device=device)
        gc = torch.empty((M, C), dtype=torch.float32, device=device)
        bc = torch.empty((M, C), dtype=torch.float32, device=device)
        gend_exp = torch.empty((M, 8), dtype=torch.float32, device=device)
        t16 = torch.empty((M, C, C), dtype=torch.float16, device=device)
        qk_attn = torch.empty((M, C, C), dtype=torch.float16, device=device)
        hit = (qc16, kc16, vb16, kbg16, qge16, kdec16, gc, bc, gend_exp, t16, qk_attn)
        _GDN_PRE_WS_CACHE[key] = hit
    return hit


def gdn_prefill_chunked(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    scale: float = 128 ** -0.5,
    chunk_size: int = 128,
) -> Optional[torch.Tensor]:
    """Fused Ascend C chunked WY-representation Gated DeltaNet prefill on dav-c100."""
    ext = _get_ext()
    if (
        ext is None
        or v.device.type != "npu"
        or v.ndim != 4
        or v.shape[0] != 1
        or v.shape[3] != 128
        or q.shape[3] != 128
        or k.shape[3] != 128
        or v.dtype != torch.float16
        or q.dtype != torch.float16
        or k.dtype != torch.float16
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or A_log.dtype != torch.float16
        or dt_bias.dtype != torch.float16
        or state.dtype != torch.float32
        or not state.is_contiguous()
    ):
        return None
    T = int(v.shape[1])
    HV = int(v.shape[2])
    H = int(q.shape[2])
    if T <= 8 or HV not in (8, 16, 32, 64) or H <= 0 or (HV % H != 0):
        return None

    C = min(int(chunk_size), 128)
    while C > 16 and T <= (C // 2):
        C //= 2
    if C not in (16, 32, 64, 128):
        return None
    nc = (T + C - 1) // C

    A_log_c = A_log if (A_log.is_contiguous() and _is_aligned(A_log)) else A_log.contiguous()
    dt_bias_c = dt_bias if (dt_bias.is_contiguous() and _is_aligned(dt_bias)) else dt_bias.contiguous()
    a_t, a_stride = _prepare_t_2d(a, T, HV)
    b_t, b_stride = _prepare_t_2d(b, T, HV)
    q_t, q_stride = _prepare_t_3d(q, T, H, 128)
    k_t, k_stride = _prepare_t_3d(k, T, H, 128)
    v_t, v_stride = _prepare_t_3d(v, T, HV, 128)

    qc16, kc16, vb16, kbg16, qge16, kdec16, gc, bc, gend_exp, t16, qk_attn = (
        _get_gdn_prefill_workspace(v.device, HV, nc, C)
    )

    # Stage 1: Fused preprocess + L2 norm + GVA expand + cumsum + zero-pad + chunk scaling
    ext.gdn_prefill_preproc(
        A_log_c, dt_bias_c, a_t, b_t, q_t, k_t, v_t,
        qc16, kc16, vb16, kbg16, qge16, kdec16, gc, bc, gend_exp,
        T, H, HV, C, nc, a_stride, b_stride, q_stride, k_stride, v_stride, float(scale),
    )

    # Stage 2: Batched FP16 Cube Gram matrices + Fused decay mask & exact FP32 (I+A)^{-1}
    kk = torch.bmm(kc16, kc16.transpose(1, 2))
    qk = torch.bmm(qc16, kc16.transpose(1, 2))
    ext.gdn_build_a_inv(kk, qk, gc, bc, t16, qk_attn, HV * nc, C)

    # Stage 3: Batched FP16 Cube WY projections u = T @ v_b, w = T @ k_bg
    u = torch.bmm(t16, vb16)
    w = torch.bmm(t16, kbg16)

    # Stage 4: Fused multi-chunk WY recurrence with resident FP32 state S in UB
    out = torch.empty((1, T, HV, 128), dtype=torch.float16, device=v.device)
    ext.gdn_prefill_wy_loop(u, w, qge16, qk_attn, kdec16, gend_exp, state, out, T, HV, C, nc)
    return out


# ── Fused GQA QK-Norm + Partial M-RoPE + Direct BNSD KV Cache Write ──────────

def gqa_qk_norm_rope_kvwrite(
    qkv: torch.Tensor,
    qn_p1: torch.Tensor,
    kn_p1: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_start: int,
    *,
    q_heads: int = 16,
    kv_heads: int = 4,
    head_dim: int = 256,
    rot_dims: int = 64,
    eps: float = 1e-6,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fuse QKV split + Gemma RMSNorm + partial M-RoPE + BNSD KV cache write.

    Supports TP=1 (16/4), TP=2 (8/2), TP=4 (4/1).
    Returns (q [1, T, q_heads, 256], gate [1, T, q_heads*256]) or None if shape is unsupported.
    """
    ext = _get_ext()
    expected_stride = q_heads * 2 * head_dim + 2 * kv_heads * head_dim
    if (
        ext is None
        or qkv.device.type != "npu"
        or qkv.dtype != torch.float16
        or qkv.ndim != 3
        or qkv.shape[0] != 1
        or kv_heads not in (1, 2, 4)
        or q_heads != kv_heads * 4
        or head_dim != 256
        or rot_dims != 64
        or qkv.shape[2] != expected_stride
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    T = int(qkv.shape[1])
    if T <= 0:
        return None
    max_len = int(k_cache.shape[2])
    qkv_c = qkv if (qkv.is_contiguous() and _is_aligned(qkv)) else qkv.contiguous()
    qn_c = qn_p1 if (qn_p1.is_contiguous() and _is_aligned(qn_p1)) else qn_p1.contiguous()
    kn_c = kn_p1 if (kn_p1.is_contiguous() and _is_aligned(kn_p1)) else kn_p1.contiguous()
    cos2 = cos.reshape(T, 64)
    sin2 = sin.reshape(T, 64)
    cos_c = cos2 if (cos2.is_contiguous() and _is_aligned(cos2)) else cos2.contiguous()
    sin_c = sin2 if (sin2.is_contiguous() and _is_aligned(sin2)) else sin2.contiguous()

    q_out = torch.empty((1, T, q_heads, 256), dtype=torch.float16, device=qkv_c.device)
    gate_out = torch.empty((1, T, q_heads * 256), dtype=torch.float16, device=qkv_c.device)
    ext.gqa_qk_norm_rope_kvwrite(
        qkv_c, qn_c, kn_c, cos_c, sin_c, q_out, gate_out, k_cache, v_cache,
        T, int(kv_start), max_len, float(eps), int(q_heads), int(kv_heads),
    )
    return q_out, gate_out


# ── Single-Pass Causal Conv1d Prefill + SiLU & Fused Gemma RMSNorm ───────────

def causal_conv1d_prefill_silu(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_taps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> Optional[torch.Tensor]:
    """Single-pass Ascend C causal conv1d (width=4) + exact FP32 SiLU + state update."""
    ext = _get_ext()
    if (
        ext is None
        or qkv.device.type != "npu"
        or qkv.dtype != torch.float16
        or qkv.ndim != 3
        or qkv.shape[0] != 1
        or qkv.shape[1] <= 0
        or (qkv.shape[2] % 256 != 0)
        or not conv_state.is_contiguous()
    ):
        return None
    T = int(qkv.shape[1])
    dim = int(qkv.shape[2])
    qkv_t, qkv_stride = _prepare_t_2d(qkv, T, dim)
    w0, w1, w2, w3 = (w.contiguous() for w in conv_w_taps)
    out = torch.empty((1, T, dim), dtype=torch.float16, device=qkv_t.device)
    ext.causal_conv1d_prefill_silu(qkv_t, conv_state, w0, w1, w2, w3, out, T, dim, qkv_stride)
    return out


def gemma_rms_norm(x: torch.Tensor, w_p1: torch.Tensor, eps: float = 1e-6) -> Optional[torch.Tensor]:
    """Fused Ascend C FP32-variance Gemma RMSNorm for D divisible by 64 (<= 4096)."""
    ext = _get_ext()
    if (
        ext is None
        or x.device.type != "npu"
        or x.dtype != torch.float16
        or x.numel() == 0
        or (x.shape[-1] % 64 != 0)
        or x.shape[-1] > 4096
    ):
        return None
    x_c = x if (x.is_contiguous() and _is_aligned(x)) else x.contiguous()
    w_c = w_p1 if (w_p1.is_contiguous() and _is_aligned(w_p1)) else w_p1.contiguous()
    D = int(x_c.shape[-1])
    M = int(x_c.numel() // D)
    out = torch.empty_like(x_c)
    ext.gemma_rms_norm(x_c, w_c, out, M, D, float(eps))
    return out


def get_tp_engine_cls():
    """Return the C++ Multi-NPU TpEngine class if compiled, else None."""
    ext = _get_ext()
    return getattr(ext, "TpEngine", None) if ext is not None else None


def get_vit_tp_engine_cls():
    """Return the C++ Multi-NPU VitTpEngine class if compiled, else None."""
    ext = _get_ext()
    return getattr(ext, "VitTpEngine", None) if ext is not None else None


# ── ViT Fused GELU (tanh) & FP32 LayerNorm ──────────────────────────────────

def vit_gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Fused Ascend C tanh-approximation GELU for FP16 ViT MLP tensors."""
    ext = _get_ext()
    if (
        ext is not None
        and x.device.type == "npu"
        and x.dtype == torch.float16
        and x.numel() > 0
        and (x.numel() % 16 == 0)
    ):
        x_c = x if (x.is_contiguous() and _is_aligned(x)) else x.contiguous()
        out = torch.empty_like(x_c)
        ext.vit_gelu_tanh(x_c, out, x_c.numel())
        return out
    return F.gelu(x, approximate="tanh")


def vit_fp32_layernorm(
    x: torch.Tensor,
    w_fp32: torch.Tensor,
    b_fp32: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Ascend C FP16 -> FP32 LayerNorm -> FP16 (zero intermediate FP32 HBM tensor)."""
    ext = _get_ext()
    if (
        ext is not None
        and x.device.type == "npu"
        and x.dtype == torch.float16
        and w_fp32.dtype == torch.float32
        and b_fp32.dtype == torch.float32
        and x.ndim == 2
        and x.shape[0] > 0
        and (x.shape[1] % 64 == 0)
        and (x.shape[1] <= 1536)
    ):
        x_c = x if (x.is_contiguous() and _is_aligned(x)) else x.contiguous()
        w_c = w_fp32 if (w_fp32.is_contiguous() and _is_aligned(w_fp32)) else w_fp32.contiguous()
        b_c = b_fp32 if (b_fp32.is_contiguous() and _is_aligned(b_fp32)) else b_fp32.contiguous()
        out = torch.empty_like(x_c)
        ext.vit_fp32_layernorm(x_c, w_c, b_c, out, int(x_c.shape[0]), int(x_c.shape[1]), float(eps))
        return out
    return F.layer_norm(x.float(), [x.shape[-1]], w_fp32, b_fp32, eps=eps).to(x.dtype)
