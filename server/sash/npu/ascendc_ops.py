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
        if hv in (16, 32, 64) and h > 0 and (hv % h == 0):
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
    """Fused Ascend C SwiGLU: silu(gu[..., :H]) * gu[..., H:] for FP16 decode."""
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
        if 0 < M <= 16 and H > 0:
            gu_c = gu if (gu.is_contiguous() and _is_aligned(gu)) else gu.contiguous()
            out = torch.empty((*gu.shape[:-1], H), dtype=torch.float16, device=gu.device)
            ext.swiglu(gu_c, out, M, H)
            return out

    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u
