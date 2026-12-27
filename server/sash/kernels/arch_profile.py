"""Centralized GPU architecture profile and hardware-trait resolution.

Single source of truth for SM90 (Hopper / H100 NVL) vs SM120 (Blackwell / RTX 5090)
capability checks, kernel dispatch gates, and per-architecture tuning constants.
Replaces scattered `_is_sm90_device`, `_IS_SM90`, and ad-hoc capability caches.
"""
from __future__ import annotations

from dataclasses import dataclass
from sash import config
import torch


_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_FP8_MM_CACHE: dict[int, bool] = {}


def _resolve_device_index(device=None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return dev.index if dev.index is not None else torch.cuda.current_device()


def get_device_capability_cached(device=None) -> tuple[int, int] | None:
    idx = _resolve_device_index(device)
    if idx is None:
        return None
    cap = _CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _CAP_CACHE[idx] = cap
    return cap


def get_sm_count_cached(device=None) -> int:
    idx = _resolve_device_index(device)
    if idx is None:
        return 0
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def is_rocm_gpu(device=None) -> bool:
    """Return True iff PyTorch was built with ROCm/HIP and `device` is a GPU."""
    return getattr(torch.version, "hip", None) is not None and _resolve_device_index(device) is not None


def probe_fp8_mm_supported(device=None) -> bool:
    """Runtime probe for OCP ``float8_e4m3fn`` ``torch._scaled_mm`` support.

    Distinguishes GPUs with native OCP E4M3FN MMA (e.g. NVIDIA SM89+, AMD
    RDNA4/CDNA4) from GPUs without FP8 MMA (RDNA3) or with FNUZ-only FP8 MMA
    (CDNA3 / MI300X ``gfx942``).
    """
    idx = _resolve_device_index(device)
    if idx is None:
        return False
    cached = _FP8_MM_CACHE.get(idx)
    if cached is not None:
        return cached
    dev = torch.device("cuda", idx)
    try:
        probe = torch.zeros(16, 16, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        unit = torch.ones(1, device=dev, dtype=torch.float32)
        for out_dtype in (torch.bfloat16, torch.float32):
            torch._scaled_mm(
                probe, probe.t(),
                scale_a=unit, scale_b=unit,
                out_dtype=out_dtype,
            )
        ok = True
    except (RuntimeError, NotImplementedError, TypeError):
        ok = False
    _FP8_MM_CACHE[idx] = ok
    return ok


def is_sm90_gpu(device=None) -> bool:
    """Return True iff the active CUDA device is NVIDIA Hopper SM90 (9.0)."""
    if is_rocm_gpu(device):
        return False
    return get_device_capability_cached(device) == (9, 0)


@dataclass(frozen=True)
class ArchProfile:
    """Immutable per-device hardware & tuning profile."""

    arch_name: str               # "sm90" | "sm120" | "rocm" | "generic"
    capability: tuple[int, int]  # e.g. (9, 0), (12, 0), or (11, 0) for gfx1100
    sm_count: int
    use_fast_accum: bool         # True on SM90 (Hopper FP8 WGMMA), False on SM120/ROCm
    kv_backend_kind: str         # "sm90_contig_fp8_vt" | "paged_fp8"
    decode_nsplit: int           # 33 on 132-SM H100 NVL, 32 on SM120/generic
    gdn_bv: int                  # 8 on SM90, 16 on SM120/generic
    draft_block_h: int           # 256 on SM90, 128 on SM120/generic
    draft_use_fp16: bool         # True on SM90 (cvt.rn.f16x2.e4m3x2), False on SM120/ROCm
    vit_attn_mode: str           # "sm90_split96_wgmma" on SM90 | "fa_varlen" on SM120/generic
    unified_decode_graph: bool   # Default True on SM90; env-overridable via UNIFIED_DECODE_GRAPH
    fused_fp8_decode: bool       # Default True on SM90; env-overridable via FUSED_FP8_DECODE
    vit_fp8_opt: bool            # Default True on SM90; env-overridable via VIT_FP8_OPT
    tp_size: int = 1             # 1 (single GPU) or 2 (SM90 NV12 Fused P2P TP2)
    is_rocm: bool = False        # True on AMD ROCm/HIP GPUs
    supports_fp8_mm: bool = True # True iff torch._scaled_mm FP8 is supported on this GPU
    sm89_fp16_accum: bool = False  # Opt-in on Ada SM89 via SM89_FP16_ACCUM=1
    sm89_rowwise_fast_accum: bool = False  # Default on Ada SM89 unless SM89_ROWWISE_FAST_ACCUM=0 or SM89_FP16_ACCUM=1

    @property
    def is_sm89(self) -> bool:
        return (not self.is_rocm) and self.capability == (8, 9)

    @property
    def is_sm90(self) -> bool:
        return (not self.is_rocm) and self.capability == (9, 0)

    @property
    def is_sm120(self) -> bool:
        return (not self.is_rocm) and self.capability == (12, 0)


def resolve_arch_profile(
    capability: tuple[int, int] | None,
    sm_count: int = 0,
    kv_heads: int = 4,
    env: dict[str, str] | None = None,
    *,
    is_rocm: bool = False,
    supports_fp8_mm: bool | None = None,
) -> ArchProfile:
    """Pure resolver for an explicit (capability, sm_count, env) tuple (unit-testable on CPU)."""
    cap = capability if capability is not None else (0, 0)
    is_89 = (not is_rocm) and cap == (8, 9)
    is_90 = (not is_rocm) and cap == (9, 0)
    is_120 = (not is_rocm) and cap == (12, 0)

    if is_rocm:
        arch_name = "rocm"
        fp8_mm = bool(supports_fp8_mm) if supports_fp8_mm is not None else False
    else:
        arch_name = "sm90" if is_90 else ("sm120" if is_120 else "generic")
        fp8_mm = bool(supports_fp8_mm) if supports_fp8_mm is not None else (cap >= (8, 9))
    tp_size = config.get_int("TP_SIZE", environ=env)
    if tp_size not in (1, 2):
        raise ValueError(f"TP_SIZE must be 1 or 2, got {tp_size}")
    use_sm90_kv = is_90 and config.get_bool("SM90_FA3_KV", environ=env)
    kv_backend_kind = "sm90_contig_fp8_vt" if use_sm90_kv else "paged_fp8"

    if use_sm90_kv:
        default_nsplit = max(32, sm_count // max(kv_heads, 1)) if sm_count else (66 if tp_size == 2 else 33)
        decode_nsplit = config.get_int("SM90_FP8_NSPLIT", default_nsplit, environ=env)
    else:
        decode_nsplit = config.get_int("FUSED_DECODE_NSPLIT", environ=env)

    sm89_fp16_accum = is_89 and config.get_bool("SM89_FP16_ACCUM", environ=env)
    sm89_rowwise_fast_accum = (
        is_89 and (not sm89_fp16_accum) and config.get_bool("SM89_ROWWISE_FAST_ACCUM", environ=env)
    )

    return ArchProfile(
        arch_name=arch_name,
        capability=cap,
        sm_count=sm_count,
        use_fast_accum=is_90,
        kv_backend_kind=kv_backend_kind,
        decode_nsplit=decode_nsplit,
        gdn_bv=8 if is_90 else 16,
        draft_block_h=256 if is_90 else 128,
        draft_use_fp16=is_90,
        vit_attn_mode="sm90_split96_wgmma" if is_90 else "fa_varlen",
        unified_decode_graph=config.get_bool("UNIFIED_DECODE_GRAPH", is_90 or tp_size == 2, environ=env),
        fused_fp8_decode=config.get_bool("FUSED_FP8_DECODE", is_90, environ=env),
        vit_fp8_opt=config.get_bool("VIT_FP8_OPT", is_90, environ=env),
        tp_size=tp_size,
        is_rocm=is_rocm,
        supports_fp8_mm=fp8_mm,
        sm89_fp16_accum=sm89_fp16_accum,
        sm89_rowwise_fast_accum=sm89_rowwise_fast_accum,
    )


def get_arch_profile(device=None, kv_heads: int = 4) -> ArchProfile:
    """Resolve the active ArchProfile for `device` honoring live environment overrides."""
    cap = get_device_capability_cached(device)
    sm_count = get_sm_count_cached(device)
    rocm = is_rocm_gpu(device)
    fp8_mm = probe_fp8_mm_supported(device) if rocm else None
    return resolve_arch_profile(
        cap, sm_count=sm_count, kv_heads=kv_heads, is_rocm=rocm, supports_fp8_mm=fp8_mm,
    )
