"""Native Huawei Ascend 910 (d801 / dav-c100) backend for SASH.

Provides pure PyTorch + torch_npu (FRACTAL_NZ FP16, npu_rms_norm, npu_rotary_mul,
chunked WY Gated DeltaNet, BNSD GQA KV cache, MTP T=4 speculative decoding, and
sparse action-grammar decoding) with zero CUDA/Triton/transformers dependencies.
"""
from __future__ import annotations

import os
import torch


def is_npu_backend() -> bool:
    """Return True when the Ascend NPU backend should be used."""
    forced = os.environ.get("SASH_BACKEND", "").strip().lower()
    if forced == "npu":
        return True
    if forced == "cuda":
        return False
    try:
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return not torch.cuda.is_available()
    except Exception:
        pass
    return False
