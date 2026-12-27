"""Zero-copy pinned host embedding table for GPU VRAM savings.

Keeps ``embed_tokens`` in page-locked host RAM and reads only the active token
rows directly over PCIe via ``cudaHostGetDevicePointer``.  For a 9B-class
checkpoint (248,320 x 4096 BF16), this saves ~2.0 GB of GPU VRAM while remaining
bit-identical to GPU-resident ``F.embedding`` and fully CUDA-graph compatible.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


def get_cuda_host_dev_ptr(tensor: torch.Tensor) -> int | None:
    """Return the GPU-accessible zero-copy device pointer for a pinned CPU tensor."""
    if not tensor.is_pinned():
        return None
    if getattr(torch.version, "hip", None) is not None:
        return None

    cudart = None
    candidates: list[str] = []
    if os.name == "nt":
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            candidates.extend(str(p) for p in sorted(torch_lib.glob("cudart64_*.dll"), reverse=True))
        candidates.extend(("cudart64_130.dll", "cudart64_12.dll", "cudart64_120.dll"))
    else:
        candidates.extend(("libcudart.so", "libcudart.so.13", "libcudart.so.12"))

    for libname in candidates:
        try:
            cudart = ctypes.CDLL(libname)
            break
        except OSError:
            continue
    if cudart is None and os.name != "nt":
        try:
            cudart = ctypes.CDLL(None)
        except OSError:
            return None
    if cudart is None:
        return None

    try:
        fn = cudart.cudaHostGetDevicePointer
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        dev_ptr = ctypes.c_void_p()
        rc = fn(ctypes.byref(dev_ptr), ctypes.c_void_p(tensor.data_ptr()), 0)
        if rc == 0 and dev_ptr.value:
            return int(dev_ptr.value)
    except Exception:
        return None
    return None


class PinnedBF16Embedding:
    """Zero-copy pinned host BF16 embedding table."""

    def __init__(self, weight_cpu: torch.Tensor) -> None:
        if weight_cpu.ndim != 2:
            raise ValueError(f"Expected 2D embedding weight, got shape {tuple(weight_cpu.shape)}")
        self.weight_host = weight_cpu.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
        self.vocab_size, self.hidden_size = self.weight_host.shape
        self.dev_ptr = get_cuda_host_dev_ptr(self.weight_host)
        if self.dev_ptr is None:
            raise RuntimeError("cudaHostGetDevicePointer unavailable for pinned embed_tokens")

    @property
    def nbytes(self) -> int:
        return self.weight_host.numel() * self.weight_host.element_size()


@triton.jit
def _embed_lookup_bf16_pinned_kernel(
    Ids_ptr,
    W_ptr,
    Out_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    idx = tl.load(Ids_ptr + tok).to(tl.int64)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    w_base = tl.cast(W_ptr, tl.pointer_type(tl.bfloat16))
    vals = tl.load(w_base + idx * D + cols, mask=mask, other=0.0)
    tl.store(Out_ptr + tok * D + cols, vals, mask=mask)


def embed_lookup_pinned_bf16(
    input_ids: torch.Tensor,
    pinned_embed: PinnedBF16Embedding,
) -> torch.Tensor:
    """CUDA-graph-safe zero-copy BF16 embedding gather from pinned host RAM."""
    orig_shape = input_ids.shape
    flat_ids = input_ids.reshape(-1).contiguous()
    n_tok = flat_ids.numel()
    d = pinned_embed.hidden_size
    out = torch.empty((n_tok, d), dtype=torch.bfloat16, device=input_ids.device)
    if n_tok > 0:
        block = 1024
        _embed_lookup_bf16_pinned_kernel[(n_tok, triton.cdiv(d, block))](
            flat_ids,
            pinned_embed.dev_ptr,
            out,
            D=d,
            BLOCK=block,
            num_warps=4,
        )
    return out.reshape(*orig_shape, d)
