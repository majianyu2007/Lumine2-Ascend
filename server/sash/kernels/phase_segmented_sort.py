"""Opt-in CUDA segmented sorting for reasoning-only nucleus sampling.

Segments have fixed addresses and GPU-resident lengths. An action row is a
zero-length segment, so CUB does not sort its vocabulary. There is no host read
of the phases. Outputs start as identity copies so empty segments always have
valid values and indices, including across CUDA graph replays.

Call prepare_segmented_sort() before capture (the usual decode warmup does so).
Building the extension needs a CUDA toolkit; importing this file does not.
"""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def prepare_segmented_sort():
    from torch.utils.cpp_extension import load
    directory = Path(__file__).resolve().parent
    return load(name='reasoning_phase_segmented_sort_v1',
                sources=[str(directory / 'phase_segmented_sort.cpp'),
                         str(directory / 'phase_segmented_sort.cu')],
                extra_cflags=['-O2'], extra_cuda_cflags=['-O2'], verbose=False)


def sort_reasoning_rows(scaled, phases):
    """Return descending values/indices; action rows retain identity ordering.

The caller must apply nucleus filtering only to reasoning rows. Shape, dtype,
and device decisions are host metadata, never values copied from the GPU.
"""
    if scaled.ndim != 2 or phases.shape != (scaled.shape[0],):
        raise ValueError('Expected logits [rows, vocab] and phases [rows]')
    if not scaled.is_cuda or scaled.dtype != torch.float32:
        raise ValueError('Segmented CUDA sort requires float32 CUDA logits')
    if phases.device != scaled.device or phases.dtype != torch.bool:
        raise ValueError('Phases must be bool tensors on the logits device')
    module = prepare_segmented_sort()
    scaled = scaled.contiguous()
    rows, vocab = scaled.shape
    if rows * vocab >= 2**31:
        raise ValueError('Segmented sort needs fewer than 2**31 total elements')
    starts = torch.arange(rows, dtype=torch.int32, device=scaled.device) * vocab
    ends = starts + phases.to(torch.int32) * vocab
    ids = torch.arange(vocab, dtype=torch.int64, device=scaled.device).expand(rows, -1).contiguous()
    # CUB does not write zero-length segments. Initialize both outputs so the
    # later scatter remains in bounds even when all four rows are actions.
    ordered, indices = scaled.clone(), ids.clone()
    module.sort_pairs(scaled, ids, ordered, indices, starts, ends)
    return ordered, indices
