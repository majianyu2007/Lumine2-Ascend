"""Shared CPU-bicubic + GPU-normalize image preprocessing for SASH.

Used by both ``sash.server`` and ``sash.bench`` so the serving path and
verification suite stay bit-identical and cannot drift.
"""
from __future__ import annotations

import io
import numpy as np
from PIL import Image
import torch

try:
    from torchvision.io import decode_jpeg as _tv_decode_jpeg
except Exception:
    _tv_decode_jpeg = None

from sash.npu import is_npu_backend as _is_npu_backend

if _is_npu_backend():
    from sash.npu.processor import SizeDict, smart_resize as _smart_resize
else:
    from transformers.image_processing_utils_fast import SizeDict
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as _smart_resize

HAS_TORCHVISION_JPEG: bool = _tv_decode_jpeg is not None


def decode_and_resize_cpu(
    raw: bytes,
    is_jpeg: bool,
    image_processor,
) -> tuple[torch.Tensor, int, int, tuple[int, int]]:
    """Decode raw image bytes on CPU and bicubic-resize with the checkpoint processor.

    Interpolation stays on CPU because torchvision's CPU and CUDA bicubic kernels
    differ slightly, which is amplified by the FP8 activation path.
    Returns ``(t_cpu, rh, rw, (orig_w, orig_h))``.
    """
    t = None
    if is_jpeg and _tv_decode_jpeg is not None:
        t_raw = _tv_decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
        if t_raw.shape[0] == 3:
            t = t_raw.unsqueeze(0)
    if t is None:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        t = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).unsqueeze(0)

    h, w = t.shape[-2:]
    ps, ms = image_processor.patch_size, image_processor.merge_size
    rh, rw = _smart_resize(
        h,
        w,
        factor=ps * ms,
        min_pixels=image_processor.size["shortest_edge"],
        max_pixels=image_processor.size["longest_edge"],
    )
    try:
        t_cpu = image_processor.resize(
            image=t,
            size=SizeDict(height=rh, width=rw),
            resample=image_processor.resample,
        )
    except TypeError:
        import torchvision.transforms.functional as _tvf

        t_cpu = _tvf.resize(
            t,
            [rh, rw],
            interpolation=_tvf.InterpolationMode.BICUBIC,
            antialias=True,
        )
    return t_cpu, int(rh), int(rw), (int(w), int(h))


def preprocess_image(
    raw: bytes,
    is_jpeg: bool,
    image_processor,
    device,
    dtype: torch.dtype,
    *,
    predecoded: tuple[torch.Tensor, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Preprocess one frame into ``(pixel_values, grid_thw_cpu, nH, nW)``.

    Bit-identical to ``image_processor(images=[pil])`` while running elementwise
    rescaling, normalization, and patch packing on ``device``.
    """
    if predecoded is not None:
        t, rh, rw = predecoded
    else:
        t, rh, rw, _ = decode_and_resize_cpu(raw, is_jpeg, image_processor)

    ps = image_processor.patch_size
    ms = image_processor.merge_size
    tps = image_processor.temporal_patch_size

    t = t.to(device, non_blocking=True)
    t = image_processor.rescale_and_normalize(
        t,
        image_processor.do_rescale,
        image_processor.rescale_factor,
        image_processor.do_normalize,
        image_processor.image_mean,
        image_processor.image_std,
    )
    bs, ch = t.shape[:2]
    nH, nW = rh // ps, rw // ps
    p = (
        t.reshape(bs, ch, nH // ms, ms, ps, nW // ms, ms, ps)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .reshape(bs * nH * nW, ch, 1, ps, ps)
    )
    pv = (
        p.expand(-1, -1, tps, -1, -1)
        .reshape(bs, nH * nW, ch * tps * ps * ps)[0]
        .to(dtype=dtype)
    )
    thw_cpu = torch.tensor([[1, nH, nW]], dtype=torch.long)
    return pv, thw_cpu, nH, nW
