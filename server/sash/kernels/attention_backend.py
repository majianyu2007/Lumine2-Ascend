"""Select the attention implementation explicitly; never silently fall back."""
from sash import config

ATTENTION_BACKEND = (config.get_str("ATTENTION_BACKEND") or config.recommended_backend()).lower()


if ATTENTION_BACKEND == "fa3":
    import torch
    is_rocm = getattr(torch.version, "hip", None) is not None
    if torch.cuda.is_available() and (is_rocm or torch.cuda.get_device_capability() != (9, 0)):
        major, minor = torch.cuda.get_device_capability()
        if is_rocm:
            try:
                gcn = (getattr(torch.cuda.get_device_properties(), "gcnArchName", "") or "").split(":", 1)[0]
            except Exception:
                gcn = ""
            gpu_tag = f"ROCm {gcn}" if gcn else f"ROCm ({major}, {minor})"
        else:
            gpu_tag = f"SM{major}{minor}"
        raise RuntimeError(
            f"The FA3 build targets Hopper SM90 (H20/H100/H200/GH200); this GPU is "
            f"{gpu_tag}. RTX 5090/SM120 and ROCm GPUs need a different backend/build; "
            f"no silent FA2 fallback. Set ATTENTION_BACKEND=fa2 or portable instead."
        )
    try:
        from flash_attn_interface import flash_attn_func, flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError(
            "FA3 requires a Hopper SM90 flash_attn_3 build (see docs/INSTALL.md). "
            "On SM120 (RTX 5090), set ATTENTION_BACKEND=fa2 with flash-attn installed."
        ) from exc
elif ATTENTION_BACKEND == "fa2":
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
elif ATTENTION_BACKEND == "portable":
    from sash.kernels.attention_portable import flash_attn_func, flash_attn_with_kvcache
else:
    raise ValueError(f"Unsupported ATTENTION_BACKEND={ATTENTION_BACKEND!r}; use fa2, fa3 or portable")
