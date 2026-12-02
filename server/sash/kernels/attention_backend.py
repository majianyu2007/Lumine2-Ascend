"""Select the attention implementation explicitly; never silently fall back."""
from sash import config

ATTENTION_BACKEND = (config.get_str("ATTENTION_BACKEND") or config.recommended_backend()).lower()


if ATTENTION_BACKEND == "fa3":
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
        major, minor = torch.cuda.get_device_capability()
        raise RuntimeError(
            f"The FA3 build targets Hopper SM90 (H20/H100/H200/GH200); this GPU is "
            f"SM{major}{minor}. RTX 5090/SM120 needs a different backend/build; "
            f"no silent FA2 fallback. Set ATTENTION_BACKEND=fa2 to use the FA2 build."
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
else:
    raise ValueError(f"Unsupported ATTENTION_BACKEND={ATTENTION_BACKEND!r}; use fa2 or fa3")
