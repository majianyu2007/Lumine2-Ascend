"""Zero-transformers drop-in replacement for Qwen3VL AutoProcessor on Ascend NPU.

Uses `tokenizers` + `jinja2` + `PIL` + `torch`, matching Hugging Face
Qwen3VLProcessor / Qwen2VLImageProcessor preprocessing and chat template
rendering while keeping Python 3.10 + torch 2.4.0 + numpy<2 completely clean.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
import torch


@dataclass
class SizeDict:
    height: int
    width: int


@dataclass
class BatchEncoding:
    input_ids: torch.Tensor


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[int, int]:
    """Exact Qwen2-VL / Qwen3-VL smart_resize matching transformers."""
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


_PIL_RESAMPLE = {
    0: Image.NEAREST,
    1: Image.LANCZOS,
    2: Image.BILINEAR,
    3: Image.BICUBIC,
    4: Image.BOX,
    5: Image.HAMMING,
}


class Qwen35ImageProcessor:
    """Drop-in subset of Qwen2VLImageProcessor used by sash.server."""

    def __init__(self, cfg: dict[str, Any]):
        self.patch_size: int = int(cfg.get("patch_size", 16))
        self.merge_size: int = int(cfg.get("merge_size", 2))
        self.temporal_patch_size: int = int(cfg.get("temporal_patch_size", 2))
        size = cfg.get("size") or {}
        self.size: dict[str, int] = {
            "shortest_edge": int(size.get("shortest_edge", cfg.get("min_pixels", 65536))),
            "longest_edge": int(size.get("longest_edge", cfg.get("max_pixels", 16777216))),
        }
        self.do_rescale: bool = bool(cfg.get("do_rescale", True))
        self.rescale_factor: float = float(cfg.get("rescale_factor", 1.0 / 255.0))
        self.do_normalize: bool = bool(cfg.get("do_normalize", True))
        self.image_mean: list[float] = list(cfg.get("image_mean", [0.5, 0.5, 0.5]))
        self.image_std: list[float] = list(cfg.get("image_std", [0.5, 0.5, 0.5]))
        self.resample: int = int(cfg.get("resample", 3))

    def resize(
        self,
        image: torch.Tensor,
        size: SizeDict,
        resample: int | None = None,
    ) -> torch.Tensor:
        """Resize [1, C, H, W] uint8 CPU tensor using PIL (exact HF CPU bicubic)."""
        rs = self.resample if resample is None else int(resample)
        pil_resample = _PIL_RESAMPLE.get(rs, Image.BICUBIC)
        if image.ndim == 4:
            arr = image[0].permute(1, 2, 0).contiguous().numpy()
        elif image.ndim == 3:
            arr = image.permute(1, 2, 0).contiguous().numpy()
        else:
            raise ValueError(f"Expected 3D/4D CHW image tensor, got shape {tuple(image.shape)}")
        pil = Image.fromarray(arr, mode="RGB")
        if pil.size != (size.width, size.height):
            pil = pil.resize((size.width, size.height), resample=pil_resample)
        out = torch.from_numpy(np.array(pil, copy=True)).permute(2, 0, 1).unsqueeze(0)
        return out

    def rescale_and_normalize(
        self,
        images: torch.Tensor,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: list[float],
        image_std: list[float],
    ) -> torch.Tensor:
        """Rescale uint8 [B, C, H, W] to float32 and normalize on target device."""
        t = images.to(dtype=torch.float32)
        if do_rescale:
            t = t * float(rescale_factor)
        if do_normalize:
            mean = torch.tensor(image_mean, dtype=torch.float32, device=t.device).view(1, -1, 1, 1)
            std = torch.tensor(image_std, dtype=torch.float32, device=t.device).view(1, -1, 1, 1)
            t = (t - mean) / std
        return t


class Qwen35Tokenizer:
    """Drop-in tokenizer wrapping Hugging Face `tokenizers.Tokenizer`.

    Compatible with sash.server, sash.special_tokens.validate(), and
    sash.protocol.action_grammar.build_from_tokenizer().
    """

    def __init__(self, model_dir: Path):
        tok_file = model_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
        self.backend_tokenizer: Tokenizer = Tokenizer.from_file(str(tok_file))
        raw_backend = json.loads(self.backend_tokenizer.to_str())
        self.all_special_ids: list[int] = sorted(
            int(item["id"]) for item in raw_backend.get("added_tokens", []) if item.get("special")
        )
        self._special_id_set = set(self.all_special_ids)
        cfg_file = model_dir / "tokenizer_config.json"
        self.init_kwargs: dict[str, Any] = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        self.eos_token: str = self.init_kwargs.get("eos_token", "<|im_end|>")
        self.eos_token_id: int | None = self.convert_tokens_to_ids(self.eos_token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.backend_tokenizer.decode([int(i) for i in token_ids], skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.backend_tokenizer.token_to_id(token)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
    ) -> BatchEncoding | dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return BatchEncoding(input_ids=torch.tensor([ids], dtype=torch.long))
        return {"input_ids": ids}


class Qwen35Processor:
    """Drop-in replacement for transformers.AutoProcessor for Qwen3.5 / Lumine 2."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.tokenizer = Qwen35Tokenizer(model_dir)

        ip_cfg: dict[str, Any] = {}
        proc_cfg_path = model_dir / "processor_config.json"
        preproc_cfg_path = model_dir / "preprocessor_config.json"
        if proc_cfg_path.is_file():
            proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
            ip_cfg.update(proc_cfg.get("image_processor", {}))
        if preproc_cfg_path.is_file():
            ip_cfg.update(json.loads(preproc_cfg_path.read_text(encoding="utf-8")))
        self.image_processor = Qwen35ImageProcessor(ip_cfg)

        tpl_path = model_dir / "chat_template.jinja"
        if not tpl_path.is_file():
            raise FileNotFoundError(f"Missing chat_template.jinja in {model_dir}")
        tpl_src = tpl_path.read_text(encoding="utf-8")

        env = Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)

        def _raise_exception(msg: str):
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
        env.filters["items"] = lambda d: d.items()
        self._chat_template = env.from_string(tpl_src)

    @classmethod
    def from_pretrained(cls, model_path: str | Path, **_kwargs) -> "Qwen35Processor":
        return cls(model_path)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        tools: list[dict[str, Any]] | None = None,
        add_vision_id: bool = False,
        **kwargs,
    ) -> str:
        if tokenize:
            raise NotImplementedError("Use tokenize=False and processor.tokenizer(...)")
        return self._chat_template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            add_vision_id=add_vision_id,
            **kwargs,
        )
