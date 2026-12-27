# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Third-Party Attribution:
# Adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer, PR #6393)
# and NVIDIA CUTLASS / CuTeDSL. Local modifications strip unrelated wrappers,
# package the module under `sash/kernels/`, and add `is_available()` probing for
# non-SM120 fallback.
"""Vendored SM120 FP8 paged split-KV prefill FMHA API (from FlashInfer PR #6393).

Stripped to the standalone paged prefill entrypoints used by engine.py:
- ``sm120_fmha_fp8_paged_prefill``
- ``_paged_kv_split_bounds``
- ``_gqa_pack_size``

Causal mask uses bottom-right alignment: query i attends to key j when
``j <= i + (kv_len - q_len)``. Requires ``nvidia-cutlass-dsl>=4.7.0``,
``apache-tvm-ffi``, and ``cuda-bindings`` on an SM120 GPU.
"""

import functools
import getpass
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Optional, Union

import torch
from packaging.version import Version

_MIN_CUTLASS_DSL_VERSION = Version("4.7.0")


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@functools.lru_cache(maxsize=1)
def _check_cutlass_dsl_version() -> None:
    """Require the CuTe DSL version used by the SM120 FMHA kernels."""
    try:
        installed_version = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "SM120 FMHA requires nvidia-cutlass-dsl>=4.7.0, but the package "
            "is not installed"
        ) from exc
    if Version(installed_version) < _MIN_CUTLASS_DSL_VERSION:
        raise RuntimeError(
            f"SM120 FMHA requires nvidia-cutlass-dsl>=4.7.0; found {installed_version}"
        )


def is_available() -> bool:
    """Return True if CuTeDSL and SM120 FMHA runtime dependencies are available."""
    try:
        _check_cutlass_dsl_version()
        import cutlass.cute  # noqa: F401
        import cuda.bindings.driver  # noqa: F401
        import tvm_ffi  # noqa: F401
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def _cutlass_dtype(torch_dtype: torch.dtype):
    import cutlass

    return {
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }[torch_dtype]


def _check_sm120(device: torch.device) -> None:
    if getattr(torch.version, "hip", None) is not None:
        raise RuntimeError("SM120 FMHA kernel requires an NVIDIA SM120 GPU, not AMD ROCm")
    major, minor = torch.cuda.get_device_capability(device)
    if not (major == 12 and minor == 0):
        raise RuntimeError(
            f"SM120 FMHA kernel requires SM120 GPU (compute capability 12.0), "
            f"got {major}.{minor}"
        )


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.").replace(".", "_")


def _sanitize_symbol_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


@functools.cache
def _get_cute_dsl_version() -> str:
    stack = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name in {"torch", "apache-tvm-ffi"} or name.startswith("nvidia-cutlass-dsl"):
            provenance = json.dumps(
                [dist.read_text("RECORD"), dist.read_text("direct_url.json")]
            ).encode()
            stack.append(
                f"{name}=={dist.version}:{hashlib.sha256(provenance).hexdigest()}"
            )
    return ";".join(
        [
            str(sys.implementation.cache_tag),
            str(sysconfig.get_config_var("SOABI")),
            *sorted(stack),
        ]
    )


def _get_compile_arch(device: torch.device) -> str:
    arch = os.environ.get("CUTE_DSL_ARCH")
    if not arch:
        major, minor = torch.cuda.get_device_capability(device)
        suffix = "a" if major >= 9 else ""
        arch = f"sm_{major}{minor}{suffix}"
    return _sanitize_symbol_name(arch.replace("_", ""))


def _source_sha256() -> str:
    root = Path(__file__).resolve().parent
    sha = hashlib.sha256()
    for path in sorted((Path(__file__).resolve(), root / "sm120_fmha_prefill_fp8_tma.py")):
        sha.update(path.name.encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


def _cache_base_dir() -> Path:
    owner = _sanitize_symbol_name(getpass.getuser()) if os.name == "nt" else str(os.getuid())
    candidates = [
        Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "qwen35" / "sm120_fmha",
        Path(tempfile.gettempdir()) / f"qwen35_sm120_fmha_{owner}",
    ]
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".probe_{os.getpid()}"
            probe.touch()
            probe.unlink()
            return path
        except OSError:
            continue
    return candidates[-1]


def _lock_cache_file(handle, *, acquire: bool) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if acquire else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if acquire else fcntl.LOCK_UN)


def _read_meta(meta_path: Path):
    try:
        with open(meta_path) as f:
            return json.load(f)
    except Exception:
        return None


def _load_or_compile_kernel(kernel_name: str, device: torch.device, compile_fn):
    import cutlass.cute as cute

    module_name = "sm120_prims_fmha_fp8"
    arch = _get_compile_arch(device)
    safe_kernel = _sanitize_symbol_name(kernel_name)
    module_dir_name = _sanitize_symbol_name(f"{module_name}_{arch}_cute_dsl")
    symbol = f"{module_name}_{safe_kernel}"
    expected_meta = {
        "arch": arch,
        "cute_dsl_version": _get_cute_dsl_version(),
        "source_sha256": _source_sha256(),
    }

    try:
        cache_base = _cache_base_dir()
        module_dir = cache_base / module_dir_name
        object_path = module_dir / f"{safe_kernel}.o"
        meta_path = module_dir / "meta.json"
        lock_path = cache_base / f"{module_dir_name}.lock"
        with open(lock_path, "a+b") as lock_file:
            _lock_cache_file(lock_file, acquire=True)
            try:
                if object_path.exists() and _read_meta(meta_path) == expected_meta:
                    try:
                        mod = cute.runtime.load_module(str(object_path), enable_tvm_ffi=True)
                        return getattr(mod, symbol)
                    except Exception:
                        pass
                if module_dir.exists() and _read_meta(meta_path) != expected_meta:
                    shutil.rmtree(module_dir, ignore_errors=True)
                compiled = compile_fn()
                try:
                    module_dir.mkdir(parents=True, exist_ok=True)
                    tmp_obj = object_path.with_suffix(f".o.tmp.{os.getpid()}")
                    tmp_meta = meta_path.with_suffix(f".json.tmp.{os.getpid()}")
                    try:
                        compiled.export_to_c(str(tmp_obj), function_name=symbol)
                        os.replace(tmp_obj, object_path)
                        if _read_meta(meta_path) != expected_meta:
                            with open(tmp_meta, "w", encoding="utf-8") as f:
                                json.dump(expected_meta, f, indent=2)
                            os.replace(tmp_meta, meta_path)
                    finally:
                        for tmp in (tmp_obj, tmp_meta):
                            if tmp.exists():
                                tmp.unlink()
                    mod = cute.runtime.load_module(str(object_path), enable_tvm_ffi=True)
                    return getattr(mod, symbol)
                except Exception:
                    return compiled
            finally:
                _lock_cache_file(lock_file, acquire=False)
    except OSError:
        return compile_fn()


def _compile_sm120_fmha_fp8_paged_kernel(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool,
    kv_tile: int,
    q_tile: int,
    num_tokens_per_page: int,
    with_lse: bool = False,
    balanced_scheduler: bool = False,
    enable_skip_softmax: bool = False,
    with_kv_tile_ranges: bool = False,
    gqa_pack_size: int = 1,
):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
    from cutlass.cute.typing import Int32

    from sash.kernels.sm120_fmha_prefill_fp8_tma import SM120FusedMultiHeadAttentionFP8ForwardTMA

    if balanced_scheduler and not is_causal:
        raise ValueError("balanced_scheduler=True requires is_causal=True")

    in_ct = _cutlass_dtype(in_dtype)
    out_ct = _cutlass_dtype(out_dtype)

    fmha = SM120FusedMultiHeadAttentionFP8ForwardTMA(
        in_dtype=in_ct,
        out_dtype=out_ct,
        is_causal=is_causal,
        head_tile=head_dim,
        kv_tile=kv_tile,
        q_tile=q_tile,
        use_paged_kv=True,
        num_tokens_per_page=num_tokens_per_page,
        balanced_scheduler=balanced_scheduler,
        gqa_pack_size=gqa_pack_size,
    )

    sym_b = cute.sym_int()
    sym_m = cute.sym_int()
    sym_num_pages = cute.sym_int()
    sym_total_q = cute.sym_int()
    sym_seqlens = cute.sym_int()
    sym_cu_q = cute.sym_int()
    sym_total_o = cute.sym_int() if with_kv_tile_ranges else sym_total_q
    fake_q = make_fake_compact_tensor(
        in_ct,
        (sym_total_q, num_qo_heads, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_o = make_fake_compact_tensor(
        out_ct,
        (sym_total_o, num_qo_heads, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_lse = (
        make_fake_compact_tensor(
            cutlass.Float32,
            (sym_total_o, num_qo_heads),
            stride_order=(1, 0),
            assumed_align=16,
        )
        if with_lse
        else None
    )

    fake_k = cute.runtime.make_fake_tensor(
        in_ct,
        (sym_num_pages, num_kv_heads, num_tokens_per_page, head_dim),
        stride=(
            cute.sym_int(),
            num_tokens_per_page * head_dim,
            head_dim,
            1,
        ),
        assumed_align=16,
    )
    fake_v = cute.runtime.make_fake_tensor(
        in_ct,
        (sym_num_pages, num_kv_heads, num_tokens_per_page, head_dim),
        stride=(
            cute.sym_int(),
            num_tokens_per_page * head_dim,
            head_dim,
            1,
        ),
        assumed_align=16,
    )

    fake_seqlens_kv = make_fake_compact_tensor(Int32, (sym_seqlens,), assumed_align=4)
    fake_cu_seqlens_q = make_fake_compact_tensor(Int32, (sym_cu_q,), assumed_align=4)
    fake_skip_softmax_threshold = (
        make_fake_compact_tensor(cutlass.Float32, (sym_b,), assumed_align=4)
        if enable_skip_softmax
        else None
    )
    fake_block_tables = make_fake_compact_tensor(
        Int32,
        (sym_b, sym_m),
        stride_order=(1, 0),
        assumed_align=4,
    )
    fake_kv_tile_ranges = (
        make_fake_compact_tensor(
            Int32, (cute.sym_int(), 2), stride_order=(1, 0), assumed_align=4
        )
        if with_kv_tile_ranges
        else None
    )
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        fmha,
        fake_q,
        fake_k,
        fake_v,
        fake_o,
        fake_lse,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        fake_skip_softmax_threshold,
        stream_fake,
        fake_seqlens_kv,
        fake_cu_seqlens_q,
        fake_block_tables,
        None,
        cutlass.Int32(1),
        True,
        fake_kv_tile_ranges,
        options="--enable-tvm-ffi",
    )


@functools.cache
def compile_sm120_fmha_fp8_paged_kernel(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool,
    kv_tile: int,
    q_tile: int,
    num_tokens_per_page: int,
    device: torch.device,
    with_lse: bool = False,
    balanced_scheduler: bool = False,
    enable_skip_softmax: bool = False,
    with_kv_tile_ranges: bool = False,
    gqa_pack_size: int = 1,
):
    if balanced_scheduler and not is_causal:
        raise ValueError("balanced_scheduler=True requires is_causal=True")
    device = torch.device(device)
    _check_sm120(device)
    kernel_name = (
        f"paged_hnd_{_dtype_name(in_dtype)}_{_dtype_name(out_dtype)}"
        f"_hq{num_qo_heads}_hkv{num_kv_heads}_d{head_dim}"
        f"_causal{int(is_causal)}_kt{kv_tile}_qt{q_tile}"
        f"_page{num_tokens_per_page}_lse{int(with_lse)}"
        f"_balanced{int(balanced_scheduler)}"
        f"_skip{int(enable_skip_softmax)}"
        + ("_kvsplit" if with_kv_tile_ranges else "")
        + (f"_gqa{gqa_pack_size}" if gqa_pack_size > 1 else "")
    )
    return _load_or_compile_kernel(
        kernel_name,
        device,
        lambda: _compile_sm120_fmha_fp8_paged_kernel(
            in_dtype,
            out_dtype,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            is_causal,
            kv_tile,
            q_tile,
            num_tokens_per_page,
            with_lse,
            balanced_scheduler,
            enable_skip_softmax,
            with_kv_tile_ranges,
            gqa_pack_size,
        ),
    )


def _validate_lse(q: torch.Tensor, lse: Optional[torch.Tensor]) -> None:
    if lse is None:
        return
    expected_shape = (q.shape[0], q.shape[1])
    if tuple(lse.shape) != expected_shape:
        raise ValueError(
            f"lse must have shape {expected_shape}, got {tuple(lse.shape)}"
        )
    if lse.dtype != torch.float32:
        raise ValueError(f"lse must have dtype torch.float32, got {lse.dtype}")
    if lse.device != q.device:
        raise ValueError("lse and q must be on the same device")
    if not lse.is_contiguous():
        raise ValueError("lse must be contiguous")


def _prepare_skip_softmax_threshold(
    skip_softmax_threshold: Optional[Union[float, torch.Tensor]],
    q: torch.Tensor,
    batch_size: int,
) -> Optional[torch.Tensor]:
    if skip_softmax_threshold is None:
        return None
    if isinstance(skip_softmax_threshold, torch.Tensor):
        if skip_softmax_threshold.dtype != torch.float32:
            raise ValueError(
                "skip_softmax_threshold must have dtype torch.float32, got "
                f"{skip_softmax_threshold.dtype}"
            )
        if not skip_softmax_threshold.is_cuda:
            raise ValueError("skip_softmax_threshold must be a CUDA tensor")
        if skip_softmax_threshold.device != q.device:
            raise ValueError("skip_softmax_threshold and q must be on the same device")
        expected_shape = (batch_size,)
        if tuple(skip_softmax_threshold.shape) != expected_shape:
            raise ValueError(
                f"skip_softmax_threshold must have shape {expected_shape}, got "
                f"{tuple(skip_softmax_threshold.shape)}"
            )
        if not skip_softmax_threshold.is_contiguous():
            raise ValueError("skip_softmax_threshold must be contiguous")
        return skip_softmax_threshold

    try:
        value = float(skip_softmax_threshold)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "skip_softmax_threshold must be None, a Python float, or a torch.Tensor"
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"skip_softmax_threshold must be finite and >= 0; got {value!r}"
        )
    return torch.full((batch_size,), value, dtype=torch.float32, device=q.device)


def _validate_hnd_paged_pool(name: str, pool: torch.Tensor) -> None:
    if pool.ndim != 4:
        raise ValueError(
            f"{name} must have HND shape "
            f"(num_pages, Hkv, page_size, D), got {tuple(pool.shape)}"
        )
    _, num_heads, page_size, head_dim = pool.shape
    expected_inner_strides = (page_size * head_dim, head_dim, 1)
    min_page_stride = num_heads * page_size * head_dim
    if (
        tuple(pool.stride()[1:]) != expected_inner_strides
        or pool.stride(0) < min_page_stride
    ):
        raise ValueError(
            f"{name} must use HND storage with compact [Hkv, page_size, D] "
            "planes; a standalone pool or a K/V plane view from a combined "
            f"cache is supported, got strides {pool.stride()}"
        )


def sm120_fmha_fp8_paged_prefill(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    o: torch.Tensor,
    block_tables: torch.Tensor,
    seqlens_kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    max_seqlen_q: Optional[int] = None,
    kv_tile: Optional[int] = None,
    q_tile: Optional[int] = None,
    lse: Optional[torch.Tensor] = None,
    v_scale: Optional[float] = None,
    enable_pdl: bool = False,
    skip_softmax_threshold: Optional[Union[float, torch.Tensor]] = None,
    kv_tile_ranges: Optional[torch.Tensor] = None,
    gqa_pack_size: int = 1,
) -> None:
    """Run SM120 FP8 FMHA prefill with HND paged K/V cache."""
    _check_cutlass_dsl_version()
    from cutlass.cute.typing import Float32, Int32
    from sash.kernels.sm120_fmha_prefill_fp8_tma import SM120FusedMultiHeadAttentionFP8ForwardTMA

    _check_sm120(q.device)
    _validate_lse(o, lse)

    assert q.ndim == 3, f"q must be packed (total_q, Hq, D), got {q.shape}"
    _, Hq, D = q.shape

    _validate_hnd_paged_pool("k_pool", k_pool)
    _validate_hnd_paged_pool("v_pool", v_pool)
    if tuple(v_pool.shape) != tuple(k_pool.shape):
        raise ValueError(
            f"v_pool must have the same HND shape as k_pool, got "
            f"{v_pool.shape} and {k_pool.shape}"
        )
    if k_pool.dtype != q.dtype or v_pool.dtype != q.dtype:
        raise ValueError("q, k_pool, and v_pool must have the same FP8 dtype")
    if k_pool.device != q.device or v_pool.device != q.device:
        raise ValueError("q, k_pool, and v_pool must be on the same device")
    _, Hkv, page_size, D_k = k_pool.shape
    assert D_k == D, f"head_dim mismatch: q={D}, k_pool={D_k}"

    assert block_tables.ndim == 2, (
        f"block_tables must be (B, max_pages), got {block_tables.shape}"
    )
    B = block_tables.shape[0]
    threshold = _prepare_skip_softmax_threshold(skip_softmax_threshold, q, B)
    num_chunks = 1 if kv_tile_ranges is None else kv_tile_ranges.shape[0] // B
    if kv_tile_ranges is not None and tuple(kv_tile_ranges.shape) != (
        num_chunks * B,
        2,
    ):
        raise ValueError(
            f"kv_tile_ranges must have shape (num_chunks * {B}, 2), got {tuple(kv_tile_ranges.shape)}"
        )
    if o.shape[0] != q.shape[0] * num_chunks:
        raise ValueError(
            f"o must have {num_chunks} row(s) per Q token, got {o.shape[0]} rows for {q.shape[0]} tokens"
        )

    in_ct = _cutlass_dtype(q.dtype)
    out_ct = _cutlass_dtype(o.dtype)

    seqlens_kv_i32 = seqlens_kv.to(torch.int32)
    cu_seqlens_q_i32 = cu_seqlens_q.to(torch.int32)
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_seqlens_q_i32[1:] - cu_seqlens_q_i32[:-1]).max().item())
    kv_tile = kv_tile or SM120FusedMultiHeadAttentionFP8ForwardTMA.SEQ_KV_TILES[0]
    q_tile = q_tile or SM120FusedMultiHeadAttentionFP8ForwardTMA.SEQ_Q_TILES[0]

    if (
        not SM120FusedMultiHeadAttentionFP8ForwardTMA.can_implement_paged(
            in_ct,
            out_ct,
            q_shape=(B, 1, Hq, D),
            k_shape=(B, 1, Hkv, D),
            num_tokens_per_page=page_size,
            kv_tile=kv_tile,
            q_tile=q_tile,
        )
        or (Hq // Hkv) % gqa_pack_size != 0
        or q_tile % gqa_pack_size != 0
    ):
        raise RuntimeError(
            f"SM120 FP8 paged FMHA cannot implement config: "
            f"q={q.shape} k_pool={k_pool.shape} in={q.dtype} out={o.dtype} "
            f"page_size={page_size} kv_tile={kv_tile} q_tile={q_tile} "
            f"gqa_pack_size={gqa_pack_size}"
        )

    kernel_fn = compile_sm120_fmha_fp8_paged_kernel(
        in_dtype=q.dtype,
        out_dtype=o.dtype,
        num_qo_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        is_causal=is_causal,
        kv_tile=kv_tile,
        q_tile=q_tile,
        num_tokens_per_page=page_size,
        device=q.device,
        with_lse=lse is not None,
        balanced_scheduler=is_causal,
        enable_skip_softmax=threshold is not None,
        **({"with_kv_tile_ranges": True} if kv_tile_ranges is not None else {}),
        **({"gqa_pack_size": gqa_pack_size} if gqa_pack_size > 1 else {}),
    )

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    scale_log2 = Float32(sm_scale * math.log2(math.e))
    output_scale = Float32(1.0 if v_scale is None else float(v_scale))

    kernel_fn(
        q,
        k_pool,
        v_pool,
        o,
        lse,
        scale_log2,
        output_scale,
        threshold,
        seqlens_kv_i32,
        cu_seqlens_q_i32,
        block_tables,
        None,
        Int32(max_seqlen_q),
        enable_pdl,
        kv_tile_ranges,
    )


def _paged_kv_split_bounds(
    q_lens: list,
    kv_lens: list,
    num_qo_heads: int,
    causal: bool,
    tile: int,
    num_ctas_per_wave: int,
    fixed_split_tokens: int,
    max_chunks: int,
    gqa_pack_size: int = 1,
) -> Optional[list]:
    """K/V tile bounds per request and chunk, or ``None`` to run unsplit."""
    overhead = 4
    kv_tiles = [ceil_div(kv, tile) for kv in kv_lens]
    visible = [
        (kv - q) // tile if causal else t
        for q, kv, t in zip(q_lens, kv_lens, kv_tiles, strict=True)
    ]
    if fixed_split_tokens > 0:
        step = ceil_div(fixed_split_tokens, tile)
        cuts = [
            list(range(step, min(v, t - 1) + 1, step))
            for t, v in zip(kv_tiles, visible, strict=True)
        ]
        num_chunks = max(len(c) for c in cuts) + 1
        if num_chunks < 2:
            return None
        if num_chunks > max_chunks:
            raise ValueError(
                f"fixed_split_size needs {num_chunks} K/V chunks, but the float workspace buffer holds "
                f"the partial outputs of only {max_chunks}"
            )
        return [
            [0, *c, t] + [t] * (num_chunks - 1 - len(c))
            for c, t in zip(cuts, kv_tiles, strict=True)
        ]
    max_chunks = min([128, max_chunks] + [v + 1 for v in visible])
    if max_chunks < 2:
        return None
    q_tile_tokens = tile // gqa_pack_size
    ctas = [
        ceil_div(q, q_tile_tokens) * (num_qo_heads // gqa_pack_size) for q in q_lens
    ]
    longest_tiles = max(kv_tiles)
    longest_ctas = sum(
        c for c, t in zip(ctas, kv_tiles, strict=True) if t == longest_tiles
    )
    total_ctas = sum(ctas)
    total_work = sum(c * t for c, t in zip(ctas, kv_tiles, strict=True))

    def cost(n: int) -> float:
        waves = ceil_div(n * longest_ctas, num_ctas_per_wave)
        longest = waves * (ceil_div(longest_tiles, n) + overhead)
        return max(
            longest, (total_work + n * total_ctas * overhead) / num_ctas_per_wave
        )

    num_chunks = min(range(1, max_chunks + 1), key=cost)
    if num_chunks < 2:
        return None
    bounds = []
    for t, v in zip(kv_tiles, visible, strict=True):
        b = [0]
        for c in range(1, num_chunks):
            target = round(c * t / num_chunks)
            b.append(min(max(target, b[-1] + 1), v - (num_chunks - 1 - c)))
        b.append(t)
        bounds.append(b)
    return bounds


def _gqa_pack_size(num_qo_heads: int, num_kv_heads: int, q_tile: int) -> int:
    """Largest power of two dividing both the GQA group and ``q_tile``."""
    group = num_qo_heads // num_kv_heads
    return min(group & -group, q_tile)
