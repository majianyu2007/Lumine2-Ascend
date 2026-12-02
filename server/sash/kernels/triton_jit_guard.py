"""Runtime monitor and strict post-warmup guard for Triton JIT specializations.

Tracks every in-process Triton specialization resolution (`JITFunction._do_compile`)
and `triton.compiler.compile` invocation—even when `TRITON_CACHE_DIR` already
holds precompiled PTX/cubin artifacts on disk—while adding zero overhead to
steady-state in-memory `kernel_cache` hits.
"""
from __future__ import annotations

from collections import deque
import sys
import threading
import time
from typing import Any
from sash import config


class _GuardState:
    """Thread-safe singleton state for Triton specialization monitoring."""

    def __init__(self, maxlen: int = 64) -> None:
        self.lock = threading.Lock()
        self.tls = threading.local()
        self.hooks_installed = False
        self.orig_do_compile = None
        self.orig_compiler_compile = None
        self.prev_listener = None
        self.prev_jit_cache_hook = None
        self.prev_jit_post_compile_hook = None
        self.seen_specializations: set[tuple[str, str]] = set()
        self.armed = False
        self.strict = False
        self.t0 = time.monotonic()
        self.warmup_specializations = 0
        self.warmup_jit_compiles = 0
        self.new_specializations_post_warmup = 0
        self.ptxas_compiles_post_warmup = 0
        self.events: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.event_seq = 0


_STATE = _GuardState()


def _strict_env_enabled() -> bool:
    return config.get_bool("STRICT_NO_POST_WARMUP_JIT")


def _format_attr_tags(attr_val: Any) -> str:
    if not attr_val:
        return ""
    tags: list[str] = []
    for item in attr_val:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            name, val = item[0], item[1]
            if name == "tt.divisibility":
                tags.append(f":{val}")
            elif name == "tt.equal_to":
                tags.append(f"={val}")
            else:
                tags.append(f"[{name}={val}]")
        else:
            tags.append(f"[{item}]")
    return "".join(tags)


def format_specialization_key(
    jit_fn: Any,
    key: Any,
    signature: dict[str, str],
    device: Any,
    constexprs: dict[Any, Any],
    options: Any,
    attrs: dict[Any, Any],
) -> str:
    """Format a deterministic, human-readable key for a Triton specialization."""
    param_names = list(getattr(jit_fn, "arg_names", None) or signature.keys())
    key_spec = key[1] if isinstance(key, (tuple, list)) and len(key) >= 2 else ()
    const_map: dict[int, Any] = {}
    for k, v in (constexprs or {}).items():
        if isinstance(k, tuple) and len(k) == 1 and isinstance(k[0], int):
            const_map[k[0]] = v
        elif isinstance(k, int):
            const_map[k] = v
    attr_map: dict[int, Any] = {}
    for k, v in (attrs or {}).items():
        if isinstance(k, tuple) and len(k) == 1 and isinstance(k[0], int):
            attr_map[k[0]] = v
        elif isinstance(k, int):
            attr_map[k] = v

    parts: list[str] = []
    for idx, name in enumerate(param_names):
        if idx in const_map:
            parts.append(f"{name}={const_map[idx]!r}")
            continue
        dtype = signature.get(name, "?")
        tag = _format_attr_tags(attr_map.get(idx))
        if not tag and isinstance(key_spec, (tuple, list)) and idx < len(key_spec):
            ks = key_spec[idx]
            if isinstance(ks, (tuple, list)) and len(ks) >= 2 and ks[1]:
                tag = f":{ks[1]}" if ks[1] != "D" else ":16"
        parts.append(f"{name}:{dtype}{tag}")

    n_warps = getattr(options, "num_warps", None)
    n_stages = getattr(options, "num_stages", None)
    n_ctas = getattr(options, "num_ctas", None)
    return f"{','.join(parts)}|warps={n_warps},stages={n_stages},ctas={n_ctas},dev={device}"


def _compilation_listener(
    *,
    src: Any = None,
    metadata: dict[str, Any] | None = None,
    metadata_group: dict[str, str] | None = None,
    times: Any = None,
    cache_hit: bool = False,
    **extra: Any,
) -> None:
    _STATE.tls.last_cache_hit = bool(cache_hit)
    prev = _STATE.prev_listener
    if callable(prev):
        prev(
            src=src,
            metadata=metadata,
            metadata_group=metadata_group,
            times=times,
            cache_hit=cache_hit,
            **extra,
        )


def record_specialization(
    kernel_name: str,
    specialization_key: str,
    *,
    was_disk_hit: bool = False,
) -> None:
    """Record a Triton specialization resolution and enforce strict guard if armed."""
    pair = (kernel_name, specialization_key)
    raise_msg: str | None = None
    warn_msg: str | None = None

    with _STATE.lock:
        is_first_in_process = pair not in _STATE.seen_specializations
        _STATE.seen_specializations.add(pair)

        if not _STATE.armed:
            if is_first_in_process:
                _STATE.warmup_specializations += 1
            if not was_disk_hit:
                _STATE.warmup_jit_compiles += 1
            return

        if is_first_in_process:
            _STATE.new_specializations_post_warmup += 1
        if not was_disk_hit:
            _STATE.ptxas_compiles_post_warmup += 1

        if is_first_in_process or not was_disk_hit:
            _STATE.event_seq += 1
            entry = {
                "seq": _STATE.event_seq,
                "ts_ms": round((time.monotonic() - _STATE.t0) * 1000.0, 3),
                "phase": "post_warmup",
                "kernel": kernel_name,
                "specialization_key": specialization_key,
                "was_disk_hit": bool(was_disk_hit),
            }
            _STATE.events.append(entry)
            msg = (
                f"Post-warmup Triton specialization triggered: "
                f"kernel={kernel_name} specialization_key={specialization_key} "
                f"was_disk_hit={bool(was_disk_hit)}"
            )
            warn_msg = f"[triton_jit_guard] WARNING: {msg}"
            if _STATE.strict:
                raise_msg = msg

    if warn_msg is not None:
        print(warn_msg, file=sys.stderr, flush=True)
    if raise_msg is not None:
        raise RuntimeError(raise_msg)


def _install_on_triton() -> bool:
    try:
        import triton
        import triton.compiler as t_compiler
        import triton.compiler.compiler as t_compiler_mod
        import triton.runtime.jit as t_jit
    except ImportError:
        return False

    has_do_compile = hasattr(t_jit.JITFunction, "_do_compile")
    orig_do_compile = (
        (_STATE.orig_do_compile or t_jit.JITFunction._do_compile)
        if has_do_compile
        else None
    )
    orig_compile = _STATE.orig_compiler_compile or t_compiler_mod.compile
    _STATE.orig_do_compile = orig_do_compile
    _STATE.orig_compiler_compile = orig_compile

    if hasattr(triton, "knobs") and hasattr(triton.knobs, "compilation"):
        comp_knobs = triton.knobs.compilation
        if getattr(comp_knobs, "listener", None) is not _compilation_listener:
            _STATE.prev_listener = getattr(comp_knobs, "listener", None)
            comp_knobs.listener = _compilation_listener

    def _compile_wrapper(src, *args, **kwargs):
        prev_hit = getattr(_STATE.tls, "last_cache_hit", None)
        _STATE.tls.last_cache_hit = None
        try:
            return orig_compile(src, *args, **kwargs)
        except BaseException:
            _STATE.tls.in_jit_run_compile = False
            raise
        finally:
            depth = getattr(_STATE.tls, "in_jit_do_compile", 0)
            in_jit_run = getattr(_STATE.tls, "in_jit_run_compile", False)
            detected_hit = getattr(_STATE.tls, "last_cache_hit", None)
            if depth == 0 and not in_jit_run:
                src_name = getattr(src, "name", None) or type(src).__name__
                src_hash = src.hash() if callable(getattr(src, "hash", None)) else "direct"
                was_hit = bool(detected_hit) if detected_hit is not None else False
                _STATE.tls.last_cache_hit = prev_hit
                record_specialization(
                    f"triton.compiler.compile:{src_name}",
                    f"hash={src_hash}",
                    was_disk_hit=was_hit,
                )
            elif detected_hit is None and prev_hit is not None:
                _STATE.tls.last_cache_hit = prev_hit

    def _do_compile_wrapper(self, key, signature, device, constexprs, options, attrs, warmup):
        depth = getattr(_STATE.tls, "in_jit_do_compile", 0)
        _STATE.tls.in_jit_do_compile = depth + 1
        _STATE.tls.last_cache_hit = None
        try:
            compiled = orig_do_compile(self, key, signature, device, constexprs, options, attrs, warmup)
        finally:
            _STATE.tls.in_jit_do_compile = depth

        was_disk_hit = getattr(_STATE.tls, "last_cache_hit", None) is True
        mod = getattr(self.fn, "__module__", "") or "?"
        qual = getattr(self.fn, "__qualname__", None) or getattr(self.fn, "__name__", "?")
        kernel_name = f"{mod}.{qual}"
        spec_key = format_specialization_key(self, key, signature, device, constexprs, options, attrs)
        record_specialization(kernel_name, spec_key, was_disk_hit=was_disk_hit)
        return compiled

    def _jit_cache_hook_wrapper(*args, **kwargs):
        _STATE.tls.in_jit_run_compile = True
        _STATE.tls.last_cache_hit = None
        prev = _STATE.prev_jit_cache_hook
        if callable(prev):
            res = prev(*args, **kwargs)
            if res:
                _STATE.tls.in_jit_run_compile = False
            return res
        return False

    def _jit_post_compile_hook_wrapper(*args, **kwargs):
        _STATE.tls.in_jit_run_compile = False
        was_disk_hit = getattr(_STATE.tls, "last_cache_hit", None) is True
        prev = _STATE.prev_jit_post_compile_hook
        if callable(prev):
            prev(*args, **kwargs)

        fn_info = kwargs.get("fn")
        cinfo = kwargs.get("compile") or {}
        jit_fn = getattr(fn_info, "fn", fn_info)
        mod = getattr(fn_info, "module", None) or getattr(getattr(jit_fn, "fn", None), "__module__", "") or "?"
        qual = getattr(fn_info, "name", None) or getattr(getattr(jit_fn, "fn", None), "__qualname__", "?")
        kernel_name = f"{mod}.{qual}"

        class _Opts:
            num_warps = cinfo.get("num_warps")
            num_stages = cinfo.get("num_stages")
            num_ctas = cinfo.get("num_ctas")

        configs = cinfo.get("configs") or []
        attrs = configs[0] if configs else {}
        spec_key = format_specialization_key(
            jit_fn,
            cinfo.get("key", kwargs.get("key")),
            cinfo.get("signature") or {},
            cinfo.get("device"),
            cinfo.get("constants") or {},
            _Opts,
            attrs,
        )
        record_specialization(kernel_name, spec_key, was_disk_hit=was_disk_hit)

    if t_compiler_mod.compile is not _compile_wrapper:
        t_compiler_mod.compile = _compile_wrapper
    if getattr(t_compiler, "compile", None) is not _compile_wrapper:
        t_compiler.compile = _compile_wrapper
    if has_do_compile:
        if t_jit.JITFunction._do_compile is not _do_compile_wrapper:
            t_jit.JITFunction._do_compile = _do_compile_wrapper
    elif hasattr(triton, "knobs") and hasattr(triton.knobs, "runtime"):
        rt_knobs = triton.knobs.runtime
        if getattr(rt_knobs, "jit_cache_hook", None) is not _jit_cache_hook_wrapper:
            prev_ch = getattr(rt_knobs, "jit_cache_hook", None)
            if getattr(prev_ch, "__name__", "") != "_jit_cache_hook_wrapper":
                _STATE.prev_jit_cache_hook = prev_ch
            rt_knobs.jit_cache_hook = _jit_cache_hook_wrapper
        if getattr(rt_knobs, "jit_post_compile_hook", None) is not _jit_post_compile_hook_wrapper:
            prev_ph = getattr(rt_knobs, "jit_post_compile_hook", None)
            if getattr(prev_ph, "__name__", "") != "_jit_post_compile_hook_wrapper":
                _STATE.prev_jit_post_compile_hook = prev_ph
            rt_knobs.jit_post_compile_hook = _jit_post_compile_hook_wrapper
    return True


def install_hooks() -> bool:
    """Idempotently install Triton JIT compilation and specialization hooks."""
    with _STATE.lock:
        ok = _install_on_triton()
        _STATE.hooks_installed = ok
        return ok


def arm_guard(strict: bool | None = None) -> dict[str, Any]:
    """Arm post-warmup specialization tracking (and optional fail-fast RuntimeError)."""
    install_hooks()
    strict_val = _strict_env_enabled() if strict is None else bool(strict)
    with _STATE.lock:
        _STATE.armed = True
        _STATE.strict = strict_val
        _STATE.new_specializations_post_warmup = 0
        _STATE.ptxas_compiles_post_warmup = 0
        _STATE.events.clear()
        return _snapshot_locked()


def reset_guard(*, clear_seen: bool = False) -> None:
    """Reset guard counters and optionally clear seen specializations (for tests)."""
    with _STATE.lock:
        _STATE.armed = False
        _STATE.strict = False
        _STATE.warmup_specializations = 0
        _STATE.warmup_jit_compiles = 0
        _STATE.new_specializations_post_warmup = 0
        _STATE.ptxas_compiles_post_warmup = 0
        _STATE.events.clear()
        _STATE.event_seq = 0
        if clear_seen:
            _STATE.seen_specializations.clear()


def _snapshot_locked() -> dict[str, Any]:
    return {
        "hooks_installed": _STATE.hooks_installed,
        "armed": _STATE.armed,
        "strict": _STATE.strict,
        "strict_no_post_warmup_jit": _STATE.strict,
        "warmup_specializations": _STATE.warmup_specializations,
        "warmup_jit_compiles": _STATE.warmup_jit_compiles,
        "new_specializations_post_warmup": _STATE.new_specializations_post_warmup,
        "ptxas_compiles_post_warmup": _STATE.ptxas_compiles_post_warmup,
        "post_warmup_new_specializations": _STATE.new_specializations_post_warmup,
        "post_warmup_jit_compiles": _STATE.ptxas_compiles_post_warmup,
        "post_warmup_jit_events": list(_STATE.events),
        "event_seq": _STATE.event_seq,
    }


def snapshot() -> dict[str, Any]:
    """Return a consistent snapshot of warmup and post-warmup JIT counters."""
    with _STATE.lock:
        return _snapshot_locked()


def health_fields() -> dict[str, Any]:
    """Return `/health` JSON telemetry fields for post-warmup JIT monitoring."""
    with _STATE.lock:
        return {
            "post_warmup_jit_compiles": _STATE.ptxas_compiles_post_warmup,
            "post_warmup_new_specializations": _STATE.new_specializations_post_warmup,
            "post_warmup_jit_events": list(_STATE.events),
            "warmup_specializations": _STATE.warmup_specializations,
            "warmup_jit_compiles": _STATE.warmup_jit_compiles,
            "strict_no_post_warmup_jit": _STATE.strict,
        }


def delta_fields(prev_snap: dict[str, Any] | None) -> dict[str, Any]:
    """Return per-event log fields only when post-warmup specializations/compiles increased."""
    with _STATE.lock:
        if prev_snap is None:
            new_sp = _STATE.new_specializations_post_warmup
            new_cmp = _STATE.ptxas_compiles_post_warmup
            prev_seq = 0
        else:
            new_sp = _STATE.new_specializations_post_warmup - int(
                prev_snap.get("post_warmup_new_specializations", 0)
            )
            new_cmp = _STATE.ptxas_compiles_post_warmup - int(
                prev_snap.get("post_warmup_jit_compiles", 0)
            )
            prev_seq = int(prev_snap.get("event_seq", 0))
        if new_sp <= 0 and new_cmp <= 0:
            return {}
        recent = [e for e in _STATE.events if int(e.get("seq", 0)) > prev_seq]
        return {
            "post_warmup_jit_compiles": _STATE.ptxas_compiles_post_warmup,
            "post_warmup_new_specializations": _STATE.new_specializations_post_warmup,
            "post_warmup_jit_events": recent or list(_STATE.events),
        }


install_hooks()
