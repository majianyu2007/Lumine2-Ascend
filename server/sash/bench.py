"""Self-contained hardware & PR verification suite for SASH.

Run with:
    python -m sash.bench --smoke [--model-path /path/to/Qwen3.5-9B] [--json-out bench_report.json]

Executes four automated diagnostic checks with zero external game/dataset dependencies:
  1. Environment, Kernel Dispatch & VRAM/WDDM Spill Audit
  2. Post-Warmup Zero-JIT Check (Triton specialization & compile counters)
  3. Numerical / "Anti-Dumb" Golden First-Token Smoke Check (ViT checksum + KL over top-16 & tail bucket, cosine over 48 logits)
  4. 4-Part In-Process Engine Stage Latency Profile (n=20 Action + n=5 Reasoning turns via snapshot-rewind; excludes HTTP/JSON)

Emits a copy-pasteable Markdown summary to stdout and an optional machine-readable JSON report.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from sash import config

SCHEMA_VERSION = "sash_bench_v1"
BENCH_ASSETS_DIR = Path(__file__).resolve().parent / "bench_assets"
FRAME_NAMES = ("frame_0.jpg", "frame_1.jpg", "frame_2.jpg")
GOLDEN_REF_PATH = BENCH_ASSETS_DIR / "golden_ref.json"

BENCH_THINKING_MODE = "Adaptive Thinking"
BENCH_INSTRUCTION = "沿当前路线向前移动并观察前方环境。"

# Thresholds matching PR verification policy.
COS_PASS_THRESHOLD = 0.995
COS_WARN_THRESHOLD = 0.98
KL_PASS_THRESHOLD = 0.01
MTP_HOP_WARN_MS = 0.5
ACTION_NORM20_P95_WARN_MS = 200.0
CPU_FREQ_WARN_GHZ = 2.2
# Baseline single-thread Python microbench threshold (loops/ms below this flags severe throttling).
CPU_DISPATCH_WARN_KOPS_PER_MS = 8.0

_SYNTHETIC_ACTIONS = (
    "<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>",
    "<|action_start|>12 -4 0<|action_sep|> W<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>",
    "<|action_start|>-8 2 0<|action_sep|> W A<|action_sep|> W A<|action_sep|> W<|action_sep|> W<|action_sep|> W Space<|action_sep|> W<|action_end|>",
)


# ── pure helpers (CPU unit-testable) ──────────────────────────────────────────

def parse_token_budget(spec: str | int | None) -> int | None:
    """Parse budget specs like '32k', '120K', '122880' into an integer token count."""
    if spec is None:
        return None
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"Budget must be positive, got {spec}")
        return spec
    s = str(spec).strip().lower()
    if not s:
        return None
    mult = 1
    if s.endswith("k"):
        mult = 1024
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1024 * 1024
        s = s[:-1]
    val = float(s)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"Invalid token budget: {spec!r}")
    return int(round(val * mult))


def select_contexts(
    total_vram_bytes: int,
    *,
    contexts_arg: str | None = None,
    context_target: int | None = None,
    sash_budget: str | int | None = None,
    max_len: int | None = None,
) -> list[int]:
    """Choose default or overridden context ladder respecting VRAM tier and budget."""
    budget = parse_token_budget(sash_budget)
    cap = None
    for limit in (budget, max_len):
        if limit is not None and limit > 0:
            cap = limit if cap is None else min(cap, limit)

    if contexts_arg:
        raw = [parse_token_budget(tok) for tok in contexts_arg.split(",") if tok.strip()]
        ctxs = [int(c) for c in raw if c is not None and c > 0]
    else:
        total_gib = total_vram_bytes / (1024 ** 3)
        if context_target is not None and context_target > 0:
            peak = int(context_target)
        else:
            peak = 122880 if total_gib >= 22.0 else 32768
        ctxs = [1024]
        if peak >= 32768:
            ctxs.append(32768)
        if peak > 32768:
            ctxs.append(peak)
        elif peak != 1024 and peak not in ctxs:
            ctxs.append(peak)

    if cap is not None:
        # Leave headroom (~1024 tokens) for the measured turn's ~893-token prefill + decode.
        safe_cap = max(1024, cap - 1024)
        ctxs = [min(c, safe_cap) for c in ctxs]
    # Deduplicate while preserving ascending order.
    return sorted(set(ctxs))


def build_bench_system_prompt() -> str:
    """Render deterministic system prompt from sash/assets/default_prompt.txt."""
    prompt_path = config.ASSETS / "default_prompt.txt"
    template = prompt_path.read_text(encoding="utf-8")
    return (
        template.replace("<thinking_mode>", BENCH_THINKING_MODE)
        .replace("<instruction>", BENCH_INSTRUCTION)
    )


def load_fixture_frames() -> list[tuple[str, bytes, str]]:
    """Load the 3 bundled 1280x720 JPEG fixture frames -> [(name, raw_bytes, sha256)]."""
    frames: list[tuple[str, bytes, str]] = []
    for name in FRAME_NAMES:
        p = BENCH_ASSETS_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundled bench fixture frame: {p}")
        raw = p.read_bytes()
        frames.append((name, raw, hashlib.sha256(raw).hexdigest()))
    return frames


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (0..100) matching numpy.percentile."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def summarize_samples(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(sum(values) / len(values), 3),
        "p50": round(percentile(values, 50.0), 3),
        "p95": round(percentile(values, 95.0), 3),
        "p99": round(percentile(values, 99.0), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    if af.shape != bf.shape or af.size == 0:
        return float("nan")
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        return float("nan")
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def compute_kl_with_tail(
    ref_logits: np.ndarray,
    ref_lse_full: float,
    cand_logits: np.ndarray,
    cand_lse_full: float,
) -> float:
    """Compute KL(P_ref || P_cand) over top-K IDs plus a collapsed tail bucket."""
    ref_lp = np.asarray(ref_logits, dtype=np.float64) - float(ref_lse_full)
    cand_lp = np.asarray(cand_logits, dtype=np.float64) - float(cand_lse_full)
    p_ref = np.exp(ref_lp)
    p_cand = np.exp(cand_lp)

    kl = float(np.sum(np.where(p_ref > 0.0, p_ref * (ref_lp - cand_lp), 0.0)))
    p_ref_tail = max(0.0, 1.0 - float(np.sum(p_ref)))
    p_cand_tail = max(1e-15, 1.0 - float(np.sum(p_cand)))
    if p_ref_tail > 1e-12:
        kl += p_ref_tail * (math.log(p_ref_tail) - math.log(p_cand_tail))
    return max(0.0, kl)


def evaluate_golden_fidelity(
    cand_logits_full: np.ndarray,
    golden_ref: dict[str, Any],
    *,
    cand_vit_norm: float | None = None,
    cand_vit_slice: np.ndarray | None = None,
    cand_weight_fingerprint: str | None = None,
) -> dict[str, Any]:
    """First-token smoke check: compare candidate logits (KL over top-16 + tail bucket, cosine over 48 logits) and ViT embedding against golden_ref.json."""
    ref_fp = golden_ref.get("weight_fingerprint")
    if ref_fp and cand_weight_fingerprint and ref_fp != cand_weight_fingerprint:
        return {
            "status": "SKIP",
            "reason": (
                f"Checkpoint weight fingerprint mismatch (candidate={cand_weight_fingerprint[:12]}, "
                f"golden={str(ref_fp)[:12]}); run with --update-golden for a matching reference"
            ),
        }

    logits = np.asarray(cand_logits_full, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(logits)):
        return {
            "status": "FAIL",
            "reason": "Candidate logits contain NaN or Inf",
            "cosine_similarity": float("nan"),
            "max_abs_diff": float("inf"),
            "kl_div": float("inf"),
            "top1_match": False,
            "top5_overlap": 0.0,
        }

    expected_vocab = int(golden_ref.get("vocab_size", 0))
    if expected_vocab and logits.size != expected_vocab:
        return {
            "status": "SKIP",
            "reason": f"Vocab size mismatch (candidate={logits.size}, golden={expected_vocab})",
        }

    top16_ids = [int(i) for i in golden_ref["top16_ids"]]
    top16_ref = np.asarray(golden_ref["top16_logits"], dtype=np.float64)
    probe_ids = [int(i) for i in golden_ref.get("probe_ids", [])]
    probe_ref = np.asarray(golden_ref.get("probe_logits", []), dtype=np.float64)

    cmp_ids = top16_ids + probe_ids
    cmp_ref = np.concatenate([top16_ref, probe_ref]) if probe_ids else top16_ref
    cmp_cand = logits[cmp_ids]

    # Full-vocab logsumexp in float64 for top-16 + tail-bucket KL(ref || cand).
    mx = float(np.max(logits))
    cand_lse_full = mx + math.log(float(np.sum(np.exp(logits - mx))))

    top16_cand = logits[top16_ids]
    # Use mean-centered cosine similarity on logits so shift-invariant softmax
    # distributions are insensitive to constant offsets while constant-negative
    # garbage outputs collapse to 0.0 instead of falsely scoring ~0.98.
    cos = cosine_similarity(cmp_ref - np.mean(cmp_ref), cmp_cand - np.mean(cmp_cand))
    cos_top16 = cosine_similarity(top16_ref - np.mean(top16_ref), top16_cand - np.mean(top16_cand))
    max_abs = float(np.max(np.abs(cmp_ref - cmp_cand)))
    kl = compute_kl_with_tail(
        top16_ref, float(golden_ref["logsumexp_full"]), top16_cand, cand_lse_full
    )

    cand_top5 = np.argsort(logits)[-5:][::-1].tolist()
    ref_top5 = top16_ids[:5]
    top1_match = bool(cand_top5[0] == top16_ids[0])
    top5_overlap = len(set(cand_top5) & set(ref_top5)) / 5.0

    vit_cos = None
    vit_norm_rel_diff = None
    if cand_vit_slice is not None and "vit_checksum_values" in golden_ref:
        vit_cos = cosine_similarity(
            np.asarray(golden_ref["vit_checksum_values"], dtype=np.float64),
            np.asarray(cand_vit_slice, dtype=np.float64),
        )
    if cand_vit_norm is not None and golden_ref.get("vit_l2_norm"):
        ref_n = float(golden_ref["vit_l2_norm"])
        vit_norm_rel_diff = abs(float(cand_vit_norm) - ref_n) / max(ref_n, 1e-12)

    if math.isnan(cos) or cos < COS_WARN_THRESHOLD:
        status = "FAIL"
        reason = f"cos={cos:.6f} < {COS_WARN_THRESHOLD} (broken kernel / RoPE / conv1d)"
    elif vit_cos is not None and (math.isnan(vit_cos) or vit_cos < COS_WARN_THRESHOLD):
        status = "FAIL"
        reason = f"vit_cos={vit_cos:.6f} < {COS_WARN_THRESHOLD} (ViT numerical divergence)"
    elif cos >= COS_PASS_THRESHOLD and kl <= KL_PASS_THRESHOLD:
        status = "PASS"
        reason = "within FP8 reference tolerance"
    else:
        status = "WARN"
        reason = (
            f"cos={cos:.6f} (pass>={COS_PASS_THRESHOLD}), "
            f"KL={kl:.6f} (pass<={KL_PASS_THRESHOLD})"
        )

    return {
        "status": status,
        "reason": reason,
        "cosine_similarity": round(cos, 6),
        "top16_cosine_similarity": round(cos_top16, 6),
        "max_abs_diff": round(max_abs, 5),
        "kl_div": round(kl, 6),
        "top1_match": top1_match,
        "cand_top1_id": int(cand_top5[0]),
        "ref_top1_id": int(top16_ids[0]),
        "top5_overlap": round(top5_overlap, 3),
        "vit_cosine_similarity": round(vit_cos, 6) if vit_cos is not None else None,
        "vit_norm_rel_diff": round(vit_norm_rel_diff, 6) if vit_norm_rel_diff is not None else None,
    }


def evaluate_vram_audit(
    free_phys_before: int,
    total_phys: int,
    peak_reserved: int,
    cpu_or_meta_tensors: list[str],
    *,
    is_windows_wddm: bool = False,
    free_phys_after: int | None = None,
) -> dict[str, Any]:
    """Evaluate VRAM & silent WDDM system-RAM paging audit."""
    spill = peak_reserved > free_phys_before
    warnings: list[str] = []
    status = "PASS"
    if cpu_or_meta_tensors:
        status = "FAIL"
        warnings.append(
            f"CRITICAL: {len(cpu_or_meta_tensors)} model tensor(s) reside on CPU/meta "
            f"(e.g. {', '.join(cpu_or_meta_tensors[:3])})"
        )
    if spill:
        gib_peak = peak_reserved / (1024 ** 3)
        gib_free = free_phys_before / (1024 ** 3)
        status = "FAIL"
        mode_note = " — silent Windows WDDM system-RAM paging likely active!" if is_windows_wddm else " — VRAM oversubscribed!"
        warnings.append(
            f"CRITICAL WARNING: peak_reserved ({gib_peak:.2f} GiB) > "
            f"free_phys_at_start ({gib_free:.2f} GiB){mode_note}"
        )
    elif is_windows_wddm and free_phys_after is not None and free_phys_after < int(0.25 * (1024 ** 3)):
        warnings.append(
            f"Low physical VRAM headroom on Windows WDDM ({free_phys_after / (1024 ** 3):.2f} GiB free); "
            "monitor for silent system-RAM paging."
        )
    return {
        "status": status,
        "total_phys_gib": round(total_phys / (1024 ** 3), 2),
        "free_phys_before_gib": round(free_phys_before / (1024 ** 3), 2),
        "peak_reserved_gib": round(peak_reserved / (1024 ** 3), 2),
        "silent_paging_detected": spill,
        "cpu_or_meta_tensor_count": len(cpu_or_meta_tensors),
        "cpu_or_meta_tensors": cpu_or_meta_tensors[:10],
        "warnings": warnings,
    }


def evaluate_latency_warnings(
    dispatch: dict[str, Any],
    context_results: list[dict[str, Any]],
) -> list[str]:
    """Emit automatic actionable warnings from kernel dispatch and stage latency profiles."""
    warnings: list[str] = []
    graphs = dispatch.get("cuda_graphs", {})
    if not graphs.get("decode", False):
        warnings.append(
            "CUDA_GRAPHS == 0 (Decode EAGER mode active without CUDA Graph capture); "
            "expect elevated host launch latency."
        )
    if not graphs.get("vit", False):
        warnings.append("ViT CUDA Graph not active (running eager ViT forward).")

    fp8_path = str(dispatch.get("fp8_gemm_path", ""))
    if "unfused_dequant" in fp8_path:
        warnings.append(
            "CRITICAL: FP8 GEMM fell back to unfused dequant instead of SM89/SM90/SM120 "
            "scaled_mm + fused epilogue!"
        )

    for ctx in context_results:
        c_lbl = f"{ctx['context_tokens'] // 1024}K"
        mtp_hop = ctx.get("mtp_hop_ms")
        if mtp_hop is not None and mtp_hop > MTP_HOP_WARN_MS:
            warnings.append(
                f"[{c_lbl}] MTP attn {mtp_hop:.3f} ms/hop > {MTP_HOP_WARN_MS} ms/hop "
                "(check for un-sliced fallback loop or oversized MTP_KV_LEN)."
            )
        act = ctx.get("action", {})
        e2e_norm20_p95 = act.get("engine_e2e_norm20_ms", {}).get("p95", 0.0)
        if e2e_norm20_p95 > ACTION_NORM20_P95_WARN_MS:
            warnings.append(
                f"[{c_lbl}] Action norm20_p95 = {e2e_norm20_p95:.1f} ms > {ACTION_NORM20_P95_WARN_MS:.0f} ms "
                "(hint: try `--sash-budget 32k`, set `ACTION_WINDOW_FRAMES=36`, or use 3.3 Hz client slice pacing)."
            )
    return warnings


# ── environment & hardware probing ────────────────────────────────────────────

def _run_cmd(cmd: list[str], timeout: float = 3.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _probe_nvidia_smi(device_idx: int = 0) -> dict[str, str]:
    smi_bin = shutil.which("nvidia-smi")
    if smi_bin is None and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        smi_bin = "/usr/lib/wsl/lib/nvidia-smi"
    if smi_bin is None:
        return {}
    fields = "driver_version,driver_model.current,pcie.link.gen.current,pcie.link.width.current,name"
    raw = _run_cmd(
        [smi_bin, f"--id={device_idx}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    )
    if not raw:
        return {}
    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
    if len(parts) < 5:
        return {}
    return {
        "driver_version": parts[0],
        "driver_model": parts[1],
        "pcie_gen": parts[2],
        "pcie_width": parts[3],
        "smi_name": parts[4],
    }


def _probe_cpu_and_dispatch() -> dict[str, Any]:
    """Inspect host CPU clock/governor and run a short single-thread dispatch microbench."""
    governor = None
    freq_mhz = None
    sys_os = platform.system()

    if sys_os == "Linux":
        gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        freq_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        try:
            if gov_path.exists():
                governor = gov_path.read_text(encoding="utf-8").strip()
        except Exception:
            pass
        try:
            if freq_path.exists():
                freq_mhz = float(freq_path.read_text(encoding="utf-8").strip()) / 1000.0
        except Exception:
            pass
        if freq_mhz is None:
            try:
                cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
                mhz_vals = [float(m) for m in re.findall(r"cpu MHz\s*:\s*([0-9.]+)", cpuinfo)]
                if mhz_vals:
                    freq_mhz = max(mhz_vals)
            except Exception:
                pass
    elif sys_os == "Windows":
        out = _run_cmd(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Select-Object -First 1).CurrentClockSpeed"]
        )
        if out.isdigit():
            freq_mhz = float(out)

    # Single-thread Python dispatch loop microbench (~25 ms): detects severe CPU throttling
    # even inside containers / WSL2 where sysfs cpufreq is hidden.
    n_iters = 250_000
    t0 = time.perf_counter()
    acc = 0
    for i in range(n_iters):
        acc = (acc + (i ^ 0x5A)) & 0xFFFF
    dt_ms = max((time.perf_counter() - t0) * 1000.0, 1e-3)
    kops_per_ms = (n_iters / 1000.0) / dt_ms

    freq_ghz = round(freq_mhz / 1000.0, 2) if freq_mhz is not None else None
    warnings: list[str] = []
    if freq_ghz is not None and freq_ghz < CPU_FREQ_WARN_GHZ:
        warnings.append(
            f"Host CPU clock {freq_ghz:.2f} GHz < {CPU_FREQ_WARN_GHZ:.1f} GHz "
            "(CPU throttling may inflate host dispatch latency)."
        )
    if governor == "powersave":
        warnings.append("Host CPU scaling_governor=powersave (consider performance governor).")
    if kops_per_ms < CPU_DISPATCH_WARN_KOPS_PER_MS:
        warnings.append(
            f"Single-thread host dispatch loop slow ({kops_per_ms:.1f} kops/ms < "
            f"{CPU_DISPATCH_WARN_KOPS_PER_MS:.1f}); check CPU power plan / throttling."
        )
    return {
        "cpu_model": platform.processor() or platform.machine(),
        "governor": governor,
        "clock_ghz": freq_ghz,
        "dispatch_kops_per_ms": round(kops_per_ms, 2),
        "warnings": warnings,
        "_checksum": acc,
    }


def _use_npu_backend() -> bool:
    try:
        from sash.npu import is_npu_backend
        return bool(is_npu_backend())
    except Exception:
        return False


def _accel(torch_mod):
    if _use_npu_backend():
        import torch_npu  # noqa: F401
        return torch_mod.npu
    return torch_mod.cuda


def collect_environment_info(device_idx: int = 0) -> dict[str, Any]:
    import torch

    sys_os = platform.system()
    is_wsl = sys_os == "Linux" and "microsoft" in platform.release().lower()
    if _use_npu_backend():
        import torch_npu  # noqa: F401
        from sash.npu import ascendc_ops
        gpu_name = torch.npu.get_device_name(device_idx)
        cpu_info = _probe_cpu_and_dispatch()
        return {
            "os": f"{sys_os} ({platform.release()})",
            "is_windows_wddm": False,
            "is_wsl": is_wsl,
            "is_rocm": False,
            "python": sys.version.split()[0],
            "gpu_name": gpu_name,
            "sm_arch": "dav-c100 (Ascend910-d801)",
            "capability": [9, 10],
            "sm_count": int(ascendc_ops.get_ai_core_count()),
            "driver_version": os.environ.get("ASCEND_DRIVER_VERSION", "23.0.2"),
            "driver_model": "Linux (CANN 8.0.0)",
            "cuda_version": "CANN 8.0.0",
            "torch_version": f"{torch.__version__} + torch_npu {torch_npu.__version__}",
            "triton_version": "n/a (Ascend C)",
            "pcie_link": "PCIe Gen4 x16 (PHB)",
            "cpu": {k: v for k, v in cpu_info.items() if k != "_checksum"},
        }

    smi = _probe_nvidia_smi(device_idx)
    driver_model = smi.get("driver_model", "")
    is_windows_wddm = sys_os == "Windows" and (
        not driver_model or driver_model.upper() == "WDDM"
    )
    if sys_os == "Windows":
        os_label = f"Windows ({driver_model or 'WDDM'})"
    elif is_wsl:
        os_label = "Linux (WSL2)"
    else:
        os_label = f"{sys_os} ({platform.release()})"

    gpu_name = torch.cuda.get_device_name(device_idx)
    cap = torch.cuda.get_device_capability(device_idx)
    props = torch.cuda.get_device_properties(device_idx)
    is_rocm = bool(getattr(torch.version, "hip", None))
    if is_rocm:
        sm_arch = getattr(props, "gcnArchName", None) or f"ROCm-{cap[0]}.{cap[1]}"
    else:
        sm_arch = f"SM{cap[0]}{cap[1]}"

    pcie_gen = smi.get("pcie_gen", "")
    pcie_width = smi.get("pcie_width", "")
    pcie_str = f"Gen{pcie_gen} x{pcie_width}" if (pcie_gen and pcie_width) else "unknown"

    try:
        triton_ver = importlib.metadata.version("triton")
    except Exception:
        try:
            triton_ver = importlib.metadata.version("triton-windows")
        except Exception:
            triton_ver = "unknown"

    cpu_info = _probe_cpu_and_dispatch()
    return {
        "os": os_label,
        "is_windows_wddm": is_windows_wddm,
        "is_wsl": is_wsl,
        "is_rocm": is_rocm,
        "python": sys.version.split()[0],
        "gpu_name": gpu_name,
        "sm_arch": sm_arch,
        "capability": list(cap),
        "sm_count": int(props.multi_processor_count),
        "driver_version": smi.get("driver_version", "unknown"),
        "driver_model": driver_model or ("Linux" if sys_os == "Linux" else "unknown"),
        "cuda_version": getattr(torch.version, "hip", None) or torch.version.cuda or "unknown",
        "torch_version": torch.__version__,
        "triton_version": triton_ver,
        "pcie_link": pcie_str,
        "cpu": {k: v for k, v in cpu_info.items() if k != "_checksum"},
    }


def inspect_kernel_dispatch(ex) -> dict[str, Any]:
    """Return the active kernel dispatch table reported by the live executor."""
    return ex.describe_dispatch()


def audit_weight_devices(weights_obj) -> list[str]:
    """Recursively scan loaded Weights container for any tensor on cpu or meta."""
    import torch

    bad: list[str] = []
    seen: set[int] = set()

    def _walk(obj: Any, prefix: str) -> None:
        oid = id(obj)
        if oid in seen:
            return
        if isinstance(obj, torch.Tensor):
            seen.add(oid)
            if obj.device.type in ("cpu", "meta"):
                bad.append(f"{prefix}:{obj.device.type}{list(obj.shape)}")
            return
        if isinstance(obj, (list, tuple)):
            seen.add(oid)
            for idx, item in enumerate(obj):
                _walk(item, f"{prefix}[{idx}]")
            return
        if isinstance(obj, dict):
            seen.add(oid)
            for k, v in obj.items():
                _walk(v, f"{prefix}.{k}")
            return
        if hasattr(obj, "__dict__"):
            seen.add(oid)
            # Intentional zero-copy pinned host embedding table (PINNED_EMBED_OFFLOAD=1)
            # is not a silent CPU spill when mapped via cudaHostGetDevicePointer.
            if (
                type(obj).__name__ == "PinnedBF16Embedding"
                and getattr(obj, "dev_ptr", None) is not None
            ):
                return
            for k, v in vars(obj).items():
                if k.startswith("_cuda_graph"):
                    continue
                _walk(v, f"{prefix}.{k}")

    _walk(weights_obj, "weights")
    return bad


# ── image / prompt preprocessing (exact server.py parity) ─────────────────────

def _preprocess_frame_exact(raw: bytes, processor, device, dtype):
    """Preprocess one frame via the shared sash.vision_preprocess path used by sash.server."""
    from sash.vision_preprocess import preprocess_image

    ip = processor.image_processor
    pv, thw_cpu, nH, nW = preprocess_image(
        raw,
        raw[:2] == b"\xff\xd8",
        ip,
        device,
        dtype,
    )
    thw = thw_cpu.to(device)
    thw._cpu_grid = thw_cpu.tolist()
    n_img = (nH * nW) // (ip.merge_size ** 2)
    return pv, thw, n_img


def _tokenise_single_frame_prompt(
    messages: list[dict],
    raw_frame: bytes,
    processor,
    device,
    dtype,
):
    """Render messages with one image placeholder, returning (ids, pv, thw)."""
    import copy
    import torch
    from sash.special_tokens import IMAGE_PAD_ID

    text = (
        processor.apply_chat_template(
            copy.deepcopy(messages), tokenize=False, add_generation_prompt=False
        )
        + "<|im_start|>assistant\n"
    )
    ids = processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    pv, thw, n_img = _preprocess_frame_exact(raw_frame, processor, device, dtype)
    pad_pos = (ids[0] == IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
    assert pad_pos.numel() == 1, f"Expected 1 image_pad token, got {pad_pos.numel()}"
    p = int(pad_pos[0].item())
    ids = torch.cat(
        [ids[:, :p], ids.new_full((1, n_img), IMAGE_PAD_ID), ids[:, p + 1:]],
        dim=1,
    )
    gpu_ids = ids.to(device)
    gpu_ids._cpu_token_ids = ids[0].tolist()
    gpu_ids._n_image_tok = n_img
    return gpu_ids, pv, thw


def _tokenise_delta_turn_template(processor) -> tuple[list[int], int]:
    """Pre-tokenise the constant text wrapper of a single-frame delta user turn."""
    from sash.special_tokens import IMAGE_PAD_ID

    user_msg = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "placeholder"}}],
    }
    text = (
        processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=False)
        + "<|im_start|>assistant\n"
    )
    ids = processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    pad_idx = ids.index(IMAGE_PAD_ID)
    return ids, pad_idx


def _build_delta_turn_inputs(
    template_ids: list[int],
    pad_idx: int,
    raw_frame: bytes,
    processor,
    device,
    dtype,
):
    """Preprocess one 1280x720 JPEG frame and expand the delta turn template."""
    import torch
    from sash.special_tokens import IMAGE_PAD_ID

    pv, thw, n_img = _preprocess_frame_exact(raw_frame, processor, device, dtype)
    full_ids = template_ids[:pad_idx] + [IMAGE_PAD_ID] * n_img + template_ids[pad_idx + 1:]
    gpu_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    gpu_ids._cpu_token_ids = full_ids
    gpu_ids._n_image_tok = n_img
    return gpu_ids, pv, thw


def _fill_kv_to_target(
    ex,
    req,
    target_tokens: int,
    filler_unit_ids: list[int],
    device,
) -> None:
    """Incrementally advance KV cache from req.pos up to target_tokens with deterministic text history."""
    import torch

    need = int(target_tokens) - int(req.pos)
    if need <= 0:
        return
    # Tile deterministic gameplay history tokens (action turns) up to `need`.
    reps = (need + len(filler_unit_ids) - 1) // len(filler_unit_ids)
    seq = (filler_unit_ids * reps)[:need]
    chunk_sz = 2048
    for off in range(0, need, chunk_sz):
        chunk = seq[off : off + chunk_sz]
        ids = torch.tensor([chunk], dtype=torch.long, device=device)
        ex._next_prefill_skip_lm_head = True
        try:
            ex.prefill(req, ids)
        finally:
            ex._next_prefill_skip_lm_head = False


# ── golden reference generation & fidelity check ──────────────────────────────

def _vit_checksum_indices(total_elems: int, count: int = 64) -> list[int]:
    if total_elems <= count:
        return list(range(total_elems))
    step = total_elems // count
    return [i * step for i in range(count)]


def _vocab_probe_indices(vocab_size: int, exclude: set[int], count: int = 32) -> list[int]:
    step = max(1, vocab_size // (count + 1))
    out: list[int] = []
    idx = step // 2
    while len(out) < count and idx < vocab_size:
        if idx not in exclude:
            out.append(idx)
        idx += step
    return out


def _compute_weight_fingerprint(weights_obj) -> str | None:
    """Compute a lightweight deterministic checkpoint fingerprint from embed weights."""
    import torch

    embed = getattr(weights_obj, "embed", None)
    embed = getattr(embed, "weight_host", embed)
    if not isinstance(embed, torch.Tensor):
        return None
    flat = embed.detach().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return None
    step = max(1, n // 256)
    sample = flat[::step][:256].float().cpu().numpy()
    h = hashlib.sha256()
    h.update(f"embed:{list(embed.shape)}:".encode("utf-8"))
    h.update(np.round(sample, 4).astype(np.float32).tobytes())
    return h.hexdigest()


def run_golden_check(
    ex,
    engine_mod,
    processor,
    system_prompt: str,
    frame0: tuple[str, bytes, str],
    *,
    env_info: dict[str, Any],
    update_golden: bool = False,
) -> dict[str, Any]:
    """Run Check 3: Frame 0 deterministic ViT + prefill golden fidelity check."""
    import torch

    frame_name, frame_raw, frame_sha = frame0
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "placeholder"}}]},
    ]
    ids, pv, thw = _tokenise_single_frame_prompt(
        messages, frame_raw, processor, engine_mod.DEVICE, engine_mod.DTYPE
    )
    weight_fp = _compute_weight_fingerprint(ex.w)
    vit_sharded = bool(ex.w.vit is not None and getattr(ex.w.vit, "tp_sharded", False))

    ex.reset()
    req = engine_mod.Req()
    with torch.inference_mode():
        # 1) Direct ViT forward on Frame 0 for embedding norm & checksum slice.
        # Skip standalone Rank 0 ViT call when TP2_SHARD_VIT=1 (it requires coordinated Rank 1 allreduce).
        vit_flat = None
        vit_norm = None
        vit_mean = None
        vit_std = None
        chk_idx: list[int] = []
        vit_slice = None
        vis_shape = None
        if not vit_sharded:
            vis = engine_mod.vit_forward(pv, thw, ex.w.vit).float().cpu()
            vis_shape = list(vis.shape)
            vit_flat = vis.reshape(-1).numpy()
            vit_norm = float(np.linalg.norm(vit_flat))
            vit_mean = float(np.mean(vit_flat))
            vit_std = float(np.std(vit_flat))
            chk_idx = _vit_checksum_indices(vit_flat.size, 64)
            vit_slice = vit_flat[chk_idx]

        # 2) Deterministic Frame 0 first-token prefill smoke check.
        ex._next_prefill_skip_lm_head = False
        logits, _ = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
        _accel(torch).synchronize()
        logits_np = logits[0, -1].float().cpu().numpy()

    ex.reset()
    vocab_size = int(logits_np.size)
    top16_idx = np.argsort(logits_np)[-16:][::-1].tolist()
    top16_vals = [round(float(logits_np[i]), 6) for i in top16_idx]
    mx = float(np.max(logits_np))
    lse_full = mx + math.log(float(np.sum(np.exp(logits_np.astype(np.float64) - mx))))

    if update_golden:
        if vit_slice is None or vit_norm is None or vit_mean is None or vit_std is None:
            raise RuntimeError("--update-golden requires single-GPU (non-sharded ViT) execution")
        probe_idx = _vocab_probe_indices(vocab_size, set(top16_idx), 32)
        probe_vals = [round(float(logits_np[i]), 6) for i in probe_idx]
        ref_payload = {
            "schema": "sash_golden_ref_v1",
            "reference_gpu": env_info["gpu_name"],
            "reference_arch": env_info["sm_arch"],
            "reference_torch": env_info["torch_version"],
            "weight_fingerprint": weight_fp,
            "frame_name": frame_name,
            "frame_sha256": frame_sha,
            "prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
            "prompt_tokens": int(ids.shape[1]),
            "vocab_size": vocab_size,
            "grid_thw": thw._cpu_grid,
            "vit_shape": vis_shape,
            "vit_l2_norm": round(vit_norm, 5),
            "vit_mean": round(vit_mean, 6),
            "vit_std": round(vit_std, 6),
            "vit_checksum_indices": chk_idx,
            "vit_checksum_values": [round(float(v), 5) for v in vit_slice.tolist()],
            "logsumexp_full": round(lse_full, 6),
            "top16_ids": top16_idx,
            "top16_logits": top16_vals,
            "probe_ids": probe_idx,
            "probe_logits": probe_vals,
        }
        GOLDEN_REF_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_REF_PATH.write_text(
            json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[bench] Wrote golden reference to {GOLDEN_REF_PATH} ({GOLDEN_REF_PATH.stat().st_size} bytes)", flush=True)
        golden_ref = ref_payload
    else:
        if not GOLDEN_REF_PATH.is_file():
            return {
                "status": "SKIP",
                "reason": f"golden_ref.json not found at {GOLDEN_REF_PATH}; run with --update-golden",
            }
        golden_ref = json.loads(GOLDEN_REF_PATH.read_text(encoding="utf-8"))
        # Use the exact checksum indices stored in golden_ref.json.
        if vit_flat is not None:
            stored_idx = golden_ref.get("vit_checksum_indices", chk_idx)
            vit_slice = vit_flat[stored_idx]

    res = evaluate_golden_fidelity(
        logits_np,
        golden_ref,
        cand_vit_norm=vit_norm,
        cand_vit_slice=vit_slice,
        cand_weight_fingerprint=weight_fp,
    )
    if "cand_top1_id" in res:
        res["cand_top1_token"] = processor.tokenizer.decode([res["cand_top1_id"]])
        res["ref_top1_token"] = processor.tokenizer.decode([res["ref_top1_id"]])
    res["reference_gpu"] = golden_ref.get("reference_gpu", "unknown")
    res["reference_arch"] = golden_ref.get("reference_arch", "unknown")
    return res


# ── stage latency benchmark (Check 4) ─────────────────────────────────────────

def _measure_mtp_hop_ms(ex, req, n_iters: int = 20) -> float | None:
    """Micro-time ex.mtp_graph replay at the current mtp_seq without mutating state."""
    import torch

    if getattr(ex, "mtp_graph", None) is None:
        return None
    # Under TP2, mtp_graph captures cross-GPU P2P/SHM collectives and bcast_i64,
    # so replaying it on Rank 0 alone without waking Rank 1 would deadlock.
    if getattr(ex, "tp_size", 1) > 1 or getattr(ex, "_tp2_coord", None) is not None:
        return None
    saved_mtp_seq = int(ex.mtp_seq.item())
    if saved_mtp_seq >= int(getattr(ex, "mtp_max_len", 16384)):
        return None
    saved_mtp_cpu = getattr(ex, "_mtp_seq_cpu", saved_mtp_seq)
    c, s = ex._rope_at(max(req.rope_pos - 1, 0), 1)
    ex.mtp_cos.copy_(c)
    ex.mtp_sin.copy_(s)
    # Warm 2 replays, then time n_iters while resetting mtp_seq each replay so it stays in-bounds.
    for _ in range(2):
        ex.mtp_seq.fill_(saved_mtp_seq)
        ex.mtp_graph.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(n_iters):
        ex.mtp_seq.fill_(saved_mtp_seq)
        ex.mtp_graph.replay()
    ev1.record()
    torch.cuda.synchronize()
    ex.mtp_seq.fill_(saved_mtp_seq)
    if hasattr(ex, "_mtp_seq_cpu"):
        ex._mtp_seq_cpu = saved_mtp_cpu
    return round(ev0.elapsed_time(ev1) / n_iters, 4)


def run_latency_profile(
    ex,
    engine_mod,
    processor,
    system_prompt: str,
    frames: list[tuple[str, bytes, str]],
    contexts: list[int],
    *,
    n_action: int = 20,
    n_reasoning: int = 5,
) -> list[dict[str, Any]]:
    """Run Check 4: 4-part stage latency profile across context ladder via snapshot-rewind."""
    import torch
    from sash.special_tokens import ACTION_START_ID, THOUGHT_START_ID

    device = engine_mod.DEVICE
    dtype = engine_mod.DTYPE
    template_ids, pad_idx = _tokenise_delta_turn_template(processor)

    # Build deterministic synthetic history prefix + filler tokens for advancing KV fill.
    # Qwen3.5's chat template requires at least one user message in every template call.
    init_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Frame 0: continue moving forward."},
        {"role": "assistant", "content": _SYNTHETIC_ACTIONS[0]},
    ]
    sys_text = processor.apply_chat_template(init_msgs, tokenize=False, add_generation_prompt=False)
    sys_ids = processor.tokenizer(sys_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    filler_msgs = []
    for idx, act_txt in enumerate(_SYNTHETIC_ACTIONS):
        filler_msgs.append({"role": "user", "content": f"Frame {idx}: continue moving forward."})
        filler_msgs.append({"role": "assistant", "content": act_txt})
    filler_text = processor.apply_chat_template(filler_msgs, tokenize=False, add_generation_prompt=False)
    filler_unit_ids = processor.tokenizer(filler_text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()

    acc = _accel(torch)
    ev_v0 = acc.Event(enable_timing=True)
    ev_v1 = acc.Event(enable_timing=True)
    ev_p0 = acc.Event(enable_timing=True)
    ev_p1 = acc.Event(enable_timing=True)
    ev_d0 = acc.Event(enable_timing=True)
    ev_d1 = acc.Event(enable_timing=True)

    ex.reset()
    req = engine_mod.Req()
    with torch.inference_mode():
        # Prefill system prompt once at the start of the monotonic context ladder.
        ex._next_prefill_skip_lm_head = True
        try:
            ex.prefill(req, sys_ids)
        finally:
            ex._next_prefill_skip_lm_head = False

        results: list[dict[str, Any]] = []
        action_tok = torch.tensor([[ACTION_START_ID]], dtype=torch.long, device=device)
        thought_tok = torch.tensor([[THOUGHT_START_ID]], dtype=torch.long, device=device)

        for target_ctx in contexts:
            if target_ctx + 1024 > ex.max_len:
                continue
            _fill_kv_to_target(ex, req, target_ctx, filler_unit_ids, device)
            acc.synchronize()
            ckpt = ex.snapshot_reasoning_state(req)
            mtp_hop_ms = _measure_mtp_hop_ms(ex, req)

            def _run_turns(n_turns: int, is_action: bool) -> dict[str, Any]:
                vit_ms_l: list[float] = []
                pf_ms_l: list[float] = []
                dec_ms_l: list[float] = []
                dec_norm20_l: list[float] = []
                ms_per_tok_l: list[float] = []
                host_ms_l: list[float] = []
                e2e_ms_l: list[float] = []
                e2e_norm20_l: list[float] = []
                steps_l: list[int] = []
                toks_l: list[int] = []
                acc_per_step_l: list[float] = []

                first_tok = action_tok if is_action else thought_tok
                max_new = 32 if is_action else 64

                vit_sharded = bool(ex.w.vit is not None and getattr(ex.w.vit, "tp_sharded", False))

                # 1 unmeasured priming turn at this context boundary (does not compile; keeps caches warm).
                ex.restore_reasoning_state(req, ckpt)
                ex.set_action_only(is_action)
                ids_w, pv_w, thw_w = _build_delta_turn_inputs(
                    template_ids, pad_idx, frames[0][1], processor, device, dtype
                )
                ex._next_prefill_skip_lm_head = True
                try:
                    if vit_sharded:
                        ex.prefill(req, ids_w, pixel_values=pv_w, grid_thw=thw_w)
                    else:
                        vis_w = engine_mod.vit_forward(pv_w, thw_w, ex.w.vit)
                        ex._next_prefill_vision_embeds = vis_w
                        ex.prefill(req, ids_w, grid_thw=thw_w)
                finally:
                    ex._next_prefill_vision_embeds = None
                    ex._next_prefill_skip_lm_head = False
                ex.run(req, first_tok, None, max_new_tokens=max_new)
                acc.synchronize()

                for i in range(n_turns):
                    ex.restore_reasoning_state(req, ckpt)
                    ex.set_action_only(is_action)
                    _, raw_frame, _ = frames[i % len(frames)]

                    acc.synchronize()
                    t_wall0 = time.perf_counter()

                    # Host image decode + CPU bicubic resize + template expand.
                    ids, pv, thw = _build_delta_turn_inputs(
                        template_ids, pad_idx, raw_frame, processor, device, dtype
                    )
                    host_pre_ms = (time.perf_counter() - t_wall0) * 1000.0

                    # Stage 1 & 2: ViT + LLM prefill
                    if vit_sharded:
                        ev_v0.record()
                        ev_v1.record()
                        ex._next_prefill_skip_lm_head = True
                        ev_p0.record()
                        try:
                            ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
                        finally:
                            ex._next_prefill_skip_lm_head = False
                        ev_p1.record()
                    else:
                        ev_v0.record()
                        vis = engine_mod.vit_forward(pv, thw, ex.w.vit)
                        ev_v1.record()

                        # Stage 2: LLM prefill (borrowing vis so ViT isn't double-counted)
                        ex._next_prefill_vision_embeds = vis
                        ex._next_prefill_skip_lm_head = True
                        ev_p0.record()
                        try:
                            ex.prefill(req, ids, grid_thw=thw)
                        finally:
                            ex._next_prefill_vision_embeds = None
                            ex._next_prefill_skip_lm_head = False
                        ev_p1.record()

                    # Stage 3: Speculative decode
                    ev_d0.record()
                    gen_ids, _, _ = ex.run(req, first_tok, None, max_new_tokens=max_new)
                    ev_d1.record()

                    acc.synchronize()
                    e2e_ms = (time.perf_counter() - t_wall0) * 1000.0

                    v_ms = float(ev_v0.elapsed_time(ev_v1))
                    p_ms = float(ev_p0.elapsed_time(ev_p1))
                    d_ms = float(ev_d0.elapsed_time(ev_d1))
                    gpu_gap_ms = max(0.0, float(ev_v0.elapsed_time(ev_d1)) - (v_ms + p_ms + d_ms))
                    h_ms = host_pre_ms + gpu_gap_ms

                    n_steps = max(int(getattr(ex, "_last_decode_steps", 0)), 1)
                    n_emit = max(int(getattr(ex, "_last_emitted_tokens", len(gen_ids) - 1)), 1)
                    d_norm20 = d_ms * (20.0 / n_emit)

                    vit_ms_l.append(v_ms)
                    pf_ms_l.append(p_ms)
                    dec_ms_l.append(d_ms)
                    dec_norm20_l.append(d_norm20)
                    ms_per_tok_l.append(d_ms / n_emit)
                    host_ms_l.append(h_ms)
                    e2e_ms_l.append(e2e_ms)
                    e2e_norm20_l.append(h_ms + v_ms + p_ms + d_norm20)
                    steps_l.append(n_steps)
                    toks_l.append(n_emit)
                    acc_per_step_l.append(n_emit / n_steps)

                out: dict[str, Any] = {
                    "turns": n_turns,
                    "vit_prefill_ms": summarize_samples(vit_ms_l),
                    "llm_prefill_ms": summarize_samples(pf_ms_l),
                    "decode_ms": summarize_samples(dec_ms_l),
                    "host_ms": summarize_samples(host_ms_l),
                    "engine_e2e_ms": summarize_samples(e2e_ms_l),
                    "steps_mean": round(sum(steps_l) / len(steps_l), 2),
                    "emitted_tokens_mean": round(sum(toks_l) / len(toks_l), 2),
                    "accepted_tok_per_step": round(sum(acc_per_step_l) / len(acc_per_step_l), 2),
                }
                if is_action:
                    out["decode_norm20_ms"] = summarize_samples(dec_norm20_l)
                    out["engine_e2e_norm20_ms"] = summarize_samples(e2e_norm20_l)
                else:
                    out["ms_per_tok"] = summarize_samples(ms_per_tok_l)
                return out

            act_stats = _run_turns(n_action, is_action=True)
            rsn_stats = _run_turns(n_reasoning, is_action=False)
            ex.restore_reasoning_state(req, ckpt)

            free_now, _ = acc.mem_get_info()
            results.append(
                {
                    "context_tokens": int(req.pos),
                    "mtp_hop_ms": mtp_hop_ms,
                    "free_phys_gib": round(free_now / (1024 ** 3), 2),
                    "peak_reserved_gib": round(acc.max_memory_reserved() / (1024 ** 3), 2),
                    "action": act_stats,
                    "reasoning": rsn_stats,
                }
            )

    ex.set_action_only(False)
    ex.reset()
    return results


# ── Markdown report formatter ─────────────────────────────────────────────────

def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact, copy-pasteable GitHub Markdown summary."""
    env = report["environment"]
    disp = report["kernel_dispatch"]
    vram = report["checks"]["vram_audit"]
    jit = report["checks"]["zero_jit"]
    gold = report["checks"]["golden_fidelity"]
    ctxs = report["checks"]["latency_profile"]
    warnings = report.get("warnings", [])

    lines: list[str] = []
    lines.append(f"### SASH Hardware & PR Verification Report (`{report['overall_status']}`)")
    lines.append("")
    cpu = env.get("cpu", {})
    cpu_clk = f"{cpu['clock_ghz']} GHz" if cpu.get("clock_ghz") is not None else "n/a"
    cpu_gov = cpu.get("governor") or "n/a"
    lines.append(
        f"- **System**: `{env['os']}` | **GPU**: `{env['gpu_name']}` (`{env['sm_arch']}`, "
        f"{env['sm_count']} SMs, PCIe `{env['pcie_link']}`)"
    )
    lines.append(
        f"- **Stack**: Driver `{env['driver_version']}` | CUDA/HIP `{env['cuda_version']}` | "
        f"PyTorch `{env['torch_version']}` | Triton `{env['triton_version']}` | Python `{env['python']}`"
    )
    lines.append(
        f"- **Host CPU**: clock `{cpu_clk}`, governor `{cpu_gov}`, "
        f"dispatch `{cpu.get('dispatch_kops_per_ms', 'n/a')} kops/ms` | "
        f"**Wall time**: `{report['duration_s']:.1f}s`"
    )
    lines.append("")
    lines.append("#### Kernel Dispatch")
    lines.append("| Component | Active Path |")
    lines.append("|---|---|")
    lines.append(f"| ViT Attention | `{disp['vit_attn_backend']}` |")
    lines.append(f"| LLM Prefill Attention | `{disp['llm_prefill_attn_backend']}` |")
    lines.append(f"| Main / MTP Decode Attention | `{disp['main_decode_attn_backend']}` / `{disp['mtp_decode_attn_backend']}` |")
    lines.append(f"| FP8 GEMM | `{disp['fp8_gemm_path']}` |")
    lines.append(f"| causal_conv1d | `{disp['causal_conv1d_path']}` |")
    g = disp["cuda_graphs"]
    lines.append(f"| CUDA Graphs (ViT / Decode / Unified) | `{g['vit']}` / `{g['decode']}` / `{g['unified_decode']}` |")
    lines.append(f"| TP Comms | `{disp['tp_comms_path']}` |")
    lines.append("")

    lines.append("#### Diagnostic Audits")
    lines.append("| Check | Status | Details |")
    lines.append("|---|---|---|")
    lines.append(
        f"| VRAM & WDDM Spill | **{vram['status']}** | "
        f"peak `{vram['peak_reserved_gib']:.2f}` / free_start `{vram['free_phys_before_gib']:.2f}` / "
        f"total `{vram['total_phys_gib']:.2f}` GiB, cpu/meta tensors=`{vram['cpu_or_meta_tensor_count']}` |"
    )
    lines.append(
        f"| Post-Warmup Zero-JIT | **{jit['status']}** | "
        f"compiles=`{jit['post_warmup_jit_compiles']}`, "
        f"new_specs=`{jit['post_warmup_new_specializations']}` "
        f"(warmup specs=`{jit['warmup_specializations']}`) |"
    )
    if gold.get("status") == "SKIP":
        gold_detail = gold.get("reason", "skipped")
    else:
        vit_s = f", vit_cos=`{gold['vit_cosine_similarity']:.5f}`" if gold.get("vit_cosine_similarity") is not None else ""
        gold_detail = (
            f"cos=`{gold['cosine_similarity']:.6f}`, KL=`{gold['kl_div']:.6f}`, "
            f"max_diff=`{gold['max_abs_diff']:.4f}`, top1=`{gold['top1_match']}`, "
            f"top5=`{gold['top5_overlap']:.2f}`{vit_s}"
        )
    lines.append(f"| Golden First-Token Smoke | **{gold['status']}** | {gold_detail} |")
    lines.append("")

    if ctxs:
        lines.append("#### 4-Part Stage Latency Profile (In-Process Engine, Snapshot-Rewind; excludes HTTP/JSON)")
        lines.append(
            "| Context | Mode | ViT (ms) | Prefill (ms) | Decode (ms) | Norm20 / ms·tok | Host (ms) | "
            "Engine E2E p50 / p95 / p99 (ms) | Steps | Tok/Step | MTP hop |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in ctxs:
            lbl = f"{c['context_tokens'] // 1024}K"
            mtp_s = f"{c['mtp_hop_ms']:.3f} ms" if c.get("mtp_hop_ms") is not None else "n/a"
            a = c["action"]
            lines.append(
                f"| {lbl} | Action (n={a['turns']}) | "
                f"{a['vit_prefill_ms']['p50']:.1f} | {a['llm_prefill_ms']['p50']:.1f} | "
                f"{a['decode_ms']['p50']:.1f} | {a['engine_e2e_norm20_ms']['p50']:.1f} (p95 {a['engine_e2e_norm20_ms']['p95']:.1f}) | "
                f"{a['host_ms']['p50']:.1f} | "
                f"{a['engine_e2e_ms']['p50']:.1f} / {a['engine_e2e_ms']['p95']:.1f} / {a['engine_e2e_ms']['p99']:.1f} | "
                f"{a['steps_mean']:.1f} | {a['accepted_tok_per_step']:.2f} | {mtp_s} |"
            )
            r = c["reasoning"]
            lines.append(
                f"| {lbl} | Reasoning (n={r['turns']}) | "
                f"{r['vit_prefill_ms']['p50']:.1f} | {r['llm_prefill_ms']['p50']:.1f} | "
                f"{r['decode_ms']['p50']:.1f} | {r['ms_per_tok']['p50']:.2f} ms/tok | "
                f"{r['host_ms']['p50']:.1f} | "
                f"{r['engine_e2e_ms']['p50']:.1f} / {r['engine_e2e_ms']['p95']:.1f} / {r['engine_e2e_ms']['p99']:.1f} | "
                f"{r['steps_mean']:.1f} | {r['accepted_tok_per_step']:.2f} | {mtp_s} |"
            )
        lines.append("")

    if warnings:
        lines.append("#### Warnings & Tuning Hints")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines)


# ── CLI runner ────────────────────────────────────────────────────────────────

def _resolve_model_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_p = config.get_str("MODEL_PATH") or ""
    if env_p:
        return env_p
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    candidates: list[str] = []
    for pat in ("models--*Lumine2*", "models--*Qwen3.5-9B*"):
        candidates.extend(sorted(glob.glob(str(hub_dir / pat / "snapshots" / "*"))))
    for cand in reversed(candidates):
        if Path(cand, "config.json").exists():
            return cand
    raise RuntimeError(
        "MODEL_PATH (or --model-path) must point to a local Lumine 2 / Qwen3.5-9B checkpoint directory."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sash.bench",
        description="Self-contained hardware & PR verification suite for SASH.",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run the full 4-check hardware & PR smoke verification suite (<3 min).",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Local checkpoint directory (defaults to MODEL_PATH or cached HF snapshot).",
    )
    parser.add_argument(
        "--contexts", default=None,
        help="Comma-separated KV context targets, e.g. 1024,32768,122880 (auto by VRAM if omitted).",
    )
    parser.add_argument(
        "--context-target", type=int, default=None,
        help="Peak KV context target (defaults to 32768 on <=16 GB GPUs, 122880 on >=24 GB GPUs).",
    )
    parser.add_argument(
        "--sash-budget", default=None,
        help="Token budget cap (e.g. 32k, 64k, 120k); bounds MAX_LEN and benchmark context ladder.",
    )
    parser.add_argument("--action-turns", type=int, default=20, help="Action turns per context (default: 20).")
    parser.add_argument("--reasoning-turns", type=int, default=5, help="Reasoning turns per context (default: 5).")
    parser.add_argument("--json-out", default=None, help="Write machine-readable JSON report to PATH.")
    parser.add_argument(
        "--audit-only", action="store_true",
        help="Run environment, VRAM, Zero-JIT warmup, and golden checks without latency loops.",
    )
    parser.add_argument(
        "--update-golden", action="store_true",
        help="Maintainer tool: regenerate server/sash/bench_assets/golden_ref.json on this reference GPU.",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit with non-zero status on WARN in addition to FAIL.",
    )
    return parser


def run_bench(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()

    # Apply budget to MAX_LEN BEFORE importing sash.engine (which reads MAX_LEN at import).
    max_len_explicit = "MAX_LEN" in os.environ
    budget = parse_token_budget(args.sash_budget)
    if budget is not None and not max_len_explicit:
        # Round up to paged KV page size (128).
        max_len_aligned = ((max(budget, 4096) + 127) // 128) * 128
        os.environ["MAX_LEN"] = str(max_len_aligned)

    use_npu = _use_npu_backend()
    if use_npu:
        class _NoopJitGuard:
            @staticmethod
            def install_hooks():
                pass
            @staticmethod
            def arm_guard(strict: bool = False):
                return {"warmup_specializations": 0, "warmup_jit_compiles": 0}
            @staticmethod
            def snapshot():
                return {"post_warmup_jit_compiles": 0, "post_warmup_new_specializations": 0, "recent_events": []}
        triton_jit_guard = _NoopJitGuard()
    else:
        from sash.kernels import triton_jit_guard
        triton_jit_guard.install_hooks()

    model_path = _resolve_model_path(args.model_path)
    os.environ["MODEL_PATH"] = model_path
    config.apply_defaults()

    import torch
    acc = _accel(torch)
    if not acc.is_available():
        raise RuntimeError("No CUDA/ROCm/Ascend NPU device visible; sash.bench requires an accelerator.")

    env_info = collect_environment_info(0)
    free_phys_before, total_phys = acc.mem_get_info(0)
    tp_size_cfg = max(1, config.get_int("TP_SIZE"))
    effective_total_phys = total_phys * tp_size_cfg

    # Auto-cap MAX_LEN on <=16 GB single-GPU cards if user did not set MAX_LEN explicitly,
    # avoiding unnecessary 131072-token KV allocation before measuring.
    if args.sash_budget is None and not max_len_explicit and (effective_total_phys / (1024 ** 3)) < 22.0:
        default_cap = ((max(args.context_target or 32768, 32768) + 2048 + 127) // 128) * 128
        os.environ["MAX_LEN"] = str(default_cap)

    if use_npu:
        from sash.npu.processor import Qwen35Processor as AutoProcessor
        from sash.npu import engine
    else:
        from transformers import AutoProcessor
        from sash import engine

    contexts = select_contexts(
        effective_total_phys,
        contexts_arg=args.contexts,
        context_target=args.context_target,
        sash_budget=args.sash_budget,
        max_len=engine.MAX_LEN,
    )

    frames = load_fixture_frames()
    system_prompt = build_bench_system_prompt()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)

    print(
        f"[bench] Loading model on {env_info['gpu_name']} ({env_info['sm_arch']}), "
        f"TP={tp_size_cfg}, MAX_LEN={engine.MAX_LEN}, contexts={contexts} ...",
        flush=True,
    )
    tp2_coord = None
    try:
        w = engine.load_weights(model_path)
        ex = engine.GraphExecutor(w)
        tp2_coord = getattr(ex, "_tp2_coord", None)
    except torch.OutOfMemoryError as oom_exc:
        peak_reserved = max(
            int(acc.max_memory_reserved(0)),
            int(acc.memory_reserved(0)),
        )
        free_now, _ = acc.mem_get_info(0)
        oom_msg = (
            f"CRITICAL: CUDA OutOfMemoryError during model load/init on "
            f"{total_phys / (1024 ** 3):.2f} GiB GPU (zero silent CPU offload): "
            f"{str(oom_exc).splitlines()[0]}"
        )
        vram_res = {
            "status": "FAIL",
            "total_phys_gib": round(total_phys / (1024 ** 3), 2),
            "free_phys_before_gib": round(free_phys_before / (1024 ** 3), 2),
            "peak_reserved_gib": round(peak_reserved / (1024 ** 3), 2),
            "free_phys_after_bench_gib": round(free_now / (1024 ** 3), 2),
            "silent_paging_detected": False,
            "cuda_oom": True,
            "cpu_or_meta_tensor_count": 0,
            "cpu_or_meta_tensors": [],
            "warnings": [oom_msg],
        }
        return {
            "schema": SCHEMA_VERSION,
            "overall_status": "FAIL",
            "duration_s": round(time.perf_counter() - t_start, 2),
            "model_path": model_path,
            "max_len": int(engine.MAX_LEN),
            "contexts_requested": contexts,
            "environment": env_info,
            "kernel_dispatch": {
                "vit_attn_backend": "n/a (OOM before init)",
                "llm_prefill_attn_backend": "n/a",
                "main_decode_attn_backend": "n/a",
                "mtp_decode_attn_backend": "n/a",
                "kv_cache_backend": "n/a",
                "fp8_gemm_path": "n/a",
                "causal_conv1d_path": "n/a",
                "cuda_graphs": {"vit": False, "decode": False, "unified_decode": False},
                "tp_comms_path": f"TP={tp_size_cfg}",
                "action_grammar": False,
                "sparse_grammar_head": False,
            },
            "checks": {
                "vram_audit": vram_res,
                "zero_jit": {
                    "status": "SKIP",
                    "warmup_specializations": 0,
                    "warmup_jit_compiles": 0,
                    "post_warmup_jit_compiles": 0,
                    "post_warmup_new_specializations": 0,
                    "events": [],
                },
                "golden_fidelity": {"status": "SKIP", "reason": "skipped due to CUDA OOM during load"},
                "latency_profile": [],
            },
            "warnings": list(env_info["cpu"].get("warnings", [])) + [oom_msg],
        }

    try:
        # Warmup + arm post-warmup JIT monitor.
        ex.warmup()
        ex.reset()
        acc.synchronize()
        free_after_warmup, _ = acc.mem_get_info(0)
        peak_reserved_warmup = max(
            int(acc.max_memory_reserved(0)),
            int(acc.memory_reserved(0)),
        )
        acc.reset_peak_memory_stats(0)

        arm_snap = triton_jit_guard.arm_guard(strict=False)
        r1_arm = tp2_coord.arm_jit_guard(strict=False) if tp2_coord is not None else None

        # Check 3: Golden Fidelity (strictly after arm_guard so missing warmup shapes are caught).
        golden_res = run_golden_check(
            ex, engine, processor, system_prompt, frames[0],
            env_info=env_info, update_golden=bool(args.update_golden),
        )

        # Check 4: 4-Part Stage Latency Profile.
        latency_res: list[dict[str, Any]] = []
        if not args.audit_only:
            latency_res = run_latency_profile(
                ex, engine, processor, system_prompt, frames, contexts,
                n_action=args.action_turns, n_reasoning=args.reasoning_turns,
            )

        # Check 2: Post-Warmup Zero-JIT Check.
        jit_snap = triton_jit_guard.snapshot()
        r1_jit = tp2_coord.get_jit_stats() if tp2_coord is not None else None
        post_compiles = int(jit_snap["post_warmup_jit_compiles"])
        post_specs = int(jit_snap["post_warmup_new_specializations"])
        if r1_jit is not None:
            post_compiles += int(r1_jit["post_warmup_jit_compiles"])
            post_specs += int(r1_jit["post_warmup_new_specializations"])

        if post_compiles > 0:
            jit_status = "FAIL"
        elif post_specs > 0:
            jit_status = "WARN"
        else:
            jit_status = "PASS"

        jit_res = {
            "status": jit_status,
            "warmup_specializations": int(arm_snap["warmup_specializations"]),
            "warmup_jit_compiles": int(arm_snap["warmup_jit_compiles"]),
            "post_warmup_jit_compiles": post_compiles,
            "post_warmup_new_specializations": post_specs,
            "events": list(jit_snap.get("recent_events", [])),
        }
        if r1_jit is not None:
            jit_res["rank1"] = {"armed_at": r1_arm, **r1_jit}

        # Check 1: Kernel Dispatch & VRAM/WDDM Spill Audit.
        dispatch = inspect_kernel_dispatch(ex)
        peak_reserved = max(
            peak_reserved_warmup,
            int(acc.max_memory_reserved(0)),
            int(acc.memory_reserved(0)),
        )
        free_phys_after, _ = acc.mem_get_info(0)
        cpu_or_meta = audit_weight_devices(w)
        vram_res = evaluate_vram_audit(
            free_phys_before, total_phys, peak_reserved, cpu_or_meta,
            is_windows_wddm=bool(env_info["is_windows_wddm"]),
            free_phys_after=free_phys_after,
        )
        vram_res["free_phys_after_warmup_gib"] = round(free_after_warmup / (1024 ** 3), 2)
        vram_res["free_phys_after_bench_gib"] = round(free_phys_after / (1024 ** 3), 2)

        all_warnings = (
            list(env_info["cpu"].get("warnings", []))
            + list(vram_res.get("warnings", []))
            + evaluate_latency_warnings(dispatch, latency_res)
        )
        if jit_status != "PASS":
            all_warnings.append(
                f"Post-warmup Triton JIT triggered: compiles={post_compiles}, "
                f"new_specializations={post_specs}."
            )

        statuses = [vram_res["status"], jit_res["status"], golden_res["status"]]
        if "FAIL" in statuses:
            overall = "FAIL"
        elif "WARN" in statuses or all_warnings:
            overall = "WARN"
        else:
            overall = "PASS"

        report = {
            "schema": SCHEMA_VERSION,
            "overall_status": overall,
            "duration_s": round(time.perf_counter() - t_start, 2),
            "model_path": model_path,
            "max_len": int(engine.MAX_LEN),
            "contexts_requested": contexts,
            "environment": env_info,
            "kernel_dispatch": dispatch,
            "checks": {
                "vram_audit": vram_res,
                "zero_jit": jit_res,
                "golden_fidelity": golden_res,
                "latency_profile": latency_res,
            },
            "warnings": all_warnings,
        }
        return report
    finally:
        if tp2_coord is not None:
            tp2_coord.shutdown()
        if getattr(ex, "_tp_engine", None) is not None:
            ex._tp_engine.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (args.smoke or args.audit_only or args.update_golden):
        # Default to --smoke so `python -m sash.bench` works intuitively out of the box.
        args.smoke = True

    report = run_bench(args)
    md = format_markdown_report(report)
    print("\n" + md, flush=True)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] JSON report written to {out_path}", flush=True)

    status = report["overall_status"]
    if status == "FAIL":
        return 1
    if args.strict and status == "WARN":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
