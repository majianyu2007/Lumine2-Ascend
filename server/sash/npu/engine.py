"""Native Huawei Ascend 910 (d801 / dav-c100) Inference Engine for Lumine 2 / Qwen3.5-9B.

Implements the complete SASH GraphExecutor contract on Ascend 910 using pure
PyTorch + torch_npu with FRACTAL_NZ FP16 weights, npu_rms_norm, npu_rotary_mul,
chunked WY Gated DeltaNet prefill, BNSD FP16 GQA KV cache, MTP T=4 speculative
decoding with exact rejection sampling and rollback, and ~475-row sparse action
grammar projection.

Architecture preserves tp_rank / tp_size weight-sharding hooks so multi-card TP
can be layered on cleanly when additional NPUs are mounted later.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.nn.functional as F
import torch_npu

from sash import config
from sash import special_tokens as st
from sash.protocol.action_only import FORBIDDEN_IDS
from sash.npu import ops, ascendc_ops
from sash.npu.grammar import (
    NpuActionGrammar,
    apply_top_p_probs,
    apply_top_p_probs_cpu,
    make_npu_grammar,
    sample_from_probs,
    sample_from_probs_cpu,
)


# ── Configuration & Model Geometry ───────────────────────────────────────────

MODEL_PATH: str = config.get_str("MODEL_PATH") or ""
DEVICE: str = os.environ.get("ASCEND_DEVICE", "npu:0")
DTYPE: torch.dtype = torch.float16

ATTENTION_BACKEND: str = "ascend_bnsd_fp16"
FUSED_DECODE_NSPLIT: int = 1
MTP_ROLLBACK: bool = config.get_bool("MTP_ROLLBACK")
MTP_LOCAL_PREFILL: bool = config.get_bool("MTP_LOCAL_PREFILL")
MTP_LOCAL_MAX_CHUNK: int = config.get_int("MTP_LOCAL_MAX_CHUNK")
MTP_KV_LEN: int = config.get_int("MTP_KV_LEN")
MTP_REASONING_TEMPERATURE: float = config.get_float("MTP_REASONING_TEMPERATURE")
MTP_ACTION_TEMPERATURE: float = config.get_float("MTP_ACTION_TEMPERATURE")
PHASE_ADAPTIVE_DRAFT: bool = config.get_bool("PHASE_ADAPTIVE_DRAFT")
DRAFT_VOCAB_PATH: str = config.get_str("DRAFT_VOCAB") or ""
REASONING_DRAFT_VOCAB_PATH: str = config.get_str("REASONING_DRAFT_VOCAB") or ""
USE_MTP: bool = os.environ.get("ASCEND_USE_MTP", "1").strip().lower() not in ("0", "false", "off", "no")
GDN_CHUNK_SIZE: int = int(os.environ.get("ASCEND_GDN_CHUNK", "128"))
if os.environ.get("ASCEND_JIT_COMPILE", "0").strip().lower() in ("0", "false", "off", "no"):
    torch.npu.set_compile_mode(jit_compile=False)
PREFILL_CHUNK: int = int(os.environ.get("ASCEND_PREFILL_CHUNK", "2048"))

TP_SIZE: int = config.get_int("TP_SIZE")
TP_RANK: int = config.get_int("TP_RANK")

VIT_THETA: float = 10000.0
MROPE_SECTION: list[int] = [11, 11, 10]


def _load_geometry(model_path: str) -> dict:
    if not model_path or not (Path(model_path) / "config.json").is_file():
        return dict(
            HIDDEN=4096, INTER=12288, VOCAB=248320, N_LAYERS=32,
            ATTN_LAYERS={3, 7, 11, 15, 19, 23, 27, 31},
            Q_HEADS=16, KV_HEADS=4, HEAD_DIM=256, ROT_DIMS=64,
            DN_KEY_HEADS=16, DN_VAL_HEADS=32, DN_DIM=128, DN_CONV=4,
            ROPE_THETA=10_000_000.0, MODEL_MAX_POS=262144,
        )
    cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    lm = cfg.get("text_config", cfg)
    layer_types = lm.get("layer_types") or []
    attn_layers = {i for i, lt in enumerate(layer_types) if lt == "full_attention"}
    rope = lm.get("rope_parameters") or {}
    partial_rot = float(lm.get("partial_rotary_factor", rope.get("partial_rotary_factor", 0.25)))
    return dict(
        HIDDEN=int(lm["hidden_size"]),
        INTER=int(lm["intermediate_size"]),
        VOCAB=int(lm["vocab_size"]),
        N_LAYERS=int(lm["num_hidden_layers"]),
        ATTN_LAYERS=attn_layers,
        Q_HEADS=int(lm["num_attention_heads"]),
        KV_HEADS=int(lm["num_key_value_heads"]),
        HEAD_DIM=int(lm["head_dim"]),
        ROT_DIMS=int(round(lm["head_dim"] * partial_rot)),
        DN_KEY_HEADS=int(lm["linear_num_key_heads"]),
        DN_VAL_HEADS=int(lm["linear_num_value_heads"]),
        DN_DIM=int(lm["linear_key_head_dim"]),
        DN_CONV=int(lm["linear_conv_kernel_dim"]),
        ROPE_THETA=float(rope.get("rope_theta", 10_000_000.0)),
        MODEL_MAX_POS=int(lm.get("max_position_embeddings", 262144)),
    )


_geo = _load_geometry(MODEL_PATH)
HIDDEN: int = _geo["HIDDEN"]
INTER: int = _geo["INTER"]
VOCAB: int = _geo["VOCAB"]
N_LAYERS: int = _geo["N_LAYERS"]
ATTN_LAYERS: set[int] = _geo["ATTN_LAYERS"]
Q_HEADS: int = _geo["Q_HEADS"]
KV_HEADS: int = _geo["KV_HEADS"]
HEAD_DIM: int = _geo["HEAD_DIM"]
ROT_DIMS: int = _geo["ROT_DIMS"]
DN_KEY_HEADS: int = _geo["DN_KEY_HEADS"]
DN_VAL_HEADS: int = _geo["DN_VAL_HEADS"]
DN_DIM: int = _geo["DN_DIM"]
DN_CONV: int = _geo["DN_CONV"]
LOCAL_Q_HEADS: int = Q_HEADS // TP_SIZE
LOCAL_KV_HEADS: int = KV_HEADS // TP_SIZE
LOCAL_DN_KEY_HEADS: int = DN_KEY_HEADS // TP_SIZE
LOCAL_DN_VAL_HEADS: int = DN_VAL_HEADS // TP_SIZE
ROPE_THETA: float = _geo["ROPE_THETA"]
TRAIN_LEN: int = config.get_int("TRAIN_LEN")
MAX_LEN: int = config.get_int("MAX_LEN")


def _ntk_theta(max_pos: int) -> float:
    if max_pos <= TRAIN_LEN:
        return ROPE_THETA
    scale = max_pos / TRAIN_LEN
    return ROPE_THETA * (scale ** (ROT_DIMS / (ROT_DIMS - 2)))


RUNTIME_THETA: float = _ntk_theta(MAX_LEN)


def _gumbel_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Sample from categorical(logits) using Gumbel-max trick (compatible with server.py)."""
    u = torch.empty_like(logits, dtype=torch.float32).uniform_(1e-7, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    return (logits.float() + g).argmax(dim=-1)


# ── M-RoPE helpers ───────────────────────────────────────────────────────────

def build_rope(T: int, offset: int = 0, device: str | torch.device = DEVICE) -> tuple[torch.Tensor, torch.Tensor]:
    half = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(offset, offset + T, device=device, dtype=torch.float32)
    freqs = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)
    return freqs.cos().to(DTYPE), freqs.sin().to(DTYPE)


def build_rope_mrope(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    device = position_ids.device
    half = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
    freqs_t = freqs[0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        length = MROPE_SECTION[dim] * 3
        idx = list(range(offset, length, 3))
        freqs_t[:, idx] = freqs[dim][:, idx]
    full = torch.cat([freqs_t, freqs_t], dim=-1)
    return full.cos().to(DTYPE), full.sin().to(DTYPE)


def compute_prefill_position_ids(
    input_ids: torch.Tensor,
    grid_thw: torch.Tensor | None,
    start_pos: int,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    ids_list = getattr(input_ids, "_cpu_token_ids", None)
    if ids_list is None:
        ids_list = input_ids[0].tolist()
    T = len(ids_list)
    cpu_grid = getattr(grid_thw, "_cpu_grid", None) if grid_thw is not None else None
    if cpu_grid is None and grid_thw is not None:
        cpu_grid = grid_thw.tolist()
    img_iter = iter(cpu_grid or [])

    pos_cpu = torch.zeros(3, T, dtype=torch.long)
    i, cur = 0, int(start_pos)
    while i < T:
        if ids_list[i] == st.VISION_START_ID:
            pos_cpu[:, i] = cur
            cur += 1
            i += 1
            thw = next(img_iter)
            t_t, t_h, t_w = int(thw[0]), int(thw[1]) // spatial_merge_size, int(thw[2]) // spatial_merge_size
            n_vis = t_t * t_h * t_w
            pos_cpu[0, i : i + n_vis] = cur
            h_pos = torch.arange(t_h, dtype=torch.long).repeat_interleave(t_w).repeat(t_t) + cur
            w_pos = torch.arange(t_w, dtype=torch.long).repeat(t_h * t_t) + cur
            pos_cpu[1, i : i + n_vis] = h_pos
            pos_cpu[2, i : i + n_vis] = w_pos
            i += n_vis
            cur += max(t_h, t_w)
        else:
            pos_cpu[:, i] = cur
            cur += 1
            i += 1
    pos = pos_cpu.to(input_ids.device)
    pos._next_rope = cur
    return pos


# ── Weights ──────────────────────────────────────────────────────────────────

class W:
    """Plain namespace holding FRACTAL_NZ FP16 weights on Ascend NPU."""


def _p1_norm(tensor: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    return (1.0 + tensor.float()).to(DTYPE).to(device)


def _pad_and_nz(w_out_in: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    rows, cols = w_out_in.shape
    pad_r = ((rows + 15) // 16) * 16 - rows
    if pad_r > 0:
        w_out_in = torch.cat([w_out_in, torch.zeros((pad_r, cols), dtype=w_out_in.dtype)], dim=0)
    return ops.to_nz_weight(w_out_in, device)


def _load_draft_shortlists(w: W, lm_cpu: torch.Tensor, device: str | torch.device) -> None:
    w.draft_ids = None
    w.draft_ids_cpu = None
    w.draft_to_local = None
    w.draft_lm_nz = None
    w.draft_k = 0
    w.reason_draft_ids = None
    w.reason_draft_ids_cpu = None
    w.reason_draft_to_local = None
    w.reason_draft_lm_nz = None
    w.reason_draft_k = 0

    def _load_one(path_str: str, label: str):
        if config.is_disabled(path_str):
            return None, None, None, None, 0
        p = Path(path_str)
        if not p.is_absolute():
            p = config.ROOT / p
        if not p.exists():
            print(f"[NPU draft head] {label}: {p} not found — using full head", flush=True)
            return None, None, None, None, 0
        meta = json.loads(p.read_text(encoding="utf-8"))
        ids = meta["ids"]
        if meta.get("vocab") not in (None, VOCAB) or not ids or max(ids) >= VOCAB or min(ids) < 0:
            return None, None, None, None, 0
        idx_cpu = torch.tensor(ids, dtype=torch.long)
        inv_cpu = torch.full((VOCAB,), -1, dtype=torch.int32)
        inv_cpu[idx_cpu] = torch.arange(len(ids), dtype=torch.int32)
        w_sub = lm_cpu.index_select(0, idx_cpu).to(DTYPE)
        w_nz = _pad_and_nz(w_sub, device)
        print(
            f"[NPU draft head] {label}: K={len(ids)} ({w_sub.numel() * 2 / 1e6:.1f} MB vs {lm_cpu.numel() * 2 / 1e6:.0f} MB)",
            flush=True,
        )
        return idx_cpu.to(device), idx_cpu.tolist(), inv_cpu.numpy(), w_nz, len(ids)

    w.draft_ids, w.draft_ids_cpu, w.draft_to_local, w.draft_lm_nz, w.draft_k = _load_one(DRAFT_VOCAB_PATH, "action")
    (
        w.reason_draft_ids,
        w.reason_draft_ids_cpu,
        w.reason_draft_to_local,
        w.reason_draft_lm_nz,
        w.reason_draft_k,
    ) = _load_one(REASONING_DRAFT_VOCAB_PATH, "reasoning")


def _open_safetensors_index(model_dir: Path) -> tuple[dict[str, Path], dict[Path, object]]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        key_to_path = {k: model_dir / v for k, v in wm.items()}
    else:
        key_to_path = {}
        for shard in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    key_to_path[k] = shard
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(key_to_path.values())}
    return key_to_path, handles


def _linear_to_cpp_args(w_obj) -> tuple[bool, bool, torch.Tensor, torch.Tensor | None, int, int]:
    """Unpack a W8A8Weight, Fp16CubeWeight, or FP16 ND tensor into TpEngine C++ descriptor args."""
    if isinstance(w_obj, ascendc_ops.W8A8Weight):
        return True, False, w_obj.w_packed, w_obj.w_scale, int(w_obj.k), int(w_obj.pad_n)
    if isinstance(w_obj, ascendc_ops.Fp16CubeWeight):
        return False, True, w_obj.w_packed, None, int(w_obj.k), int(w_obj.pad_n)
    return False, False, w_obj, None, int(w_obj.shape[0]), int(w_obj.shape[1])


def load_weights(
    path: str | Path,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    device: str | torch.device = DEVICE,
) -> W:
    """Load Qwen3.5-9B / Lumine 2 checkpoint into Ascend 910 FRACTAL_NZ FP16 / W8A8 (TP=1, 2, or 4)."""
    model_dir = Path(path)
    tp_size = TP_SIZE if tp_size is None else int(tp_size)
    tp_rank = TP_RANK if tp_rank is None else int(tp_rank)
    if tp_size not in (1, 2, 4):
        raise ValueError(f"Ascend NPU TP supports tp_size in (1, 2, 4), got {tp_size}")
    if tp_size > 1:
        n_avail = torch.npu.device_count()
        if n_avail < tp_size:
            raise RuntimeError(f"Requested TP_SIZE={tp_size} but only {n_avail} Ascend NPUs are visible")

    key_to_path, handles = _open_safetensors_index(model_dir)

    def get(key: str) -> torch.Tensor:
        return handles[key_to_path[key]].get_tensor(key)

    def has(key: str) -> bool:
        return key in key_to_path

    def to_dev(key: str, dev: str | torch.device = device) -> torch.Tensor:
        return get(key).to(DTYPE).to(dev)

    def to_p1(key: str, dev: str | torch.device = device) -> torch.Tensor:
        return _p1_norm(get(key), dev)

    def to_nz(key: str, dev: str | torch.device = device) -> torch.Tensor:
        return ops.to_nz_weight(get(key), dev)

    w = W()
    w.model_path = str(model_dir)
    w.device = str(device)
    w.tp_rank = tp_rank
    w.tp_size = tp_size
    w.tp_devices = [f"npu:{r}" for r in range(tp_size)] if tp_size > 1 else [str(device)]
    w.local_q_heads = Q_HEADS // tp_size
    w.local_kv_heads = KV_HEADS // tp_size
    w.local_dn_k_heads = DN_KEY_HEADS // tp_size
    w.local_dn_v_heads = DN_VAL_HEADS // tp_size
    w.local_inter = INTER // tp_size

    use_w8a8 = ascendc_ops.w8a8_available()
    use_cpp_engine = (
        os.environ.get("ASCEND_USE_CPP_ENGINE", "1").strip().lower() not in ("0", "false", "off", "no")
        and ascendc_ops.get_tp_engine_cls() is not None
    )
    skip_down_w8a8 = os.environ.get("ASCEND_W8A8_SKIP_DOWN", "1").strip().lower() not in ("0", "false", "off", "no")
    smooth_down_w8a8 = os.environ.get("ASCEND_W8A8_SMOOTH_DOWN", "1").strip().lower() not in ("0", "false", "off", "no")

    def to_llm_w(t: torch.Tensor, dev: str | torch.device = device, *, allow_w8a8: bool = True):
        if allow_w8a8 and use_w8a8 and ascendc_ops.can_quantize_w8a8(t):
            return ascendc_ops.pack_w8a8_weight(t, dev)
        if use_cpp_engine and ascendc_ops.can_pack_fp16_cube(t):
            return ascendc_ops.pack_fp16_cube_weight(t, dev)
        return ops.to_nz_weight(t, dev, use_nz=not use_cpp_engine)

    def to_llm(name: str, dev: str | torch.device = device, *, allow_w8a8: bool = True):
        return to_llm_w(get(name), dev, allow_w8a8=allow_w8a8)

    print(
        f"[NPU load] Loading weights from {model_dir} -> {w.tp_devices} "
        f"(TP={tp_size}, FP16 FRACTAL_NZ={ops.USE_FRACTAL_NZ}, W8A8={use_w8a8}) ...",
        flush=True,
    )
    w.embed = to_dev("model.language_model.embed_tokens.weight", w.tp_devices[0])
    final_norm_cpu = get("model.language_model.norm.weight")
    w.norms_tp = [_p1_norm(final_norm_cpu, d) for d in w.tp_devices]
    w.norm = w.norms_tp[0]
    del final_norm_cpu

    lm_key = "lm_head.weight" if has("lm_head.weight") else "model.language_model.embed_tokens.weight"
    lm_cpu = get(lm_key)
    w.lm_nz = ops.to_nz_weight(lm_cpu, w.tp_devices[0])
    _load_draft_shortlists(w, lm_cpu, w.tp_devices[0])
    w._lm_cpu_temp = lm_cpu

    local_inter = w.local_inter
    local_q = w.local_q_heads
    local_kv = w.local_kv_heads
    local_dk = w.local_dn_k_heads
    local_dv = w.local_dn_v_heads
    ib_pad = ((local_dv + 15) // 16) * 16  # 32 for TP1, 16 for TP2, 16 for TP4 (32B aligned!)

    w.layers_tp: list[list[W]] = [[] for _ in range(tp_size)]
    for i in range(N_LAYERS):
        lp = f"model.language_model.layers.{i}."
        n1_cpu = get(lp + "input_layernorm.weight")
        n2_cpu = get(lp + "post_attention_layernorm.weight")

        gate_w = get(lp + "mlp.gate_proj.weight")
        up_w = get(lp + "mlp.up_proj.weight")
        down_w = get(lp + "mlp.down_proj.weight")
        if use_w8a8 and (not skip_down_w8a8) and smooth_down_w8a8:
            u_f = up_w.float()
            d_f = down_w.float()
            s = (u_f.abs().amax(dim=1).clamp(min=1e-5).pow(0.5) / d_f.abs().amax(dim=0).clamp(min=1e-5).pow(0.5)).clamp(0.1, 10.0)
            up_w = u_f / s[:, None]
            down_w = d_f * s[None, :]
            del u_f, d_f, s

        if i in ATTN_LAYERS:
            ap = lp + "self_attn."
            qw = get(ap + "q_proj.weight")
            kw = get(ap + "k_proj.weight")
            vw = get(ap + "v_proj.weight")
            ow = get(ap + "o_proj.weight")
            qn_cpu = get(ap + "q_norm.weight")
            kn_cpu = get(ap + "k_norm.weight")
            for r in range(tp_size):
                dev = w.tp_devices[r]
                with torch.npu.device(dev):
                    lw = W()
                    lw.norm1 = _p1_norm(n1_cpu, dev)
                    lw.norm2 = _p1_norm(n2_cpu, dev)
                    g_r = gate_w[r * local_inter : (r + 1) * local_inter]
                    u_r = up_w[r * local_inter : (r + 1) * local_inter]
                    d_r = down_w[:, r * local_inter : (r + 1) * local_inter].contiguous()
                    lw.gateup_nz = to_llm_w(torch.cat([g_r, u_r], dim=0), dev)
                    lw.down_nz = to_llm_w(d_r, dev, allow_w8a8=not skip_down_w8a8)

                    qw_r = qw[r * local_q * 2 * HEAD_DIM : (r + 1) * local_q * 2 * HEAD_DIM]
                    kw_r = kw[r * local_kv * HEAD_DIM : (r + 1) * local_kv * HEAD_DIM]
                    vw_r = vw[r * local_kv * HEAD_DIM : (r + 1) * local_kv * HEAD_DIM]
                    ow_r = ow[:, r * local_q * HEAD_DIM : (r + 1) * local_q * HEAD_DIM].contiguous()
                    lw.qkv_nz = to_llm_w(torch.cat([qw_r, kw_r, vw_r], dim=0), dev)
                    lw.o_nz = to_llm_w(ow_r, dev)
                    lw.qn = _p1_norm(qn_cpu, dev)
                    lw.kn = _p1_norm(kn_cpu, dev)
                    w.layers_tp[r].append(lw)
            del qw, kw, vw, ow, qn_cpu, kn_cpu
        else:
            dp = lp + "linear_attn."
            cw_full = get(dp + "conv1d.weight").squeeze(1)
            alog_full = get(dp + "A_log")
            dt_full = get(dp + "dt_bias")
            normw_cpu = get(dp + "norm.weight")
            qkv_full = get(dp + "in_proj_qkv.weight")
            z_full = get(dp + "in_proj_z.weight")
            b_full = get(dp + "in_proj_b.weight")
            a_full = get(dp + "in_proj_a.weight")
            out_full = get(dp + "out_proj.weight")

            full_qk = DN_KEY_HEADS * DN_DIM
            full_v = DN_VAL_HEADS * DN_DIM
            q_part, k_part, v_part = qkv_full.split([full_qk, full_qk, full_v], dim=0)
            cq_part, ck_part, cv_part = cw_full.split([full_qk, full_qk, full_v], dim=0)

            for r in range(tp_size):
                dev = w.tp_devices[r]
                with torch.npu.device(dev):
                    lw = W()
                    lw.norm1 = _p1_norm(n1_cpu, dev)
                    lw.norm2 = _p1_norm(n2_cpu, dev)
                    g_r = gate_w[r * local_inter : (r + 1) * local_inter]
                    u_r = up_w[r * local_inter : (r + 1) * local_inter]
                    d_r = down_w[:, r * local_inter : (r + 1) * local_inter].contiguous()
                    lw.gateup_nz = to_llm_w(torch.cat([g_r, u_r], dim=0), dev)
                    lw.down_nz = to_llm_w(d_r, dev, allow_w8a8=not skip_down_w8a8)

                    qr = q_part[r * local_dk * DN_DIM : (r + 1) * local_dk * DN_DIM]
                    kr = k_part[r * local_dk * DN_DIM : (r + 1) * local_dk * DN_DIM]
                    vr = v_part[r * local_dv * DN_DIM : (r + 1) * local_dv * DN_DIM]
                    qkv_r = torch.cat([qr, kr, vr], dim=0)

                    cqr = cq_part[r * local_dk * DN_DIM : (r + 1) * local_dk * DN_DIM]
                    ckr = ck_part[r * local_dk * DN_DIM : (r + 1) * local_dk * DN_DIM]
                    cvr = cv_part[r * local_dv * DN_DIM : (r + 1) * local_dv * DN_DIM]
                    cw_cpu = torch.cat([cqr, ckr, cvr], dim=0).to(DTYPE).contiguous()
                    lw.conv_w = cw_cpu.to(dev)
                    lw.conv_w_taps = tuple(cw_cpu[:, tap].contiguous().view(1, 1, -1).to(dev) for tap in range(4))

                    alog_r = alog_full[r * local_dv : (r + 1) * local_dv]
                    dt_r = dt_full[r * local_dv : (r + 1) * local_dv]
                    if ib_pad > local_dv:
                        alog_r = F.pad(alog_r, (0, ib_pad - local_dv))
                        dt_r = F.pad(dt_r, (0, ib_pad - local_dv))
                    lw.A_log = alog_r.to(DTYPE).contiguous().to(dev)
                    lw.dt = dt_r.to(DTYPE).contiguous().to(dev)
                    lw.normw = normw_cpu.to(DTYPE).contiguous().to(dev)

                    z_r = z_full[r * local_dv * DN_DIM : (r + 1) * local_dv * DN_DIM]
                    b_r = b_full[r * local_dv : (r + 1) * local_dv]
                    a_r = a_full[r * local_dv : (r + 1) * local_dv]
                    if ib_pad > local_dv:
                        zpad = torch.zeros((ib_pad - local_dv, b_r.shape[1]), dtype=b_r.dtype)
                        b_r = torch.cat([b_r, zpad], dim=0)
                        a_r = torch.cat([a_r, zpad], dim=0)

                    in_cat = torch.cat([qkv_r, z_r, b_r, a_r], dim=0)
                    if use_w8a8 or use_cpp_engine:
                        pad128 = ((in_cat.shape[0] + 127) // 128) * 128 - in_cat.shape[0]
                        if pad128 > 0:
                            in_cat = torch.cat([in_cat, torch.zeros((pad128, in_cat.shape[1]), dtype=in_cat.dtype)], dim=0)
                    lw.in_split = (int(qkv_r.shape[0]), int(z_r.shape[0]), int(ib_pad), int(in_cat.shape[0]))
                    lw.in_nz = to_llm_w(in_cat, dev)

                    out_r = out_full[:, r * local_dv * DN_DIM : (r + 1) * local_dv * DN_DIM].contiguous()
                    lw.out_nz = to_llm_w(out_r, dev)
                    w.layers_tp[r].append(lw)
            del cw_full, alog_full, dt_full, normw_cpu, qkv_full, z_full, b_full, a_full, out_full
            del q_part, k_part, v_part, cq_part, ck_part, cv_part
        del n1_cpu, n2_cpu, gate_w, up_w, down_w

    w.layers = w.layers_tp[0]

    mp = "mtp."
    if has(mp + "fc.weight"):
        ap = mp + "layers.0.self_attn."
        w.mtp = W()
        w.mtp.pre_fc_norm_h = to_p1(mp + "pre_fc_norm_hidden.weight")
        w.mtp.pre_fc_norm_e = to_p1(mp + "pre_fc_norm_embedding.weight")
        w.mtp.fc_nz = to_llm(mp + "fc.weight")
        w.mtp.norm1 = to_p1(mp + "layers.0.input_layernorm.weight")
        w.mtp.norm2 = to_p1(mp + "layers.0.post_attention_layernorm.weight")
        mq = get(ap + "q_proj.weight")
        mk = get(ap + "k_proj.weight")
        mv = get(ap + "v_proj.weight")
        w.mtp.qkv_nz = to_llm_w(torch.cat([mq, mk, mv], dim=0))
        del mq, mk, mv
        w.mtp.o_nz = to_llm(ap + "o_proj.weight")
        w.mtp.qn = to_p1(ap + "q_norm.weight")
        w.mtp.kn = to_p1(ap + "k_norm.weight")
        mg = get(mp + "layers.0.mlp.gate_proj.weight")
        mu = get(mp + "layers.0.mlp.up_proj.weight")
        w.mtp.gateup_nz = to_llm_w(torch.cat([mg, mu], dim=0))
        del mg, mu
        w.mtp.down_nz = to_llm(mp + "layers.0.mlp.down_proj.weight", allow_w8a8=not skip_down_w8a8)
        w.mtp.norm = to_p1(mp + "norm.weight")
    else:
        w.mtp = None

    vp = "model.visual."
    if any(k.startswith(vp) for k in key_to_path):
        vcfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8")).get("vision_config", {})
        w.vit = W()
        w.vit.hidden = int(vcfg["hidden_size"])
        w.vit.heads = int(vcfg["num_heads"])
        w.vit.depth = int(vcfg["depth"])
        w.vit.merge = int(vcfg["spatial_merge_size"])
        patch_raw = get(vp + "patch_embed.proj.weight").flatten(1)
        w.vit.patch_in_dim = int(patch_raw.shape[1])
        w.vit.patch_w = ops.to_nz_weight(patch_raw, device)
        del patch_raw
        w.vit.patch_b = to_dev(vp + "patch_embed.proj.bias")
        w.vit.pos_emb = to_dev(vp + "pos_embed.weight")
        w.vit.blocks = []
        vit_hd = w.vit.hidden // w.vit.heads
        use_vit_fa = ascendc_ops.is_available() and (vit_hd == 72)
        w.vit.use_vit_fa = use_vit_fa
        vit_tp_cls = ascendc_ops.get_vit_tp_engine_cls() if (use_cpp_engine and use_vit_fa) else None
        vit_tp = 2 if (vit_tp_cls is not None and tp_size >= 2 and (w.vit.heads % 2 == 0)) else 1
        w.vit.vit_tp = vit_tp
        w.vit.blocks_tp = [[] for _ in range(vit_tp)]
        w.vit.vit_engine = None

        mp2 = vp + "merger."
        mn_w_cpu = get(mp2 + "norm.weight").float()
        mn_b_cpu = get(mp2 + "norm.bias").float()
        w.vit.mn_w_tp = [mn_w_cpu.to(w.tp_devices[r]) for r in range(vit_tp)]
        w.vit.mn_b_tp = [mn_b_cpu.to(w.tp_devices[r]) for r in range(vit_tp)]
        w.vit.mn_w = w.vit.mn_w_tp[0]
        w.vit.mn_b = w.vit.mn_b_tp[0]
        del mn_w_cpu, mn_b_cpu

        local_vit_h = w.vit.heads // vit_tp
        local_fc1_n = 0

        for i in range(w.vit.depth):
            bp = vp + f"blocks.{i}."
            n1w_c = get(bp + "norm1.weight").float()
            n1b_c = get(bp + "norm1.bias").float()
            n2w_c = get(bp + "norm2.weight").float()
            n2b_c = get(bp + "norm2.bias").float()
            pb_c = get(bp + "attn.proj.bias")
            fc1w_c = get(bp + "mlp.linear_fc1.weight")
            fc1b_c = get(bp + "mlp.linear_fc1.bias")
            fc2w_c = get(bp + "mlp.linear_fc2.weight")
            fc2b_c = get(bp + "mlp.linear_fc2.bias")

            if use_vit_fa:
                H_v = w.vit.heads
                qw_raw = get(bp + "attn.qkv.weight").view(3, H_v, 72, w.vit.hidden)
                qb_raw = get(bp + "attn.qkv.bias").view(3, H_v, 72)
                pw_raw = get(bp + "attn.proj.weight").view(w.vit.hidden, H_v, 72)

                if vit_tp_cls is not None:
                    # Pad local fc1 rows to multiple of 128 (2152 -> 2176 for TP=2, 4304 -> 4352 for TP=1)
                    # so ALL 4 ViT projections (qkv, proj, fc1, fc2) use native Ascend C FP16 Cube GEMM!
                    fc1_full = int(fc1w_c.shape[0])
                    fc1_per = fc1_full // vit_tp
                    fc1_pad = ((fc1_per + 127) // 128) * 128
                    local_fc1_n = fc1_pad
                    z12_w = torch.zeros((local_vit_h, 12, w.vit.hidden), dtype=qw_raw.dtype)
                    z8_w = torch.zeros((local_vit_h, 8, w.vit.hidden), dtype=qw_raw.dtype)
                    z12_b = torch.zeros((local_vit_h, 12), dtype=qb_raw.dtype)
                    z8_b = torch.zeros((local_vit_h, 8), dtype=qb_raw.dtype)
                    for r in range(vit_tp):
                        dev_r = w.tp_devices[r]
                        with torch.npu.device(dev_r):
                            h0, h1 = r * local_vit_h, (r + 1) * local_vit_h
                            vb = W()
                            vb.n1w = n1w_c.to(dev_r)
                            vb.n1b = n1b_c.to(dev_r)
                            vb.n2w = n2w_c.to(dev_r)
                            vb.n2b = n2b_c.to(dev_r)

                            q_w = torch.cat([qw_raw[0, h0:h1, :36], z12_w, qw_raw[0, h0:h1, 36:], z12_w], dim=1).reshape(local_vit_h * 96, w.vit.hidden)
                            k_w = torch.cat([qw_raw[1, h0:h1, :36], z12_w, qw_raw[1, h0:h1, 36:], z12_w], dim=1).reshape(local_vit_h * 96, w.vit.hidden)
                            v_w = torch.cat([qw_raw[2, h0:h1], z8_w], dim=1).reshape(local_vit_h * 80, w.vit.hidden)
                            vb.qkv_nz = ascendc_ops.pack_fp16_cube_weight(torch.cat([q_w, k_w, v_w], dim=0), dev_r)

                            q_b = torch.cat([qb_raw[0, h0:h1, :36], z12_b, qb_raw[0, h0:h1, 36:], z12_b], dim=1).reshape(local_vit_h * 96)
                            k_b = torch.cat([qb_raw[1, h0:h1, :36], z12_b, qb_raw[1, h0:h1, 36:], z12_b], dim=1).reshape(local_vit_h * 96)
                            v_b = torch.cat([qb_raw[2, h0:h1], z8_b], dim=1).reshape(local_vit_h * 80)
                            vb.qkv_b = torch.cat([q_b, k_b, v_b], dim=0).to(DTYPE).contiguous().to(dev_r)

                            pw_r = pw_raw[:, h0:h1, :]
                            pw_pad = torch.cat([pw_r, torch.zeros((w.vit.hidden, local_vit_h, 8), dtype=pw_r.dtype)], dim=2).reshape(w.vit.hidden, local_vit_h * 80)
                            vb.proj_nz = ascendc_ops.pack_fp16_cube_weight(pw_pad, dev_r)
                            vb.proj_b = pb_c.to(DTYPE).contiguous().to(dev_r)

                            f0, f1 = r * fc1_per, (r + 1) * fc1_per
                            fc1w_r = fc1w_c[f0:f1]
                            fc1b_r = fc1b_c[f0:f1]
                            fc2w_r = fc2w_c[:, f0:f1]
                            if fc1_pad > fc1_per:
                                pad_n = fc1_pad - fc1_per
                                fc1w_r = torch.cat([fc1w_r, torch.zeros((pad_n, fc1w_r.shape[1]), dtype=fc1w_r.dtype)], dim=0)
                                fc1b_r = torch.cat([fc1b_r, torch.zeros((pad_n,), dtype=fc1b_r.dtype)], dim=0)
                                fc2w_r = torch.cat([fc2w_r, torch.zeros((fc2w_r.shape[0], pad_n), dtype=fc2w_r.dtype)], dim=1)
                            vb.fc1_nz = ascendc_ops.pack_fp16_cube_weight(fc1w_r, dev_r)
                            vb.fc1_b = fc1b_r.to(DTYPE).contiguous().to(dev_r)
                            vb.fc2_nz = ascendc_ops.pack_fp16_cube_weight(fc2w_r.contiguous(), dev_r)
                            vb.fc2_b = fc2b_c.to(DTYPE).contiguous().to(dev_r)
                            w.vit.blocks_tp[r].append(vb)
                    del qw_raw, qb_raw, pw_raw, z12_w, z8_w, z12_b, z8_b
                else:
                    vb = W()
                    vb.n1w = n1w_c.to(device)
                    vb.n1b = n1b_c.to(device)
                    vb.n2w = n2w_c.to(device)
                    vb.n2b = n2b_c.to(device)
                    z12_w = torch.zeros((H_v, 12, w.vit.hidden), dtype=qw_raw.dtype)
                    z8_w = torch.zeros((H_v, 8, w.vit.hidden), dtype=qw_raw.dtype)
                    q_w = torch.cat([qw_raw[0, :, :36], z12_w, qw_raw[0, :, 36:], z12_w], dim=1).reshape(H_v * 96, w.vit.hidden)
                    k_w = torch.cat([qw_raw[1, :, :36], z12_w, qw_raw[1, :, 36:], z12_w], dim=1).reshape(H_v * 96, w.vit.hidden)
                    v_w = torch.cat([qw_raw[2], z8_w], dim=1).reshape(H_v * 80, w.vit.hidden)
                    vb.qkv_nz = ops.to_nz_weight(torch.cat([q_w, k_w, v_w], dim=0), device)
                    z12_b = torch.zeros((H_v, 12), dtype=qb_raw.dtype)
                    z8_b = torch.zeros((H_v, 8), dtype=qb_raw.dtype)
                    q_b = torch.cat([qb_raw[0, :, :36], z12_b, qb_raw[0, :, 36:], z12_b], dim=1).reshape(H_v * 96)
                    k_b = torch.cat([qb_raw[1, :, :36], z12_b, qb_raw[1, :, 36:], z12_b], dim=1).reshape(H_v * 96)
                    v_b = torch.cat([qb_raw[2], z8_b], dim=1).reshape(H_v * 80)
                    vb.qkv_b = torch.cat([q_b, k_b, v_b], dim=0).to(DTYPE).to(device)
                    pw_pad = torch.cat([pw_raw, torch.zeros((w.vit.hidden, H_v, 8), dtype=pw_raw.dtype)], dim=2).reshape(w.vit.hidden, H_v * 80)
                    vb.proj_nz = ops.to_nz_weight(pw_pad, device)
                    vb.proj_b = pb_c.to(DTYPE).to(device)
                    vb.fc1_nz = ops.to_nz_weight(fc1w_c, device)
                    vb.fc1_b = fc1b_c.to(DTYPE).to(device)
                    vb.fc2_nz = ops.to_nz_weight(fc2w_c, device)
                    vb.fc2_b = fc2b_c.to(DTYPE).to(device)
                    w.vit.blocks_tp[0].append(vb)
                    del qw_raw, qb_raw, pw_raw, z12_w, z8_w, z12_b, z8_b
            else:
                vb = W()
                vb.n1w = n1w_c.to(device)
                vb.n1b = n1b_c.to(device)
                vb.n2w = n2w_c.to(device)
                vb.n2b = n2b_c.to(device)
                vb.qkv_nz = to_nz(bp + "attn.qkv.weight")
                vb.qkv_b = to_dev(bp + "attn.qkv.bias")
                vb.proj_nz = to_nz(bp + "attn.proj.weight")
                vb.proj_b = pb_c.to(DTYPE).to(device)
                vb.fc1_nz = ops.to_nz_weight(fc1w_c, device)
                vb.fc1_b = fc1b_c.to(DTYPE).to(device)
                vb.fc2_nz = ops.to_nz_weight(fc2w_c, device)
                vb.fc2_b = fc2b_c.to(DTYPE).to(device)
                w.vit.blocks_tp[0].append(vb)
            del n1w_c, n1b_c, n2w_c, n2b_c, pb_c, fc1w_c, fc1b_c, fc2w_c, fc2b_c

        w.vit.blocks = w.vit.blocks_tp[0]
        w.vit._vit_tp_cls = vit_tp_cls
        w.vit._local_vit_h = local_vit_h
        w.vit._local_fc1_n = local_fc1_n
        w.vit._vit_hd = vit_hd

        w.vit.mfc1_nz = to_nz(mp2 + "linear_fc1.weight")
        w.vit.mfc1_b = to_dev(mp2 + "linear_fc1.bias")
        w.vit.mfc2_nz = to_nz(mp2 + "linear_fc2.weight")
        w.vit.mfc2_b = to_dev(mp2 + "linear_fc2.bias")
    else:
        w.vit = None

    handles.clear()
    gc.collect()
    mem_str = ", ".join(
        f"{d}={torch.npu.memory_allocated(d) / (1024 ** 3):.2f} GiB" for d in w.tp_devices
    )
    print(f"[NPU load] Complete! NPU memory allocated: {mem_str}", flush=True)
    return w


# ── ViT Vision Encoder ───────────────────────────────────────────────────────

_VIT_CACHE_MAX = 4
_vit_rope_cache: dict = {}
_vit_pos_cache: dict = {}


def _vit_cache_put(cache: dict, key, value):
    if len(cache) >= _VIT_CACHE_MAX:
        cache.clear()
    cache[key] = value
    return value


def _vit_pos_embed(H: int, W_grid: int, vit_w: W) -> torch.Tensor:
    key = (H, W_grid, vit_w.pos_emb.device)
    hit = _vit_pos_cache.get(key)
    if hit is not None:
        return hit
    M = vit_w.merge
    grid_sz = int(vit_w.pos_emb.shape[0] ** 0.5)
    pos = vit_w.pos_emb.reshape(1, grid_sz, grid_sz, vit_w.hidden).permute(0, 3, 1, 2)
    pos = F.interpolate(pos.float(), size=(H, W_grid), mode="bilinear", align_corners=True).to(DTYPE)
    pos = pos.permute(0, 2, 3, 1).reshape(H * W_grid, vit_w.hidden)
    pos = pos.reshape(H // M, M, W_grid // M, M, vit_w.hidden).permute(0, 2, 1, 3, 4).reshape(H * W_grid, vit_w.hidden)
    return _vit_cache_put(_vit_pos_cache, key, pos.contiguous())


def _vit_rope(H: int, W_grid: int, vit_w: W) -> tuple[torch.Tensor, torch.Tensor]:
    key = (H, W_grid, vit_w.pos_emb.device)
    hit = _vit_rope_cache.get(key)
    if hit is not None:
        return hit
    dev = vit_w.pos_emb.device
    hdim = vit_w.hidden // vit_w.heads
    M = vit_w.merge
    half = hdim // 2
    inv = 1.0 / (VIT_THETA ** (torch.arange(0, half, 2, device=dev, dtype=torch.float32) / half))
    hpos = torch.arange(H, device=dev).unsqueeze(1).expand(H, W_grid)
    hpos = hpos.reshape(H // M, M, W_grid // M, M).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(W_grid, device=dev).unsqueeze(0).expand(H, W_grid)
    wpos = wpos.reshape(H // M, M, W_grid // M, M).permute(0, 2, 1, 3).flatten()
    fh = torch.outer(hpos.float(), inv)
    fw = torch.outer(wpos.float(), inv)
    freqs = torch.cat([fh, fw], dim=-1)
    freqs2 = torch.cat([freqs, freqs], dim=-1)
    cos_full = freqs2.cos().to(DTYPE).contiguous()
    sin_full = freqs2.sin().to(DTYPE).contiguous()
    cos48 = F.pad(freqs.cos().to(DTYPE), (0, 12)).contiguous() if hdim == 72 else None
    sin48 = F.pad(freqs.sin().to(DTYPE), (0, 12)).contiguous() if hdim == 72 else None
    val = (cos_full, sin_full, cos48, sin48)
    return _vit_cache_put(_vit_rope_cache, key, val)


def _vit_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * c + x_rot * s


def _vit_block(
    x: torch.Tensor,
    vb: W,
    cos: torch.Tensor,
    sin: torch.Tensor,
    vit_w: W,
    cos48: torch.Tensor | None = None,
    sin48: torch.Tensor | None = None,
) -> torch.Tensor:
    N = x.shape[0]
    H = vit_w.heads
    HD = vit_w.hidden // H

    h = ascendc_ops.vit_fp32_layernorm(x, vb.n1w, vb.n1b, eps=1e-6)
    if getattr(vit_w, "use_vit_fa", False) and cos48 is not None and sin48 is not None:
        qkv = ops.nz_linear(h, vb.qkv_nz, vb.qkv_b)
        attn = ascendc_ops.vit_flash_attn(qkv, cos48, sin48, H, scale=HD ** -0.5)
        x = x + ops.nz_linear(attn, vb.proj_nz, vb.proj_b)
    else:
        qkv = ops.nz_linear(h, vb.qkv_nz, vb.qkv_b).view(N, 3, H, HD)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = _vit_apply_rope(q, cos, sin)
        k = _vit_apply_rope(k, cos, sin)

        q_b = q.transpose(0, 1).unsqueeze(0)
        k_b = k.transpose(0, 1).unsqueeze(0)
        v_b = v.transpose(0, 1).unsqueeze(0)
        if HD == 72:
            q_b = F.pad(q_b, (0, 56))
            k_b = F.pad(k_b, (0, 56))
            v_b = F.pad(v_b, (0, 56))
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False, scale=HD ** -0.5)[..., :HD]
        else:
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False, scale=HD ** -0.5)
        attn = attn.squeeze(0).transpose(0, 1).reshape(N, vit_w.hidden)
        x = x + ops.nz_linear(attn, vb.proj_nz, vb.proj_b)

    h2 = ascendc_ops.vit_fp32_layernorm(x, vb.n2w, vb.n2b, eps=1e-6)
    fc1 = ascendc_ops.vit_gelu_tanh(ops.nz_linear(h2, vb.fc1_nz, vb.fc1_b))
    x = x + ops.nz_linear(fc1, vb.fc2_nz, vb.fc2_b)
    return x


@torch.inference_mode()
def vit_forward(pixel_values: torch.Tensor, grid_thw: torch.Tensor, vit_w: W) -> torch.Tensor:
    M = vit_w.merge
    x = ops.nz_linear(pixel_values.to(DTYPE), vit_w.patch_w, vit_w.patch_b)

    outputs = []
    offset = 0
    cpu_grid = getattr(grid_thw, "_cpu_grid", None)
    grid_rows = cpu_grid if cpu_grid is not None else grid_thw.tolist()
    for (T, H, W_grid) in grid_rows:
        T, H, W_grid = int(T), int(H), int(W_grid)
        n = T * H * W_grid
        xi = x[offset : offset + n]

        pos = _vit_pos_embed(H, W_grid, vit_w)
        xi = (xi.reshape(T, H * W_grid, vit_w.hidden) + pos.unsqueeze(0)).reshape(n, vit_w.hidden)

        cos, sin, cos48, sin48 = _vit_rope(H, W_grid, vit_w)
        if T > 1:
            cos = cos.repeat(T, 1)
            sin = sin.repeat(T, 1)
            if cos48 is not None:
                cos48 = cos48.repeat(T, 1)
                sin48 = sin48.repeat(T, 1)

        veng = getattr(vit_w, "vit_engine", None)
        if veng is None and getattr(vit_w, "_vit_tp_cls", None) is not None:
            # Lazy-init VitTpEngine (after all torch_npu multi-device allocations have finished!)
            vcls = vit_w._vit_tp_cls
            veng = vcls(
                vit_w.vit_tp, vit_w.depth, vit_w.hidden,
                vit_w._local_vit_h, vit_w._local_fc1_n, float(vit_w._vit_hd ** -0.5),
            )
            for r in range(vit_w.vit_tp):
                veng.set_merger_norm(r, vit_w.mn_w_tp[r], vit_w.mn_b_tp[r])
                for i in range(vit_w.depth):
                    vb = vit_w.blocks_tp[r][i]
                    veng.set_block(
                        r, i, vb.n1w, vb.n1b, vb.n2w, vb.n2b,
                        True, vb.qkv_nz.w_packed, int(vb.qkv_nz.k), int(vb.qkv_nz.pad_n), vb.qkv_b,
                        True, vb.proj_nz.w_packed, int(vb.proj_nz.k), int(vb.proj_nz.pad_n), vb.proj_b,
                        True, vb.fc1_nz.w_packed, int(vb.fc1_nz.k), int(vb.fc1_nz.pad_n), vb.fc1_b,
                        True, vb.fc2_nz.w_packed, int(vb.fc2_nz.k), int(vb.fc2_nz.pad_n), vb.fc2_b,
                    )
            vit_w.vit_engine = veng
            import atexit
            atexit.register(veng.shutdown)
        if veng is not None and cos48 is not None and sin48 is not None:
            xi_c = xi.contiguous()
            out_normed = torch.empty_like(xi_c)
            veng.forward(xi_c, cos48.contiguous(), sin48.contiguous(), out_normed, n)
            xi = out_normed
        else:
            for vb in vit_w.blocks:
                xi = _vit_block(xi, vb, cos, sin, vit_w, cos48=cos48, sin48=sin48)
            xi = ascendc_ops.vit_fp32_layernorm(xi, vit_w.mn_w, vit_w.mn_b, eps=1e-6)

        xi = xi.view(T * (H // M) * (W_grid // M), M * M * vit_w.hidden)
        xi = ascendc_ops.vit_gelu_tanh(ops.nz_linear(xi, vit_w.mfc1_nz, vit_w.mfc1_b))
        xi = ops.nz_linear(xi, vit_w.mfc2_nz, vit_w.mfc2_b)
        outputs.append(xi)
        offset += n

    return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]


# ── Per-request cursor state ─────────────────────────────────────────────────

class Req:
    """Tracks KV slot cursor `pos` and M-RoPE position cursor `rope_pos` independently."""

    def __init__(self):
        self.pos: int = 0
        self.rope_pos: int = 0


def _insert_vision(x: torch.Tensor, input_ids: torch.Tensor, vis: torch.Tensor, image_pad_id: int) -> None:
    mask = input_ids[0] == image_pad_id
    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() != vis.shape[0]:
        raise RuntimeError(f"Vision token count mismatch: {idx.numel()} pads vs {vis.shape[0]} embeds")
    x[0, idx, :] = vis


# ── Ascend 910 Executor (GraphExecutor Drop-in) ──────────────────────────────

class AscendExecutor:
    """Single-session SASH executor for Huawei Ascend 910 (d801)."""

    def __init__(self, w: W, max_len: int = MAX_LEN, tp_ctx=None, run_setup_graph: bool = True):
        self.w = w
        self.device = torch.device(w.device)
        self.max_len = int(max_len)
        self.mtp_max_len = int(MTP_KV_LEN)
        self.tp_size = int(getattr(w, "tp_size", 1))
        self.tp_rank = int(getattr(w, "tp_rank", 0))
        self.tp_ctx = tp_ctx
        self._tp2_coord = None

        self.arch = SimpleNamespace(arch_name="Ascend910-d801-dav-c100", decode_nsplit=1)
        self.kv_backend = SimpleNamespace(kind="ascend_bnsd_fp16")
        self._sm90_kv_dtype = "ascend_fp16"
        self._sm90_fp8_nsplit = None

        self.reasoning_temperature = float(config.get_float("REASONING_TEMPERATURE"))
        self.action_temperature = float(config.get_float("ACTION_TEMPERATURE"))
        self.reasoning_top_p = float(config.get_float("REASONING_TOP_P"))
        self.action_top_p = float(config.get_float("ACTION_TOP_P"))
        mtp_hops = config.get_int("MTP_REASONING_HOPS")
        self.mtp_reasoning_hops = mtp_hops if mtp_hops in (2, 3) else 2
        self.use_mtp = bool(USE_MTP and w.mtp is not None)

        self.action_only_enabled = False
        self.action_only_forbidden_ids = torch.tensor(FORBIDDEN_IDS, dtype=torch.long, device=self.device)
        # Telemetry scalars live on CPU (never read by NPU kernels) -> zero fill_/sync overhead
        self.temperature_phase = torch.zeros((), dtype=torch.bool)
        self._phase_cpu = False
        self._phase_before_confirm = False

        lm_cpu_temp = getattr(w, "_lm_cpu_temp", None)
        if config.get_bool("ACTION_GRAMMAR") and getattr(w, "model_path", ""):
            self.action_grammar: NpuActionGrammar | None = make_npu_grammar(
                w.model_path, VOCAB, lm_cpu_temp, self.device
            )
        else:
            self.action_grammar = None
        if hasattr(w, "_lm_cpu_temp"):
            delattr(w, "_lm_cpu_temp")
            gc.collect()
        self.mtp_action_grammar = bool(config.get_bool("MTP_ACTION_GRAMMAR") and self.action_grammar is not None)

        self.tp_devices = list(getattr(w, "tp_devices", [str(self.device)]))
        self.local_q_heads = int(getattr(w, "local_q_heads", Q_HEADS // self.tp_size))
        self.local_kv_heads = int(getattr(w, "local_kv_heads", KV_HEADS // self.tp_size))
        self.local_dn_k_heads = int(getattr(w, "local_dn_k_heads", DN_KEY_HEADS // self.tp_size))
        self.local_dn_v_heads = int(getattr(w, "local_dn_v_heads", DN_VAL_HEADS // self.tp_size))
        self.local_inter = int(getattr(w, "local_inter", INTER // self.tp_size))

        self.kc_tp: list[dict[int, torch.Tensor]] = [{} for _ in range(self.tp_size)]
        self.vc_tp: list[dict[int, torch.Tensor]] = [{} for _ in range(self.tp_size)]
        for r, dev in enumerate(self.tp_devices):
            with torch.npu.device(dev):
                for i in ATTN_LAYERS:
                    self.kc_tp[r][i] = torch.zeros((1, self.local_kv_heads, self.max_len, HEAD_DIM), dtype=DTYPE, device=dev)
                    self.vc_tp[r][i] = torch.zeros((1, self.local_kv_heads, self.max_len, HEAD_DIM), dtype=DTYPE, device=dev)
                torch.npu.synchronize(dev)
        self.kc = self.kc_tp[0]
        self.vc = self.vc_tp[0]

        dn_dim_total = self.local_dn_k_heads * DN_DIM * 2 + self.local_dn_v_heads * DN_DIM
        self.dn_tp: list[dict[int, list[torch.Tensor]]] = [{} for _ in range(self.tp_size)]
        for r, dev in enumerate(self.tp_devices):
            with torch.npu.device(dev):
                for i in range(N_LAYERS):
                    if i not in ATTN_LAYERS:
                        conv = torch.zeros((1, DN_CONV - 1, dn_dim_total), dtype=DTYPE, device=dev)
                        conv_buf = torch.zeros((1, DN_CONV - 1 + 4, dn_dim_total), dtype=DTYPE, device=dev)
                        rec = torch.zeros((1, self.local_dn_v_heads, DN_DIM, DN_DIM), dtype=torch.float32, device=dev)
                        rec0 = torch.empty_like(rec)
                        rec1 = torch.empty_like(rec)
                        rec2 = torch.empty_like(rec)
                        self.dn_tp[r][i] = [conv, rec, rec0, rec1, rec2, conv_buf]
                torch.npu.synchronize(dev)
        self.dn = self.dn_tp[0]

        # Flat lists spanning ALL TP ranks so reset / rollback / snapshot cover every NPU
        dn_vals = [self.dn_tp[r][i] for r in range(self.tp_size) for i in sorted(self.dn_tp[r])]
        self._conv_list = [d[0] for d in dn_vals]
        self._rec_in_list = [d[1] for d in dn_vals]
        self._rec_srcs = [[d[2] for d in dn_vals], [d[3] for d in dn_vals], [d[4] for d in dn_vals]]
        self._conv_buf_list = [d[5] for d in dn_vals]

        # MTP stays unsharded on npu:0 (full KV_HEADS=4, zero TP comms during 3-hop draft)
        self.mtp_kc = torch.zeros((1, KV_HEADS, self.mtp_max_len, HEAD_DIM), dtype=DTYPE, device=self.device)
        self.mtp_vc = torch.zeros((1, KV_HEADS, self.mtp_max_len, HEAD_DIM), dtype=DTYPE, device=self.device)

        # Build unified C++ Multi-Thread Multi-NPU TpEngine (used for TP=1, TP=2, and TP=4!)
        self._tp_engine = None
        use_cpp_engine = os.environ.get("ASCEND_USE_CPP_ENGINE", "1").strip().lower() not in ("0", "false", "off", "no")
        tp_cls = ascendc_ops.get_tp_engine_cls() if use_cpp_engine else None
        if tp_cls is not None and hasattr(w, "layers_tp"):
            eng = tp_cls(
                self.tp_size, N_LAYERS, self.max_len, HIDDEN,
                self.local_inter, self.local_q_heads, self.local_kv_heads,
                self.local_dn_k_heads, self.local_dn_v_heads, GDN_CHUNK_SIZE,
            )
            for r in range(self.tp_size):
                eng.set_final_norm(r, w.norms_tp[r])
                for i in range(N_LAYERS):
                    lw = w.layers_tp[r][i]
                    if i in ATTN_LAYERS:
                        eng.set_layer_gqa(
                            r, i, lw.norm1, lw.norm2,
                            *_linear_to_cpp_args(lw.qkv_nz),
                            *_linear_to_cpp_args(lw.o_nz),
                            lw.qn, lw.kn, self.kc_tp[r][i], self.vc_tp[r][i],
                        )
                    else:
                        iqkv, iz, ib_pad, in_stride = lw.in_split
                        conv, rec, rec0, rec1, rec2, conv_buf = self.dn_tp[r][i]
                        eng.set_layer_gdn(
                            r, i, lw.norm1, lw.norm2,
                            *_linear_to_cpp_args(lw.in_nz),
                            iqkv, iz, ib_pad, in_stride,
                            *_linear_to_cpp_args(lw.out_nz),
                            lw.A_log, lw.dt, lw.normw,
                            lw.conv_w_taps[0], lw.conv_w_taps[1], lw.conv_w_taps[2], lw.conv_w_taps[3],
                            conv, rec, rec0, rec1, rec2, conv_buf,
                        )
                    eng.set_layer_mlp(
                        r, i,
                        *_linear_to_cpp_args(lw.gateup_nz),
                        *_linear_to_cpp_args(lw.down_nz),
                    )
            self._tp_engine = eng
            import atexit
            atexit.register(eng.shutdown)
        elif self.tp_size > 1:
            raise RuntimeError("TP_SIZE > 1 requires the compiled Ascend C _lumine_ascendc extension (TpEngine)")

        # Initialize VitTpEngine AFTER all torch_npu multi-device allocations have drained!
        if w.vit is not None and getattr(w.vit, "vit_engine", None) is None and getattr(w.vit, "_vit_tp_cls", None) is not None:
            vcls = w.vit._vit_tp_cls
            veng = vcls(
                w.vit.vit_tp, w.vit.depth, w.vit.hidden,
                w.vit._local_vit_h, w.vit._local_fc1_n, float(w.vit._vit_hd ** -0.5),
            )
            for r in range(w.vit.vit_tp):
                veng.set_merger_norm(r, w.vit.mn_w_tp[r], w.vit.mn_b_tp[r])
                for i in range(w.vit.depth):
                    vb = w.vit.blocks_tp[r][i]
                    veng.set_block(
                        r, i, vb.n1w, vb.n1b, vb.n2w, vb.n2b,
                        True, vb.qkv_nz.w_packed, int(vb.qkv_nz.k), int(vb.qkv_nz.pad_n), vb.qkv_b,
                        True, vb.proj_nz.w_packed, int(vb.proj_nz.k), int(vb.proj_nz.pad_n), vb.proj_b,
                        True, vb.fc1_nz.w_packed, int(vb.fc1_nz.k), int(vb.fc1_nz.pad_n), vb.fc1_b,
                        True, vb.fc2_nz.w_packed, int(vb.fc2_nz.k), int(vb.fc2_nz.pad_n), vb.fc2_b,
                    )
            w.vit.vit_engine = veng
            import atexit
            atexit.register(veng.shutdown)

        self.kv_seq = torch.zeros(1, dtype=torch.int32)
        self.mtp_seq = torch.zeros(1, dtype=torch.int32)
        self._kv_seq_cpu: int = 0
        self._mtp_seq_cpu: int = 0

        self.rope_cos, self.rope_sin = build_rope(self.max_len, offset=0, device=self.device)

        self._prefill_hidden = torch.zeros((1, 1, HIDDEN), dtype=DTYPE, device=self.device)
        self._mtp_prefill_pending: bool = False
        self._mtp_prefill_pos: int = 0
        self._mtp_prefill_rope_pos: int = 0
        self._mtp_hidden_cur: torch.Tensor | None = None
        self._mtp_grammar_state_cur: int = 0
        self._prev_mtp_logits = None
        self._next_draft_id: int | None = None

        self.tail_unbacked: bool = False
        self.last_finish_reason: str = "stop"
        self._step_kv_rows: int = 0
        self._last_step_accept_count: int | None = None
        self._last_step_chain_entries: int = 2
        self._last_step_drafts: int = 3
        self._slot_accept_rates: list[float] = [0.0, 0.0, 0.0]
        self._phase_decode_timer = None
        self._mtp_phase_metrics = None
        self._last_decode_steps: int = 0
        self._last_emitted_tokens: int = 0

        self._last_turn_vision = None
        self._next_prefill_vision_embeds = None
        self._next_prefill_skip_lm_head: bool = False
        self._next_prefill_mtp_cap: int | None = None
        self._reasoning_checkpoint = None
        self._decode_start_checkpoint = None
        self._decode_start_buffers = None

        mem_str = ", ".join(
            f"{d}={torch.npu.memory_allocated(d) / (1024 ** 3):.2f} GiB" for d in self.tp_devices
        )
        print(
            f"[AscendExecutor] Ready on {self.tp_devices} (TP={self.tp_size}): max_len={self.max_len}, "
            f"mtp_max_len={self.mtp_max_len}, use_mtp={self.use_mtp}, "
            f"ascendc={ascendc_ops.is_available()}, cpp_tp_engine={self._tp_engine is not None}, "
            f"w8a8={ascendc_ops.w8a8_available()}, "
            f"sparse_grammar={bool(self.action_grammar and self.action_grammar.sparse_head)}, "
            f"HBM=[{mem_str}]",
            flush=True,
        )

    def describe_dispatch(self) -> dict[str, object]:
        """Return active Ascend NPU kernel dispatch summary (parity with upstream sash.bench)."""
        w8 = ascendc_ops.w8a8_available()
        ac = ascendc_ops.is_available()
        vit_cpp = bool(ac and self.w.vit is not None and getattr(self.w.vit, "vit_engine", None) is not None)
        return {
            "vit_attn_backend": (
                f"ascendc_vit_fa2_cpp(vit_tp={getattr(self.w.vit, 'vit_tp', 1)})"
                if vit_cpp
                else ("ascendc_vit_fa2" if ac else "torch_sdpa")
            ),
            "llm_prefill_attn_backend": "ascendc_gqa_fa2_fused_gate" if ac else "torch_bmm",
            "main_decode_attn_backend": f"ascendc_gqa_splitkv(kv_h={self.local_kv_heads})" if ac else "torch_bmm",
            "mtp_decode_attn_backend": "ascendc_gqa_splitkv(kv_h=4)" if ac else "torch_bmm",
            "kv_cache_backend": "ascend_bnsd_fp16",
            "fp8_gemm_path": (
                "ascendc_w8a8_int8_cube+fp16_cube_down" if w8
                else ("ascendc_fp16_cube" if self._tp_engine is not None else "aclnn_fp16_fractal_nz")
            ),
            "causal_conv1d_path": "ascendc_causal_conv1d_fused" if ac else "torch_fallback",
            "cuda_graphs": {
                "vit": vit_cpp,
                "decode": bool(self._tp_engine is not None),
                "unified_decode": bool(self._tp_engine is not None),
            },
            "tp_comms_path": (
                "single-NPU C++ AscendC (TP=1)"
                if self.tp_size == 1
                else f"direct-PCIe-P2P C++ multi-thread (TP={self.tp_size})"
            ),
        }

    def set_action_only(self, enabled: bool) -> None:
        self.action_only_enabled = bool(enabled)

    def mask_action_only_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.action_only_enabled:
            logits = logits.clone()
            logits.index_fill_(-1, self.action_only_forbidden_ids, -1e30)
        return logits

    def _advance_phase(self, phase: bool, token_id: int) -> bool:
        if token_id == st.THOUGHT_START_ID:
            return True
        if token_id in st.PHASE_CLOSE_IDS:
            return False
        return phase

    def _set_kv_seq(self, val: int) -> None:
        self._kv_seq_cpu = int(val)
        self.kv_seq.fill_(self._kv_seq_cpu)

    def _set_mtp_seq(self, val: int) -> None:
        self._mtp_seq_cpu = int(val)
        self.mtp_seq.fill_(self._mtp_seq_cpu)

    def _rope_at(self, pos: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
        N = self.rope_cos.shape[0]
        idx = pos % N
        if idx + T <= N:
            return self.rope_cos[idx : idx + T], self.rope_sin[idx : idx + T]
        tail = N - idx
        return (
            torch.cat([self.rope_cos[idx:], self.rope_cos[: T - tail]], dim=0),
            torch.cat([self.rope_sin[idx:], self.rope_sin[: T - tail]], dim=0),
        )

    def _restore_slot(self, slot_idx: int) -> None:
        if self._tp_engine is not None:
            self._tp_engine.restore_slot(int(slot_idx))
            return
        s0 = slot_idx + 1
        s1 = s0 + (DN_CONV - 1)
        for dst, src in zip(self._rec_in_list, self._rec_srcs[slot_idx]):
            dst.copy_(src)
        for dst, buf in zip(self._conv_list, self._conv_buf_list):
            dst.copy_(buf[:, s0:s1, :])

    @torch.inference_mode()
    def reset(self, req: Req | None = None) -> None:
        self._set_kv_seq(0)
        self._set_mtp_seq(0)
        if self._tp_engine is not None:
            self._tp_engine.reset_gdn()
        else:
            for c in self._conv_list:
                c.zero_()
            for r in self._rec_in_list:
                r.zero_()
        self._mtp_prefill_pending = False
        self._mtp_hidden_cur = None
        self._prev_mtp_logits = None
        self._next_draft_id = None
        self._step_kv_rows = 0
        self._last_step_accept_count = None
        self.tail_unbacked = False
        self._phase_cpu = False
        self._phase_before_confirm = False
        self.temperature_phase.zero_()
        self._last_turn_vision = None
        self._reasoning_checkpoint = None
        self._decode_start_checkpoint = None
        if self.action_grammar is not None:
            self.action_grammar.reset()
        if req is not None:
            req.pos = 0
            req.rope_pos = 0

    @torch.inference_mode()
    def snapshot_reasoning_state(self, req: Req) -> dict:
        if self._tp_engine is not None:
            self._tp_engine.save_gdn_bank(0)
            ckpt = {
                "kv_seq": self._kv_seq_cpu,
                "mtp_seq": self._mtp_seq_cpu,
                "mtp_seq_cpu": self._mtp_seq_cpu,
                "pos": int(req.pos),
                "rope_pos": int(req.rope_pos),
                "cpp_bank": 0,
            }
            self._reasoning_checkpoint = ckpt
            return ckpt
        conv_snap = [c.clone() for c in self._conv_list]
        rec_snap = [r.clone() for r in self._rec_in_list]
        ckpt = {
            "kv_seq": self._kv_seq_cpu,
            "mtp_seq": self._mtp_seq_cpu,
            "mtp_seq_cpu": self._mtp_seq_cpu,
            "pos": int(req.pos),
            "rope_pos": int(req.rope_pos),
            "conv": conv_snap,
            "rec_in": rec_snap,
        }
        self._reasoning_checkpoint = ckpt
        return ckpt

    @torch.inference_mode()
    def restore_reasoning_state(self, req: Req, checkpoint: dict | None = None) -> dict:
        if checkpoint is None:
            checkpoint = self._reasoning_checkpoint
        if checkpoint is None:
            raise RuntimeError("No reasoning state checkpoint available to restore")
        self._set_kv_seq(checkpoint["kv_seq"])
        self._set_mtp_seq(checkpoint["mtp_seq"])
        req.pos = int(checkpoint["pos"])
        req.rope_pos = int(checkpoint["rope_pos"])
        if self._tp_engine is not None and "cpp_bank" in checkpoint:
            self._tp_engine.load_gdn_bank(int(checkpoint["cpp_bank"]))
        else:
            for dst, src in zip(self._conv_list, checkpoint["conv"]):
                dst.copy_(src)
            for dst, src in zip(self._rec_in_list, checkpoint["rec_in"]):
                dst.copy_(src)
        self._mtp_prefill_pending = False
        self._mtp_hidden_cur = None
        self._prev_mtp_logits = None
        self._next_draft_id = None
        self._step_kv_rows = 0
        self._last_step_accept_count = None
        self.tail_unbacked = False
        self._phase_cpu = False
        self._phase_before_confirm = False
        self.temperature_phase.zero_()
        if self.action_grammar is not None:
            self.action_grammar.reset()
        return checkpoint

    @torch.inference_mode()
    def snapshot_decode_start(self, req: Req) -> dict:
        if (
            not self._mtp_prefill_pending
            or req.pos != self._mtp_prefill_pos
            or req.rope_pos != self._mtp_prefill_rope_pos
        ):
            raise RuntimeError("Decode checkpoint requires a fresh prefill boundary")
        if self._tp_engine is not None:
            self._tp_engine.save_gdn_bank(1)
            mtp_live = [self.mtp_kc[:, :, -2:, :], self.mtp_vc[:, :, -2:, :]]
            if self._decode_start_buffers is None:
                self._decode_start_buffers = [torch.empty_like(t) for t in mtp_live]
            for dst, src in zip(self._decode_start_buffers, mtp_live):
                dst.copy_(src)
            ckpt = {
                "buffers": self._decode_start_buffers,
                "cpp_bank": 1,
                "kv_seq": self._kv_seq_cpu,
                "mtp_seq": self._mtp_seq_cpu,
                "pos": int(req.pos),
                "rope_pos": int(req.rope_pos),
                "mtp_prefill_pending": self._mtp_prefill_pending,
                "mtp_prefill_pos": self._mtp_prefill_pos,
                "mtp_prefill_rope_pos": self._mtp_prefill_rope_pos,
                "step_kv_rows": self._step_kv_rows,
                "tail_unbacked": self.tail_unbacked,
            }
            self._decode_start_checkpoint = ckpt
            return ckpt
        live = [
            *self._conv_list,
            *self._rec_in_list,
            self.mtp_kc[:, :, -2:, :],
            self.mtp_vc[:, :, -2:, :],
        ]
        if self._decode_start_buffers is None:
            self._decode_start_buffers = [torch.empty_like(t) for t in live]
        for dst, src in zip(self._decode_start_buffers, live):
            dst.copy_(src)
        ckpt = {
            "buffers": self._decode_start_buffers,
            "kv_seq": self._kv_seq_cpu,
            "mtp_seq": self._mtp_seq_cpu,
            "pos": int(req.pos),
            "rope_pos": int(req.rope_pos),
            "mtp_prefill_pending": self._mtp_prefill_pending,
            "mtp_prefill_pos": self._mtp_prefill_pos,
            "mtp_prefill_rope_pos": self._mtp_prefill_rope_pos,
            "step_kv_rows": self._step_kv_rows,
            "tail_unbacked": self.tail_unbacked,
        }
        self._decode_start_checkpoint = ckpt
        return ckpt

    @torch.inference_mode()
    def restore_decode_start(self, req: Req, checkpoint: dict) -> None:
        if checkpoint is not self._decode_start_checkpoint:
            raise RuntimeError("Decode checkpoint is stale or belongs to another executor")
        if self._tp_engine is not None and "cpp_bank" in checkpoint:
            self._tp_engine.load_gdn_bank(int(checkpoint["cpp_bank"]))
            mtp_live = [self.mtp_kc[:, :, -2:, :], self.mtp_vc[:, :, -2:, :]]
            for dst, src in zip(mtp_live, checkpoint["buffers"]):
                dst.copy_(src)
        else:
            live = [
                *self._conv_list,
                *self._rec_in_list,
                self.mtp_kc[:, :, -2:, :],
                self.mtp_vc[:, :, -2:, :],
            ]
            for dst, src in zip(live, checkpoint["buffers"]):
                dst.copy_(src)
        self._set_kv_seq(checkpoint["kv_seq"])
        self._set_mtp_seq(checkpoint["mtp_seq"])
        req.pos = int(checkpoint["pos"])
        req.rope_pos = int(checkpoint["rope_pos"])
        self._mtp_prefill_pending = checkpoint["mtp_prefill_pending"]
        self._mtp_prefill_pos = checkpoint["mtp_prefill_pos"]
        self._mtp_prefill_rope_pos = checkpoint["mtp_prefill_rope_pos"]
        self._step_kv_rows = checkpoint["step_kv_rows"]
        self.tail_unbacked = checkpoint["tail_unbacked"]
        self._mtp_hidden_cur = None
        self._prev_mtp_logits = None
        self._next_draft_id = None

    def _spinback_factors(self, rope_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        half = ROT_DIMS // 2
        inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=self.device, dtype=torch.float32) / half))
        angle = float(rope_count) * inv_freq
        return angle.cos().repeat(2), angle.sin().repeat(2)

    @torch.inference_mode()
    def evict_mtp_span(self, offset: int, mtp_count: int, rope_count: int, _sync_tp2: bool = True) -> bool:
        seq = self._mtp_seq_cpu
        if offset < 0 or mtp_count < 0 or offset + mtp_count > seq or rope_count < 0:
            return False
        new_seq = seq - mtp_count
        if new_seq > offset:
            if mtp_count:
                self.mtp_kc[:, :, offset:new_seq, :].copy_(
                    self.mtp_kc[:, :, offset + mtp_count : seq, :].clone()
                )
                self.mtp_vc[:, :, offset:new_seq, :].copy_(
                    self.mtp_vc[:, :, offset + mtp_count : seq, :].clone()
                )
            if rope_count:
                cos_c, sin_c = self._spinback_factors(rope_count)
                ops.spin_back_k_cache_bnsd(self.mtp_kc, offset, new_seq, cos_c, sin_c, rot_dims=ROT_DIMS)
        self._set_mtp_seq(new_seq)
        return True

    @torch.inference_mode()
    def evict_oldest_mtp(self, mtp_count: int, rope_count: int) -> None:
        if mtp_count < 0:
            return
        self.evict_mtp_span(0, min(mtp_count, self._mtp_seq_cpu), rope_count)

    @torch.inference_mode()
    def evict_turn_span(
        self,
        req: Req,
        evict_count: int,
        offset: int,
        rope_count: int | None = None,
        mtp_count: int | None = None,
        mtp_offset: int = 0,
    ) -> bool:
        seq = int(req.pos)
        if rope_count is None:
            rope_count = evict_count
        invalid = (
            offset < 0
            or evict_count < 0
            or offset + evict_count > seq
            or rope_count < 0
            or req.pos < evict_count
            or req.rope_pos < rope_count
        )
        if mtp_count is not None:
            invalid = invalid or (mtp_offset < 0 or mtp_count < 0 or mtp_offset + mtp_count > self._mtp_seq_cpu)
        if invalid:
            print(f"[NPU evict] skip: seq={seq} offset={offset} evict_count={evict_count}", flush=True)
            return False

        if mtp_count is None:
            self._set_mtp_seq(0)
        else:
            self.evict_mtp_span(mtp_offset, mtp_count, rope_count)

        new_seq = seq - evict_count
        cos_c = sin_c = None
        if rope_count and new_seq > offset:
            cos_c, sin_c = self._spinback_factors(rope_count)

        if self._tp_engine is not None:
            if new_seq > offset and (evict_count > 0 or cos_c is not None):
                self._tp_engine.evict_kv(
                    int(offset), int(evict_count), int(seq),
                    cos_c.contiguous() if cos_c is not None else None,
                    sin_c.contiguous() if sin_c is not None else None,
                )
        else:
            for r, dev in enumerate(self.tp_devices):
                for i in ATTN_LAYERS:
                    if evict_count and new_seq > offset:
                        self.kc_tp[r][i][:, :, offset:new_seq, :].copy_(
                            self.kc_tp[r][i][:, :, offset + evict_count : seq, :].clone()
                        )
                        self.vc_tp[r][i][:, :, offset:new_seq, :].copy_(
                            self.vc_tp[r][i][:, :, offset + evict_count : seq, :].clone()
                        )
                    if cos_c is not None:
                        ops.spin_back_k_cache_bnsd(self.kc_tp[r][i], offset, new_seq, cos_c, sin_c, rot_dims=ROT_DIMS)

        self._set_kv_seq(new_seq)
        req.pos -= evict_count
        req.rope_pos -= rope_count
        return True

    @torch.inference_mode()
    def evict_oldest_turn(
        self,
        req: Req,
        evict_count: int,
        offset: int,
        rope_count: int | None = None,
        mtp_count: int | None = None,
    ) -> bool:
        return self.evict_turn_span(
            req, evict_count, offset, rope_count=rope_count, mtp_count=mtp_count, mtp_offset=0
        )

    @torch.inference_mode()
    def truncate_step(self, req: Req, keep: int) -> None:
        if keep < 1 or keep > self._step_kv_rows:
            return
        drop = self._step_kv_rows - keep
        if drop > 0:
            self._set_kv_seq(self._kv_seq_cpu - drop)
            req.pos -= drop
            req.rope_pos -= drop
            if keep < 4 and self.use_mtp:
                self._restore_slot(keep - 1)
        if MTP_ROLLBACK and self._last_step_accept_count is not None:
            idx = max(keep - 2, 0)
            acc_kept = min(self._last_step_accept_count, self._last_step_chain_entries)
            drop_mtp = max(0, acc_kept - idx - 1) + 1
            if drop_mtp > 0:
                self._set_mtp_seq(max(0, self._mtp_seq_cpu - drop_mtp))
            self._last_step_accept_count = None
        self._step_kv_rows = keep

    def turn_tail_ids(self, tail: int | None, already_closed: bool) -> torch.Tensor:
        ids = [] if tail is None else [int(tail)]
        if not already_closed:
            ids.append(st.IM_END_ID)
        ids.append(st.NEWLINE_ID)
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        t._cpu_token_ids = ids
        return t

    def _prefill_chunk(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_start: int,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        if self._tp_engine is not None and B == 1:
            x_c = x.contiguous()
            cos_c = rope_cos.reshape(T, ROT_DIMS).contiguous()
            sin_c = rope_sin.reshape(T, ROT_DIMS).contiguous()
            out = torch.empty_like(x_c)
            self._tp_engine.forward(x_c, cos_c, sin_c, out, T, int(kv_start), False, False)
            return out

        qk_inner = self.local_dn_k_heads * DN_DIM
        v_inner = self.local_dn_v_heads * DN_DIM
        gdn_scale = DN_DIM ** -0.5

        for i, lw in enumerate(self.w.layers):
            h = ops.gemma_rms_norm(x, lw.norm1)
            if i in ATTN_LAYERS:
                qkv = ops.nz_linear(h, lw.qkv_nz)
                fused = ascendc_ops.gqa_qk_norm_rope_kvwrite(
                    qkv, lw.qn, lw.kn, rope_cos, rope_sin, self.kc[i], self.vc[i], kv_start,
                    q_heads=self.local_q_heads, kv_heads=self.local_kv_heads, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
                )
                if fused is not None:
                    q, gate = fused
                    attn_out = ops.gqa_prefill_attn(q, None, None, self.kc[i], self.vc[i], kv_start)
                else:
                    q, k, v, gate = ops.qk_norm_rope(
                        qkv, lw.qn, lw.kn, rope_cos, rope_sin,
                        q_heads=self.local_q_heads, kv_heads=self.local_kv_heads, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
                    )
                    attn_out = ops.gqa_prefill_attn(q, k, v, self.kc[i], self.vc[i], kv_start)
                gated = attn_out.reshape(B, T, -1) * torch.sigmoid(gate)
                x = x + ops.nz_linear(gated, lw.o_nz)
            else:
                in_out = ops.nz_linear(h, lw.in_nz)
                iqkv, iz, ib_pad, _ = lw.in_split
                qkv = in_out[:, :, :iqkv]
                z = in_out[:, :, iqkv : iqkv + iz]
                b = in_out[:, :, iqkv + iz : iqkv + iz + self.local_dn_v_heads]
                a = in_out[:, :, iqkv + iz + ib_pad : iqkv + iz + ib_pad + self.local_dn_v_heads]
                conv_state, rec_state = self.dn[i][0], self.dn[i][1]
                qkv_conv = ops.causal_conv1d_prefill(qkv, conv_state, lw.conv_w_taps)
                q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
                q_g = q_raw.view(B, T, self.local_dn_k_heads, DN_DIM)
                k_g = k_raw.view(B, T, self.local_dn_k_heads, DN_DIM)
                v_g = v_raw.view(B, T, self.local_dn_v_heads, DN_DIM)
                gdn_out = ops.gdn_prefill_chunked(
                    lw.A_log[: self.local_dn_v_heads], a, b, lw.dt[: self.local_dn_v_heads],
                    q_g, k_g, v_g, rec_state, scale=gdn_scale, chunk_size=GDN_CHUNK_SIZE,
                )
                z4d = z.view(B, T, self.local_dn_v_heads, DN_DIM)
                gated = ops.plain_rms_norm_gated(gdn_out, z4d, lw.normw).reshape(B, T, v_inner)
                x = x + ops.nz_linear(gated, lw.out_nz)

            h2 = ops.gemma_rms_norm(x, lw.norm2)
            gu = ops.nz_linear(h2, lw.gateup_nz)
            down = ops.nz_linear(ascendc_ops.swiglu(gu), lw.down_nz)
            x = x + down
        return x

    def _populate_mtp_prefill_tail(
        self,
        e_tail: torch.Tensor,
        x_tail: torch.Tensor,
        rc_tail: torch.Tensor,
        rs_tail: torch.Tensor,
        max_tokens: int,
    ) -> int:
        if not self.use_mtp or self.w.mtp is None:
            return 0
        L = int(x_tail.shape[1])
        M = min(max(L - 1, 0), max(0, int(max_tokens)))
        avail = self.mtp_max_len - self._mtp_seq_cpu
        M = min(M, max(0, avail))
        if M <= 0:
            return 0
        mtp = self.w.mtp
        start = L - 1 - M
        e_in = e_tail[:, start + 1 : L]
        h_in = ops.gemma_rms_norm(x_tail[:, start : L - 1], self.w.norm)
        c_in = rc_tail[start : L - 1]
        s_in = rs_tail[start : L - 1]

        cat = torch.cat([ops.gemma_rms_norm(e_in, mtp.pre_fc_norm_e), ops.gemma_rms_norm(h_in, mtp.pre_fc_norm_h)], dim=-1)
        h_fc = ops.nz_linear(cat, mtp.fc_nz)
        h_n1 = ops.gemma_rms_norm(h_fc, mtp.norm1)
        qkv = ops.nz_linear(h_n1, mtp.qkv_nz)
        _, k, v, _ = ops.qk_norm_rope(
            qkv, mtp.qn, mtp.kn, c_in, s_in,
            q_heads=Q_HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
        )
        cur = self._mtp_seq_cpu
        self.mtp_kc[:, :, cur : cur + M, :].copy_(k.transpose(1, 2))
        self.mtp_vc[:, :, cur : cur + M, :].copy_(v.transpose(1, 2))
        self._set_mtp_seq(cur + M)
        return M

    @torch.inference_mode()
    def prefill(
        self,
        req: Req,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, None]:
        self._decode_start_checkpoint = None
        T = int(input_ids.shape[1])
        assert req.pos + T <= self.max_len, f"KV buffer full: {req.pos} + {T} > {self.max_len}"

        x = F.embedding(input_ids, self.w.embed)
        vis_override = self._next_prefill_vision_embeds
        skip_lm_head = bool(self._next_prefill_skip_lm_head)
        mtp_cap = self._next_prefill_mtp_cap
        self._next_prefill_vision_embeds = None
        self._next_prefill_skip_lm_head = False
        self._next_prefill_mtp_cap = None

        use_mrope = False
        pos_ids = None
        if vis_override is not None:
            _insert_vision(x, input_ids, vis_override, st.IMAGE_PAD_ID)
            pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
            use_mrope = True
        elif pixel_values is not None and self.w.vit is not None:
            vis = vit_forward(pixel_values, grid_thw, self.w.vit)
            cpu_grid = getattr(grid_thw, "_cpu_grid", None)
            if cpu_grid is None:
                cpu_grid = grid_thw.tolist()
            t_l, h_l, w_l = cpu_grid[-1]
            n_vis_last = (int(t_l) * int(h_l) * int(w_l)) // (self.w.vit.merge ** 2)
            self._last_turn_vision = (
                (vis[-n_vis_last:].clone(), (int(t_l), int(h_l), int(w_l)))
                if vis.shape[0] >= n_vis_last > 0
                else None
            )
            _insert_vision(x, input_ids, vis, st.IMAGE_PAD_ID)
            pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
            use_mrope = True
        else:
            self._last_turn_vision = None

        mtp_limit = (
            0
            if (not MTP_LOCAL_PREFILL or not self.use_mtp)
            else (MTP_LOCAL_MAX_CHUNK if mtp_cap is None else max(0, int(mtp_cap)))
        )

        x_last = e_tail = rc_last = rs_last = None
        m_keep = 1
        start_rope = req.rope_pos
        for c0 in range(0, T, PREFILL_CHUNK):
            c1 = min(c0 + PREFILL_CHUNK, T)
            cl = c1 - c0
            x_c = x[:, c0:c1].contiguous()
            if use_mrope:
                rope_cos, rope_sin = build_rope_mrope(pos_ids[:, c0:c1])
            else:
                rope_cos, rope_sin = build_rope(cl, offset=start_rope + c0, device=self.device)
            if c1 == T and mtp_limit > 0 and cl > 1:
                m_keep = min(cl, mtp_limit + 1)
                e_tail = x_c[:, -m_keep:].clone()
            else:
                m_keep = 1
            x_last = self._prefill_chunk(x_c, rope_cos, rope_sin, req.pos)
            rc_last, rs_last = rope_cos, rope_sin
            req.pos += cl
            self._set_kv_seq(req.pos)

        if use_mrope:
            next_rope = getattr(pos_ids, "_next_rope", None)
            req.rope_pos = int(next_rope) if next_rope is not None else (int(pos_ids.max().item()) + 1)
        else:
            req.rope_pos += T

        if e_tail is not None and x_last is not None:
            self._populate_mtp_prefill_tail(e_tail, x_last[:, -m_keep:, :], rc_last[-m_keep:], rs_last[-m_keep:], mtp_limit)

        hidden_last = ops.gemma_rms_norm(x_last[:, -1:, :], self.w.norm)
        self._prefill_hidden.copy_(hidden_last)
        self._mtp_prefill_pos = req.pos
        self._mtp_prefill_rope_pos = req.rope_pos
        self._mtp_prefill_pending = True

        if skip_lm_head:
            return None, None
        logits = ops.nz_linear(hidden_last, self.w.lm_nz)
        return logits, None

    def _decode_trunk(
        self,
        tok_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_seq: int,
    ) -> torch.Tensor:
        B, T = tok_ids.shape
        x = F.embedding(tok_ids, self.w.embed)
        if self._tp_engine is not None and B == 1:
            x_c = x.contiguous()
            cos_c = cos.reshape(T, ROT_DIMS).contiguous()
            sin_c = sin.reshape(T, ROT_DIMS).contiguous()
            out = torch.empty_like(x_c)
            self._tp_engine.forward(x_c, cos_c, sin_c, out, T, int(kv_seq), True, True)
            return out

        qk_inner = self.local_dn_k_heads * DN_DIM
        v_inner = self.local_dn_v_heads * DN_DIM
        gdn_scale = DN_DIM ** -0.5

        for i, lw in enumerate(self.w.layers):
            h = ops.gemma_rms_norm(x, lw.norm1)
            if i in ATTN_LAYERS:
                qkv = ops.nz_linear(h, lw.qkv_nz)
                fused = ascendc_ops.gqa_qk_norm_rope_kvwrite(
                    qkv, lw.qn, lw.kn, cos, sin, self.kc[i], self.vc[i], kv_seq,
                    q_heads=self.local_q_heads, kv_heads=self.local_kv_heads, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
                )
                if fused is not None:
                    q, gate = fused
                    attn_out = ops.gqa_decode_attn(q, None, None, self.kc[i], self.vc[i], kv_seq)
                else:
                    q, k, v, gate = ops.qk_norm_rope(
                        qkv, lw.qn, lw.kn, cos, sin,
                        q_heads=self.local_q_heads, kv_heads=self.local_kv_heads, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
                    )
                    attn_out = ops.gqa_decode_attn(q, k, v, self.kc[i], self.vc[i], kv_seq)
                gated = attn_out.reshape(B, T, -1) * torch.sigmoid(gate)
                x = x + ops.nz_linear(gated, lw.o_nz)
            else:
                in_out = ops.nz_linear(h, lw.in_nz)
                iqkv, iz, ib_pad, _ = lw.in_split
                qkv = in_out[:, :, :iqkv]
                z = in_out[:, :, iqkv : iqkv + iz]
                b = in_out[:, :, iqkv + iz : iqkv + iz + self.local_dn_v_heads]
                a = in_out[:, :, iqkv + iz + ib_pad : iqkv + iz + ib_pad + self.local_dn_v_heads]
                conv, rec, rec0, rec1, rec2, conv_buf = self.dn[i]
                if T == 4:
                    qkv_conv = ascendc_ops.causal_conv1d_step_t4(qkv, conv, conv_buf, lw.conv_w_taps)
                    q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
                    q_g = q_raw.view(B, 4, self.local_dn_k_heads, DN_DIM)
                    k_g = k_raw.view(B, 4, self.local_dn_k_heads, DN_DIM)
                    v_g = v_raw.view(B, 4, self.local_dn_v_heads, DN_DIM)
                    gdn_out = ascendc_ops.gdn_step_t4(
                        lw.A_log, a, b, lw.dt, q_g, k_g, v_g, rec, rec0, rec1, rec2, scale=gdn_scale
                    )
                else:
                    qkv_conv = ops.causal_conv1d_step_t1(qkv, conv, lw.conv_w_taps)
                    q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
                    q_g = q_raw.view(B, T, self.local_dn_k_heads, DN_DIM)
                    k_g = k_raw.view(B, T, self.local_dn_k_heads, DN_DIM)
                    v_g = v_raw.view(B, T, self.local_dn_v_heads, DN_DIM)
                    gdn_out = ops.gdn_prefill_sequential(
                        lw.A_log[: self.local_dn_v_heads], a, b, lw.dt[: self.local_dn_v_heads],
                        q_g, k_g, v_g, rec, scale=gdn_scale,
                    )
                z4d = z.view(B, T, self.local_dn_v_heads, DN_DIM)
                gated = ascendc_ops.plain_rms_norm_gated(gdn_out, z4d, lw.normw).reshape(B, T, v_inner)
                x = x + ops.nz_linear(gated, lw.out_nz)

            h2 = ops.gemma_rms_norm(x, lw.norm2)
            gu = ops.nz_linear(h2, lw.gateup_nz)
            down = ops.nz_linear(ascendc_ops.swiglu(gu), lw.down_nz)
            x = x + down

        return ops.gemma_rms_norm(x, self.w.norm)

    def _q_prob_at(self, q_raw: torch.Tensor, q_tag: str, tok_id: int) -> float:
        """O(1) lookup of draft probability q(tok_id) without materializing 248K vectors."""
        if q_tag == "compact_cpu":
            loc = int(self.action_grammar.vocab_to_compact_cpu[tok_id])
            return float(q_raw[loc].item()) if loc >= 0 else 0.0
        if q_tag == "reason_short":
            loc = int(self.w.reason_draft_to_local[tok_id])
            return float(q_raw[loc].item()) if loc >= 0 else 0.0
        return float(q_raw[tok_id].item())

    def _q_probs_on_indices_cpu(self, q_raw: torch.Tensor, q_tag: str, idx_cpu: torch.Tensor) -> torch.Tensor:
        """Fetch draft probabilities q[idx_cpu] on CPU for a small sparse support (<= 512 tokens)."""
        n = int(idx_cpu.numel())
        if n == 0:
            return torch.empty(0, dtype=torch.float32)
        if q_tag == "compact_cpu":
            lut = self.action_grammar.vocab_to_compact_cpu
            locs = torch.as_tensor(lut[idx_cpu.numpy()], dtype=torch.long)
            out = torch.zeros(n, dtype=torch.float32)
            valid = locs >= 0
            if bool(valid.any()):
                out[valid] = q_raw[locs[valid]]
            return out
        if q_tag == "reason_short":
            locs = torch.as_tensor(self.w.reason_draft_to_local[idx_cpu.numpy()], dtype=torch.long)
            out = torch.zeros(n, dtype=torch.float32)
            valid = locs >= 0
            if bool(valid.any()):
                vals = q_raw.index_select(0, locs[valid].to(device=self.device, dtype=torch.long)).cpu()
                out[valid] = vals
            return out
        return q_raw.index_select(0, idx_cpu.to(device=self.device, dtype=torch.long)).cpu()

    def _q_to_full_dev(self, q_raw: torch.Tensor, q_tag: str) -> torch.Tensor:
        """Materialize full [VOCAB] NPU tensor only for the rare flat-distribution fallback."""
        if q_tag == "full_dev":
            return q_raw
        q_full = torch.zeros(VOCAB, dtype=torch.float32, device=self.device)
        if q_tag == "compact_cpu":
            q_full.scatter_(0, self.action_grammar.non_thought_ids, q_raw.to(self.device))
        elif q_tag == "reason_short":
            q_full.scatter_(0, self.w.reason_draft_ids, q_raw)
        return q_full

    def _mtp_hop(
        self,
        hidden: torch.Tensor,
        cur_tok_id: int,
        rope_pos: int,
        in_thought_phase: bool,
        grammar_state_in: int,
    ) -> tuple[torch.Tensor, int, torch.Tensor, str, int]:
        mtp = self.w.mtp
        # Zero-copy slice from on-device embedding table (avoids H2D torch.tensor allocation)
        embed = self.w.embed[cur_tok_id : cur_tok_id + 1].unsqueeze(0)
        cat = torch.cat(
            [ops.gemma_rms_norm(embed, mtp.pre_fc_norm_e), ops.gemma_rms_norm(hidden, mtp.pre_fc_norm_h)],
            dim=-1,
        )
        h = ops.nz_linear(cat, mtp.fc_nz)
        h_n1 = ops.gemma_rms_norm(h, mtp.norm1)

        cos, sin = self._rope_at(rope_pos, 1)
        qkv = ops.nz_linear(h_n1, mtp.qkv_nz)
        seq = min(self._mtp_seq_cpu, self.mtp_max_len - 1)
        fused = ascendc_ops.gqa_qk_norm_rope_kvwrite(
            qkv, mtp.qn, mtp.kn, cos, sin, self.mtp_kc, self.mtp_vc, seq,
            q_heads=Q_HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
        )
        if fused is not None:
            q, gate = fused
            attn_out = ops.gqa_decode_attn(q, None, None, self.mtp_kc, self.mtp_vc, seq)
        else:
            q, k, v, gate = ops.qk_norm_rope(
                qkv, mtp.qn, mtp.kn, cos, sin,
                q_heads=Q_HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, rot_dims=ROT_DIMS,
            )
            attn_out = ops.gqa_decode_attn(q, k, v, self.mtp_kc, self.mtp_vc, seq)
        self._set_mtp_seq(seq + 1)

        gated = attn_out.reshape(1, 1, -1) * torch.sigmoid(gate)
        h = h + ops.nz_linear(gated, mtp.o_nz)

        h_n2 = ops.gemma_rms_norm(h, mtp.norm2)
        gu = ops.nz_linear(h_n2, mtp.gateup_nz)
        h = h + ops.nz_linear(ascendc_ops.swiglu(gu), mtp.down_nz)
        act = ops.gemma_rms_norm(h, mtp.norm)

        out_thought = self._advance_phase(in_thought_phase, cur_tok_id)
        g = self.action_grammar
        g_out = g.next_state(grammar_state_in, cur_tok_id) if g is not None else -1

        if g is not None and g.sparse_head and g_out != g.thought:
            # Transfer 475 floats (1.9 KB) once to CPU -> ~15 us mask+softmax+sample, zero NPU syncs
            compact_cpu = g.project_compact(act)[0, 0].cpu()
            if self.mtp_action_grammar:
                compact_cpu = g.mask_compact_row_cpu(compact_cpu, g_out)
            q_probs_cpu = apply_top_p_probs_cpu(compact_cpu, MTP_ACTION_TEMPERATURE, 1.0)
            c_idx = sample_from_probs_cpu(q_probs_cpu)
            draft_id = int(g.compact_ids_cpu[c_idx])
            return act, draft_id, q_probs_cpu, "compact_cpu", g_out

        temp = MTP_REASONING_TEMPERATURE if out_thought else MTP_ACTION_TEMPERATURE
        if out_thought and self.w.reason_draft_lm_nz is not None:
            short = ops.nz_linear(act, self.w.reason_draft_lm_nz)[0, 0, : self.w.reason_draft_k].float()
            if temp != 1.0:
                short = short / float(temp)
            q_short = torch.softmax(short - short.max(), dim=-1)
            s_idx = sample_from_probs(q_short)
            draft_id = int(self.w.reason_draft_ids_cpu[s_idx])
            # Keep sparse [65536] q_short on NPU — avoid 3x 1 MB zeros + scatter_(248320) per step!
            return act, draft_id, q_short, "reason_short", g_out

        if (not out_thought) and self.w.draft_lm_nz is not None:
            short = ops.nz_linear(act, self.w.draft_lm_nz)[0, 0, : self.w.draft_k].float()
            q_short = apply_top_p_probs(short, temp, 1.0)
            q_full = torch.zeros(VOCAB, dtype=torch.float32, device=self.device)
            q_full.scatter_(0, self.w.draft_ids, q_short)
            if g is not None and self.mtp_action_grammar:
                masked = torch.where(g.mask_full_row(torch.zeros_like(q_full), g_out) > -1e29, q_full, 0.0)
                msum = masked.sum()
                if msum > 0:
                    q_full = masked / msum
                else:
                    q_full.zero_()
                    q_full[g.fallback] = 1.0
            draft_id = sample_from_probs(q_full)
            return act, draft_id, q_full, "full_dev", g_out

        full_logits = ops.nz_linear(act, self.w.lm_nz)[0, 0].float()
        if g is not None and self.mtp_action_grammar and g_out != g.thought:
            full_logits = g.mask_full_row(full_logits, g_out)
        q_full = apply_top_p_probs(full_logits, temp, 1.0)
        draft_id = sample_from_probs(q_full)
        return act, draft_id, q_full, "full_dev", g_out

    def _decode_step_t1(self, req: Req, confirm_id: int) -> list[int]:
        cos, sin = self._rope_at(req.rope_pos, 1)
        tok_t = torch.tensor([[confirm_id]], dtype=torch.long, device=self.device)
        hidden = self._decode_trunk(tok_t, cos, sin, req.pos)

        req.pos += 1
        req.rope_pos += 1
        self._set_kv_seq(req.pos)
        self._step_kv_rows = 1

        phase_after = self._advance_phase(self._phase_before_confirm, confirm_id)
        self._phase_before_confirm = phase_after
        self._phase_cpu = phase_after
        self.temperature_phase.fill_(phase_after)

        temp = self.reasoning_temperature if phase_after else self.action_temperature
        top_p = self.reasoning_top_p if phase_after else self.action_top_p

        g = self.action_grammar
        if g is not None:
            s_next = g.next_state(g.state_int, confirm_id)
            if s_next < 0:
                raise RuntimeError("Invalid action grammar state in T=1 decode")
            g.set_state_int(s_next)
            if g.sparse_head and s_next != g.thought:
                compact_cpu = g.mask_compact_row_cpu(g.project_compact(hidden)[0, 0].cpu(), s_next)
                probs_cpu = apply_top_p_probs_cpu(compact_cpu, temp, top_p)
                tok_out = int(g.compact_ids_cpu[sample_from_probs_cpu(probs_cpu)])
                self._phase_cpu = self._advance_phase(phase_after, tok_out)
                return [tok_out]
            full_logits = g.mask_full_row(ops.nz_linear(hidden, self.w.lm_nz)[0, 0].float(), s_next)
        else:
            full_logits = ops.nz_linear(hidden, self.w.lm_nz)[0, 0].float()
            if self.action_only_enabled:
                full_logits.index_fill_(0, self.action_only_forbidden_ids, -1e30)

        probs = apply_top_p_probs(full_logits, temp, top_p)
        tok_out = sample_from_probs(probs)
        self._phase_cpu = self._advance_phase(phase_after, tok_out)
        return [tok_out]

    def _ensure_mtp_seed(self, req: Req, first_tok_int: int) -> None:
        if not self._mtp_prefill_pending:
            return
        if req.pos != self._mtp_prefill_pos or req.rope_pos != self._mtp_prefill_rope_pos:
            raise RuntimeError("Prompt positions changed before first MTP draft")
        g_in = self.action_grammar.state_int if self.action_grammar is not None else -1
        h_out, d0, q0, q0_tag, g_out = self._mtp_hop(
            self._prefill_hidden,
            first_tok_int,
            rope_pos=req.rope_pos - 1,
            in_thought_phase=self._phase_before_confirm,
            grammar_state_in=g_in,
        )
        self._mtp_hidden_cur = h_out
        self._mtp_grammar_state_cur = g_out
        self._prev_mtp_logits = (q0, q0_tag)
        self._next_draft_id = d0
        self._mtp_prefill_pending = False

    def _decode_step_spec4(self, req: Req, confirm_id: int) -> tuple[list[int], int, int]:
        self._ensure_mtp_seed(req, confirm_id)
        d0 = int(self._next_draft_id)
        q0, q0_tag = self._prev_mtp_logits
        h_mtp = self._mtp_hidden_cur
        g_mtp = self._mtp_grammar_state_cur

        p0 = self._advance_phase(self._phase_before_confirm, confirm_id)
        h_mtp1, d1, q1, q1_tag, g_mtp1 = self._mtp_hop(
            h_mtp, d0, rope_pos=req.rope_pos, in_thought_phase=p0, grammar_state_in=g_mtp
        )
        p1 = self._advance_phase(p0, d0)
        _, d2, q2, q2_tag, _ = self._mtp_hop(
            h_mtp1, d1, rope_pos=req.rope_pos + 1, in_thought_phase=p1, grammar_state_in=g_mtp1
        )
        p2 = self._advance_phase(p1, d1)
        p3 = self._advance_phase(p2, d2)

        chain_entries = 2
        self._last_step_chain_entries = chain_entries
        self._last_step_drafts = 3

        verify_ids = [confirm_id, d0, d1, d2]
        tok_t = torch.tensor([verify_ids], dtype=torch.long, device=self.device)
        cos, sin = self._rope_at(req.rope_pos, 4)
        hidden4 = self._decode_trunk(tok_t, cos, sin, req.pos)

        g = self.action_grammar
        states = g.scan_cpu(verify_ids) if g is not None else [-1, -1, -1, -1]
        phases = [p0, p1, p2, p3]
        drafts = [d0, d1, d2]
        qs = [(q0, q0_tag), (q1, q1_tag), (q2, q2_tag)]

        all_non_thought = (g is not None and g.sparse_head and all(s != g.thought for s in states))
        compact_ids_cpu_t = None
        thk_batch_cache: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}

        if all_non_thought:
            # Single 7.6 KB D2H transfer for all 4 rows -> entire verify+sample loop runs on CPU (~40 us)!
            logits_4_cpu = g.project_compact(hidden4)[0].cpu()
            logits_4 = None
        else:
            logits_4 = ops.nz_linear(hidden4, self.w.lm_nz)[0].float()
            logits_4_cpu = None
            # Batched NPU top-512 prep for all thought rows in ONE pass (~24 KB D2H total!)
            if g is not None:
                thk_rows = [r for r in range(4) if states[r] == g.thought]
                if thk_rows:
                    sub = logits_4[thk_rows]
                    t_mask = g.thought_legal_dev.unsqueeze(0)
                    r_temp = self.reasoning_temperature
                    if r_temp != 1.0:
                        sub = torch.where(t_mask, sub / r_temp, -1e30)
                    else:
                        sub = torch.where(t_mask, sub, -1e30)
                    tv, ti = torch.topk(sub, k=512, dim=-1, sorted=True)
                    mx = tv[:, :1]
                    z_all = torch.exp(sub - mx).sum(dim=-1)
                    tv_cpu = tv.cpu()
                    ti_cpu = ti.cpu()
                    z_cpu = z_all.cpu()
                    for idx_b, r_row in enumerate(thk_rows):
                        thk_batch_cache[r_row] = (tv_cpu[idx_b], ti_cpu[idx_b], float(z_cpu[idx_b].item()))

        accept_count = 0
        correction_tok: int | None = None
        for r in range(3):
            temp = self.reasoning_temperature if phases[r] else self.action_temperature
            top_p = self.reasoning_top_p if phases[r] else self.action_top_p
            q_raw, q_tag = qs[r]
            if all_non_thought:
                row_logits_cpu = g.mask_compact_row_cpu(logits_4_cpu[r], states[r])
                p_dist_cpu = apply_top_p_probs_cpu(row_logits_cpu, temp, top_p)
                if q_tag == "compact_cpu":
                    q_dist_cpu = q_raw
                else:
                    if compact_ids_cpu_t is None:
                        compact_ids_cpu_t = torch.as_tensor(g.compact_ids_cpu, dtype=torch.long)
                    q_dist_cpu = self._q_probs_on_indices_cpu(q_raw, q_tag, compact_ids_cpu_t)
                d_local = int(g.vocab_to_compact_cpu[drafts[r]])
                p_d = float(p_dist_cpu[d_local].item()) if d_local >= 0 else 0.0
                q_d = float(q_dist_cpu[d_local].item()) if d_local >= 0 else 0.0
                alpha = 0.0 if p_d <= 0.0 else (1.0 if q_d <= 0.0 else min(1.0, p_d / q_d))
                u = float(torch.rand((), device="cpu").item())
                if u < alpha:
                    accept_count += 1
                else:
                    resid = (p_dist_cpu - q_dist_cpu).clamp_(min=0.0)
                    rsum = float(resid.sum().item())
                    pick = sample_from_probs_cpu(resid / rsum if rsum > 1e-12 else p_dist_cpu)
                    correction_tok = int(g.compact_ids_cpu[pick])
                    break
            elif r in thk_batch_cache:
                tv_r, ti_r, z_r = thk_batch_cache[r]
                mx_r = float(tv_r[0].item())
                if math.isfinite(mx_r) and mx_r > -1e29 and math.isfinite(z_r) and z_r > 0.0:
                    p_top = torch.exp(tv_r - mx_r) / z_r
                    cdf = torch.cumsum(p_top, dim=-1)
                    if top_p >= 1.0 or float(cdf[-1].item()) >= float(top_p):
                        if top_p < 1.0:
                            rem = (cdf - p_top) >= float(top_p)
                            rem[0] = False
                            kept = p_top.masked_fill(rem, 0.0)
                            ks = float(kept.sum().item())
                            kept = kept / max(ks, 1e-30)
                        else:
                            kept = p_top / max(float(p_top.sum().item()), 1e-30)
                        d_tok = drafts[r]
                        m_idx = (ti_r == d_tok).nonzero(as_tuple=False)
                        p_d = float(kept[int(m_idx[0, 0].item())].item()) if m_idx.numel() > 0 else 0.0
                        q_d = self._q_prob_at(q_raw, q_tag, d_tok)
                        alpha = 0.0 if p_d <= 0.0 else (1.0 if q_d <= 0.0 else min(1.0, p_d / q_d))
                        u = float(torch.rand((), device="cpu").item())
                        if u < alpha:
                            accept_count += 1
                            continue
                        n_act = max(1, int((kept > 0.0).sum().item()))
                        act_ids = ti_r[:n_act]
                        act_p = kept[:n_act]
                        act_q = self._q_probs_on_indices_cpu(q_raw, q_tag, act_ids)
                        resid = (act_p - act_q).clamp_(min=0.0)
                        rsum = float(resid.sum().item())
                        pick = sample_from_probs_cpu(resid / rsum if rsum > 1e-12 else act_p)
                        correction_tok = int(act_ids[pick].item())
                        break
                # Rare flat-distribution fallback -> exact full-vocab NPU path
                row_logits = g.mask_full_row(logits_4[r], states[r])
                p_dist = apply_top_p_probs(row_logits, temp, top_p)
                q_dist = self._q_to_full_dev(q_raw, q_tag)
                d_tok = drafts[r]
                p_d = float(p_dist[d_tok].item())
                q_d = float(q_dist[d_tok].item())
                alpha = 0.0 if p_d <= 0.0 else (1.0 if q_d <= 0.0 else min(1.0, p_d / q_d))
                u = float(torch.rand((), device="cpu").item())
                if u < alpha:
                    accept_count += 1
                else:
                    resid = (p_dist - q_dist).clamp_(min=0.0)
                    rsum = float(resid.sum().item())
                    correction_tok = sample_from_probs(resid / rsum if rsum > 1e-12 else p_dist)
                    break
            elif g is not None and states[r] != g.thought:
                # Non-thought transition row inside a mixed batch (e.g. <|thought_end|> -> <|action_start|>)
                row_compact_cpu = logits_4[r].index_select(0, g.non_thought_ids).cpu()
                row_logits_cpu = g.mask_compact_row_cpu(row_compact_cpu, states[r])
                p_dist_cpu = apply_top_p_probs_cpu(row_logits_cpu, temp, top_p)
                if q_tag == "compact_cpu":
                    q_dist_cpu = q_raw
                else:
                    if compact_ids_cpu_t is None:
                        compact_ids_cpu_t = torch.as_tensor(g.compact_ids_cpu, dtype=torch.long)
                    q_dist_cpu = self._q_probs_on_indices_cpu(q_raw, q_tag, compact_ids_cpu_t)
                d_local = int(g.vocab_to_compact_cpu[drafts[r]])
                p_d = float(p_dist_cpu[d_local].item()) if d_local >= 0 else 0.0
                q_d = float(q_dist_cpu[d_local].item()) if d_local >= 0 else 0.0
                alpha = 0.0 if p_d <= 0.0 else (1.0 if q_d <= 0.0 else min(1.0, p_d / q_d))
                u = float(torch.rand((), device="cpu").item())
                if u < alpha:
                    accept_count += 1
                else:
                    resid = (p_dist_cpu - q_dist_cpu).clamp_(min=0.0)
                    rsum = float(resid.sum().item())
                    pick = sample_from_probs_cpu(resid / rsum if rsum > 1e-12 else p_dist_cpu)
                    correction_tok = int(g.compact_ids_cpu[pick])
                    break
            else:
                row_logits = logits_4[r]
                if self.action_only_enabled:
                    row_logits = row_logits.clone()
                    row_logits.index_fill_(0, self.action_only_forbidden_ids, -1e30)
                p_dist = apply_top_p_probs(row_logits, temp, top_p)
                q_dist = self._q_to_full_dev(q_raw, q_tag)
                d_tok = drafts[r]
                p_d = float(p_dist[d_tok].item())
                q_d = float(q_dist[d_tok].item())
                alpha = 0.0 if p_d <= 0.0 else (1.0 if q_d <= 0.0 else min(1.0, p_d / q_d))
                u = float(torch.rand((), device="cpu").item())
                if u < alpha:
                    accept_count += 1
                else:
                    resid = (p_dist - q_dist).clamp_(min=0.0)
                    rsum = float(resid.sum().item())
                    correction_tok = sample_from_probs(resid / rsum if rsum > 1e-12 else p_dist)
                    break

        if accept_count == 3:
            temp = self.reasoning_temperature if phases[3] else self.action_temperature
            top_p = self.reasoning_top_p if phases[3] else self.action_top_p
            if all_non_thought:
                row_logits_cpu = g.mask_compact_row_cpu(logits_4_cpu[3], states[3])
                p_bonus_cpu = apply_top_p_probs_cpu(row_logits_cpu, temp, top_p)
                bonus_tok = int(g.compact_ids_cpu[sample_from_probs_cpu(p_bonus_cpu)])
            elif 3 in thk_batch_cache:
                tv_r, ti_r, z_r = thk_batch_cache[3]
                mx_r = float(tv_r[0].item())
                bonus_tok = -1
                if math.isfinite(mx_r) and mx_r > -1e29 and math.isfinite(z_r) and z_r > 0.0:
                    p_top = torch.exp(tv_r - mx_r) / z_r
                    cdf = torch.cumsum(p_top, dim=-1)
                    if top_p >= 1.0 or float(cdf[-1].item()) >= float(top_p):
                        if top_p < 1.0:
                            rem = (cdf - p_top) >= float(top_p)
                            rem[0] = False
                            kept = p_top.masked_fill(rem, 0.0)
                            kept = kept / max(float(kept.sum().item()), 1e-30)
                        else:
                            kept = p_top / max(float(p_top.sum().item()), 1e-30)
                        bonus_tok = int(ti_r[sample_from_probs_cpu(kept)].item())
                if bonus_tok < 0:
                    row_logits = g.mask_full_row(logits_4[3], states[3])
                    bonus_tok = sample_from_probs(apply_top_p_probs(row_logits, temp, top_p))
            elif g is not None and states[3] != g.thought:
                row_compact_cpu = logits_4[3].index_select(0, g.non_thought_ids).cpu()
                row_logits_cpu = g.mask_compact_row_cpu(row_compact_cpu, states[3])
                p_bonus_cpu = apply_top_p_probs_cpu(row_logits_cpu, temp, top_p)
                bonus_tok = int(g.compact_ids_cpu[sample_from_probs_cpu(p_bonus_cpu)])
            else:
                row_logits = logits_4[3]
                if self.action_only_enabled:
                    row_logits = row_logits.clone()
                    row_logits.index_fill_(0, self.action_only_forbidden_ids, -1e30)
                bonus_tok = sample_from_probs(apply_top_p_probs(row_logits, temp, top_p))
            emitted = [d0, d1, d2, bonus_tok]
            next_slot = 3
        else:
            emitted = drafts[:accept_count] + [int(correction_tok)]
            next_slot = accept_count
            self._restore_slot(accept_count)

        k_rows = accept_count + 1
        self._step_kv_rows = k_rows
        req.pos += k_rows
        req.rope_pos += k_rows
        self._set_kv_seq(req.pos)

        if g is not None:
            committed_state = states[accept_count]
            if committed_state < 0:
                g.invalid_commit.fill_(True)
                raise RuntimeError("Invalid action grammar state in verified prefix")
            g.set_state_int(committed_state)
        self._phase_before_confirm = phases[accept_count]
        self.temperature_phase.fill_(self._phase_before_confirm)
        self._phase_cpu = self._advance_phase(self._phase_before_confirm, emitted[-1])
        self._last_step_accept_count = accept_count

        if MTP_ROLLBACK and accept_count < chain_entries:
            self._set_mtp_seq(max(0, self._mtp_seq_cpu - (chain_entries - accept_count)))

        next_confirm = emitted[-1]
        if next_confirm not in st.STOP_IDS:
            g_in = g.state_int if g is not None else -1
            h_next, d0_next, q0_next, q0_tag_next, g_next = self._mtp_hop(
                hidden4[:, next_slot : next_slot + 1, :],
                next_confirm,
                rope_pos=req.rope_pos - 1,
                in_thought_phase=self._phase_before_confirm,
                grammar_state_in=g_in,
            )
            self._mtp_hidden_cur = h_next
            self._mtp_grammar_state_cur = g_next
            self._prev_mtp_logits = (q0_next, q0_tag_next)
            self._next_draft_id = d0_next
        else:
            self._last_step_accept_count = None
            self._mtp_hidden_cur = None
            self._prev_mtp_logits = None
            self._next_draft_id = None

        return emitted, accept_count, 3

    @torch.inference_mode()
    def run(self, req: Req, tok_id: torch.Tensor, init_draft, max_new_tokens: int = 20):
        first_tok_int = int(tok_id.reshape(()).item())
        generated = [first_tok_int]
        self._phase_before_confirm = False
        self._phase_cpu = self._advance_phase(False, first_tok_int)
        self.temperature_phase.zero_()
        if self.action_grammar is not None:
            self.action_grammar.reset()

        self.tail_unbacked = True
        confirm = first_tok_int
        drafted = accepted = step_count = 0
        slot_accepts = [0, 0, 0]

        def _done(tid: int) -> bool:
            return tid in st.STOP_IDS

        def _store():
            n_steps = max(step_count, 1)
            self._slot_accept_rates = [s / n_steps for s in slot_accepts]
            self._last_decode_steps = step_count
            self._last_emitted_tokens = max(len(generated) - 1, 0)

        while len(generated) < max_new_tokens and not _done(generated[-1]):
            if self.use_mtp:
                emitted, n_acc, n_dr = self._decode_step_spec4(req, confirm)
                drafted += n_dr
                accepted += n_acc
                for s in range(min(n_acc, 3)):
                    slot_accepts[s] += 1
            else:
                emitted = self._decode_step_t1(req, confirm)
            step_count += 1

            for idx, tid in enumerate(emitted):
                generated.append(tid)
                if _done(tid) or len(generated) >= max_new_tokens:
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    self.last_finish_reason = "stop" if _done(tid) else "length"
                    _store()
                    return generated[:max_new_tokens], (accepted / drafted if drafted else 0.0), drafted
            confirm = emitted[-1]

        self.last_finish_reason = "stop" if _done(generated[-1]) else "length"
        _store()
        return generated[:max_new_tokens], (accepted / drafted if drafted else 0.0), drafted

    @torch.inference_mode()
    def run_streaming(self, req: Req, tok_id: torch.Tensor, init_draft, max_new_tokens: int = 20):
        first_tok_int = int(tok_id.reshape(()).item())
        last_id = first_tok_int
        n_generated = 1
        self._phase_before_confirm = False
        self._phase_cpu = self._advance_phase(False, first_tok_int)
        self.temperature_phase.zero_()
        if self.action_grammar is not None:
            self.action_grammar.reset()

        self.tail_unbacked = True
        confirm = first_tok_int
        drafted = accepted = step_count = 0
        slot_accepts = [0, 0, 0]

        def _done(tid: int) -> bool:
            return tid in st.STOP_IDS

        def _store():
            n_steps = max(step_count, 1)
            self._stream_accept_rate = accepted / drafted if drafted else 0.0
            self._stream_slot_accepts = [s / n_steps for s in slot_accepts]
            self._stream_n_steps = drafted
            self._stream_n_generated = n_generated
            self._last_decode_steps = step_count
            self._last_emitted_tokens = max(n_generated - 1, 0)

        while n_generated < max_new_tokens and not _done(last_id):
            if self.use_mtp:
                emitted, n_acc, n_dr = self._decode_step_spec4(req, confirm)
                drafted += n_dr
                accepted += n_acc
                for s in range(min(n_acc, 3)):
                    slot_accepts[s] += 1
            else:
                emitted = self._decode_step_t1(req, confirm)
            step_count += 1

            for idx, tid in enumerate(emitted):
                last_id = tid
                yield tid
                n_generated += 1
                if _done(tid) or n_generated >= max_new_tokens:
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    self.last_finish_reason = "stop" if _done(tid) else "length"
                    _store()
                    return
            confirm = emitted[-1]

        self.last_finish_reason = "stop" if _done(last_id) else "length"
        _store()

    @torch.inference_mode()
    def warmup(self) -> None:
        print("[AscendExecutor] Running warmup (CANN op compilation) ...", flush=True)
        try:
            if self.w.vit is not None:
                pv = torch.zeros((44 * 80, self.w.vit.patch_in_dim), dtype=DTYPE, device=self.device)
                thw = torch.tensor([[1, 44, 80]], dtype=torch.long)
                thw._cpu_grid = [[1, 44, 80]]
                vit_forward(pv, thw, self.w.vit)

            req = Req()
            ids0 = torch.randint(100, 1000, (1, 64), dtype=torch.long, device=self.device)
            ids0._cpu_token_ids = ids0[0].tolist()
            self.prefill(req, ids0)
            ids1 = torch.randint(100, 1000, (1, 32), dtype=torch.long, device=self.device)
            ids1._cpu_token_ids = ids1[0].tolist()
            self.prefill(req, ids1)

            first = torch.tensor([[st.ACTION_START_ID]], dtype=torch.long, device=self.device)
            self.run(req, first, None, max_new_tokens=6)
        finally:
            self.reset()
            torch.npu.synchronize()
        print("[AscendExecutor] Warmup complete!", flush=True)


GraphExecutor = AscendExecutor
