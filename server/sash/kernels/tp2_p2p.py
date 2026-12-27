"""SM90 NV12 Fused P2P TP2 context, IPC slab manager, and hardware pair validation.

Provides:
  * Strict NV12 HBM3 pair validation (only Pair A `0,1` or Pair B `2,3` on H100 NVL;
    rejects H100 PCIe HBM2e Pair C `4,5` and cross-pair PCIe/UPI splits).
  * JIT-compiled CUDA C++ extension (`sash/kernels/tp2_p2p_ext.cu`) with raw cudaMalloc
    IPC slab management and CUDA-Graph-safe lock-free monotonic sys-scope barriers.
  * `TP2Context`: high-level wrappers for fused Split-K+P2P+RMSNorm+FP8, chunked
    BF16 P2P AllReduce, predicated vocab/draft gathers, and Guardrail C consensus.
"""
from __future__ import annotations

import atexit
import ctypes
import mmap
import os
from pathlib import Path
from typing import Sequence
import uuid

from sash import config
import torch


# Symmetric IPC slab layout (all regions 256-byte aligned, total ~36.3 MiB / GPU)
# Three completely isolated 2-slot ping-pong BF16 channels guarantee mixed-M calls
# (M=4 trunk <-> M=1 MTP <-> arbitrary-M Prefill/ViT) never share buffers, flags,
# or monotonic sequence counters, and fixed _RECV_MAX_D=4096 stride prevents
# D=1152 (ViT) vs D=4096 (Prefill) slot aliasing.
_DECODE_MAX_ROWS = 4
_MTP_MAX_ROWS = 1
_BULK_MAX_ROWS = 2048
_RECV_MAX_D = 4096
_LOGITS_MAX_ELEMS_PER_SLOT = 4 * 131072   # >= 4 * (VOCAB // 2)
_DRAFT_MAX_K = 65536                      # >= K_reason // 2
_NUM_CTRL_CH = 8


def _align256(n: int) -> int:
    return (n + 255) & ~255


_OFF_DECODE_RECV = 0
_SZ_DECODE_RECV = _align256(2 * _DECODE_MAX_ROWS * _RECV_MAX_D * 2)  # 65,536 B
_OFF_MTP_RECV = _OFF_DECODE_RECV + _SZ_DECODE_RECV
_SZ_MTP_RECV = _align256(2 * _MTP_MAX_ROWS * _RECV_MAX_D * 2)        # 16,384 B
_OFF_BULK_RECV = _OFF_MTP_RECV + _SZ_MTP_RECV
_SZ_BULK_RECV = _align256(2 * _BULK_MAX_ROWS * _RECV_MAX_D * 2)      # 33,554,432 B
_OFF_RECV_LOGITS = _OFF_BULK_RECV + _SZ_BULK_RECV
_SZ_RECV_LOGITS = _align256(2 * _LOGITS_MAX_ELEMS_PER_SLOT * 2)      # 2,097,152 B
_OFF_RECV_DRAFT = _OFF_RECV_LOGITS + _SZ_RECV_LOGITS
_SZ_RECV_DRAFT = _align256(2 * _DRAFT_MAX_K * 4)                     # 524,288 B
_OFF_CTRL_I64 = _OFF_RECV_DRAFT + _SZ_RECV_DRAFT
_SZ_CTRL_I64 = _align256(2 * 64 * 8)                                 # 1,024 B
_OFF_CTRL_CONSENSUS = _OFF_CTRL_I64 + _SZ_CTRL_I64
_SZ_CTRL_CONSENSUS = _align256(2 * 128 * 4)                          # 1,024 B
_OFF_DECODE_FLAGS = _OFF_CTRL_CONSENSUS + _SZ_CTRL_CONSENSUS
_SZ_DECODE_FLAGS = _align256(2 * _DECODE_MAX_ROWS * 8)               # 256 B
_OFF_MTP_FLAGS = _OFF_DECODE_FLAGS + _SZ_DECODE_FLAGS
_SZ_MTP_FLAGS = _align256(2 * _MTP_MAX_ROWS * 8)                     # 256 B
_OFF_BULK_FLAGS = _OFF_MTP_FLAGS + _SZ_MTP_FLAGS
_SZ_BULK_FLAGS = _align256(2 * _BULK_MAX_ROWS * 8)                   # 32,768 B
_OFF_CTRL_FLAGS = _OFF_BULK_FLAGS + _SZ_BULK_FLAGS
_SZ_CTRL_FLAGS = _align256(2 * _NUM_CTRL_CH * 8)                     # 256 B
_OFF_ACK_FLAGS = _OFF_CTRL_FLAGS + _SZ_CTRL_FLAGS
_SZ_ACK_FLAGS = _align256(2 * _NUM_CTRL_CH * 8)                      # 256 B
_IPC_SLAB_NBYTES = _OFF_ACK_FLAGS + _SZ_ACK_FLAGS

_OFF_DECODE_SEQ = 0
_SZ_DECODE_SEQ = _align256(_DECODE_MAX_ROWS * 8)                     # 256 B
_OFF_MTP_SEQ = _OFF_DECODE_SEQ + _SZ_DECODE_SEQ
_SZ_MTP_SEQ = _align256(_MTP_MAX_ROWS * 8)                           # 256 B
_OFF_BULK_SEQ = _OFF_MTP_SEQ + _SZ_MTP_SEQ
_SZ_BULK_SEQ = _align256(_BULK_MAX_ROWS * 8)                         # 16,384 B
_OFF_LOCAL_CTRL_SEQ = _OFF_BULK_SEQ + _SZ_BULK_SEQ
_SZ_LOCAL_CTRL_SEQ = _align256(_NUM_CTRL_CH * 8)                     # 256 B
_LOCAL_SEQ_NBYTES = _OFF_LOCAL_CTRL_SEQ + _SZ_LOCAL_CTRL_SEQ

# Per-channel descriptors: (recv_off, flags_off, seq_off, max_rows, flag_stride)
_BF16_CHANNELS = {
    "decode": (_OFF_DECODE_RECV, _OFF_DECODE_FLAGS, _OFF_DECODE_SEQ, _DECODE_MAX_ROWS, _DECODE_MAX_ROWS),
    "mtp":    (_OFF_MTP_RECV,    _OFF_MTP_FLAGS,    _OFF_MTP_SEQ,    _MTP_MAX_ROWS,    _MTP_MAX_ROWS),
    "bulk":   (_OFF_BULK_RECV,   _OFF_BULK_FLAGS,   _OFF_BULK_SEQ,   _BULK_MAX_ROWS,   _BULK_MAX_ROWS),
}


def ipc_slab_layout() -> dict:
    """Return exact byte layout of all IPC and local-seq regions for layout audits."""
    return {
        "ipc_total_bytes": _IPC_SLAB_NBYTES,
        "seq_total_bytes": _LOCAL_SEQ_NBYTES,
        "recv_d_stride": _RECV_MAX_D,
        "ipc_regions": {
            "decode_recv": (_OFF_DECODE_RECV, _SZ_DECODE_RECV),
            "mtp_recv": (_OFF_MTP_RECV, _SZ_MTP_RECV),
            "bulk_recv": (_OFF_BULK_RECV, _SZ_BULK_RECV),
            "logits_recv": (_OFF_RECV_LOGITS, _SZ_RECV_LOGITS),
            "draft_recv": (_OFF_RECV_DRAFT, _SZ_RECV_DRAFT),
            "ctrl_i64": (_OFF_CTRL_I64, _SZ_CTRL_I64),
            "ctrl_consensus": (_OFF_CTRL_CONSENSUS, _SZ_CTRL_CONSENSUS),
            "decode_flags": (_OFF_DECODE_FLAGS, _SZ_DECODE_FLAGS),
            "mtp_flags": (_OFF_MTP_FLAGS, _SZ_MTP_FLAGS),
            "bulk_flags": (_OFF_BULK_FLAGS, _SZ_BULK_FLAGS),
            "ctrl_flags": (_OFF_CTRL_FLAGS, _SZ_CTRL_FLAGS),
            "ack_flags": (_OFF_ACK_FLAGS, _SZ_ACK_FLAGS),
        },
        "seq_regions": {
            "decode_seq": (_OFF_DECODE_SEQ, _SZ_DECODE_SEQ),
            "mtp_seq": (_OFF_MTP_SEQ, _SZ_MTP_SEQ),
            "bulk_seq": (_OFF_BULK_SEQ, _SZ_BULK_SEQ),
            "ctrl_seq": (_OFF_LOCAL_CTRL_SEQ, _SZ_LOCAL_CTRL_SEQ),
        },
        "bf16_channels": dict(_BF16_CHANNELS),
    }

CH_BCAST_I64 = 0
CH_GATHER_LOGITS = 1
CH_GATHER_DRAFT = 2
CH_CONSENSUS = 3

# Standard 2-GPU NV12 bridged HBM3 physical pairs ((0, 1) and (2, 3)).
VALID_HBM3_NV12_PAIRS = frozenset({(0, 1), (2, 3)})
# Optional PCIe NV12 bridged pair ((4, 5)) allowed when TP2_ALLOW_PCIE_NV12_PAIR=1 is set.
VALID_PCIE_NV12_PAIRS = frozenset({(4, 5)})

_EXT_MOD = None
_ACTIVE_TP_CTX: "TP2Context | None" = None


def get_tp_size() -> int:
    val = config.get_int("TP_SIZE")
    if val not in (1, 2):
        raise ValueError(f"TP_SIZE must be 1 or 2, got {val}")
    return val


def get_tp_rank() -> int:
    if _ACTIVE_TP_CTX is not None:
        return _ACTIVE_TP_CTX.rank
    return config.get_int("TP_RANK")


def get_tp_ctx() -> "TP2Context | None":
    return _ACTIVE_TP_CTX


def set_tp_ctx(ctx: "TP2Context | None") -> None:
    global _ACTIVE_TP_CTX
    _ACTIVE_TP_CTX = ctx


def parse_visible_devices(env_val: str | None) -> tuple[int, ...] | None:
    if not env_val or not env_val.strip():
        return None
    parts = [p.strip() for p in env_val.split(",") if p.strip()]
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def shard_gdn_qkv(
    tensor: torch.Tensor, dn_key_heads: int, dn_val_heads: int, dn_dim: int, rank: int, tp_size: int = 2,
) -> torch.Tensor:
    """Head-wise split of concatenated GDN [Q, K, V] along dim 0 (works for in_proj_qkv & conv1d)."""
    if tp_size == 1:
        return tensor
    qk = dn_key_heads * dn_dim
    v = dn_val_heads * dn_dim
    q_part, k_part, v_part = tensor.split([qk, qk, v], dim=0)
    qk_r = qk // tp_size
    v_r = v // tp_size
    return torch.cat([
        q_part[rank * qk_r : (rank + 1) * qk_r],
        k_part[rank * qk_r : (rank + 1) * qk_r],
        v_part[rank * v_r : (rank + 1) * v_r],
    ], dim=0).contiguous()


def shard_vit_qkv(
    tensor: torch.Tensor, num_heads: int, head_dim: int, rank: int, tp_size: int = 2,
) -> torch.Tensor:
    """Head-wise split of concatenated ViT [Q, K, V] along dim 0 (works for weight & bias)."""
    if tp_size == 1:
        return tensor
    d = num_heads * head_dim
    q_part, k_part, v_part = tensor.split([d, d, d], dim=0)
    d_r = d // tp_size
    return torch.cat([
        q_part[rank * d_r : (rank + 1) * d_r],
        k_part[rank * d_r : (rank + 1) * d_r],
        v_part[rank * d_r : (rank + 1) * d_r],
    ], dim=0).contiguous()


def vit_fc1_slice(d_in: int, rank: int, tp_size: int = 2, align: int = 16) -> tuple[int, int]:
    """Return 16-aligned [start, end) slice for ViT MLP fc1/fc2 (e.g. 4304 -> 2160 + 2144)."""
    if tp_size == 1:
        return 0, d_in
    assert tp_size == 2 and d_in % align == 0, f"d_in={d_in} must be divisible by {align}"
    mid = ((d_in // 2 + align - 1) // align) * align
    return (0, mid) if rank == 0 else (mid, d_in)


_SHM_HALF_NBYTES = (_IPC_SLAB_NBYTES + 4095) & ~4095
_SHM_TOTAL_NBYTES = 2 * _SHM_HALF_NBYTES
_SHM_PREFIX = "shm:"
_SHM_MAPPED_TOKEN = b"shm_mapped"
_SHM_ACK_TOKEN = b"shm_ack"


def resolve_tp2_transport(
    can_p2p: tuple[bool, bool],
    requested: str | None = None,
) -> str:
    """Resolve TP2 collective transport ('p2p' or 'shm')."""
    mode = (requested if requested is not None else config.get_str("TP2_TRANSPORT")).strip().lower()
    if mode not in ("auto", "p2p", "shm"):
        raise ValueError(f"TP2_TRANSPORT must be 'auto', 'p2p', or 'shm', got {mode!r}")
    if mode == "p2p":
        return "p2p"
    if mode == "shm":
        return "shm"
    return "p2p" if (can_p2p[0] and can_p2p[1]) else "shm"


def validate_nv12_pair(
    gpu_names: Sequence[str],
    visible_ids: tuple[int, ...] | None = None,
    can_p2p: tuple[bool, bool] = (True, True),
    allow_any_pair: bool = False,
    allow_pcie_nv12_pair: bool = False,
    require_p2p: bool = True,
) -> None:
    """Validate TP2 GPU pair constraints.

    Enforces:
      * At least 2 visible GPUs with bidirectional P2P access when `require_p2p=True`
        (skipped for zero-copy mapped host-SHM transport when `require_p2p=False`).
      * Unless `allow_any_pair=True` (or running non-H100 GPUs over SHM), neither GPU
        is an H100 PCIe (HBM2e) card unless `allow_pcie_nv12_pair=True` and physical
        `visible_ids` match a bonded NV12 pair.
    """
    if len(gpu_names) < 2:
        raise RuntimeError(f"TP_SIZE=2 requires at least 2 visible GPUs, found {len(gpu_names)}")
    if require_p2p and not (can_p2p[0] and can_p2p[1]):
        raise RuntimeError(
            "TP_SIZE=2 requires bidirectional NVLink P2P access between rank 0 and rank 1"
        )
    if allow_any_pair:
        return
    is_h100_pair = any("H100" in name.upper() for name in gpu_names[:2])
    if not require_p2p and not is_h100_pair:
        return
    if not allow_pcie_nv12_pair:
        for idx, name in enumerate(gpu_names[:2]):
            if "PCIE" in name.upper():
                raise RuntimeError(
                    f"TP_SIZE=2 prohibits H100 PCIe HBM2e GPU {idx} ({name!r}); "
                    "pin to H100 NVL NV12 Pair A (0,1) or Pair B (2,3) "
                    "(or set TP2_ALLOW_PCIE_NV12_PAIR=1 for functional pre-verification on Pair C 4,5)."
                )
    if visible_ids is not None:
        if len(visible_ids) < 2:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES must specify 2 GPUs, got {visible_ids}")
        pair = tuple(sorted(visible_ids[:2]))
        allowed = (
            VALID_HBM3_NV12_PAIRS | VALID_PCIE_NV12_PAIRS
            if allow_pcie_nv12_pair
            else VALID_HBM3_NV12_PAIRS
        )
        if pair not in allowed:
            raise RuntimeError(
                f"Physical GPU pair {visible_ids[:2]} is not an allowed bonded NV12 pair; "
                f"allowed={sorted(allowed)}, got {pair}."
            )


def load_p2p_ext():
    """JIT-compile and cache the TP2 P2P / mapped-SHM CUDA C++ extension."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD
    from torch.utils.cpp_extension import load

    arch_tag = "sm90"
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        arch_tag = f"sm{maj}{min_}"
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{maj}.{min_}")
    else:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    src = str(Path(__file__).resolve().with_name("tp2_p2p_ext.cu"))
    build_dir = os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/h100_torch_ext")
    ext_dir = Path(build_dir) / f"tp2_p2p_ext_{arch_tag}"
    ext_dir.mkdir(parents=True, exist_ok=True)
    _EXT_MOD = load(
        name="tp2_p2p_ext",
        sources=[src],
        build_directory=str(ext_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
        ],
        verbose=False,
    )
    return _EXT_MOD


class TP2Context:
    """Per-rank TP2 IPC buffer context (NVLink P2P or zero-copy mapped host SHM) and fused launchers."""

    def __init__(
        self,
        rank: int,
        device_idx: int,
        peer_device_idx: int,
        strict_fence: bool | None = None,
        transport: str = "p2p",
        shm_path: str | None = None,
    ):
        if rank not in (0, 1):
            raise ValueError(f"TP2 rank must be 0 or 1, got {rank}")
        if transport not in ("p2p", "shm"):
            raise ValueError(f"TP2 transport must be 'p2p' or 'shm', got {transport!r}")
        self.rank = rank
        self.world_size = 2
        self.device_idx = device_idx
        self.peer_device_idx = peer_device_idx
        self.transport = transport
        self.strict_fence = (
            config.get_bool("TP2_P2P_STRICT_FENCE", transport == "shm")
            if strict_fence is None
            else bool(strict_fence)
        )
        self._closed = False
        self._local_seq_ptr = 0
        self._local_slab_ptr = 0
        self._peer_slab_ptr = 0
        self._shm_path: str | None = None
        self._shm_owns_file = False
        self._shm_fd: int | None = None
        self._shm_mmap: mmap.mmap | None = None
        self._shm_host_addr = 0
        self.ext = load_p2p_ext()

        torch.cuda.set_device(device_idx)
        self._local_seq_ptr = int(self.ext.alloc_raw_device(_LOCAL_SEQ_NBYTES))

        if transport == "p2p":
            if not self.ext.enable_peer_access(peer_device_idx):
                raise RuntimeError(
                    f"Rank {rank}: failed to enable CUDA peer access {device_idx} -> {peer_device_idx}"
                )
            self._local_slab_ptr = int(self.ext.alloc_raw_device(_IPC_SLAB_NBYTES))
            self._ipc_handle: bytes = self.ext.get_ipc_handle(self._local_slab_ptr)
        else:
            if rank == 0:
                if shm_path is None:
                    shm_path = f"/dev/shm/lumine_tp2_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                    fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    try:
                        os.ftruncate(fd, _SHM_TOTAL_NBYTES)
                    except Exception:
                        os.close(fd)
                        try:
                            os.unlink(shm_path)
                        except FileNotFoundError:
                            pass
                        raise
                    os.close(fd)
                    self._shm_owns_file = True
                    self._shm_path = shm_path
                try:
                    self._map_shm_slab(shm_path, zero_init=self._shm_owns_file)
                except Exception:
                    self._unlink_shm_file()
                    raise
                self._ipc_handle = f"{_SHM_PREFIX}{shm_path}".encode("utf-8")
                if self._shm_owns_file:
                    atexit.register(self._unlink_shm_file)
            elif shm_path is not None:
                self._map_shm_slab(shm_path, zero_init=False)
                self._ipc_handle = _SHM_MAPPED_TOKEN
            else:
                self._ipc_handle = _SHM_ACK_TOKEN

    def _map_shm_slab(self, shm_path: str, zero_init: bool) -> None:
        fd = os.open(shm_path, os.O_RDWR)
        mm = None
        try:
            mm = mmap.mmap(fd, _SHM_TOTAL_NBYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            host_addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            if zero_init:
                # Fault and zero all pages upfront before pinning for CUDA.
                ctypes.memset(host_addr, 0, _SHM_TOTAL_NBYTES)
            try:
                dev_base = int(self.ext.host_register_mapped(host_addr, _SHM_TOTAL_NBYTES))
            except RuntimeError as exc:
                mib = _SHM_TOTAL_NBYTES / (1024 * 1024)
                raise RuntimeError(
                    f"cudaHostRegister failed while pinning {mib:.1f} MiB host SHM slab "
                    f"({shm_path}): {exc}. Check locked memory limit (`ulimit -l` / "
                    "RLIMIT_MEMLOCK; e.g. `ulimit -l unlimited` or `--ulimit memlock=-1`)."
                ) from exc
        except Exception:
            if mm is not None:
                mm.close()
            os.close(fd)
            raise
        self._shm_path = shm_path
        self._shm_fd = fd
        self._shm_mmap = mm
        self._shm_host_addr = host_addr
        self._local_slab_ptr = dev_base if self.rank == 0 else dev_base + _SHM_HALF_NBYTES
        self._peer_slab_ptr = dev_base + _SHM_HALF_NBYTES if self.rank == 0 else dev_base

    def _unlink_shm_file(self) -> None:
        try:
            atexit.unregister(self._unlink_shm_file)
        except Exception:
            pass
        if self._shm_owns_file and self._shm_path:
            try:
                os.unlink(self._shm_path)
            except FileNotFoundError:
                pass
            self._shm_owns_file = False

    @property
    def shm_path(self) -> str | None:
        return self._shm_path

    @property
    def ipc_handle(self) -> bytes:
        return self._ipc_handle

    def attach_peer(self, peer_ipc_handle: bytes) -> None:
        torch.cuda.set_device(self.device_idx)
        if self.transport == "p2p":
            self._peer_slab_ptr = int(self.ext.open_ipc_handle(peer_ipc_handle))
            return
        if self.rank == 1 and self._peer_slab_ptr == 0:
            txt = peer_ipc_handle.decode("utf-8")
            if not txt.startswith(_SHM_PREFIX):
                raise RuntimeError(f"Rank 1 expected shm handle, got {peer_ipc_handle!r}")
            self._map_shm_slab(txt[len(_SHM_PREFIX):], zero_init=False)
        elif self.rank == 0 and peer_ipc_handle == _SHM_MAPPED_TOKEN:
            # Peer already mmap'd and pinned the shared inode; safe to unlink path now.
            self._unlink_shm_file()

    def _require_attached(self) -> None:
        if self._peer_slab_ptr == 0:
            raise RuntimeError("TP2Context.attach_peer() must be called before P2P ops")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            torch.cuda.set_device(self.device_idx)
            torch.cuda.synchronize()
        except Exception:
            pass
        if self.transport == "p2p":
            if self._peer_slab_ptr:
                try:
                    self.ext.close_ipc_handle(self._peer_slab_ptr)
                except Exception:
                    pass
                self._peer_slab_ptr = 0
            if self._local_slab_ptr:
                try:
                    self.ext.free_raw_device(self._local_slab_ptr)
                except Exception:
                    pass
                self._local_slab_ptr = 0
        else:
            self._peer_slab_ptr = 0
            self._local_slab_ptr = 0
            if self._shm_host_addr:
                try:
                    self.ext.host_unregister(self._shm_host_addr)
                except Exception:
                    pass
                self._shm_host_addr = 0
            if self._shm_mmap is not None:
                try:
                    self._shm_mmap.close()
                except Exception:
                    pass
                self._shm_mmap = None
            if self._shm_fd is not None:
                try:
                    os.close(self._shm_fd)
                except Exception:
                    pass
                self._shm_fd = None
            self._unlink_shm_file()
        if self._local_seq_ptr:
            try:
                self.ext.free_raw_device(self._local_seq_ptr)
            except Exception:
                pass
            self._local_seq_ptr = 0

    def __del__(self):
        self.close()

    # ── Fused Decode Trunk Epilogues (1-shot NVLink P2P on isolated `decode` channel) ──
    def splitk_p2p_add_rms_norm_fp8(
        self,
        part: torch.Tensor,
        ws: torch.Tensor,
        x_io: torch.Tensor,
        norm_w: torch.Tensor,
        split_k: int,
        eps: float = 1e-6,
        strict_fence: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_attached()
        M = x_io.numel() // x_io.shape[-1]
        D = x_io.shape[-1]
        out_fp8 = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x_io.device)
        out_sc = torch.empty((M,), dtype=torch.float32, device=x_io.device)
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        self.ext.splitk_p2p_add_rms_norm_fp8(
            part, ws, x_io, norm_w, out_fp8, out_sc,
            self._local_slab_ptr + _OFF_DECODE_RECV,
            self._peer_slab_ptr + _OFF_DECODE_RECV,
            self._local_slab_ptr + _OFF_DECODE_FLAGS,
            self._peer_slab_ptr + _OFF_DECODE_FLAGS,
            self._local_seq_ptr + _OFF_DECODE_SEQ,
            int(split_k), _DECODE_MAX_ROWS, _DECODE_MAX_ROWS, float(eps), sf,
        )
        return out_fp8, out_sc

    def splitk_p2p_add_rms_norm_bf16(
        self,
        part: torch.Tensor,
        ws: torch.Tensor,
        x_io: torch.Tensor,
        norm_w: torch.Tensor,
        split_k: int,
        eps: float = 1e-6,
        strict_fence: bool | None = None,
    ) -> torch.Tensor:
        self._require_attached()
        out_bf16 = torch.empty_like(x_io)
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        self.ext.splitk_p2p_add_rms_norm_bf16(
            part, ws, x_io, norm_w, out_bf16,
            self._local_slab_ptr + _OFF_DECODE_RECV,
            self._peer_slab_ptr + _OFF_DECODE_RECV,
            self._local_slab_ptr + _OFF_DECODE_FLAGS,
            self._peer_slab_ptr + _OFF_DECODE_FLAGS,
            self._local_seq_ptr + _OFF_DECODE_SEQ,
            int(split_k), _DECODE_MAX_ROWS, _DECODE_MAX_ROWS, float(eps), sf,
        )
        return out_bf16

    # ── General Chunked BF16 P2P AllReduce (channel-isolated: decode / mtp / bulk) ──
    def allreduce_bf16_(
        self,
        x_io: torch.Tensor,
        channel: str = "bulk",
        strict_fence: bool | None = None,
    ) -> torch.Tensor:
        self._require_attached()
        recv_off, flags_off, seq_off, max_rows, flag_stride = _BF16_CHANNELS[channel]
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        if not x_io.is_contiguous():
            x_c = x_io.contiguous()
            self.ext.p2p_allreduce_bf16(
                x_c,
                self._local_slab_ptr + recv_off,
                self._peer_slab_ptr + recv_off,
                self._local_slab_ptr + flags_off,
                self._peer_slab_ptr + flags_off,
                self._local_seq_ptr + seq_off,
                max_rows, _RECV_MAX_D, flag_stride, sf,
            )
            x_io.copy_(x_c)
            return x_io
        self.ext.p2p_allreduce_bf16(
            x_io,
            self._local_slab_ptr + recv_off,
            self._peer_slab_ptr + recv_off,
            self._local_slab_ptr + flags_off,
            self._peer_slab_ptr + flags_off,
            self._local_seq_ptr + seq_off,
            max_rows, _RECV_MAX_D, flag_stride, sf,
        )
        return x_io

    def scaled_allreduce_add_rms_norm_fp8(
        self,
        raw_f32: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        x_io: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float = 1e-6,
        channel: str = "bulk",
        strict_fence: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused Prefill: scale FP32 GEMM output -> BF16 P2P AllReduce -> x+=sum -> Gemma RMSNorm -> FP8."""
        self._require_attached()
        recv_off, flags_off, seq_off, max_rows, flag_stride = _BF16_CHANNELS[channel]
        orig_shape = x_io.shape
        D = orig_shape[-1]
        M = x_io.numel() // D
        raw_c = raw_f32 if raw_f32.is_contiguous() else raw_f32.contiguous()
        sa_c = scale_a.reshape(-1)
        if not sa_c.is_contiguous():
            sa_c = sa_c.contiguous()
        sb_c = scale_b.reshape(-1)
        if not sb_c.is_contiguous():
            sb_c = sb_c.contiguous()
        out_fp8 = torch.empty(orig_shape, dtype=torch.float8_e4m3fn, device=x_io.device)
        out_sc = torch.empty((M, 1), dtype=torch.float32, device=x_io.device)
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        self.ext.p2p_scaled_allreduce_add_rms_norm_fp8(
            raw_c, sa_c, sb_c, x_io, norm_w, out_fp8, out_sc,
            self._local_slab_ptr + recv_off,
            self._peer_slab_ptr + recv_off,
            self._local_slab_ptr + flags_off,
            self._peer_slab_ptr + flags_off,
            self._local_seq_ptr + seq_off,
            max_rows, _RECV_MAX_D, flag_stride, float(eps), sf,
        )
        return out_fp8, out_sc

    def bcast_bf16_(
        self,
        x_io: torch.Tensor,
        channel: str = "bulk",
        strict_fence: bool | None = None,
    ) -> torch.Tensor:
        """One-way Rank 0 -> Rank 1 NVLink BF16 broadcast on `bulk` channel (zero CPU shm copy)."""
        self._require_attached()
        recv_off, flags_off, seq_off, max_rows, flag_stride = _BF16_CHANNELS[channel]
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        if not x_io.is_contiguous():
            x_c = x_io.contiguous()
            self.ext.p2p_bcast_bf16(
                self.rank, x_c,
                self._local_slab_ptr + recv_off,
                self._peer_slab_ptr + recv_off,
                self._local_slab_ptr + flags_off,
                self._peer_slab_ptr + flags_off,
                self._local_seq_ptr + seq_off,
                max_rows, _RECV_MAX_D, flag_stride, sf,
            )
            if self.rank == 1:
                x_io.copy_(x_c)
            return x_io
        self.ext.p2p_bcast_bf16(
            self.rank, x_io,
            self._local_slab_ptr + recv_off,
            self._peer_slab_ptr + recv_off,
            self._local_slab_ptr + flags_off,
            self._peer_slab_ptr + flags_off,
            self._local_seq_ptr + seq_off,
            max_rows, _RECV_MAX_D, flag_stride, sf,
        )
        return x_io

    # ── Vocab & Draft Logit Gathers (Rank 1 -> Rank 0) ───────────────────────
    def gather_vocab_half_bf16(
        self,
        local_half_or_full: torch.Tensor,
        M: int,
        v_half: int,
        pred_flag: torch.Tensor | None = None,
    ) -> None:
        """Rank 1 sends its [M, v_half] BF16 shard into Rank 0's [M, 2*v_half][:, v_half:]."""
        self._require_attached()
        self.ext.p2p_gather_half_bf16(
            self.rank,
            local_half_or_full,
            pred_flag,
            self._local_slab_ptr + _OFF_RECV_LOGITS,
            self._peer_slab_ptr + _OFF_RECV_LOGITS,
            self._local_slab_ptr + _OFF_CTRL_FLAGS,
            self._peer_slab_ptr + _OFF_CTRL_FLAGS,
            self._local_slab_ptr + _OFF_ACK_FLAGS,
            self._peer_slab_ptr + _OFF_ACK_FLAGS,
            self._local_seq_ptr + _OFF_LOCAL_CTRL_SEQ,
            int(M), int(v_half), _LOGITS_MAX_ELEMS_PER_SLOT, CH_GATHER_LOGITS,
        )

    def gather_draft_f32(
        self,
        tensor_arg: torch.Tensor,
        k_half: int,
        peer_ids: torch.Tensor | None = None,
        pred_flag: torch.Tensor | None = None,
    ) -> None:
        """Rank 1 pushes [k_half] FP32 values; Rank 0 scatters into [V] at `peer_ids`."""
        self._require_attached()
        self.ext.p2p_gather_draft_f32(
            self.rank,
            tensor_arg,
            peer_ids,
            pred_flag,
            self._local_slab_ptr + _OFF_RECV_DRAFT,
            self._peer_slab_ptr + _OFF_RECV_DRAFT,
            self._local_slab_ptr + _OFF_CTRL_FLAGS,
            self._peer_slab_ptr + _OFF_CTRL_FLAGS,
            self._local_slab_ptr + _OFF_ACK_FLAGS,
            self._peer_slab_ptr + _OFF_ACK_FLAGS,
            self._local_seq_ptr + _OFF_LOCAL_CTRL_SEQ,
            int(k_half), _DRAFT_MAX_K, CH_GATHER_DRAFT,
        )

    # ── Guardrail C: Token & Verify Consensus Broadcasts (Rank 0 -> Rank 1) ──
    def bcast_i64(self, scalar_i64: torch.Tensor, strict_fence: bool | None = None) -> torch.Tensor:
        self._require_attached()
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        self.ext.p2p_bcast_i64(
            self.rank,
            scalar_i64,
            self._local_slab_ptr + _OFF_CTRL_I64,
            self._peer_slab_ptr + _OFF_CTRL_I64,
            self._local_slab_ptr + _OFF_CTRL_FLAGS,
            self._peer_slab_ptr + _OFF_CTRL_FLAGS,
            self._local_slab_ptr + _OFF_ACK_FLAGS,
            self._peer_slab_ptr + _OFF_ACK_FLAGS,
            self._local_seq_ptr + _OFF_LOCAL_CTRL_SEQ,
            CH_BCAST_I64, sf,
        )
        return scalar_i64

    def sync_consensus(
        self,
        accepts: torch.Tensor,
        sampled: torch.Tensor,
        drafts: torch.Tensor,
        phase_bool: torch.Tensor,
        gram_state: torch.Tensor,
        gram_invalid_bool: torch.Tensor,
        has_grammar: bool,
        strict_fence: bool | None = None,
    ) -> None:
        self._require_attached()
        sf = self.strict_fence if strict_fence is None else bool(strict_fence)
        self.ext.p2p_sync_consensus(
            self.rank,
            accepts,
            sampled,
            drafts,
            phase_bool.view(torch.int8),
            gram_state,
            gram_invalid_bool.view(torch.int8),
            bool(has_grammar),
            self._local_slab_ptr + _OFF_CTRL_CONSENSUS,
            self._peer_slab_ptr + _OFF_CTRL_CONSENSUS,
            self._local_slab_ptr + _OFF_CTRL_FLAGS,
            self._peer_slab_ptr + _OFF_CTRL_FLAGS,
            self._local_slab_ptr + _OFF_ACK_FLAGS,
            self._peer_slab_ptr + _OFF_ACK_FLAGS,
            self._local_seq_ptr + _OFF_LOCAL_CTRL_SEQ,
            CH_CONSENSUS, sf,
        )
