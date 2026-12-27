"""Dual-process SM90 NV12 TP2 Coordinator (Rank 0) & Lock-Free Worker (Rank 1).

Design:
  * Rank 0 runs inside the normal HTTP server / benchmark process on visible GPU 0.
  * Rank 1 runs in a dedicated `spawn` child process on visible GPU 1 pinned to
    adjacent NUMA 0 CPU cores — zero Python GIL contention and zero CUDA Graph
    allocator contention.
  * Hot-path `decode_step` uses a 64-byte POSIX shared-memory doorbell (`cmd_seq`
    / `ack_seq`, zero pickle, ~0.5 us dispatch). Both GPUs synchronize hardware-
    directly inside the captured CUDA graph over NV12 P2P (`sash/kernels/tp2_p2p.py`).
  * Prefill / reasoning compaction / reset / checkpoint commands transfer variable tensors via a
    pre-allocated 32 MiB POSIX shared-memory payload slab (zero pipe copy).
"""
from __future__ import annotations

import atexit
import ctypes
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import signal
import threading
import time
import traceback
from sash import config
import numpy as np
import torch

from sash.kernels.tp2_p2p import (
    TP2Context,
    parse_visible_devices,
    resolve_tp2_transport,
    set_tp_ctx,
    validate_nv12_pair,
)


# Command opcodes
CMD_NONE = 0
CMD_DECODE_STEP = 1
CMD_PREFILL = 2
CMD_MTP_PREFILL = 3
CMD_EVICT_TURN_SPAN = 4
CMD_EVICT_MTP_SPAN = 5
CMD_RESET = 6
CMD_TRUNCATE_STEP = 7
CMD_SNAPSHOT_REASONING = 8
CMD_RESTORE_REASONING = 9
CMD_GET_STATE_DIGEST = 10
CMD_SETUP_GRAPH = 11
CMD_WARMUP_BACKEND = 12
CMD_ARM_JIT_GUARD = 13
CMD_GET_JIT_STATS = 14
CMD_SNAPSHOT_DECODE_START = 15
CMD_RESTORE_DECODE_START = 16
CMD_SHUTDOWN = 99

_SHM_HEADER_BYTES = 4096
_SHM_PAYLOAD_BYTES = 32 * 1024 * 1024  # 32 MiB for prefill pixel_values / vis_override
_SHM_TOTAL_BYTES = _SHM_HEADER_BYTES + _SHM_PAYLOAD_BYTES


class _DoorbellHeader(ctypes.Structure):
    _fields_ = [
        ("cmd_seq", ctypes.c_int64),
        ("ack_seq", ctypes.c_int64),
        ("done_seq", ctypes.c_int64),
        ("cmd_op", ctypes.c_int32),
        ("status", ctypes.c_int32),
        # Hot-path decode_step fields (zero pickle)
        ("rope_pos", ctypes.c_int64),
        ("confirm_id", ctypes.c_int64),
        ("draft_id", ctypes.c_int64),
        ("use_r2", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        # Variable payload header for non-decode control ops
        ("meta_len", ctypes.c_int32),
        ("data_len", ctypes.c_int32),
    ]


def _pin_numa0_cores(rank: int) -> None:
    """Pin rank 0 and rank 1 to NUMA 0 physical cores (avoid cross-NUMA hops without starving on 8 busy cores)."""
    try:
        avail = sorted(os.sched_getaffinity(0))
        # Restrict to lower-indexed physical cores (avoiding cross-socket NUMA hops and SMT siblings).
        numa0 = [c for c in avail if c < 96]
        if len(numa0) >= 16:
            os.sched_setaffinity(0, set(numa0))
    except Exception:
        pass


def _pack_tensor_to_shm(buf: memoryview, offset: int, t: torch.Tensor | None):
    """Write a CPU/CUDA tensor into shm payload without pickle; return (desc, new_offset)."""
    if t is None:
        return None, offset
    t_cpu = t.detach().cpu().contiguous()
    # Handle bfloat16 cleanly via uint16 view (numpy has no native bfloat16).
    is_bf16 = t_cpu.dtype == torch.bfloat16
    raw = t_cpu.view(torch.uint16).numpy() if is_bf16 else t_cpu.numpy()
    raw_bytes = raw.view(np.uint8).ravel()
    nbytes = int(raw_bytes.size)
    aligned = (offset + 63) & ~63
    if aligned + nbytes > _SHM_PAYLOAD_BYTES:
        raise RuntimeError(
            f"TP2 shm payload overflow ({aligned + nbytes} > {_SHM_PAYLOAD_BYTES})"
        )
    dst = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=_SHM_HEADER_BYTES + aligned)
    np.copyto(dst, raw_bytes)
    desc = (aligned, nbytes, tuple(t_cpu.shape), "bfloat16" if is_bf16 else str(t_cpu.dtype).replace("torch.", ""))
    return desc, aligned + nbytes


def _unpack_tensor_from_shm(buf: memoryview, desc, device: str) -> torch.Tensor | None:
    if desc is None:
        return None
    aligned, nbytes, shape, dtype_name = desc
    raw = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=_SHM_HEADER_BYTES + aligned)
    if dtype_name == "bfloat16":
        t = torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(shape)
    else:
        dt = getattr(torch, dtype_name)
        np_dt = torch.empty(0, dtype=dt).numpy().dtype
        t = torch.from_numpy(raw.view(np_dt).copy()).reshape(shape)
    return t.to(device, non_blocking=False) if device != "cpu" else t


def _rank1_worker_main(
    shm_name: str,
    conn,
    model_path: str,
    max_len: int,
    env_snapshot: dict[str, str],
) -> None:
    """Entry point for Rank 1 worker process pinned to visible GPU 1."""
    shm = None
    tp_ctx = None
    try:
        try:
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
        except Exception:
            pass
        for k, v in env_snapshot.items():
            os.environ[k] = v
        os.environ["TP_SIZE"] = "2"
        os.environ["TP_RANK"] = "1"
        _pin_numa0_cores(rank=1)

        torch.cuda.set_device(1)
        transport = env_snapshot.get("TP2_TRANSPORT", "p2p")
        tag, peer_handle = conn.recv()
        assert tag == "ipc_handle", f"Unexpected handshake tag: {tag}"
        shm_path = None
        if transport == "shm":
            txt = peer_handle.decode("utf-8")
            if not txt.startswith("shm:"):
                raise RuntimeError(f"Rank 1 expected shm handle, got {peer_handle!r}")
            shm_path = txt[len("shm:"):]
        tp_ctx = TP2Context(
            rank=1, device_idx=1, peer_device_idx=0,
            transport=transport, shm_path=shm_path,
        )
        set_tp_ctx(tp_ctx)
        tp_ctx.attach_peer(peer_handle)
        conn.send(("ipc_handle", tp_ctx.ipc_handle))

        # Import engine AFTER TP_RANK=1 & tp_ctx are installed so DEVICE/local heads match Rank 1.
        from sash.kernels import triton_jit_guard as _r1_jit_guard
        _r1_jit_guard.install_hooks()
        from sash import engine
        if engine.TP_RANK != 1 or engine.DEVICE != "cuda:1":
            engine.TP_RANK = 1
            engine.DEVICE = "cuda:1"
            if hasattr(engine, "_UNIT_SCALE") and engine._UNIT_SCALE.device != torch.device("cuda:1"):
                engine._UNIT_SCALE = engine._UNIT_SCALE.to("cuda:1")
        assert torch.cuda.current_device() == 1, f"Rank 1 expected cuda:1, got {torch.cuda.current_device()}"
        from sash.kernels.decode_preamble_graph import unified_step_setup

        w = engine.load_weights(model_path, tp_rank=1, tp_size=2)
        ex = engine.GraphExecutor(w, max_len=max_len, tp_ctx=tp_ctx, run_setup_graph=False)
        req = engine.Req()
        confirm_dev = torch.zeros((1, 1), dtype=torch.long, device=engine.DEVICE)
        draft_dev = torch.zeros((1, 1), dtype=torch.long, device=engine.DEVICE)

        shm = shared_memory.SharedMemory(name=shm_name)
        hdr = _DoorbellHeader.from_buffer(shm.buf)
        buf = shm.buf

        conn.send(("ready", {"pid": os.getpid(), "device": torch.cuda.current_device()}))

        r1_decode_ckpt = None
        last_seq = 0
        spin_iters = 0
        while True:
            cur_seq = hdr.cmd_seq
            if cur_seq == last_seq:
                spin_iters += 1
                if spin_iters > 200_000:
                    time.sleep(0.0001)
                continue
            spin_iters = 0
            last_seq = cur_seq
            op = hdr.cmd_op

            if op == CMD_DECODE_STEP:
                rope_pos = int(hdr.rope_pos)
                cid = int(hdr.confirm_id)
                did = int(hdr.draft_id)
                use_r2 = bool(hdr.use_r2)
                # Ack immediately after reading 32-byte header so Rank 0 can queue next step
                # once GPU execution finishes.
                hdr.ack_seq = cur_seq

                if cid >= 0:
                    confirm_dev.fill_(cid)
                    c_arg = confirm_dev
                else:
                    c_arg = ex.mtp_tok_in
                if did >= 0:
                    draft_dev.fill_(did)
                    d_arg = draft_dev
                else:
                    d_arg = ex.draft_id
                unified_step_setup(ex, rope_pos, c_arg, d_arg)
                actual_r2 = bool(use_r2 and ex.spec_preamble_graph_r2 is not None)
                ex._last_step_use_r2 = actual_r2
                ex._last_step_rec_srcs = (
                    ex._rec_srcs_r2
                    if actual_r2
                    else getattr(ex, "_rec_srcs_r3", ex._rec_srcs)
                )
                if actual_r2:
                    ex.spec_preamble_graph_r2.replay()
                else:
                    ex.spec_preamble_graph.replay()
                hdr.done_seq = cur_seq
                continue

            if op == CMD_SHUTDOWN:
                hdr.ack_seq = cur_seq
                hdr.done_seq = cur_seq
                break

            # Non-decode control commands read pickle metadata from pipe + tensors from shm.
            hdr.ack_seq = cur_seq
            cmd_msg = conn.recv()
            try:
                if op == CMD_SETUP_GRAPH:
                    ex.setup_graph()
                    conn.send(("ok", None))

                elif op == CMD_PREFILL:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    ex.kv_seq.fill_(req.pos)
                    if cmd_msg.get("mtp_seq_sync") is not None:
                        ex._mtp_seq_cpu = int(cmd_msg["mtp_seq_sync"])
                    ex._next_prefill_mtp_cap = cmd_msg["mtp_cap"]
                    ex._next_prefill_skip_lm_head = bool(cmd_msg["skip_lm_head"])
                    ex._next_prefill_p2p_vis_rows = int(cmd_msg.get("p2p_vis_rows", 0))
                    input_ids = _unpack_tensor_from_shm(buf, cmd_msg["input_ids"], engine.DEVICE)
                    pixel_values = _unpack_tensor_from_shm(buf, cmd_msg["pixel_values"], engine.DEVICE)
                    grid_thw = _unpack_tensor_from_shm(buf, cmd_msg["grid_thw"], "cpu")
                    vis_override = _unpack_tensor_from_shm(buf, cmd_msg["vis_override"], engine.DEVICE)
                    if grid_thw is not None and cmd_msg.get("cpu_grid") is not None:
                        grid_thw._cpu_grid = cmd_msg["cpu_grid"]
                    ex._next_prefill_vision_embeds = vis_override
                    ex.prefill(req, input_ids, pixel_values=pixel_values, grid_thw=grid_thw)
                    conn.send(("ok", {"pos": req.pos, "rope_pos": req.rope_pos}))

                elif op == CMD_MTP_PREFILL:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    if cmd_msg.get("mtp_seq_sync") is not None:
                        ex._mtp_seq_cpu = int(cmd_msg["mtp_seq_sync"])
                    ex.temperature_phase.zero_()
                    ex._phase_cpu = False
                    if ex.action_grammar is not None:
                        ex.action_grammar.reset()
                    confirm_dev.fill_(int(cmd_msg["confirm_id"]))
                    draft_dev.fill_(int(cmd_msg["draft_id"]))
                    ex._ensure_mtp_prefill(req, confirm_dev, draft_dev)
                    conn.send(("ok", None))

                elif op == CMD_EVICT_TURN_SPAN:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    ex.kv_seq.fill_(req.pos)
                    if cmd_msg.get("mtp_seq_sync") is not None:
                        ms = int(cmd_msg["mtp_seq_sync"])
                        ex.mtp_seq.fill_(ms)
                        ex._mtp_seq_cpu = ms
                    ok = ex.evict_turn_span(
                        req,
                        int(cmd_msg["evict_count"]),
                        int(cmd_msg["offset"]),
                        rope_count=cmd_msg["rope_count"],
                        mtp_count=cmd_msg["mtp_count"],
                        mtp_offset=int(cmd_msg["mtp_offset"]),
                    )
                    conn.send(("ok", {"ok": bool(ok), "pos": req.pos, "rope_pos": req.rope_pos}))

                elif op == CMD_EVICT_MTP_SPAN:
                    if cmd_msg.get("mtp_seq_sync") is not None:
                        ms = int(cmd_msg["mtp_seq_sync"])
                        ex.mtp_seq.fill_(ms)
                        ex._mtp_seq_cpu = ms
                    ok = ex.evict_mtp_span(
                        int(cmd_msg["offset"]),
                        int(cmd_msg["mtp_count"]),
                        int(cmd_msg["rope_count"]),
                    )
                    conn.send(("ok", {"ok": bool(ok)}))

                elif op == CMD_RESET:
                    ex.reset()
                    req.pos = 0
                    req.rope_pos = 0
                    conn.send(("ok", None))

                elif op == CMD_TRUNCATE_STEP:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    if cmd_msg.get("mtp_seq_sync") is not None:
                        ex._mtp_seq_cpu = int(cmd_msg["mtp_seq_sync"])
                    ex._step_kv_rows = int(cmd_msg["step_kv_rows"])
                    ex._last_step_accept_count = cmd_msg["last_accept"]
                    ex._last_step_chain_entries = int(cmd_msg["chain_entries"])
                    if "use_r2" in cmd_msg:
                        actual_r2 = bool(cmd_msg["use_r2"] and getattr(ex, "_rec_srcs_r2", None) is not None)
                        ex._last_step_use_r2 = actual_r2
                        ex._last_step_rec_srcs = (
                            ex._rec_srcs_r2
                            if actual_r2
                            else getattr(ex, "_rec_srcs_r3", getattr(ex, "_rec_srcs", None))
                        )
                    ex.truncate_step(req, int(cmd_msg["keep"]))
                    conn.send(("ok", None))

                elif op == CMD_SNAPSHOT_DECODE_START:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    r1_decode_ckpt = ex.snapshot_decode_start(req)
                    conn.send(("ok", None))

                elif op == CMD_RESTORE_DECODE_START:
                    ex.restore_decode_start(req, r1_decode_ckpt)
                    conn.send(("ok", {"pos": req.pos, "rope_pos": req.rope_pos}))

                elif op == CMD_SNAPSHOT_REASONING:
                    req.pos = int(cmd_msg["req_pos"])
                    req.rope_pos = int(cmd_msg["req_rope_pos"])
                    ex.snapshot_reasoning_state(req)
                    conn.send(("ok", None))

                elif op == CMD_RESTORE_REASONING:
                    ex.restore_reasoning_state(req)
                    conn.send(("ok", {"pos": req.pos, "rope_pos": req.rope_pos}))

                elif op == CMD_GET_STATE_DIGEST:
                    torch.cuda.synchronize()
                    convs, rec_ins = ex._gdn_state_tensors()
                    digest = {
                        "kv_seq": int(ex.kv_seq.item()),
                        "mtp_seq": int(ex.mtp_seq.item()),
                        "phase": bool(ex.temperature_phase.item()),
                        "grammar_state": (
                            int(ex.action_grammar.state.item())
                            if ex.action_grammar is not None
                            else None
                        ),
                        "rec_norms": [float(r.float().norm().item()) for r in rec_ins],
                        "conv_norms": [float(c.float().norm().item()) for c in convs],
                    }
                    conn.send(("ok", digest))

                elif op == CMD_WARMUP_BACKEND:
                    with torch.inference_mode():
                        ex.kv_backend.warmup_attn_splits(ex)
                        ex.kv_backend.warmup_slide(ex)
                        torch.cuda.synchronize()
                    conn.send(("ok", None))

                elif op == CMD_ARM_JIT_GUARD:
                    strict = cmd_msg.get("strict")
                    torch.cuda.synchronize()
                    snap = _r1_jit_guard.arm_guard(strict=strict)
                    conn.send(("ok", snap))

                elif op == CMD_GET_JIT_STATS:
                    conn.send(("ok", _r1_jit_guard.snapshot()))

                else:
                    conn.send(("err", f"Unknown TP2 opcode: {op}"))
            except Exception as e:
                conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
            hdr.done_seq = cur_seq

    except Exception as e:
        try:
            conn.send(("fatal", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        except Exception:
            pass
    finally:
        if tp_ctx is not None:
            tp_ctx.close()
        hdr = None
        buf = None
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


class TP2Coordinator:
    """Rank-0 coordinator managing the Rank-1 process, shm doorbell, and NV12 IPC."""

    def __init__(self, model_path: str, max_len: int):
        allow_any = config.get_bool("TP2_ALLOW_ANY_PAIR")
        allow_pcie_nv12 = config.get_bool("TP2_ALLOW_PCIE_NV12_PAIR")
        n_dev = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(min(n_dev, 2))]
        can01 = torch.cuda.can_device_access_peer(0, 1) if n_dev >= 2 else False
        can10 = torch.cuda.can_device_access_peer(1, 0) if n_dev >= 2 else False
        transport = resolve_tp2_transport((can01, can10))
        vis_ids = parse_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
        validate_nv12_pair(
            names,
            visible_ids=vis_ids,
            can_p2p=(can01, can10),
            allow_any_pair=allow_any,
            allow_pcie_nv12_pair=allow_pcie_nv12,
            require_p2p=(transport == "p2p"),
        )
        cap0 = torch.cuda.get_device_capability(0)
        cap1 = torch.cuda.get_device_capability(1)
        if cap0 != cap1:
            raise RuntimeError(
                f"TP_SIZE=2 requires matching compute capability across both GPUs; "
                f"got GPU 0 {names[0]!r} (SM {cap0[0]}.{cap0[1]}) and "
                f"GPU 1 {names[1]!r} (SM {cap1[0]}.{cap1[1]}). "
                "Set CUDA_VISIBLE_DEVICES to a homogeneous GPU pair."
            )

        _pin_numa0_cores(rank=0)
        torch.cuda.set_device(0)
        self.tp_ctx = TP2Context(rank=0, device_idx=0, peer_device_idx=1, transport=transport)
        self.transport = transport
        set_tp_ctx(self.tp_ctx)

        self._lock = threading.RLock()
        self._closed = False
        self._cmd_seq = 0
        self._shm = shared_memory.SharedMemory(create=True, size=_SHM_TOTAL_BYTES)
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf)), 0, _SHM_HEADER_BYTES)
        self._hdr = _DoorbellHeader.from_buffer(self._shm.buf)

        ctx = mp.get_context("spawn")
        self._parent_conn, child_conn = ctx.Pipe(duplex=True)
        env_snap = {k: v for k, v in os.environ.items() if isinstance(v, str)}
        env_snap["TP_SIZE"] = "2"
        env_snap["TP_RANK"] = "1"
        env_snap["TP2_TRANSPORT"] = transport
        self._proc = ctx.Process(
            target=_rank1_worker_main,
            args=(self._shm.name, child_conn, model_path, int(max_len), env_snap),
            daemon=False,
        )
        # Ensure spawned Rank 1 inherits TP_RANK=1 before importing __main__/engine!
        prev_tp_rank = os.environ.get("TP_RANK")
        os.environ["TP_RANK"] = "1"
        try:
            self._proc.start()
        finally:
            if prev_tp_rank is None:
                os.environ.pop("TP_RANK", None)
            else:
                os.environ["TP_RANK"] = prev_tp_rank
        child_conn.close()

        # Exchange IPC handles BEFORE Rank 0 captures graphs (Rank 0 sends first so
        # mapped SHM path is ready before Rank 1 initializes its TP2Context).
        self._parent_conn.send(("ipc_handle", self.tp_ctx.ipc_handle))
        tag, payload = self._parent_conn.recv()
        if tag != "ipc_handle":
            self.shutdown()
            raise RuntimeError(f"Rank 1 IPC handshake failed ({tag}): {payload}")
        self.tp_ctx.attach_peer(payload)

        # Wait for Rank 1 weight load + graph capture completion
        tag, ready = self._parent_conn.recv()
        if tag != "ready":
            self.shutdown()
            raise RuntimeError(f"Rank 1 startup failed ({tag}): {ready}")
        self.worker_pid = int(ready["pid"])
        atexit.register(self.shutdown)

    def _wait_ack_prev(self) -> None:
        target = self._cmd_seq
        while self._hdr.ack_seq < target:
            pass

    def _dispatch_control(self, op: int, msg: dict):
        with self._lock:
            self._wait_ack_prev()
            self._cmd_seq += 1
            self._hdr.cmd_op = op
            self._hdr.cmd_seq = self._cmd_seq
            self._parent_conn.send(msg)
            tag, resp = self._parent_conn.recv()
            if tag != "ok":
                raise RuntimeError(f"Rank 1 op {op} failed ({tag}): {resp}")
            return resp

    def dispatch_setup_graph(self) -> None:
        """Start Rank 1 setup_graph concurrently with Rank 0 so P2P warmups run in lockstep."""
        with self._lock:
            self._wait_ack_prev()
            self._cmd_seq += 1
            self._hdr.cmd_op = CMD_SETUP_GRAPH
            self._hdr.cmd_seq = self._cmd_seq
            self._parent_conn.send({})

    def wait_setup_graph(self) -> None:
        with self._lock:
            tag, resp = self._parent_conn.recv()
            if tag != "ok":
                raise RuntimeError(f"Rank 1 setup_graph failed ({tag}): {resp}")

    def dispatch_decode_step(
        self, rope_pos: int, use_r2: bool, confirm_id: int = -1, draft_id: int = -1,
    ) -> None:
        """Non-blocking lock-free doorbell wake (~0.5 us) for Rank 1 decode graph replay."""
        with self._lock:
            self._wait_ack_prev()
            self._cmd_seq += 1
            self._hdr.rope_pos = int(rope_pos)
            self._hdr.confirm_id = int(confirm_id)
            self._hdr.draft_id = int(draft_id)
            self._hdr.use_r2 = 1 if use_r2 else 0
            self._hdr.cmd_op = CMD_DECODE_STEP
            self._hdr.cmd_seq = self._cmd_seq

    def dispatch_prefill(
        self,
        req_pos: int,
        req_rope_pos: int,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        vis_override: torch.Tensor | None,
        mtp_cap,
        skip_lm_head: bool,
        p2p_vis_rows: int = 0,
        mtp_seq_sync: int | None = None,
    ) -> None:
        with self._lock:
            self._wait_ack_prev()
            off = 0
            ids_desc, off = _pack_tensor_to_shm(self._shm.buf, off, input_ids)
            pv_desc, off = _pack_tensor_to_shm(self._shm.buf, off, None if p2p_vis_rows > 0 else pixel_values)
            grid_desc, off = _pack_tensor_to_shm(self._shm.buf, off, grid_thw)
            vis_desc, off = _pack_tensor_to_shm(self._shm.buf, off, None if p2p_vis_rows > 0 else vis_override)
            msg = {
                "req_pos": int(req_pos),
                "req_rope_pos": int(req_rope_pos),
                "input_ids": ids_desc,
                "pixel_values": pv_desc,
                "grid_thw": grid_desc,
                "cpu_grid": getattr(grid_thw, "_cpu_grid", None) if grid_thw is not None else None,
                "vis_override": vis_desc,
                "mtp_cap": mtp_cap,
                "skip_lm_head": bool(skip_lm_head),
                "p2p_vis_rows": int(p2p_vis_rows),
                "mtp_seq_sync": None if mtp_seq_sync is None else int(mtp_seq_sync),
            }
            self._cmd_seq += 1
            self._hdr.cmd_op = CMD_PREFILL
            self._hdr.cmd_seq = self._cmd_seq
            self._parent_conn.send(msg)

    def wait_prefill(self) -> dict:
        with self._lock:
            tag, resp = self._parent_conn.recv()
            if tag != "ok":
                raise RuntimeError(f"Rank 1 prefill failed ({tag}): {resp}")
            return resp

    def dispatch_mtp_prefill(
        self, req_pos: int, req_rope_pos: int, confirm_id: int, draft_id: int,
        mtp_seq_sync: int | None = None,
    ) -> None:
        with self._lock:
            self._wait_ack_prev()
            self._cmd_seq += 1
            self._hdr.cmd_op = CMD_MTP_PREFILL
            self._hdr.cmd_seq = self._cmd_seq
            self._parent_conn.send({
                "req_pos": int(req_pos),
                "req_rope_pos": int(req_rope_pos),
                "confirm_id": int(confirm_id),
                "draft_id": int(draft_id),
                "mtp_seq_sync": None if mtp_seq_sync is None else int(mtp_seq_sync),
            })

    def wait_mtp_prefill(self) -> None:
        with self._lock:
            tag, resp = self._parent_conn.recv()
            if tag != "ok":
                raise RuntimeError(f"Rank 1 mtp_prefill failed ({tag}): {resp}")

    def evict_turn_span(self, req_pos: int, req_rope_pos: int, evict_count: int, offset: int,
                        rope_count, mtp_count, mtp_offset: int, mtp_seq_sync: int | None = None) -> dict:
        return self._dispatch_control(CMD_EVICT_TURN_SPAN, {
            "req_pos": int(req_pos),
            "req_rope_pos": int(req_rope_pos),
            "evict_count": int(evict_count),
            "offset": int(offset),
            "rope_count": rope_count,
            "mtp_count": mtp_count,
            "mtp_offset": int(mtp_offset),
            "mtp_seq_sync": None if mtp_seq_sync is None else int(mtp_seq_sync),
        })

    def evict_mtp_span(
        self, offset: int, mtp_count: int, rope_count: int, mtp_seq_sync: int | None = None,
    ) -> dict:
        return self._dispatch_control(CMD_EVICT_MTP_SPAN, {
            "offset": int(offset),
            "mtp_count": int(mtp_count),
            "rope_count": int(rope_count),
            "mtp_seq_sync": None if mtp_seq_sync is None else int(mtp_seq_sync),
        })

    def reset(self) -> None:
        self._dispatch_control(CMD_RESET, {})

    def truncate_step(self, req_pos: int, req_rope_pos: int, step_kv_rows: int,
                      last_accept, chain_entries: int, keep: int,
                      mtp_seq_sync: int | None = None,
                      use_r2: bool = False) -> None:
        self._dispatch_control(CMD_TRUNCATE_STEP, {
            "req_pos": int(req_pos),
            "req_rope_pos": int(req_rope_pos),
            "step_kv_rows": int(step_kv_rows),
            "last_accept": last_accept,
            "chain_entries": int(chain_entries),
            "keep": int(keep),
            "mtp_seq_sync": None if mtp_seq_sync is None else int(mtp_seq_sync),
            "use_r2": bool(use_r2),
        })

    def snapshot_decode_start(self, req_pos: int, req_rope_pos: int) -> None:
        self._dispatch_control(CMD_SNAPSHOT_DECODE_START, {
            "req_pos": int(req_pos),
            "req_rope_pos": int(req_rope_pos),
        })

    def restore_decode_start(self) -> dict:
        return self._dispatch_control(CMD_RESTORE_DECODE_START, {})

    def snapshot_reasoning(self, req_pos: int, req_rope_pos: int) -> None:
        self._dispatch_control(CMD_SNAPSHOT_REASONING, {
            "req_pos": int(req_pos),
            "req_rope_pos": int(req_rope_pos),
        })

    def restore_reasoning(self) -> dict:
        return self._dispatch_control(CMD_RESTORE_REASONING, {})

    def get_state_digest(self) -> dict:
        return self._dispatch_control(CMD_GET_STATE_DIGEST, {})

    def warmup_backend(self) -> None:
        self._dispatch_control(CMD_WARMUP_BACKEND, {})

    def arm_jit_guard(self, strict: bool | None = None) -> dict:
        return self._dispatch_control(CMD_ARM_JIT_GUARD, {"strict": strict})

    def get_jit_stats(self) -> dict:
        return self._dispatch_control(CMD_GET_JIT_STATS, {})

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if getattr(self, "_proc", None) is not None and self._proc.is_alive():
                self._cmd_seq += 1
                self._hdr.cmd_op = CMD_SHUTDOWN
                self._hdr.cmd_seq = self._cmd_seq
                self._proc.join(timeout=5.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=2.0)
        except Exception:
            pass
        try:
            self._parent_conn.close()
        except Exception:
            pass
        try:
            self.tp_ctx.close()
            set_tp_ctx(None)
        except Exception:
            pass
        try:
            self._hdr = None
            if getattr(self, "_shm", None) is not None:
                self._shm.close()
                self._shm.unlink()
                self._shm = None
        except Exception:
            pass
