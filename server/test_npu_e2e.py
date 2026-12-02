"""End-to-end offline acceptance & latency benchmark for Lumine 2 on Ascend 910 (d801).

Tests:
1. Real 19.3GB LumineResearch/Lumine2 checkpoint loading into FRACTAL_NZ FP16 & HBM audit.
2. Warmup + 720p (1280x720) Genshin-prompted multi-turn inference in Instant mode (--no-reasoning)
   with both MTP T=4 speculative decoding and T=1 baseline.
3. Adaptive Thinking mode (--reasoning) with thought + action generation and SASH compaction.
4. Action syntax validation via sash.protocol.action_validation.validate_action_reply().
5. Live FastAPI HTTP endpoints: GET /health, POST /v1/chat/completions (non-stream & SSE), POST /reset.
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = Path(__file__).resolve().parent

os.environ.setdefault("SASH_BACKEND", "npu")
os.environ.setdefault("MODEL_PATH", str(REPO_ROOT / "models" / "Lumine2"))
os.environ.setdefault("MAX_LEN", "65536")
os.environ.setdefault("MTP_KV_LEN", "8192")

from PIL import Image
import torch
import torch_npu
from fastapi.testclient import TestClient

import sash.server as srv
from sash.protocol.action_validation import validate_action_reply


def load_720p_jpeg_b64(img_path: Path) -> str:
    pil = Image.open(img_path).convert("RGB").resize((1280, 720), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_genshin_system_prompt(reasoning: bool) -> str:
    root = REPO_ROOT / "client" / "prompts"
    base = (root / "games" / "genshin_impact_cn.txt").read_text(encoding="utf-8")
    mode = (root / "modes" / ("reasoning.txt" if reasoning else "instant.txt")).read_text(encoding="utf-8")
    return (
        (base.rstrip() + "\n\n" + mode.lstrip())
        .replace("<instruction>", "推进游戏主线剧情，逐步探索和解锁地图")
        .replace("<history_rounds>", "15")
    )


def main():
    t_start = time.perf_counter()
    srv._reasoning = False
    srv._action_window_frames = 135
    srv._reasoning_history_rounds = 15
    srv._force_thinking_steps = -1
    srv._idle_secs = 3600
    srv._install_log_handlers(str(SERVER_DIR / "test_npu_e2e.jsonl"))
    srv.init_engine()
    print(f"\n[E2E] Engine loaded + warmed up in {time.perf_counter() - t_start:.1f}s", flush=True)
    print(f"[E2E] HBM allocated={torch.npu.memory_allocated('npu:0')/(1024**3):.2f} GiB, "
          f"reserved={torch.npu.memory_reserved('npu:0')/(1024**3):.2f} GiB", flush=True)

    shots = sorted((SERVER_DIR / "tests" / "test_data" / "screenshots").glob("*.png"))
    assert shots, "No test screenshots found"
    frames = [load_720p_jpeg_b64(p) for p in shots]

    client = TestClient(srv.app)

    # 1. GET /health
    r = client.get("/health")
    assert r.status_code == 200, r.text
    h = r.json()
    print(f"[E2E] /health OK: arch={h['arch_name']}, kv_backend={h['kv_backend']}, "
          f"grammar={h['action_grammar']}, sparse_head={h['grammar_sparse_head']}, max_len={h['max_len']}", flush=True)

    # 2. Instant Mode (MTP T=4) — 5 turns on 720p frames
    sys_instant = build_genshin_system_prompt(reasoning=False)
    print("\n=== TEST 1: Instant Mode (MTP T=4, 720p frames) ===", flush=True)
    srv._executor.use_mtp = True
    r_reset = client.post("/reset")
    assert r_reset.status_code == 200
    latencies_mtp = []
    for step in range(5):
        frame_b64 = frames[step % len(frames)]
        payload = {
            "messages": [
                {"role": "system", "content": sys_instant},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame_b64}},
                ]},
            ],
            "max_tokens": 64,
            "action_only": True,
        }
        t0 = time.perf_counter()
        resp = client.post("/v1/chat/completions", json=payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
        body = resp.json()
        reply = body["choices"][0]["message"]["content"]
        validate_action_reply(reply)
        timing_hdr = json.loads(resp.headers.get("X-Evaluation-Timing", "{}"))
        latencies_mtp.append(dt_ms)
        print(
            f"  step {step}: wall={dt_ms:7.1f} ms | "
            f"pre={timing_hdr.get('preprocess_ms')}ms pf={timing_hdr.get('prefill_ms')}ms "
            f"dec={timing_hdr.get('decode_ms')}ms tok={timing_hdr.get('n_generated')} "
            f"acc={timing_hdr.get('accept_rate')} | reply={reply}",
            flush=True,
        )

    # 3. Instant Mode (T=1 baseline) — 3 turns for A/B comparison
    print("\n=== TEST 2: Instant Mode (T=1 baseline, 720p frames) ===", flush=True)
    srv._executor.use_mtp = False
    client.post("/reset")
    latencies_t1 = []
    for step in range(3):
        frame_b64 = frames[step % len(frames)]
        payload = {
            "messages": [
                {"role": "system", "content": sys_instant},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame_b64}},
                ]},
            ],
            "max_tokens": 64,
            "action_only": True,
        }
        t0 = time.perf_counter()
        resp = client.post("/v1/chat/completions", json=payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
        reply = resp.json()["choices"][0]["message"]["content"]
        validate_action_reply(reply)
        timing_hdr = json.loads(resp.headers.get("X-Evaluation-Timing", "{}"))
        latencies_t1.append(dt_ms)
        print(
            f"  step {step}: wall={dt_ms:7.1f} ms | "
            f"pre={timing_hdr.get('preprocess_ms')}ms pf={timing_hdr.get('prefill_ms')}ms "
            f"dec={timing_hdr.get('decode_ms')}ms tok={timing_hdr.get('n_generated')} | reply={reply}",
            flush=True,
        )

    # 4. Adaptive Thinking Mode (--reasoning) — force thinking on step 0, then action on step 1
    print("\n=== TEST 3: Adaptive Thinking Mode (MTP T=4, force think + action) ===", flush=True)
    srv._executor.use_mtp = True
    srv._reasoning = True
    srv._action_window_frames = 120
    srv._force_thinking_steps = 1  # force thought on turn 0
    client.post("/reset")
    sys_reason = build_genshin_system_prompt(reasoning=True)
    for step in range(2):
        srv._force_thinking_steps = 1 if step == 0 else 120
        frame_b64 = frames[step % len(frames)]
        payload = {
            "messages": [
                {"role": "system", "content": sys_reason},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame_b64}},
                ]},
            ],
            "max_tokens": 256,
            "include_reasoning_context": True,
        }
        t0 = time.perf_counter()
        resp = client.post("/v1/chat/completions", json=payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
        body = resp.json()
        reply = body["choices"][0]["message"]["content"]
        validate_action_reply(reply)
        assert "reasoning_context" in body and isinstance(body["reasoning_context"]["history"], list)
        print(f"  step {step}: wall={dt_ms:7.1f} ms | rounds={len(body['reasoning_context']['history'])} | reply={reply[:160]}", flush=True)

    # 5. SSE Streaming test
    print("\n=== TEST 4: SSE Streaming ===", flush=True)
    srv._reasoning = False
    client.post("/reset")
    payload = {
        "messages": [
            {"role": "system", "content": sys_instant},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frames[0]}},
            ]},
        ],
        "max_tokens": 64,
        "action_only": True,
        "stream": True,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    chunks = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            obj = json.loads(line[6:])
            delta = obj["choices"][0].get("delta", {}).get("content", "")
            chunks.append(delta)
    full_sse = "".join(chunks)
    validate_action_reply(full_sse)
    print(f"  SSE OK: {full_sse}", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    print(f"  Warm Instant MTP T=4 avg (steps 1..4): {sum(latencies_mtp[1:])/len(latencies_mtp[1:]):.1f} ms", flush=True)
    print(f"  Warm Instant T=1     avg (steps 1..2): {sum(latencies_t1[1:])/len(latencies_t1[1:]):.1f} ms", flush=True)
    print(f"  Peak HBM allocated: {torch.npu.max_memory_allocated('npu:0')/(1024**3):.2f} GiB", flush=True)
    print("=== E2E ACCEPTANCE PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
