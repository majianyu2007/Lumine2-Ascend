"""Opt-in single-GPU turn benchmark: set MODEL_PATH and run from server/.

Replays the bundled room image against real weights. Includes preprocessing,
prefill and generation; excludes HTTP transport and game input. Each JSON row
reports the actual cache length before/after the turn and PyTorch peak memory.
Set VISION_FEATURE_CACHE=0 to measure vision processing on every turn. With
VISION_FEATURE_CACHE=1, repeating the same image can reuse cached features.
"""
import base64
import io
import json
from pathlib import Path
import sys
import time

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    from sash import config, server

    server._reasoning = False
    server._idle_secs = 0
    server._kv_window = config.get_int("MAX_LEN")
    frame = io.BytesIO()
    with Image.open(ROOT / "tests/test_data/screenshots/room.png") as image:
        image.convert("RGB").resize((1280, 720)).save(frame, "JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(frame.getvalue()).decode("ascii")
    observation = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
    history = [{"role": "system", "content": "Observe the room and choose the next action."}]
    torch.manual_seed(3)
    server.init_engine()
    if config.get_bool("VISION_FEATURE_CACHE"):
        from sash.vision_cache import install
        install(server, server.engine)
    for turn in range(1, 200):
        history.append(observation)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        reply, timing = server._handle_chat(history, max_tokens=64, parse_ms=0, action_only=True)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        history.append({"role": "assistant", "content": reply})
        before, after = timing["kv_before"], server._state.req.pos
        if turn > 1 and (timing["cold_start"] or timing["n_evicted"]):
            raise RuntimeError("Unexpected reset or eviction during the benchmark")
        print(json.dumps(dict(turn=turn, kv_before=before, kv_after=after,
                              turn_ms=round(elapsed, 2), prefill_ms=timing["prefill_ms"],
                              generated=timing["n_generated"],
                              peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))),
              flush=True)
        if after >= server._kv_window - 2048:
            return
    raise RuntimeError("Did not reach the requested cache depth")


if __name__ == "__main__":
    main()
