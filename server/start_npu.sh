#!/usr/bin/env bash
# Launch Lumine 2 SASH server on Huawei Ascend 910 (d801 / dav-c100), supporting TP=1 / TP=2 / TP=4.
# Defaults to Adaptive Thinking mode (--reasoning) on 0.0.0.0:8000 with a 48-frame action window
# and full-precision Tier 6 Ascend C FP16 Cube (ASCEND_W8A8=0, TP=4 peak 9.3 GiB / TP=1 peak 21.0 GiB);
# set TP_SIZE=4 (or TP_SIZE=2) for multi-NPU Direct PCIe P2P acceleration, or pass --no-reasoning for Instant mode.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="${VENV_PY:-$REPO_ROOT/.venv/bin/python}"

# Source CANN 8.0.0 environment (sets PYTHONPATH for tbe, LD_LIBRARY_PATH, etc.)
if [ -n "${ASCEND_ENV_SCRIPT:-}" ] && [ -f "$ASCEND_ENV_SCRIPT" ]; then
    # shellcheck disable=SC1090
    source "$ASCEND_ENV_SCRIPT"
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

export SASH_BACKEND=npu
export MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/Lumine2}"
if [ ! -d "$MODEL_PATH" ]; then
    echo "[ERROR] MODEL_PATH directory not found: $MODEL_PATH" >&2
    echo "        Set MODEL_PATH=/path/to/Lumine2 before running ./start_npu.sh" >&2
    exit 1
fi
export TP_SIZE="${TP_SIZE:-1}"
if [ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
    case "$TP_SIZE" in
        4) export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3" ;;
        2) export ASCEND_RT_VISIBLE_DEVICES="0,1" ;;
        *) export ASCEND_RT_VISIBLE_DEVICES="0" ;;
    esac
fi
export ASCEND_DEVICE="${ASCEND_DEVICE:-npu:0}"
export ASCEND_USE_NZ="${ASCEND_USE_NZ:-1}"
export ASCEND_W8A8="${ASCEND_W8A8:-0}"
export ASCEND_USE_MTP="${ASCEND_USE_MTP:-1}"
export ASCEND_GDN_CHUNK="${ASCEND_GDN_CHUNK:-128}"
export MAX_LEN="${MAX_LEN:-65536}"
export MTP_KV_LEN="${MTP_KV_LEN:-8192}"
export MTP_LOCAL_MAX_CHUNK="${MTP_LOCAL_MAX_CHUNK:-256}"
export ACTION_GRAMMAR="${ACTION_GRAMMAR:-1}"
export GRAMMAR_SPARSE_HEAD="${GRAMMAR_SPARSE_HEAD:-1}"
export MTP_ACTION_GRAMMAR="${MTP_ACTION_GRAMMAR:-1}"
# Keep upstream exact action sampling (1.0 / 0.99) to prevent autoregressive static-action
# mode collapse (holding Alt / 0 0 0); mildly tighten reasoning sampling (0.8 / 0.90) to
# suppress rare tail-token hallucinations.
export REASONING_TEMPERATURE="${REASONING_TEMPERATURE:-0.8}"
export REASONING_TOP_P="${REASONING_TOP_P:-0.90}"
export ACTION_TEMPERATURE="${ACTION_TEMPERATURE:-1.0}"
export ACTION_TOP_P="${ACTION_TOP_P:-0.99}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# Default to --reasoning (Adaptive Thinking, recommended by upstream for real gameplay)
# and a 52-frame pure-sawtooth action window (+ 12 reasoning rounds, force-thinking=52)
# so 32 GB HBM (MAX_LEN=65536) keeps ~2x longer short-term memory with >2x fewer forced pauses.
HAS_MODE=0
USE_REASONING=1
HAS_HOST=0
HAS_PORT=0
HAS_IDLE=0
HAS_LOG=0
HAS_WIN=0
HAS_ROUNDS=0
HAS_FORCE=0
for arg in "$@"; do
    case "$arg" in
        --reasoning) HAS_MODE=1; USE_REASONING=1 ;;
        --no-reasoning) HAS_MODE=1; USE_REASONING=0 ;;
        --host|--host=*) HAS_HOST=1 ;;
        --port|--port=*) HAS_PORT=1 ;;
        --idle-reset-secs|--idle-reset-secs=*) HAS_IDLE=1 ;;
        --log-file|--log-file=*) HAS_LOG=1 ;;
        --action-window-frames|--action-window-frames=*) HAS_WIN=1 ;;
        --reasoning-history-rounds|--reasoning-history-rounds=*) HAS_ROUNDS=1 ;;
        --force-thinking-steps|--force-thinking-steps=*) HAS_FORCE=1 ;;
    esac
done

EXTRA_ARGS=()
[ "$HAS_MODE" -eq 0 ] && EXTRA_ARGS+=(--reasoning)
[ "$HAS_WIN"  -eq 0 ] && EXTRA_ARGS+=(--action-window-frames 48)
if [ "$USE_REASONING" -eq 1 ]; then
    [ "$HAS_ROUNDS" -eq 0 ] && EXTRA_ARGS+=(--reasoning-history-rounds 12)
    [ "$HAS_FORCE"  -eq 0 ] && EXTRA_ARGS+=(--force-thinking-steps 48)
fi
[ "$HAS_HOST" -eq 0 ] && EXTRA_ARGS+=(--host 0.0.0.0)
[ "$HAS_PORT" -eq 0 ] && EXTRA_ARGS+=(--port 8000)
[ "$HAS_IDLE" -eq 0 ] && EXTRA_ARGS+=(--idle-reset-secs 3600)
[ "$HAS_LOG"  -eq 0 ] && EXTRA_ARGS+=(--log-file "$SCRIPT_DIR/server_npu.jsonl")

cd "$SCRIPT_DIR"
exec "$VENV_PY" -m sash.server "${EXTRA_ARGS[@]}" "$@"
