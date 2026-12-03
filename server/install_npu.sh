#!/usr/bin/env bash
# Reproducible one-click installer for Lumine2-Ascend on Huawei Ascend 910 (d801 / CANN 8.0.0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.10}"

if [ -n "${ASCEND_ENV_SCRIPT:-}" ] && [ -f "$ASCEND_ENV_SCRIPT" ]; then
    # shellcheck disable=SC1090
    source "$ASCEND_ENV_SCRIPT"
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple/}"

if [ ! -d "$VENV_DIR" ]; then
    uv venv --python "$PYTHON_BIN" "$VENV_DIR"
fi

# Install core packages first, then torchvision==0.19.0 --no-deps to keep torch==2.4.0 pinned
uv pip install --python "$VENV_DIR/bin/python" \
    "torch==2.4.0" "torch-npu==2.4.0.post2" "numpy<2" \
    "safetensors" "tokenizers" "jinja2" "fastapi" "uvicorn" "Pillow" "orjson" \
    "einops" "huggingface-hub" "httpx" "packaging" "pyyaml" \
    "attrs" "cffi" "decorator" "psutil" "protobuf<5" "scipy" "setuptools" "sympy"

uv pip install --python "$VENV_DIR/bin/python" --no-deps "torchvision==0.19.0"

# Register server/ into venv without overwriting CANN's PYTHONPATH
SITE_DIR="$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$SCRIPT_DIR" > "$SITE_DIR/sash_editable.pth"

# Build custom Ascend C fused kernels (dav-c100) if bisheng compiler is available
if [ -x "$SCRIPT_DIR/sash/npu/csrc/build_ascendc.sh" ] && (command -v bisheng >/dev/null 2>&1 || [ -x "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}/compiler/ccec_compiler/bin/bisheng" ]); then
    echo "[Lumine2-Ascend] Building custom Ascend C fused kernels ..."
    bash "$SCRIPT_DIR/sash/npu/csrc/build_ascendc.sh" || echo "[Lumine2-Ascend] WARNING: Ascend C build failed; will fall back to PyTorch ops."
else
    echo "[Lumine2-Ascend] bisheng not found; skipping optional Ascend C kernel build (PyTorch fallback active)."
fi

"$VENV_DIR/bin/python" -c '
import torch, torch_npu, torchvision, numpy, tokenizers, safetensors, fastapi
import sash.server as srv
from sash.npu import ascendc_ops
print("[Lumine2-Ascend] Install OK:",
      "torch=", torch.__version__,
      "torch_npu=", torch_npu.__version__,
      "numpy=", numpy.__version__,
      "npu_count=", torch.npu.device_count(),
      "_USE_NPU=", srv._USE_NPU,
      "ascendc=", ascendc_ops.is_available())
'
