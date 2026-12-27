#!/usr/bin/env bash
# AMD ROCm 服务端环境配置与保存脚本（适用于 Linux / WSL2 + AMD ROCm GPU）。
# Server setup helper for AMD ROCm GPUs (Linux / WSL2).
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
MODEL_DIR=${MODEL_PATH:-}
VENV_DIR=${VENV_DIR:-}
ROCM_PATH=${ROCM_PATH:-}

usage() {
    cat <<'EOF'
Usage: bash server/install_rocm.sh [--model-path /path/to/checkpoint] [--venv /path/to/venv]
用法：bash server/install_rocm.sh [--model-path /模型目录] [--venv /虚拟环境目录]
Configures launch.env for AMD ROCm (including WSL2 DXG detection) and runs sash.check_install --smoke.
Requires an existing ROCm installation ($ROCM_PATH, default /opt/rocm) and a Python venv with ROCm PyTorch,
Triton, and SASH Python dependencies (transformers, flash-linear-attention, fastapi, uvicorn, etc.) installed.
为 AMD ROCm（含 WSL2 DXG 检测）写入 launch.env 并执行 sash.check_install --smoke 校验。
需先安装 ROCm（默认 /opt/rocm）并准备好包含 ROCm PyTorch、Triton 及 SASH 依赖的 Python 虚拟环境。
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        --venv) (($# >= 2)) || fail '--venv needs a directory'; VENV_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
trap 'printf "Installation failed at line %s. Fix the error above and rerun install_rocm.sh.\n" "$LINENO" >&2' ERR

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script in Linux x86_64 / WSL2.'
cd "$APP_DIR"
if [[ -f "$CACHE_DIR/launch.env" ]]; then
    # shellcheck disable=SC1091
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
    VENV_DIR=${VENV_DIR:-${LUMINE_VENV_DIR:-}}
    ROCM_PATH=${ROCM_PATH:-${LUMINE_ROCM_PATH:-}}
    CC=${CC:-${LUMINE_CC:-}}
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-${LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-}}
    HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-${LUMINE_HSA_ENABLE_DXG_DETECTION:-}}
    ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-${LUMINE_ROCPROFILER_REGISTER_ENABLED:-}}
    HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-${LUMINE_HSA_OVERRIDE_GFX_VERSION:-}}
fi
VENV_DIR=${VENV_DIR:-$APP_DIR/.venv}
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
if [[ -z "$MODEL_DIR" ]]; then
    [[ -t 0 ]] || fail 'Supply --model-path /path/to/Lumine-2/checkpoint. Download weights from https://huggingface.co/LumineResearch/Lumine2 or https://huggingface.co/LumineResearch/Lumine2-EN.'
    read -r -p '模型目录 / Local Lumine 2 checkpoint directory (Linux path): ' MODEL_DIR
fi
[[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the complete Lumine 2 checkpoint first."
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)

[[ -d "$ROCM_PATH" ]] || fail "ROCm directory not found at $ROCM_PATH. Install ROCm first."
ROCM_PATH=$(cd -- "$ROCM_PATH" && pwd)
[[ -x "$VENV_DIR/bin/python" ]] || fail "Python venv not found at $VENV_DIR. Pass --venv /path/to/rocm-venv with ROCm PyTorch + Triton installed."
VENV_DIR=$(cd -- "$VENV_DIR" && pwd)

# 数据与运行缓存跟随项目目录，避免写入用户主目录。
# Keep build and runtime caches beside the project.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_DIR/xdg}"
export HF_HOME="${HF_HOME:-$CACHE_DIR/huggingface}"
export TMPDIR="${TMPDIR:-$CACHE_DIR/tmp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$CACHE_DIR/torch-extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CACHE_DIR/cuda}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

export ROCM_PATH
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -z "${CC:-}" && -x /usr/bin/gcc ]]; then
    CC=/usr/bin/gcc
fi
if [[ -n "${CC:-}" ]]; then
    export CC
fi
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"

if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    export HSA_OVERRIDE_GFX_VERSION
fi

IS_WSL=0
if [[ -e /dev/dxg ]]; then
    IS_WSL=1
    # Strip WSL2 Windows drive mounts (/mnt/c, etc.) so ROCm/Triton use Linux toolchains.
    cleaned_path=$(printf '%s' "$PATH" | tr ':' '\n' | { grep -Ev '^/mnt/[a-zA-Z](/|$)' || true; } | paste -sd:)
    export PATH="$ROCM_PATH/bin${cleaned_path:+:$cleaned_path}"
    export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
    export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-0}"
else
    export PATH="$ROCM_PATH/bin:$PATH"
fi

export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[1/2] 验证 AMD ROCm GPU 与 SASH 内核 / Verifying AMD ROCm GPU and SASH kernels\n'
"$VENV_DIR/bin/python" -m sash.check_install --smoke

printf '\n[2/2] 保存启动配置 / Saving launch configuration\n'
mkdir -p "$CACHE_DIR"
umask 077
tmp_env="$CACHE_DIR/launch.env.tmp"
{
    printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"
    printf 'LUMINE_VENV_DIR=%q\n' "$VENV_DIR"
    printf 'LUMINE_ROCM_PATH=%q\n' "$ROCM_PATH"
    if [[ -n "${CC:-}" ]]; then
        printf 'LUMINE_CC=%q\n' "$CC"
    fi
    printf 'LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=%q\n' "$TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
    if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
        printf 'LUMINE_HSA_OVERRIDE_GFX_VERSION=%q\n' "$HSA_OVERRIDE_GFX_VERSION"
    fi
    if ((IS_WSL)); then
        printf 'LUMINE_HSA_ENABLE_DXG_DETECTION=%q\n' "${HSA_ENABLE_DXG_DETECTION:-1}"
        printf 'LUMINE_ROCPROFILER_REGISTER_ENABLED=%q\n' "${ROCPROFILER_REGISTER_ENABLED:-0}"
    fi
} > "$tmp_env"
mv -f "$tmp_env" "$CACHE_DIR/launch.env"

printf '\nAMD ROCm 服务端配置完成 / AMD ROCm server setup complete!\n'
printf '下一步 / Next: cd "%s" && bash start.sh --idle-reset-secs 3600\n' "$APP_DIR"
