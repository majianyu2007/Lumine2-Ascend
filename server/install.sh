#!/usr/bin/env bash
# 服务端安装：对应根 README「快速开始 › 2. 安装并启动 Server」；在 Linux / WSL2 终端执行。
# Server installation: root README "Quick Start › 2. Install and Start Server"; run in a Linux / WSL2 terminal.
# 流程：检查 GPU 与编译工具 → 准备 CUDA → 安装 Python 与依赖 → 验证并保存。
# Steps: GPU and build tools → CUDA Toolkit → Python and dependencies → verify and save.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
MODEL_DIR=${MODEL_PATH:-}
usage() {
    cat <<'EOF'
Usage: bash server/install.sh [--model-path /path/to/checkpoint]
用法：bash server/install.sh [--model-path /模型目录]
Installs build tools, CUDA 13.0 if needed, Python 3.13 and server dependencies.
自动安装编译工具、缺失的 CUDA 13.0、Python 3.13 和服务端依赖。
Automatic system setup supports Ubuntu 22.04/24.04 x86_64 (including WSL2).
自动配置系统环境支持 Ubuntu 22.04/24.04 x86_64（含 WSL2）。
Other Linux distributions need a C++ compiler and CUDA 13.0/13.3 preinstalled.
其他 Linux 发行版需预装 C++ 编译器和 CUDA 13.0/13.3。
Prompts for a local Lumine 2 checkpoint if no path was supplied or saved.
未指定或保存模型路径时，交互询问本地 Lumine 2 检查点目录。
After installation, run bash start.sh from server/ to start the service.
安装完成后，在 server/ 目录运行 bash start.sh 启动服务。
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
trap 'printf "Installation failed at line %s. Fix the error above and rerun install.sh.\n" "$LINENO" >&2' ERR
# 开始前：检查系统并确定模型路径；参数优先于上次保存的设置。
# Before installation: check the OS and resolve the model path; arguments override saved settings.
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script in Linux x86_64 / WSL2, not Windows PowerShell.'
cd "$APP_DIR"
if [[ -f "$CACHE_DIR/launch.env" ]]; then
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
fi
if [[ -z "$MODEL_DIR" ]]; then
    [[ -t 0 ]] || fail 'Supply --model-path /path/to/Lumine-2/checkpoint. Download weights from https://huggingface.co/LumineResearch/Lumine2 or https://huggingface.co/LumineResearch/Lumine2-EN.'
    read -r -p '模型目录 / Local Lumine 2 checkpoint directory (Linux path): ' MODEL_DIR
fi
[[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the complete Lumine 2 checkpoint first."
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)

# 数据跟随项目目录，避免将 Python、下载和编译缓存写入用户目录。
# Keep Python, downloads and build caches beside the project.
export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
export UV_MANAGED_PYTHON=1
export UV_CACHE_DIR="$CACHE_DIR/uv-cache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TMPDIR="$CACHE_DIR/tmp"
export TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch-extensions"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
export CUDA_CACHE_PATH="$CACHE_DIR/cuda"
mkdir -p "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

# 1/4 · 检查 GPU 与编译工具 / Check GPU and build tools
# 先确认 NVIDIA GPU 可见；Ubuntu 自动安装编译工具，其他发行版检查已有工具。
# Confirm GPU access first; install build tools on Ubuntu, or check existing tools elsewhere.
printf '\n[1/4] 检查 GPU 与编译工具 / Checking GPU and build tools\n'
command -v nvidia-smi >/dev/null || fail 'NVIDIA GPU not visible. On WSL2 install/update the Windows NVIDIA driver first.'
nvidia-smi
ID= VERSION_ID=
[[ ! -f /etc/os-release ]] || source /etc/os-release
AUTO_UBUNTU=0
if [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]]; then
    AUTO_UBUNTU=1
fi
as_root() {
    if ((EUID == 0)); then "$@"; else sudo "$@"; fi
}
if ((AUTO_UBUNTU)); then
    as_root apt-get update
    as_root apt-get install -y build-essential curl ca-certificates git pkg-config
else
    for tool in c++ curl git; do command -v "$tool" >/dev/null || fail "Install $tool with your distribution's package manager first."; done
fi

# 2/4 · 准备 CUDA Toolkit / Prepare CUDA Toolkit
# 优先使用指定或已有的 CUDA 13.0/13.3；缺失时在受支持的 Ubuntu 安装 13.0。
# Reuse a selected or existing CUDA 13.0/13.3; install 13.0 on supported Ubuntu if missing.
printf '\n[2/4] 准备 CUDA Toolkit / Preparing CUDA Toolkit\n'
CUDA_ROOT=${CUDA_HOME:-${LUMINE_CUDA_HOME:-}}
if [[ -z "$CUDA_ROOT" ]] && command -v nvcc >/dev/null; then
    if nvcc --version | grep -Eq 'release 13\.(0|3),'; then
        CUDA_ROOT=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    fi
fi
if [[ -z "$CUDA_ROOT" ]]; then
    for candidate in /usr/local/cuda-13.0 /usr/local/cuda-13.3; do
        if [[ -x "$candidate/bin/nvcc" ]]; then CUDA_ROOT=$candidate; break; fi
    done
fi
if [[ -z "$CUDA_ROOT" ]]; then
    ((AUTO_UBUNTU)) || fail 'Install CUDA Toolkit 13.0 or 13.3, then set CUDA_HOME and rerun.'
    mkdir -p "$CACHE_DIR"
    curl --fail --location --retry 3 \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb" \
        -o "$CACHE_DIR/cuda-keyring.deb"
    as_root dpkg -i "$CACHE_DIR/cuda-keyring.deb"
    as_root apt-get update
    # 只安装 Toolkit：WSL2 使用 Windows 主机驱动，不安装 Linux GPU 驱动。
    # Toolkit only: WSL2 uses the Windows host driver, not a Linux GPU driver.
    as_root apt-get install -y cuda-toolkit-13-0
    CUDA_ROOT=/usr/local/cuda-13.0
fi
[[ -x "$CUDA_ROOT/bin/nvcc" ]] || fail "No nvcc in $CUDA_ROOT/bin"
"$CUDA_ROOT/bin/nvcc" --version | grep -Eq 'release 13\.(0|3),' || fail 'Use CUDA Toolkit 13.0 or 13.3; select it with CUDA_HOME.'
export CUDA_HOME="$CUDA_ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 3/4 · 安装 Python 与服务端依赖 / Install Python and server dependencies
# 在 server/.venv 创建或复用 Linux Python 环境，与 Windows Client 环境分开。
# Create or reuse the Linux environment in server/.venv, separate from the Windows Client.
printf '\n[3/4] 安装 Python 与服务端依赖 / Installing Python and server dependencies\n'
if [[ ! -e "$APP_DIR/.venv" ]]; then
    if command -v uv >/dev/null; then
        UV_BIN=$(command -v uv)
    else
        mkdir -p "$CACHE_DIR"
        curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$CACHE_DIR/install-uv.sh"
        UV_INSTALL_DIR="$CACHE_DIR/uv" UV_NO_MODIFY_PATH=1 sh "$CACHE_DIR/install-uv.sh"
        UV_BIN="$CACHE_DIR/uv/uv"
    fi
    "$UV_BIN" venv --python 3.13 --seed "$APP_DIR/.venv"
fi
PYTHON="$APP_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || fail 'server/.venv is not a Linux environment. Move it aside and rerun.'
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 13), "server/.venv must use Python 3.13"'
# 先安装 CUDA 版 PyTorch，再让项目 CUDA 扩展使用同一环境编译。
# Install CUDA-enabled PyTorch first, then compile project CUDA extensions against it.
"$PYTHON" -m pip install --upgrade pip setuptools wheel packaging ninja
"$PYTHON" -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
"$PYTHON" -m pip install --no-build-isolation -e "$APP_DIR"
GPU_ARCH=$("$PYTHON" -c 'import torch; m,n=torch.cuda.get_device_capability(); print(f"{m}{n}")')
if [[ "$GPU_ARCH" == 90 ]]; then
    # Hopper 额外安装 FA3；RTX 5090（SM120）无需这一项。
    # Install FA3 additionally on Hopper; RTX 5090 (SM120) skips this step.
    "$PYTHON" -m pip install --no-build-isolation \
        'git+https://github.com/Dao-AILab/flash-attention.git@v2.8.3#subdirectory=hopper'
elif [[ "$GPU_ARCH" != 120 ]]; then
    fail "Automatic setup targets SM120 / SM90; detected SM$GPU_ARCH. With several GPUs, select the inference GPU first: export CUDA_VISIBLE_DEVICES=GPU-<uuid> (nvidia-smi --query-gpu=name,uuid --format=csv). See docs/INSTALL.md."
fi

# 4/4 · 验证并保存 / Verify and save
# GPU 检查通过后才保存模型与 CUDA 路径，供 start.sh 下次自动使用。
# Save model and CUDA paths only after GPU checks pass, for later start.sh runs.
printf '\n[4/4] 验证并保存 / Checking GPU kernels and saving startup settings\n'
"$PYTHON" -m sash.check_install --smoke
mkdir -p "$CACHE_DIR"
umask 077
{
    printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"
    printf 'LUMINE_CUDA_HOME=%q\n' "$CUDA_HOME"
} > "$CACHE_DIR/launch.env.tmp"
mv "$CACHE_DIR/launch.env.tmp" "$CACHE_DIR/launch.env"
printf '\n服务端安装完成 / Server installation complete. Model path saved for future launches.\n'
# 安装完成即退出；启动服务使用同目录下的 start.sh。
# Installation ends here; use start.sh in the same directory to run Server.
printf '下一步 / Next: bash start.sh --idle-reset-secs 3600 (from server/).\n'
