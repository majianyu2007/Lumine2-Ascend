#!/usr/bin/env bash
# Build Lumine2-Ascend unified Ascend C fused kernel extension for Ascend 910 (dav-c100, CANN 8.0.0).
# Compiles all Ascend C device kernels (all_kernels.cpp unity TU: GDN decode/prefill,
# W8A8 INT8 Cube GEMM, ViT FlashAttention-2, GQA Prefill/Decode FlashAttention, fused small ops)
# + torch_bindings.cpp into a single TaskQueue-safe PyTorch C++ extension (_lumine_ascendc*.so).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASCEND_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
ARCH="${ASCEND_AICORE_ARCH:-dav-c100}"

if command -v bisheng >/dev/null 2>&1; then
    BISHENG="bisheng"
elif [[ -x "$ASCEND_HOME/compiler/ccec_compiler/bin/bisheng" ]]; then
    BISHENG="$ASCEND_HOME/compiler/ccec_compiler/bin/bisheng"
else
    echo "ERROR: bisheng compiler not found. Ensure CANN toolkit is sourced (ASCEND_TOOLKIT_HOME=$ASCEND_HOME)." >&2
    exit 1
fi

TIKCFW="$ASCEND_HOME/tools/tikcpp/tikcfw"
if [[ ! -f "$TIKCFW/kernel_operator.h" ]]; then
    echo "ERROR: Ascend C headers not found under $TIKCFW" >&2
    exit 1
fi

# Locate Python interpreter (prefer active venv or repo .venv)
if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif [[ -x "$(cd "$SCRIPT_DIR/../../../.." && pwd)/.venv/bin/python" ]]; then
    PY="$(cd "$SCRIPT_DIR/../../../.." && pwd)/.venv/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

echo "[build_ascendc] Compiling unified Ascend C device kernels for --cce-aicore-arch=$ARCH ..."
"$BISHENG" -O2 -std=c++17 -fPIC -x cce --cce-aicore-arch="$ARCH" \
    -Wno-ignored-attributes \
    -I"$TIKCFW" -I"$TIKCFW/impl" -I"$TIKCFW/interface" \
    -c "$SCRIPT_DIR/all_kernels.cpp" -o "$SCRIPT_DIR/all_kernels.o"

# Query PyTorch + torch_npu include/lib paths & ABI from target Python
eval "$("$PY" - << 'EOF'
import os, shlex, sysconfig, torch, torch_npu
from torch.utils.cpp_extension import include_paths, library_paths
npu_dir = os.path.dirname(torch_npu.__file__)
print(f"PY_INC={shlex.quote(sysconfig.get_path('include'))}")
print(f"EXT_SUFFIX={shlex.quote(sysconfig.get_config_var('EXT_SUFFIX') or '.so')}")
print(f"TORCH_INC_FLAGS={shlex.quote(' '.join('-I' + p for p in include_paths()))}")
print(f"TORCH_LIB_DIR={shlex.quote(library_paths()[0])}")
print(f"NPU_INC_DIR={shlex.quote(os.path.join(npu_dir, 'include'))}")
print(f"NPU_LIB_DIR={shlex.quote(os.path.join(npu_dir, 'lib'))}")
print(f"CXX11_ABI={1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0}")
EOF
)"

echo "[build_ascendc] Compiling torch_npu OpCommand + Multi-NPU TpEngine bindings (CXX11_ABI=$CXX11_ABI) ..."
# shellcheck disable=SC2086
g++ -O3 -std=c++17 -fPIC -pthread -D_GLIBCXX_USE_CXX11_ABI="$CXX11_ABI" \
    -I"$PY_INC" $TORCH_INC_FLAGS -I"$NPU_INC_DIR" -I"$ASCEND_HOME/include" \
    -c "$SCRIPT_DIR/torch_bindings.cpp" -o "$SCRIPT_DIR/torch_bindings.o"

OUT_EXT="$SCRIPT_DIR/_lumine_ascendc${EXT_SUFFIX}"
echo "[build_ascendc] Linking unified fatobj PyTorch extension $OUT_EXT ..."
"$BISHENG" --cce-fatobj-link -shared \
    "$SCRIPT_DIR/all_kernels.o" \
    "$SCRIPT_DIR/torch_bindings.o" \
    -L"$ASCEND_HOME/lib64" \
    -L"$ASCEND_HOME/runtime/lib64" \
    -L"$TORCH_LIB_DIR" \
    -L"$NPU_LIB_DIR" \
    -Wl,-rpath,"$TORCH_LIB_DIR" \
    -Wl,-rpath,"$NPU_LIB_DIR" \
    -lascendcl -lruntime -lnnopbase -lopapi -lpthread -ltorch -ltorch_cpu -ltorch_python -lc10 -ltorch_npu -lstdc++ \
    -o "$OUT_EXT"

rm -f "$SCRIPT_DIR/all_kernels.o" "$SCRIPT_DIR/gdn_kernels.o" "$SCRIPT_DIR/w8a8_kernels.o" "$SCRIPT_DIR/torch_bindings.o" "$SCRIPT_DIR/liblumine_ascendc.so"
echo "[build_ascendc] Built $OUT_EXT successfully."
