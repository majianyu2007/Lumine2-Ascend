<h1 align="center">服务端安装指南</h1>
<p align="center">从环境准备到服务就绪，按顺序完成以下五步。</p>
<p align="center"><a href="INSTALL.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../../README.zh-CN.md#quick-start">快速开始</a> · <a href="../README.zh-CN.md">服务端首页</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../../client/docs/INSTALL.zh-CN.md">客户端安装</a></p>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="20%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>确认环境</strong></a><br><sub>GPU</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>安装依赖</strong></a><br><sub>Python</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>准备模型</strong></a><br><sub>模型</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>04</sub><br><a href="#step-4"><strong>启动服务</strong></a><br><sub>预热</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>05</sub><br><a href="#step-5"><strong>检查服务</strong></a><br><sub>HTTP</sub></p></td>
  </tr>
</table>

> 默认在同一台 Windows 电脑上运行游戏和 Client，通过 WSL2（或独立 Linux GPU 服务器）运行 Server。RTX 40 系（SM89）与 RTX 50 系（SM120）显卡也支持**原生 Windows（`win_amd64`，无需编译 C++/CUDA 扩展）**直接运行——见下方[原生 Windows 安装与测试](#native-windows)。

<a id="script-install"></a>

<details>
<summary>快捷安装：使用脚本（推荐）</summary>

先准备好 WSL2 和 NVIDIA 驱动（[第 1 步](#step-1)），并下载完整模型（[第 3 步](#step-3)），在 WSL2 的 `server/` 目录执行：

```bash
bash install.sh --model-path /path/to/model
bash start.sh --idle-reset-secs 3600
```

`install.sh` 安装环境，`start.sh` 启动服务；随后按[第 5 步](#step-5)检查即可。安装选项见[第 2 步备注](#installer-notes)，换模型、显存不足与日志见[第 4 步备注](#launch-notes)。需要手动安装时，再按以下五步操作。

</details>

<a id="step-1"></a>

## 1. 确认环境

| 项目 | 要求 |
|---|---|
| 系统 | Linux `x86_64`（含 WSL2），或 **Windows `x64`**（原生 `win_amd64` portable 路径） |
| Python | 3.13 |
| CUDA Toolkit | Linux/WSL2：13.0 / 13.3（含 `nvcc`） · 原生 Windows：**无需安装**（官方 PyPI wheel 与 `triton-windows` 自带工具链） |
| 编译工具 | Linux/WSL2：C++ 编译器、Python 头文件 · 原生 Windows：**无需安装**（零 C++/CUDA 扩展编译） |
| GPU | NVIDIA RTX 50 系（Blackwell SM120）、H100（Hopper SM90），或 **RTX 40 系（Ada SM89）** |
| 显存 | 默认 128K 上下文建议至少 16 GB（16 GB 显卡与游戏同跑时可设 `MAX_LEN=32768`），优先 24 GB |

```bash
uname -sm
python3.13 --version
nvcc --version
nvidia-smi
```

> **完成标志**
>
> 系统和版本符合要求，`nvidia-smi` 能显示目标 GPU。

<details>
<summary>备注：同机部署、硬件与显存</summary>

**同机环境准备**

尚未安装 WSL2 时，在 Windows 管理员 PowerShell 中执行，按提示重启并完成 Linux 发行版初始化：

```powershell
wsl --install -d Ubuntu-24.04
wsl --update
wsl --list --verbose
```

确认发行版的版本为 `2`。按 [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#getting-started-with-cuda-on-wsl)在 Windows 安装支持 WSL 的 NVIDIA 驱动，在 WSL2 内安装上表要求的 CUDA Toolkit；不要在 WSL2 内安装 Linux GPU 驱动。然后回到本步骤执行环境检查。

Windows 客户端使用 Windows Python；服务端的 Python 环境和 `.venv` 在 WSL2 中创建。项目与模型路径应使用当前环境可访问的写法，两个系统不要共用同一个虚拟环境。安装后按第 2、5 步在目标机器验证内核和服务。

**游戏与推理的资源分配**

同机运行时，游戏与推理共享 GPU、显存和系统资源。下面的显存数据仅指服务端，不包含游戏与桌面占用。RTX 5090 台式机和笔记本也应按实际可用显存判断；需要给游戏留出空间时，可通过[模型与容量设置](CONFIGURATION.zh-CN.md#model)调小 `MAX_LEN`。应分别确认服务预热和游戏运行时的资源余量。

**后端与服务端显存**

- **Blackwell SM120**：通过 `nvidia-cutlass-dsl` 使用原生 CuTeDSL FP8 TMA 分页 split-KV 预填充（Linux 与原生 Windows 均可通过官方 PyPI wheel 开箱即用）。
- **Ada SM89（RTX 40 系）及无 CuTeDSL 回退**：使用 GQA 打包的分页 FP8 split-KV Triton 预填充内核（`paged_kv.fused_prefill_attn_fp8_paged`），直接在 FP8 Tensor Core 上计算，无需将 KV gather/反量化为 BF16；同时在不支持 cuBLASLt 行级 FP8 缩放的环境中自动走融合 `fp8_epilogue_scale`。
- **Hopper SM90**：使用 `ATTENTION_BACKEND=fa3`，需要单独安装 `flash_attn_3`。
- **免编译便携后端（`ATTENTION_BACKEND=portable`）**：未安装 `flash_attn` 时（包括原生 Windows）自动选择，使用 PyTorch Flash/cuDNN SDPA + 调优 Triton FA2 + 支持 CUDA 图的 split-K `flash_attn_with_kvcache`（`sash/kernels/attention_portable.py`）与融合 Triton `causal_conv1d`（`sash/kernels/causal_conv1d_triton.py`）。
- **显存明细**：完整 128K 上下文下，稳态峰值显存约为 **13.1–13.6 GB**，包含 FP8 权重、分页 FP8 KV 缓存和 CUDA 图。延迟加载 safetensors 避免一次性在内存驻留全部 BF16 权重，但启动量化阶段仍需一定显存余量，因此建议至少 16 GB（16 GB 显卡与游戏同跑建议设置 `MAX_LEN=32768`）、优先 24 GB 显存。
- **BF16 KV 缓存**：设置 `KV_CACHE_DTYPE=bf16` 会使 KV 缓存占用加倍；128K 上下文下总峰值显存约为 **16.1 GB**。

对应参数见[配置附录 G：KV 缓存与计算后端](CONFIGURATION.zh-CN.md#hardware)。

</details>

<a id="data-drive"></a>
<a id="storage"></a>

<details>
<summary>备注：项目目录、缓存与 WSL 存储位置</summary>

**项目与模型路径**

源码、模型和 WSL 发行版可以存放在你选择的位置。Windows 和 WSL 中的路径写法不同，可在 Ubuntu 中运行 `wslpath 'Windows 绝对路径'` 获取对应的 Linux 路径。将安装和启动命令中的示例路径替换为实际路径。

**环境与缓存**

两端安装脚本将下载的 Python、uv / pip 缓存和安装临时文件保存在各自 `.install-cache/`，虚拟环境保存在各自 `.venv/`。服务启动脚本默认也将 Hugging Face、Triton、CUDA 和 PyTorch 扩展缓存放在 `server/.install-cache/`，可通过对应环境变量覆盖。CUDA Toolkit 和 apt 系统包仍安装到 Linux 标准目录，实际存储在 WSL 发行版的虚拟磁盘中。

已有 Python 环境会复用，不会自动搬迁；移动项目后建议重新运行安装脚本创建环境，不要直接搬运虚拟环境。

**自定义 WSL 存储位置（可选）**

新安装时，可在 `wsl --install -d Ubuntu-24.04` 后添加 `--location "<目标目录>"`，将占位符替换为自己的 Windows 目录；见 [WSL 官方命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands#install)。若参数不可用，先运行 `wsl --update` 并查看 `wsl --help`。

迁移已有发行版前，先保存工作并退出 WSL 程序，再在 Windows PowerShell 中执行，将目标路径替换为尚未占用的目录：

```powershell
wsl --update
wsl --shutdown
wsl --manage Ubuntu-24.04 --move "<目标目录>"
```

发行版名称按实际情况替换。`--manage --move` 说明见 [WSL 官方命令帮助](https://github.com/microsoft/WSL/blob/master/localization/strings/en-US/Resources.resw)；不要用注销发行版代替迁移。

**WSL 交换文件（可选）**

交换文件的位置需单独设置，`--location` 和发行版迁移不会自动修改它。在 Windows PowerShell 中运行 `notepad "$env:USERPROFILE\.wslconfig"`，保留已有设置，在 `[wsl2]` 小节中设置 `swapFile` 为目标文件的 Windows 绝对路径；路径中的反斜杠应写成双反斜杠，并先创建父目录。

保存工作并退出 WSL 程序后，执行 `wsl --shutdown`；下次启动时生效。该配置影响所有 WSL2 发行版，完整格式见 [Microsoft 文档](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)。Windows 组件、驱动和这份配置文件仍使用系统规定的位置。

</details>

<a id="step-2"></a>

## 2. 安装依赖

先创建 Python 环境，再安装 PyTorch 和项目依赖。Hopper 用户还需完成下方的 FA3 安装。

**创建环境**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
```

**安装 PyTorch 与项目依赖**

使用 CUDA 13.0 的 PyTorch 包，版本与 [pyproject.toml](../pyproject.toml) 一致（[官方安装说明](https://pytorch.org/get-started/previous-versions/#v2120)）。

```bash
python -m pip install torch==2.12.0 torchvision==0.27.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install --no-build-isolation -e .
```

`--no-build-isolation` 让 CUDA 扩展使用刚安装的 PyTorch 编译。后续步骤继续使用当前环境。

**Hopper SM90：安装 FlashAttention-3**

Blackwell 用户可直接进行下方的安装检查。

从 [FlashAttention v2.8.3 的 Hopper 实现](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3#flashattention-3-beta-release)安装 FA3，该版本提供本项目使用的 `flash_attn_interface` 接口。需要 Git，编译可能耗时较长。

```bash
python -m pip install --no-build-isolation \
  "git+https://github.com/Dao-AILab/flash-attention.git@v2.8.3#subdirectory=hopper"
```

**检查安装**

检查依赖和 GPU 内核，此时不需要模型权重：

```bash
python -m sash.check_install --smoke
```

> **完成标志**
>
> 命令正常退出，输出包含 `"gpu_smoke": "passed"`。

<a id="native-windows"></a>

### 原生 Windows 安装与测试（`win_amd64`，RTX 40 系 SM89 / RTX 50 系 SM120）

在 Windows 10/11（`x64`）上，可以直接在 **PowerShell** 中安装并运行 Server——**无需 WSL2、无需 Visual Studio / MSVC、无需安装系统级 CUDA Toolkit**，只需较新的 NVIDIA 显卡驱动与 Python 3.13（或 `uv`）。

`pyproject.toml` 在 Windows 上会自动安装官方 `win_amd64` wheel（`triton-windows`、`nvidia-cutlass-dsl[cu13]`、`apache-tvm-ffi`、`cuda-bindings`）并跳过 `flash-attn` / `causal-conv1d`，运行时自动选择 `ATTENTION_BACKEND=portable` + `causal_conv1d_triton`：
- **RTX 50 系（SM120）**：使用 `sm120_fmha` FP8 TMA 预填充 + `portable` ViT/MTP/conv1d。
- **RTX 40 系（SM89，如 RTX 4090 / 4080）**：自动使用 `fused_prefill_attn_fp8_paged`（SM89 原生 FP8 Tensor Core 分页预填充）+ `portable` ViT/MTP/conv1d。

已安装 `uv` 时，在 `server/` 目录下打开 PowerShell，运行以下命令，将 `<path-to-model>` 替换为模型权重目录。

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelPath "<path-to-model>"
powershell -ExecutionPolicy Bypass -File .\start.ps1 -ServerHost 127.0.0.1 --idle-reset-secs 3600
```

安装脚本创建 `.venv-windows`，并在 GPU 自检成功后保存模型路径。启动时可用 `-ModelPath` 或 `MODEL_PATH` 覆盖。示例只监听本机。在可信局域网中，省略 `-ServerHost` 即可使用默认的 `0.0.0.0:8000`。如需手动安装，请按以下步骤操作。

**1. 创建 Python 3.13 环境并安装依赖**（在 `server/` 目录的 PowerShell 中执行）：

```powershell
# 使用 pip（需已安装 Windows 版 Python 3.13）
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e .
```

或使用 [`uv`](https://docs.astral.sh/uv/getting-started/installation/)（缺少 Python 3.13 时会自动下载）：

```powershell
uv venv --python 3.13 .venv
uv pip install --python .\.venv\Scripts\python.exe -e . `
  --extra-index-url https://download.pytorch.org/whl/cu130 `
  --index-strategy unsafe-best-match
.\.venv\Scripts\Activate.ps1
```

> **提示（如果 C 盘剩余空间紧张）：** 安装和启动前可将临时文件与内核/模型缓存重定向到其他盘（如 `E:`）：
> ```powershell
> $env:TEMP="E:\lumine2-cache\tmp"; $env:TMP="E:\lumine2-cache\tmp"
> $env:TRITON_CACHE_DIR="E:\lumine2-cache\triton"
> $env:XDG_CACHE_HOME="E:\lumine2-cache\xdg"
> $env:HF_HOME="E:\lumine2-cache\hf"
> ```

**2. 检查 GPU 内核（无需模型权重）：**

```powershell
python -m sash.check_install --smoke
```

正常输出包含 `"attention_backend": "portable"`、`"gpu_smoke": "passed"`，以及 `"sm120_fmha_smoke": "passed"`（RTX 50 系）或 `"paged_fp8_triton_prefill_smoke": "passed"`（RTX 40 系 SM89）。

在原生 Windows 上运行内核与配置单元测试：

```powershell
python -m unittest tests.test_portable_kernels tests.test_paged_kv tests.test_config tests.test_kv_backend_bf16 tests.test_triton_jit_guard -v
```

**3. 在 Windows 上直接启动服务：**

```powershell
$env:MODEL_PATH = "<path-to-model>"
# 16 GB 显卡与游戏同跑时，建议同时设置：$env:MAX_LEN = "32768"
python -m sash.server --port 8000 --idle-reset-secs 3600
```

首次启动会编译并缓存 Triton（以及 SM120 上的 CuTeDSL）内核到磁盘（约 45–65 秒），后续启动从磁盘缓存加载仅需约 12–15 秒。另开 PowerShell 执行 `curl.exe --fail http://127.0.0.1:8000/health` 验证，随后按常规启动 Client 即可。

如需验证完整模型在预热后的零 Triton JIT 行为：

```powershell
$env:MODEL_PATH = "<path-to-model>"
$env:STRICT_NO_POST_WARMUP_JIT = "1"
python -m sash.check_install --verify-warmup
```

#### 在多 GPU Windows 主机上选择推理显卡

如果一张显卡运行游戏，另一张显卡负责单卡推理，请在运行 Server 的 PowerShell 中通过 UUID 选择推理显卡。安装阶段需要运行 GPU 冒烟测试时，使用相同的选择。

```powershell
nvidia-smi --query-gpu=index,name,uuid --format=csv
$env:CUDA_VISIBLE_DEVICES = Read-Host 'Inference GPU UUID (GPU-...)'
$env:TP_SIZE = '1'
python -m sash.server --host 127.0.0.1 --port 8000 --idle-reset-secs 3600
```

使用已安装的 Server 环境，并按上文设置 `MODEL_PATH`。指定显卡在 Server 进程内映射为 CUDA 设备 0。通过 `/health` 的 `gpu` 和 `gpu_uuid` 确认推理设备。

Windows Client 负责采集游戏画面和发送键鼠输入。可在 **设置 → 系统 → 屏幕 → 显卡** 中为游戏可执行文件选择渲染显卡。游戏提供独立显卡设置或启动参数时，按需使用，并通过游戏的渲染日志或任务管理器的 **GPU 引擎** 列确认实际设备。

<a id="installer-notes"></a>

<details>
<summary>备注：脚本安装的选项与行为</summary>

脚本检查 NVIDIA GPU，在 Ubuntu 22.04 / 24.04 `x86_64` 上自动安装编译工具和缺失的 CUDA Toolkit 13.0，再创建 Python 3.13 环境、安装固定版本依赖并检查 GPU 内核。Hopper 会额外安装 FA3。其他 Linux 发行版需预先准备 C++ 编译器、Git、curl 和 CUDA Toolkit 13.0 / 13.3。显卡驱动需提前安装；WSL2 使用 Windows 驱动。系统依赖安装需要 `sudo` 权限。

模型必须已下载完整；省略 `--model-path` 时优先使用已保存路径，否则交互询问。路径与 CUDA 位置保存在本机 `.install-cache/launch.env`，不进入版本控制。安装脚本完成后退出，之后使用 `bash start.sh --idle-reset-secs 3600` 启动服务。

若已有 CUDA Toolkit，可用 `CUDA_HOME=/usr/local/cuda-13.3 bash install.sh` 选择它。环境不符或依赖失败时脚本立即停止；修复后可以重新执行，不会删除已有环境。

主机上有多张 NVIDIA 显卡时，请在运行安装脚本和每次启动前通过 UUID 选择推理显卡，使内核检查和 Server 使用同一张卡：

```bash
nvidia-smi --query-gpu=index,name,uuid,compute_cap,memory.total --format=csv
export CUDA_VISIBLE_DEVICES=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx   # 推理显卡的 UUID
bash install.sh --model-path /path/to/model
bash start.sh --idle-reset-secs 3600
```

请使用 UUID 而不是编号：`nvidia-smi` 按 PCI 总线顺序列出显卡，而 CUDA 默认把最快的显卡排在最前，同一张卡因此可能有两个不同的编号。指定显卡在 Server 进程内映射为 CUDA 设备 0；启动日志以及 `/health` 的 `gpu` 和 `gpu_uuid` 字段会给出实际使用的显卡。未指定时，安装脚本和 Server 使用 CUDA 设备 0。

引导工具参考 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)与 [NVIDIA CUDA 安装说明](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)。

</details>

<details>
<summary>备注：依赖、后端与检查范围</summary>

**依赖组成**

`flash-attn` 和 `causal-conv1d` 需要通过 `--no-build-isolation` 使用已安装的 PyTorch 编译。固定版本的依赖还包括 `flash-linear-attention`、`triton`，以及 SM120 的 CuTeDSL 组件：`nvidia-cutlass-dsl`、`apache-tvm-ffi`、`cuda-bindings`。

**后端选择**

`sash/config.py` 在 Hopper SM90 上默认选择 `ATTENTION_BACKEND=fa3`，已安装 `flash_attn` 时在其他 GPU 上选择 `ATTENTION_BACKEND=fa2`，未安装 `flash_attn` 时（如原生 Windows）自动选择 `ATTENTION_BACKEND=portable`。`sash/kernels/attention_backend.py` 不会在显式指定的后端不可用时静默切换；Hopper 的 `flash_attn_3` 需按上面的命令单独安装。

后端与内核开关见[配置附录 G](CONFIGURATION.zh-CN.md#hardware)。

**GPU 检查**

`--smoke` 需要 GPU，但不加载模型权重。在已安装 CuTeDSL 的 SM120 上，会测试 `sash/kernels/sm120_fmha.py` 中的 `sm120_fmha_fp8_paged_prefill`，以及 `paged_kv.merge_split_kv` 和 `paged_kv.fused_decode_attn_fp8_paged`；在 SM89（RTX 40 系）或未安装 CuTeDSL 时，会测试 `paged_kv.fused_prefill_attn_fp8_paged`（Triton 分页 FP8 预填充）与 `paged_kv.fused_decode_attn_fp8_paged`。

**仅检查导入**

构建环境没有 GPU 时，可先使用 `--imports-only` 检查依赖导入；此检查不代替 GPU 冒烟测试。显式指定已安装的后端（`fa2`、`fa3` 或 `portable`）：

```bash
ATTENTION_BACKEND=portable python -m sash.check_install --imports-only
```

</details>

<a id="step-3"></a>

## 3. 准备模型

**模型下载：** 从 Hugging Face 下载 [Lumine2](https://huggingface.co/LumineResearch/Lumine2) 或 [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN)，两者使用同一套服务端，如何选择见 [README](../../README.zh-CN.md#prepare) 中的模型说明。例如：

```bash
hf download LumineResearch/Lumine2 --local-dir ~/models/Lumine2
```

将路径替换为本地模型检查点目录。目录应包含 `config.json`、safetensors 权重及分词器/处理器文件。

```bash
export MODEL_PATH=/path/to/local/model
ls "$MODEL_PATH/config.json"
```

> **完成标志**
>
> 显示 `config.json` 的路径，且模型文件已完整下载。需要自动下载时，使用本步骤备注中的替代方式。

<details>
<summary>备注：模型下载、提示词与草稿词表</summary>

**自动下载模型**

完成第 2 步后，可由 `start.sh` 从 Hugging Face 下载检查点并启动服务，替代第 3、4 步。将 `owner/repo` 替换为可访问的模型仓库：

```bash
env -u MODEL_PATH MODEL_REPO=owner/repo bash start.sh --port 8000
```

按需设置 `MODEL_REVISION`（版本）和 `MODEL_CHECKPOINT`（仓库内的检查点子目录）。等待下载、加载和预热完成，出现第 4 步所述的监听提示后继续第 5 步。

**系统提示词**

客户端需要自行发送系统提示词；`sash/assets/default_prompt.txt` 是模型训练时使用的提示词模板。使用方式见 [API 请求示例](API.zh-CN.md#using-the-server)。

**草稿词表**

默认使用 `sash/assets/draft_vocab.json`。可通过 `DRAFT_VOCAB` 指定其他词表，或设置 `DRAFT_VOCAB=0` 使用完整词表。

模型路径与容量见[附录 A](CONFIGURATION.zh-CN.md#model)，草稿词表见[附录 D](CONFIGURATION.zh-CN.md#mtp)。

**其他配置**

完整的运行时环境变量、默认值和用途见[配置附录](CONFIGURATION.zh-CN.md)。

</details>

<a id="step-4"></a>

## 4. 启动服务

在同一终端运行，首次启动先使用默认配置：

```bash
bash start.sh --port 8000
```

启动会检查依赖、加载模型并预热；看到 `Model ready.` 后仍需等待预热完成。

> **完成标志**
>
> 出现 `Uvicorn running on ...:8000` 的监听提示。保持这个终端运行。

<a id="launch-notes"></a>

<details>
<summary>备注：再次启动、换模型、显存不足与日志</summary>

以后只需在本目录执行 `bash start.sh --idle-reset-secs 3600`。更新模型路径后需停止已有服务再启动。可重新运行安装脚本保存新路径，或通过 `MODEL_PATH=/new/path bash start.sh` 临时覆盖；显式 `MODEL_REPO` 仍可用于下载其他检查点。

同机游戏与模型共享显存；如果启动时显存不足，可尝试 `MAX_LEN=32768 bash start.sh --idle-reset-secs 3600`，然后在 Windows 中用 Python 启动客户端连接此服务。服务输出显示在当前终端；从 `client/` 启动时，客户端日志保存在 `client/execution_data/`。

</details>

<details>
<summary>备注：运行模式与双卡启动</summary>

**Python 解释器**

`start.sh` 优先使用 `.venv/bin/python`，不存在时使用 `python3`。可通过 `VENV_DIR=/path/to/venv` 指定其他环境，或通过 `PYTHON_BIN=/path/to/python` 直接指定解释器；`PYTHON_BIN` 优先级更高。

**默认参数**

上下文容量为 `131072` 个 token，使用 `T=4` 的多 token 预测（MTP），默认启用 `--reasoning`。

| 参数 | 默认值 |
|---|---|
| `--reasoning-history-rounds` | `15` |
| `--action-window-frames` | `120` |
| `--force-thinking-steps` | `120` |

**推理模式**

每次产生新的思考，都会清空动作帧，并将本轮思考合并到推理前缀中。默认参数使动作窗口呈锯齿式增长和重置；设置 `--force-thinking-steps -1` 可禁用强制思考，让动作帧在超出窗口时滑动淘汰。显式指定默认参数的启动方式为：

```bash
MODEL_PATH=/path/to/local/model bash start.sh \
  --reasoning-history-rounds 15 \
  --action-window-frames 120 \
  --force-thinking-steps 120
```

**仅动作模式**

`--no-reasoning` 关闭思考，只生成动作，并通过滑动窗口保留最近 135 帧：

```bash
MODEL_PATH=/path/to/local/model bash start.sh \
  --no-reasoning --action-window-frames 135
```

**直接启动**

已完成依赖检查并准备好本地模型时，也可以直接运行服务模块：

```bash
MODEL_PATH=/path/to/local/model python -m sash.server --port 8000
```

**双卡启动**

两张通过 NVLink 互联的 Hopper GPU 可设置 `TP_SIZE=2` 启用张量并行；在 SXM5 NVSwitch 环境中，还需设置 `TP2_ALLOW_ANY_PAIR=1`：

```bash
CUDA_VISIBLE_DEVICES=0,1 TP_SIZE=2 MODEL_PATH=/path/to/local/model \
  python -m sash.server --port 8000
```

按需查阅配置附录中的[上下文与思考历史](CONFIGURATION.zh-CN.md#context)、[采样](CONFIGURATION.zh-CN.md#sampling)、[双卡张量并行](CONFIGURATION.zh-CN.md#parallel)和[命令行参数](CONFIGURATION.zh-CN.md#command-line)。

</details>

<a id="step-5"></a>

## 5. 检查服务

在**同一台机器上新开一个终端**，运行：

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

> **完成标志**
>
> 返回 JSON，包含 `"status": "ok"` 和 `"engine": "sash"`。

安装完成。接下来可以按 [API 请求示例](API.zh-CN.md#using-the-server)发送第一条请求，或查看[配置附录](CONFIGURATION.zh-CN.md)。

<details>
<summary>备注：深度验证与开发测试</summary>

以下为可选的深度验证。先停止服务，再在第 2 步的 Python 环境中运行需要的检查。依赖导入和 GPU 冒烟测试的范围见第 2 步备注。

诊断开关及含义见[配置附录 I：诊断与审计](CONFIGURATION.zh-CN.md#diagnostics)。

**预热后的零 JIT 检查**

需要 GPU 和模型权重。`--verify-warmup` 加载模型并运行预热，检查预热后是否不再触发新的 Triton 编译：

```bash
MODEL_PATH=/path/to/local/model STRICT_NO_POST_WARMUP_JIT=1 \
  python -m sash.check_install --verify-warmup
```

**单元测试**

不需要模型权重。请取消设置 `MODEL_PATH`，否则测试发现流程还会为 `tests/test_server.py` 加载模型：

```bash
env -u MODEL_PATH python -m unittest discover -s tests -v
```

测试涵盖配置、特殊 token、动作语法及校验、推理历史与缓存状态管理，以及通过 CPU 模拟实现测试的 HTTP 接口和解码重试；存在相应 GPU 时，还会运行 Triton 内核测试。

**Triton 内核自测与完整模型的服务逻辑冒烟测试**

需要 GPU，并设置 `MODEL_PATH`：

```bash
MODEL_PATH=/path/to/local/model python -m unittest tests.test_kernels -v
MODEL_PATH=/path/to/local/model MAX_LEN=131072 \
  python tests/test_server.py
```

</details>

## 遇到问题时

| 步骤 | 问题 | 建议处理 |
|:---:|---|---|
| [02](#step-2) | 找不到 `nvcc` 或编译失败 | Linux/WSL2 下确认已安装 CUDA Toolkit、`nvcc`、C++ 编译器和 Python 头文件；原生 Windows 请按[免编译 Windows 路径](#native-windows)执行 `pip install -e .`（不要加 `--no-build-isolation`） |
| [02](#step-2) | 找不到 `flash_attn_interface` | Hopper 需完成上面的 FA3 安装，并使用同一个 Python 环境 |
| [02](#step-2) | 没有可见的 CUDA GPU | 检查 `nvidia-smi`、CUDA 版 PyTorch（`+cu130`），以及 `CUDA_VISIBLE_DEVICES` 是否屏蔽了 GPU |
| [04](#step-4) | 显存不足 | 先释放 GPU 显存；可尝试 `MAX_LEN=32768 bash start.sh --port 8000`（Windows 下 `$env:MAX_LEN="32768"`）缩小上下文容量 |
| [05](#step-5) | 连接失败 | 确认第 4 步已出现监听提示、服务仍在运行，且端口一致 |
