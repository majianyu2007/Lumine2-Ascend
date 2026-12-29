<h1 align="center">Lumine2-Ascend：Lumine 2 华为昇腾 910 NPU 原生移植版</h1>

<p align="center">
  <a href="https://www.lumine2-ai.org/"><img src="https://img.shields.io/badge/Upstream_Project-0077ff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="上游项目主页"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Model-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="模型权重"></a>
  <a href="server/docs/ASCEND910.zh-CN.md"><img src="https://img.shields.io/badge/昇腾910部署指南-e60012?style=for-the-badge" alt="昇腾 910 部署指南"></a>
  <a href="https://arxiv.org/abs/2612.02332"><img src="https://img.shields.io/badge/Technical_Report-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="技术报告"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong> · <a href="server/docs/ASCEND910.zh-CN.md">昇腾 910 详细技术文档</a></p>

> **华为昇腾 910（第一代 `d801` / `dav-c100`，32 GB HBM/卡）多卡原生 NPU 移植（`TP=1 / 2 / 4`）**
>
> **Lumine2-Ascend** 将 [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) 实时游戏智能体推理服务端（SASH 引擎 + Qwen3.5-9B）原生移植到 **1 / 2 / 4 卡第一代昇腾 910**（CANN 8.0.0 + Python 3.10 + `torch==2.4.0` + `torch-npu==2.4.0.post2`，零 CUDA / Triton / `transformers 5.x` 依赖），已同步最新上游 `vision_preprocess.py`、`sash.bench` 与 Windows `client/`，直接加载官方 `LumineResearch/Lumine2` 权重。
>
> - **Tier 6 全栈昇腾优化（22 个手写 Ascend C `dav-c100` 融合核 + C++ 多线程直连 PCIe P2P 引擎）**：统一编译为 `_lumine_ascendc*.so`，0 字节 HBM 滞留泄漏并按 `rtGetAiCoreCount()` 动态适配 30 AI Cores：
>   - **原生 FP16 Cube GEMM 与 W8A8 Cube（`fp16_gemm_kernels.cpp`、`w8a8_kernels.cpp`）**：手写硬件 `Mmad<float, half, half>` 原生 FP16 Cube GEMM（Decode **1,078–1,430 GB/s**，Prefill 较 `torch_npu` FRACTAL_NZ 快 **1.35×–2.0×**，**`max_diff=0.000000`**），以及 W8A8 INT8×INT8 Cube GEMM（Decode 最高 **1,020 GB/s**、Prefill **285 TOPS**）。
>   - **C++ 直连 PCIe P2P 张量并行（`tp_engine.cpp`）**：单进程多线程 **`TpEngine`（LLM `TP=1/2/4`）** 与 **`VitTpEngine`（ViT `TP=1/2`）** 全程跑在纯 ACL Stream 上，内置融合通信算子（`AllReduce+Residual+RMSNorm` / `AllReduce+Residual+Bias+FP32 LayerNorm`）与纯 ACL KV 自旋淘汰（`k_cache_spinback_kernel`）。
>   - **视觉、注意力与 GDN 融合核**：手写 **ViT FlashAttention-2 + 2D RoPE**（`ViT TP=2` 整网仅 **`82.5–86.5 ms`**）、融合 FP32 `* sigmoid(gate)` 的 **GQA Prefill FA2**、参数化 **GQA Split-KV FlashDecoding**（`kv_h=4/2/1`）、支持 `TP=4 HV=8` 的 **GDN Prefill 3 阶段分块 WY**、**GDN T=4 UB 常驻 Decode**、单遍 **Causal Conv1d Prefill + SiLU**（`max_diff=0.000000`）及 **QK-Norm + M-RoPE + 直写 BNSD KV**。
> - **4 卡昇腾 910（`TP=4` 全精度 FP16，零量化损 `cos=0.999991`，720p《原神》中文）实测**：
>   - **64K 端到端（`test_npu_e2e.py`）**：Warm Prefill **`213.6–218.9 ms`**、3 步 MTP 动作解码 **`60.5–62.7 ms`（`20.6 ms/步`）**、纯 NPU 耗时 **`275.1–281.3 ms`（3.6 Hz）**、Server `total_ms` **`337.3–349.9 ms`**、端到端 HTTP 均耗 **`359.9 ms`（~2.8 Hz，较初版基线提速 `2.72×`）**；思考单步 **`36.8 ms/步`**（`1.47 s`）、SASH 压缩 **`167.6 ms`**、64K 峰值显存仅 **`9.32 GiB`**（`9.16 / 4.26 / 3.81 / 3.81 GiB`），0 语法重试。
>   - **128K 标准基准（`sash.bench --smoke`，`MAX_LEN=131072`）**：峰值显存仅 **`10.06 / 32.00 GiB`**，`Golden First-Token = PASS`（`cos=0.999052, top1=True, top5=1.00`）、`Zero-JIT = PASS`；动作引擎 E2E p50 **`372.0 ms`（1K）/ `361.6 ms`（32K）/ `438.7 ms`（120K）**；思考速率 **`10.68–13.07 ms/tok`（76–94 tok/s）**。
>   - **《原神》实机联调验证（347 步连续自主探索，KV `3.2K→56.6K`，0 报错 / 0 语法重试）**：暖态动作纯 NPU **`269.8 ms` 最低 / `350.7 ms` 中位**、服务端 **`411.2 ms` 中位**（含 ~53 ms CPU 解图）；13 次实机动态思考服务端均值仅 **`858.1 ms`（<1 秒）**，全程自主完成开地图传送雪山锚点、探索营地与避战导航。
> - **昇腾 910 快速启动**：`cd server && bash install_npu.sh && MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ./start_npu.sh`（支持 `TP_SIZE=1 / 2 / 4`）。完整 6 配置对比与 Windows《原神》联调见 **[server/docs/ASCEND910.zh-CN.md](server/docs/ASCEND910.zh-CN.md)**。

---

<p align="center">
  <a href="docs/teaser.jpg"><img src="docs/teaser.jpg" width="100%" alt="Lumine 2：完整通关现代 3A 游戏的实时开放通用智能体"></a>
</p>

**Lumine 2** 是一个开源的通用游戏智能体，像人一样直接看屏幕画面、用键盘鼠标操作，并在需要时动态思考规划，能实时打通整部现代 3A 游戏，也能直接上手训练中从未见过的新游戏。它基于 **Qwen3.5-9B**，以 5 Hz 读取 720p 游戏画面、以 30 Hz 输出键鼠操作，借助 **SASH** 双层记忆机制同时记住最近 24 秒的画面与几分钟前的思考。配合自研实时推理引擎，在**单张 RTX 5090 D v2 显卡**上就能边跑游戏边实时游玩。

<a id="overview"></a>
<a id="highlights"></a>

## 总览

- **首个完整通关现代 3A 游戏主线的智能体：** 全程自主通关《赛博朋克 2077》完整主线（**23.7 小时**，快于人类玩家平均通关时长）及《漫威蜘蛛侠 2》完整主线（**约 23 小时**）。《原神》从零号新档出发 **14.3 小时**完成蒙德完整主线（冒险等阶 19）；《魔兽世界》新号 **21 小时**练至 31 级。
- **强零样本跨游戏泛化：** 在从未见过训练数据的情况下，零样本完整通关《赛博朋克 2077：往日之影》资料片主线。在覆盖多品类的 **35 款评测游戏**（含 **14 款训练外游戏**，如《崩坏：星穹铁道》《影之刃零》）中均能持续推进数小时剧情。
- **消费级显卡就能跑：** 可在**单张 RTX 5090 D v2（24 GB）**上与游戏同卡实时共跑（5 Hz 视觉观测、30 Hz 键鼠输出，200 ms 实时预算），满上下文峰值显存仅 **14.1 GB**，同卡共跑《原神》平均单步仅 **136 ms**。
- **双时间尺度记忆与双模式运行：** [SASH](server/docs/ARCHITECTURE.zh-CN.md) 在 128K 上下文内同时保留 **24 秒近期画面** 与 **15 轮跨分钟推理情节**；支持 **Adaptive Thinking（动态思考）** 与 **Instant（低延迟纯动作）** 两种模式。
- **全栈开放生态：** 开源实时推理引擎（`server/`）、支持 Windows 并实验性支持 Linux 的实时评测客户端（`client/`）、覆盖 **134 款游戏共 8,788 小时**的 [1080p@60Hz 游戏数据集](https://huggingface.co/datasets/LumineResearch/Lumine2-data) 以及 [Lumine2](https://huggingface.co/LumineResearch/Lumine2) 与 [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) 两个模型权重。

## 组件与系统要求

<table align="center" width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <h3 align="center">Lumine 2 Server</h3>
      <p align="center">实时 FP8 推理引擎<br>SASH 上下文管理 · OpenAI 兼容接口<br><sub>Linux / WSL2 / 原生 Windows · Python 3.13</sub></p>
      <p align="center"><a href="server/README.zh-CN.md">了解组件</a> · <a href="server/docs/INSTALL.zh-CN.md">安装指南</a> · <a href="server/docs/API.zh-CN.md">API 接口</a></p>
    </td>
    <td width="50%" align="center" valign="top">
      <h3 align="center">Lumine 2 Client</h3>
      <p align="center">画面捕获与系统级键鼠执行<br>可编辑游戏提示词<br><sub>Windows · Linux（实验性） · Python 3.10+</sub></p>
      <p align="center"><a href="client/README.zh-CN.md">了解组件</a> · <a href="client/docs/INSTALL.zh-CN.md">安装指南</a> · <a href="client/docs/CONFIGURATION.zh-CN.md">配置附录</a></p>
    </td>
  </tr>
</table>

| 组件 | 操作系统 | Python | 硬件与运行环境 |
|---|---|---|---|
| **服务端**（`server/`） | Linux `x86_64`（Ubuntu 22.04/24.04 或 WSL2），或[原生 Windows `x64`](server/docs/INSTALL.zh-CN.md#native-windows)（免编译） | 3.13 | NVIDIA **RTX 50 系（SM120）**、**H100（SM90）**或 **RTX 40 系（SM89）**；Linux/WSL2 需 CUDA **13.0 / 13.3**（原生 Windows 无需安装）；建议显存 ≥ 16 GB（推荐 24 GB 及以上）。 |
| **客户端**（`client/`） | Windows 10 / 11；Linux 桌面（[实验性](client/docs/INSTALL.zh-CN.md#linux)） | 3.10+ | 已运行的 PC 游戏 + 可访问的推理服务（本机原生 Windows、WSL2 或 Linux，或远端 Linux 服务器）。 |

**实时推理速度与显存占用**（每 200 ms 输入一帧新画面，常规动作需在 **200 ms** 内返回）：

| 部署方式 | 满上下文单步耗时 | 相对基线提速 | 峰值显存 | 实机运行表现 |
|---|---:|---:|---:|---|
| **本地单卡 RTX 5090 D v2 (24 GB)** | 156 ms | 4.79× | 14.1 GB | 单卡同时部署游戏和模型，一边玩一边推理：平均 **136 ms**/步，**99.6%** 的操作在 200 ms 内响应 |
| **远端单卡 H100 (TP=1)** | 100 ms | 5.55× | 14.2 GB | 本地玩游戏、远端部署模型推理：单步 **77–100 ms**（另加约 7 ms 网络延迟），全程流畅实时 |
| **远端双卡 H100 (TP=2)** | 73 ms | 7.59× | 9.0 GB / 卡 | 本地玩游戏、远端双卡并行推理：单步 **69–73 ms**，**100%** 的操作在 200 ms 内响应 |
| **远端四卡昇腾 910 `d801` (TP=4, 全精度 FP16)** | 275 ms NPU / 360 ms E2E | **2.72×** *(较初版 NPU)* | 9.3 GiB *(64K)* / 10.1 GiB *(128K)* | 第一代 2019 昇腾（C++ `TpEngine` PCIe P2P，零量化损 `cos=0.999991`）：纯 NPU **275 ms (3.6 Hz)** / HTTP **360 ms (~2.8 Hz)**，轻松跑满 **128K** 上下文 |
| **远端双卡昇腾 910 `d801` (TP=2, 全精度 FP16)** | 300 ms NPU / 385 ms E2E | **2.55×** *(较初版 NPU)* | 13.2 GiB *(64K)* | 双卡直连 PCIe P2P + ViT TP=2：纯 NPU **300 ms** / HTTP **384.5 ms (~2.6 Hz)**，思考 **1.39 s** |
| **远端单卡昇腾 910 `d801` (TP=1, W8A8 / FP16)** | 354–449 ms / 403–489 ms | **2.18× / 2.00×** *(较初版 NPU)* | 15.9 / 21.0 GiB *(64K)* | 单卡 C++ `TpEngine` + 22 核 Ascend C（约 2.0–2.5 Hz） |

<a id="quick-start"></a>

## 快速开始

<a id="native-windows-server"></a>
<a id="remote-server"></a>

**选择部署方式。** 下文步骤对应默认方案：单台 Windows 电脑，Server 运行在 WSL2 中。其他方案请按对应行操作。

| 部署方式 | Server | Client | 状态 | 步骤 |
|---|---|---|---|---|
| 单台 Windows 电脑（默认） | WSL2 | Windows | 支持 | 下文第 1–3 步 |
| 单台 Windows 电脑，不装 WSL2 | 原生 Windows | Windows | 尚未在各型号机器上经过充分测试；如遇问题，建议改用默认方案 | 用[原生 Windows 安装](server/docs/INSTALL.zh-CN.md#native-windows)代替第 2 步 |
| Windows 电脑 + 独立 Linux GPU 服务器（局域网或远程） | Linux，无需 WSL2 | Windows | 支持 | 在 Linux 服务器上执行第 2 步，在 Windows 上执行第 3 步，并将 `MODEL_API_URL` 指向服务器地址；详见[部署方式说明](server/README.zh-CN.md#deployment)与[连接配置](client/docs/CONFIGURATION.zh-CN.md#connection) |
| Linux 桌面 | Linux，本机或远程 | Linux（Wayland / X11） | 实验性 | 用 [Linux 指南](client/docs/INSTALL.zh-CN.md#linux)代替第 3 步。若连接远程服务器，请将 `MODEL_API_URL` 中的 `127.0.0.1` 替换为服务器的 IP 地址或主机名。 |

以单台 **RTX 5090 D v2 Windows 电脑**为例：游戏和 Client 在 Windows 原生运行，Server 通过 WSL2 使用 Linux 推理依赖。**首次安装一次，以后只需启动服务再用 Python 运行客户端。**

<a id="prepare"></a>

### 1. 获取源码并准备环境

在已安装 Git 的 **Windows PowerShell** 中进入目标目录并克隆仓库：

```powershell
git clone https://github.com/LumineResearch/Lumine2.git
cd Lumine2
```

- **显卡驱动：** 安装支持 CUDA on WSL 的 [NVIDIA Windows 驱动](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)（**切勿**在 WSL2 内单独安装 Linux 显卡驱动）。同机部署时游戏与推理共享显存，容量说明见[环境与显存说明](server/docs/INSTALL.zh-CN.md#step-1)。
- **模型权重：** 从 Hugging Face 下载 [Lumine2](https://huggingface.co/LumineResearch/Lumine2) 或 [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN)，安装 Server 时填入模型所在目录。Lumine2 是技术报告中的模型，报告中的所有结果均来自它，即使游戏界面为英文通常也用中文思考；Lumine2-EN 训练配方和数据相同，但提高了英文数据比例，搭配英文 system prompt 和英文 HUD 时用英文思考，尚未像 Lumine2 那样经过全面评测，更推荐英语用户使用。两者共用同一套 Server 与 Client。例如使用 Hugging Face CLI（需先安装 `huggingface_hub`）：`hf download LumineResearch/Lumine2 --local-dir ~/models/Lumine2`。
- **WSL2（仅默认方案需要）：** 在**管理员权限的 Windows PowerShell** 中执行（已有 Ubuntu 24.04 / WSL2 可跳过）：

```powershell
wsl --install -d Ubuntu-24.04
```

按提示重启，打开 **Ubuntu 24.04** 完成用户名与密码初始化。如需自定义 WSL 存储位置或迁移，见[目录与存储说明](server/docs/INSTALL.zh-CN.md#storage)。

<a id="install"></a>
<a id="server-setup"></a>

### 2. 安装并启动 Server

在 **WSL2 的 Ubuntu 终端**进入项目的 `server/` 目录（独立 Linux GPU 服务器直接在其 `server/` 目录执行）：

```bash
# 首次安装环境（按提示输入本地模型目录的 Linux 路径）
bash install.sh

# 启动推理服务（默认 Adaptive Thinking 模式，监听 8000 端口）
bash start.sh --idle-reset-secs 3600
```

等待终端出现 **`Uvicorn running on ...:8000`** 后保持此终端运行。

如需复现技术报告中的完整表现，可在启动 Server 前设置以下环境变量；相比默认的 FP8 KV 缓存，BF16 KV 缓存可略微提升游戏表现，但会占用更多显存并增加推理耗时，通常需要在专业级显卡上使用：

```ini
KV_CACHE_DTYPE=bf16
```

例如：`KV_CACHE_DTYPE=bf16 bash start.sh --idle-reset-secs 3600`。

<details>
<summary>备注：启动参数、运行模式与速度调优</summary>

- **推荐模式：** `start.sh` 默认启用 **Adaptive Thinking 模式**（`--reasoning`，最多保留 15 轮情节记忆、120 帧近期画面、`--force-thinking-steps 120`），**推荐始终使用该默认配置**；`--no-reasoning`（Instant 纯动作模式，保留最新 135 帧）**仅用于测试**。
- **速度与能力权衡：** 如需进一步加快推理速度，可适当调小 `--force-thinking-steps` 或 `--action-window-frames` 以缩短上下文窗口，但这会影响模型的长程记忆与游戏能力。
- **端口与更多参数：** 如需修改端口，添加 `--port <端口>` 并同步更新客户端的 `MODEL_API_URL`。更多示例见[启动参数与示例](server/docs/CONFIGURATION.zh-CN.md#startup-examples)和[配置附录](server/docs/CONFIGURATION.zh-CN.md)。

</details>

<a id="play"></a>
<a id="client-setup"></a>

### 3. 安装 Client 并运行游戏测试

> **推荐游戏与 Windows 设置：**
> 为获得最优表现，请使用 **1080p（1920×1080）** 分辨率，将 Windows 显示缩放设为 **100%**，鼠标保持**默认指针灵敏度**并**关闭“提高指针精确度”**；游戏内界面与 HUD 语言建议设为**中文或英文**。

回到项目根目录的 **Windows PowerShell**，进入 `client/` 完成首次安装：

```powershell
cd client
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

看到 `Client installation complete` 后，按以下两步开始游玩：

1. **准备游戏的 system prompt：** [client/prompts/games/](client/prompts/games/) 已内置《原神》、《赛博朋克 2077》和《漫威蜘蛛侠 2》的中英文提示词；若要游玩其他游戏，请参考已有模板撰写对应的 `client/prompts/games/<game>_cn.txt`（或 `_en.txt`），说明按键与基本玩法（详见[新增游戏指南](client/docs/CONFIGURATION.zh-CN.md#prompts)）。推荐使 system prompt 的语言与游戏内使用的语言保持一致；使用英文 system prompt 和英文界面时，推荐搭配 Lumine2-EN。你也可以自由添加或修改 system prompt，例如补充游戏知识、机制说明或游玩策略，来引导模型行为并进一步提升其能力。
2. **打开游戏并启动 Client：** 手动打开游戏（这里以 **《赛博朋克 2077》** 为例）并进入可操作场景，确认第 2 步的 Server 仍在运行，再直接执行（无需激活虚拟环境）：

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_cn" `
  --instruction "推进游戏主线剧情" `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

在 5 秒倒计时内切回游戏窗口；运行过程中随时按 **Ctrl+F12**（全局热键）或在客户端终端按 **Ctrl+C** 即可立即停止。

<details>
<summary>备注：参数说明、内置提示词与运行日志</summary>

- **核心参数：** `--game` 选择 [client/prompts/games/](client/prompts/games/) 中的游戏 system prompt，`--instruction` 指定任务，`--process-name` 指定游戏可执行文件名用于自动聚焦窗口。`--start-delay` 默认 5 秒；`--max-steps 0` 表示持续运行直到手动停止（设为正整数可在固定步数后自动结束）。每次测试建议使用新的 `--execution-data-path`，同名文件会追加写入。
- **内置提示词：** [client/prompts/games/](client/prompts/games/) 内置了《原神》（`genshin_impact_cn` / `genshin_impact_en`）、《赛博朋克 2077》（`cyberpunk_2077_cn` / `cyberpunk_2077_en`）和《漫威蜘蛛侠 2》（`spider_man_2_cn` / `spider_man_2_en`）的中英文 system prompt（`--game` 需与去掉 `.txt` 后的文件名一致；省略 `--game` 可交互选择）。如需游玩其他游戏，可按[新增游戏指南](client/docs/CONFIGURATION.zh-CN.md#prompts)编写 `client/prompts/games/<游戏名>.txt`。
- **配置文件与模式自动适配：** 默认任务、进程名和交接释放按键可预先保存在 [client/config.json](client/config.json)（命令行参数优先）。客户端会自动匹配服务端的 Adaptive Thinking 或 Instant 模式。
- **停止与日志：** 停止 Client 后 Server 仍会保持就绪，方便直接开启下一次测试；需释放显存时在 Server 终端按 **Ctrl+C**。运行日志以 JSONL 格式保存在 `client/execution_data/`，完整记录每一步的输入画面、模型思考、键鼠动作及耗时信息，方便后续回看、分析与调试；但长时间运行会累积较大的日志文件，若不需要可直接删除。

</details>

<a id="output-format"></a>
<a id="action-space"></a>
<a id="special-token-与输出格式"></a>
<a id="动作空间与按键"></a>

## 输出格式与动作空间

模型每一步返回可选的思考内容和一个动作，动作覆盖接下来的 200 ms：鼠标的相对位移和滚轮量，之后是 6 个 33 ms 的按键切片，动作词表共 85 个键。Special token、两种输出格式和完整按键列表见 [API 使用指南](server/docs/API.zh-CN.md#output-format)。

<a id="documentation"></a>

## 文档导航

| 文档 | 内容 |
|---|---|
| [01 · 服务端安装](server/docs/INSTALL.zh-CN.md) | 环境准备、权重配置、显存说明、启动与检查 |
| [02 · 客户端安装](client/docs/INSTALL.zh-CN.md) | 连接服务、运行游戏、停止与查看日志 |
| [03 · 服务端配置](server/docs/CONFIGURATION.zh-CN.md) | 推理参数、SASH 窗口与计算后端设置 |
| [04 · 客户端配置](client/docs/CONFIGURATION.zh-CN.md) | 任务指令、按键、模式与新增游戏提示词 |
| [05 · 架构与实现](server/docs/ARCHITECTURE.zh-CN.md) | SASH 结构图、缓存复用与推理引擎细节 |
| [06 · API 接口](server/docs/API.zh-CN.md) | 请求格式、响应示例、输出格式、动作空间与自定义客户端接入 |

<details>
<summary>目录结构</summary>

```text
Lumine2/
├── README.md / README.zh-CN.md
├── LICENSE
├── docs/                         Logo · Teaser（teaser.jpg）
├── server/                       GPU 推理服务端（SASH）
│   ├── docs/                     安装 · 配置 · 架构 · API
│   ├── sash/                     服务端实现与定制内核
│   ├── tests/                    单元、内核与服务端回归测试
│   ├── install.sh
│   ├── start.sh
│   └── LICENSE                   Apache 2.0
└── client/                       Windows 与 Linux 游戏客户端
    ├── docs/                     安装 · 配置
    ├── lumine2_client/           画面捕获、窗口聚焦、键鼠输入与评测循环
    ├── prompts/                  游戏提示词（games/）与模式模板（modes/）
    ├── tests/                    包结构与安装脚本测试
    ├── config.json               任务与游戏配置
    ├── install.ps1
    ├── install.sh
    └── run.py                    Python 命令行入口
```

</details>

## 安全与合规使用

> [!WARNING]
> **宿主机安全提示：** Lumine 2 通过**操作系统级键鼠事件**（而非游戏专用 API）进行操控，动作并非严格限定在游戏窗口内。异常输出、误点击或意外组合键可能触及桌面其他应用或系统弹窗，极端情况下存在修改/删除文件或改动系统设置的风险。我们建议仅在**隔离或专用测试环境**（如无个人敏感数据的虚拟机或专用测试机）、**受限用户账户**以及**持续人工值守**条件下运行，并随时准备按 **Ctrl+F12** 或 **Ctrl+C** 中断控制。

- **合规使用与公平竞技：** Lumine 2 面向研究、个人单机体验、游戏测试与交互辅助等合规场景。请勿用于作弊外挂、在多人在线游戏中获取不公平优势或部署违反游戏服务条款的自动化脚本。
- **网络暴露：** Server 不带鉴权，`start.sh` 默认监听 `0.0.0.0`，任何能访问该端口的人都可以向它发送请求，请仅在可信网络中使用。使用远端 Linux 服务器时，建议以 `SERVER_HOST=127.0.0.1 bash start.sh ...` 启动并通过 SSH 隧道连接（`ssh -L 8000:127.0.0.1:8000 <user>@<server>`），客户端 `MODEL_API_URL` 保持为 `http://127.0.0.1:8000/v1/chat/completions`；否则请用防火墙限制该端口的访问来源。

## 许可证

- **代码与模型权重：** 本项目的代码、文档与模型权重采用 [Apache License 2.0](LICENSE)。
- **数据集与标注：** [Lumine2-data](https://huggingface.co/datasets/LumineResearch/Lumine2-data) 中的原创数据集材料与标注采用 **CC BY 4.0** 协议。
- **第三方权利声明：** 上述协议仅适用于 Lumine 2 作者原创材料。游戏录像中呈现的商业电子游戏画面及第三方依赖均归各自开发者、发行商或原作者所有。

---

> 查找前作？请参阅 **Lumine 1**（[项目主页](https://www.lumine-ai.org/) · [技术报告](https://arxiv.org/abs/2511.08892)）。

## FAQ

### 模型在大世界中表现正常，但在 GUI 页面难以准确点击按钮，尤其是鼠标移动很快时，该怎么办？

请先检查运行设置是否正确：

1. **分辨率：1080p（1920×1080）。**
2. **Windows 显示缩放：100%。**
3. **Windows 和游戏内的鼠标灵敏度均使用默认值。** 如果曾调整过任意一处，请恢复默认设置。
4. **关闭 Windows 的“增强指针精度”（Enhance pointer precision）。** 在 Windows 11 中，打开**“设置” → “蓝牙和其他设备” → “鼠标”**，直接将**“增强指针精度”**开关设为**“关”**。

> [!IMPORTANT]
> **最后一步非常容易被忽视，请务必确认已关闭！** 即使 Windows 和游戏内的鼠标灵敏度都已恢复默认，也需要单独关闭此选项。它会根据鼠标移动速度调整指针位移，可能导致模型在 GUI 中移动过头、难以准确点击按钮。

在 Linux 上，对应的设置是把客户端虚拟鼠标的指针加速配置设为**平坦（flat）**，详见 [Linux 指南](client/docs/INSTALL.zh-CN.md#linux)。
