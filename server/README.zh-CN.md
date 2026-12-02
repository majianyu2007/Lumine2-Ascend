<h1 align="center">Lumine2 Server</h1>
<p align="center">Lumine 2 实时推理引擎 · SASH 上下文管理</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">项目总览</a> · <a href="#quick-start">快速开始</a> · <a href="docs/INSTALL.zh-CN.md">安装指南</a> · <a href="docs/CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../client/README.zh-CN.md">客户端</a></p>

为基于 Qwen3.5-9B 的 Lumine 2 提供实时推理与 OpenAI 兼容接口。通过 **SASH（Sliding-And-Sawtooth Hybrid）推理**维护情节历史与近期历史，支持长时间连续游戏。

<a id="deployment"></a>

**运行环境：** Linux / WSL2 · Python 3.13 · CUDA 13.0 / 13.3 · NVIDIA RTX 5090（SM120）/ H100（SM90），其他型号不保证可用。

<details>
<summary>部署说明：同机 WSL2 与独立 Linux 服务器</summary>

### 为什么 Server 使用 Linux 环境？

Server 的推理加速依赖 PyTorch / CUDA、FlashAttention、Triton 和自定义 CUDA 扩展，当前安装流程面向 Linux。这些组件的支持情况决定了环境选择：[Triton 官方支持平台](https://github.com/triton-lang/triton#compatibility)列出 Linux；[FlashAttention 安装说明](https://github.com/Dao-AILab/flash-attention#installation-and-features)也以 Linux 为要求，并注明 Windows 编译仍需更多测试。因此，我们推荐在 Linux 环境中安装 Server，以使用项目的优化内核；原生 Windows 服务端尚未验证。

### 同一台 Windows 电脑：推荐 WSL2

以 **RTX 5090 Windows 笔记本或台式机**为例，游戏和 Client 直接在 Windows 中运行，Server 在 WSL2 中运行。[WSL2（适用于 Linux 的 Windows 子系统）](https://learn.microsoft.com/en-us/windows/wsl/about)通过轻量虚拟机运行真正的 Linux 内核，安装 Ubuntu 等发行版后，就能在这台 Windows 电脑上打开 Linux 终端，无需额外的 Linux 电脑或双系统切换。

Server 通过 [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 使用本机 NVIDIA GPU：显卡驱动安装在 Windows，Linux 版 CUDA Toolkit 与服务端 Python 环境安装在 WSL2。Windows 侧的 Client 使用自己的 Python 环境，通过 `http://localhost:8000` 连接 Server。

推荐 WSL2 是为了兼容 Linux 推理依赖并使用 GPU 优化内核；实际性能仍取决于 GPU、可用显存和游戏负载。同机运行时，游戏与模型共享 GPU 资源，需按[环境与显存说明](docs/INSTALL.zh-CN.md#step-1)配置上下文容量。

### Windows 客户端 + Linux 服务器：无需 WSL2

如果已有独立的 Linux GPU 主机，直接在该主机安装和运行 Server，Windows 电脑只运行游戏和 Client，并通过服务器地址连接。**两端都不需要为这套部署安装 WSL2**，服务端安装指南中的 Linux 命令直接在服务器终端执行。

| 部署方式 | Server 运行位置 | Client 连接地址 |
|---|---|---|
| 同机 · Windows 笔记本或台式机 | 本机 WSL2 的 Linux 环境 | `http://localhost:8000` |
| 分机 · Windows + Linux GPU 主机 | Linux 服务器，无需 WSL2 | `http://<服务器地址>:8000` |

具体安装步骤见[服务端安装指南](docs/INSTALL.zh-CN.md)。

</details>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装服务端</strong></a><br><sub>环境与模型</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>启动服务</strong></a><br><sub>加载与预热</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>检查服务</strong></a><br><sub>健康接口</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. 快速开始

<a id="step-1"></a>

### 1.1 安装服务端

在本机 **WSL2 的 Ubuntu 终端**进入项目的 `server/` 目录后执行：

```bash
bash install.sh --model-path /path/to/model
```

将模型路径替换为实际目录；省略 `--model-path` 可交互填写。[模型下载入口](docs/INSTALL.zh-CN.md#step-3)仍待补充。脚本依次完成 **检查 GPU 与编译工具 → 准备 CUDA Toolkit → 安装 Python 与服务端依赖 → 验证并保存**，各阶段均有中英文提示。

看到 `Server installation complete` 后，进入下一步。

<a id="step-2"></a>

### 1.2 启动服务

在同一个终端执行，模型路径会从安装时保存的设置中读取：

```bash
bash start.sh --idle-reset-secs 3600
```

等待出现 `Uvicorn running on ...:8000`，保持这个终端运行。

<details>
<summary>备注：采样参数、Reasoning 与 Instant 模式</summary>

采样、模式与窗口均可通过启动参数设置。以下使用默认值，无需调整的参数可以省略；修改后重启服务。命令行参数优先于同名环境变量。

- 思考采样（温度 / top-p）：`--reasoning-temperature 1.0`、`--reasoning-top-p 0.95`。
- 动作采样（温度 / top-p）：`--action-temperature 1.0`、`--action-top-p 0.99`。

以上为默认取值，可以尝试自行调节温度与 top-p，在具体游戏中获得更好的效果。

**Reasoning（默认）**：允许先思考再行动。`--force-thinking-steps 120` 表示连续 119 轮未思考时，在第 120 轮强制思考；设为 `-1` 关闭周期性强制思考，模型仍可自行思考。

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

**Instant**：`--no-reasoning` 只生成动作；`--action-window-frames 135` 保留最近 135 帧（含当前帧）。

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

动作窗口限制历史帧数；测试总轮数用 **Client 的 `--max-steps`** 控制，与模式无关。更多说明见[配置附录](docs/CONFIGURATION.zh-CN.md#startup-examples)。

</details>

<a id="step-3"></a>

### 1.3 检查服务

另开一个 WSL2 终端执行：

```bash
curl --fail http://localhost:8000/health
```

**完成标志：** 返回 `"status": "ok"` 和 `"engine": "sash"`。接下来按[项目首页](../README.zh-CN.md#play)在 Windows 中用 Python 运行客户端，连接此服务。

以后从 **1.2** 开始启动服务，再运行客户端。按 **Ctrl+C** 停止服务。独立 Linux 主机使用同一安装脚本，目录改为主机上的实际路径；环境准备、目录与存储设置和手动安装见[安装指南](docs/INSTALL.zh-CN.md)。

<a id="architecture"></a>

## 2. 核心结构

SASH 将上下文分成两个时间尺度：**情节历史**保存跨越数分钟的观察—推理—动作片段，**近期历史**保存连续的观察—动作对。近期历史随新推理锯齿式重置，情节历史按滑动窗口保留。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_a_v9.pdf"><img src="docs/figures/history_sliding_a_v9.png" width="100%" alt="SASH 上下文窗口：上层为情节历史，下层为近期历史；新的推理片段保留到上层，并触发下层的锯齿式重置。"></a>
      <p align="center"><strong>（a）SASH&nbsp;上下文窗口</strong><br><sub>情节历史&nbsp;+&nbsp;近期历史</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_b_v9.pdf"><img src="docs/figures/history_sliding_b_v9.png" width="100%" alt="历史更新时序：累积近期历史，将新的推理片段保留到情节历史，并在超出保留上限时移除最早片段。"></a>
      <p align="center"><strong>（b）历史更新时序</strong><br><sub>累积&nbsp;→&nbsp;推理&nbsp;→&nbsp;整理</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = 观察 · R = 推理 · A = 动作 · E = 推理片段。点击图片可查看原始 PDF。</sub></p>

默认保留最多 **15 个推理片段**与 **120 帧近期历史**（5 Hz 下为 24 秒）。完整更新规则、纯动作模式与内核实现见[架构与实现](docs/ARCHITECTURE.zh-CN.md)。

<a id="using-the-server"></a>
<a id="command-line-flags-python--m-sashserver"></a>

## 3. 按需查阅

| 需要做什么 | 文档 |
|---|---|
| 安装、准备模型、启动与检查 | [安装指南](docs/INSTALL.zh-CN.md) |
| 选择存储位置、查看显存要求 | [目录与存储](docs/INSTALL.zh-CN.md#storage) · [环境与显存](docs/INSTALL.zh-CN.md#step-1) |
| 理解 SASH、注意力内核与双卡实现 | [架构与实现](docs/ARCHITECTURE.zh-CN.md) |
| 调整推理模式、上下文与启动参数 | [配置附录](docs/CONFIGURATION.zh-CN.md) · [命令行参数](docs/CONFIGURATION.zh-CN.md#command-line) |
| 接入自己的客户端 | [API 请求、动作解析与会话规则](docs/API.zh-CN.md) |
| 验证 GPU 内核、预热与回归测试 | [开发检查](docs/INSTALL.zh-CN.md#step-5) |

游戏交互使用 [Lumine2 Client](../client/README.zh-CN.md)。自行接入时，向 `POST /v1/chat/completions` 发送系统提示词和当前帧；服务端维护历史与 KV 缓存。

## 4. 代码导航

<details>
<summary>展开目录与模块职责</summary>

```text
server/
├── install.sh           环境与依赖安装
├── start.sh             模型加载与服务启动
├── sash/
│   ├── server.py        HTTP 接口与会话管理
│   ├── engine.py        推理引擎与模型执行
│   ├── config.py        配置与默认值
│   ├── check_install.py 依赖、内核与预热检查
│   ├── assets/          提示词与 MTP 草稿词表
│   ├── protocol/        动作协议与情节历史
│   ├── kernels/         GPU 计算内核与双卡并行
│   └── diagnostics/     推理诊断
├── tests/               单元、GPU 与服务测试
└── docs/                安装、配置、架构与 API
```

完整模块职责与执行流程见[代码导航](docs/ARCHITECTURE.zh-CN.md#source-map)和[执行栈](docs/ARCHITECTURE.zh-CN.md#execution)。

</details>

## 5. 致谢

感谢 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 与 [NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass) 提供本项目采用的 SM120 FP8 TMA FMHA 实现。引入位置与版权署名收录在 [LICENSE](LICENSE) 末尾。

## 6. 许可证

本项目的代码与文档采用 [Apache License 2.0](../LICENSE)。
