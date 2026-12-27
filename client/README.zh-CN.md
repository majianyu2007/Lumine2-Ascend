<h1 align="center">Lumine2 Client</h1>
<p align="center">Windows 与 Linux 上的游戏交互与实时评测</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">项目总览</a> · <a href="#quick-start">快速开始</a> · <a href="docs/INSTALL.zh-CN.md">安装指南</a> · <a href="docs/CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../server/README.zh-CN.md">服务端</a></p>

捕获当前游戏画面，向模型服务发送请求，再执行返回的键鼠动作。游戏持续运行，推理与动作执行并行，客户端记录每一步的结果与时间。

**运行环境：** Windows 或 Linux 桌面（[实验性](docs/INSTALL.zh-CN.md#linux)） · Python 3.10+ · 已启动的游戏 · 可访问的模型服务。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装客户端</strong></a><br><sub>独立&nbsp;Python&nbsp;环境</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>准备游戏</strong></a><br><sub>服务与游戏窗口</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>开始游玩</strong></a><br><sub>启动与停止</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. 快速开始

<a id="step-1"></a>

### 1.1 安装客户端

在 **Windows PowerShell** 中进入项目的 `client/` 目录后执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

脚本步骤：**准备 Python 环境 → 安装客户端 → 检查启动入口**，各步注释与进度提示均为中英文对照。在 Linux 上请改为执行 `bash install.sh`，并参阅 [Linux 说明](docs/INSTALL.zh-CN.md#linux)。

看到 `Client installation complete` 后，进入下一步。

<a id="step-2"></a>

### 1.2 准备游戏

仅能选择 [prompts/games/](prompts/games/) 中已有 system prompt 的游戏；玩其他游戏前，需先编写对应的 `prompts/games/<游戏名>.txt`，格式见[新增游戏指南](docs/CONFIGURATION.zh-CN.md#prompts)。

按[根目录指南](../README.zh-CN.md#server-setup)启动服务端。手动打开游戏，进入可操作的场景；任务与游戏进程名可预先保存在 [config.json](config.json) 中。

<a id="step-3"></a>

### 1.3 开始游玩

回到同一个 Windows PowerShell 终端，在 `client/` 目录执行：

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

API 地址的端口应与第 2 步一致；`--start-delay 5` 表示等待 5 秒后开始控制，`--max-steps 0` 表示持续运行直到手动停止。`--execution-data-path` 指定本次日志文件；每次测试建议更换文件名，使用同名文件会追加记录。

**完成标志：** 终端显示任务与服务配置，游戏开始执行动作。

客户端连接 `MODEL_API_URL` 指定的已启动服务，并加载《赛博朋克 2077》的 system prompt。在倒计时内切到游戏窗口；按 **Ctrl+F12** 或 **Ctrl+C** 停止。任务与进程名可在 [config.json](config.json) 中设置，或使用 `--game`、`--instruction` 和 `--process-name` 参数。

### 可选的推理服务地址

标准流程启动并连接官方 SASH Server。若要在本次运行中连接其他兼容服务，可用 `--model-api-url` 指定服务根地址、`/v1` 根地址，或完整的 `/v1/chat/completions`、`/chat/completions` 地址。以下命令连接已在本机 8765 端口启动的兼容服务。

```powershell
python run.py --game cyberpunk_2077_en --model-api-url http://127.0.0.1:8765
```

该参数在本次运行中优先于 `MODEL_API_URL` 和 `MODEL_BASE_URL`。服务需要提供 Lumine 动作以及 `/health` 和 `/reset`。即时模式发送 `action_only`，思考模式还要求返回 `reasoning_context.history`。采样和上下文策略由服务端控制。请填写最终服务地址，客户端将重定向视为错误。[Lumine API](../server/docs/API.zh-CN.md) · [连接设置](docs/CONFIGURATION.zh-CN.md#connection)

分机部署时，将示例中的 `MODEL_API_URL` 替换为 `http://<服务器地址>:<端口>/v1/chat/completions`，端口须与 Server 一致。完整流程与日志说明见[安装指南](docs/INSTALL.zh-CN.md)，连接参数见[配置附录](docs/CONFIGURATION.zh-CN.md#connection)。

### 可选的自适应移动续接

默认沿用已有的批次松键配置。若希望在等待下一批动作时短暂保持已按住的移动键，可把以下设置合并到现有配置中。

```json
{
  "action_continuity": {"mode": "adaptive", "max_extension_ms": 180, "visual_feedback": true},
  "games": {
    "cyberpunk_2077_en": {
      "action_profile": {"W": "continuous", "A": "continuous", "S": "continuous", "D": "continuous", "Space": "pulse"}
    }
  }
}
```

只有明确标记为 `continuous` 的移动键可在最后一片动作执行完后继续保持。自适应等待默认 180 ms，硬上限 250 ms。带思考的回复不计入动作延迟估计，收到这类回复后会松开续接的移动键。日志分别记录六片动作的完成时间和续接时长。[自适应续接设置和日志字段](docs/CONFIGURATION.zh-CN.md#adaptive-handoff)

## 2. 按需查阅

| 需要做什么 | 文档 |
|---|---|
| 安装、连接、启动与停止 | [五步安装指南](docs/INSTALL.zh-CN.md) |
| 设置服务地址、任务与按键 | [连接设置](docs/CONFIGURATION.zh-CN.md#connection) · [游戏配置](docs/CONFIGURATION.zh-CN.md#games) |
| 查询完整启动参数 | [命令行参数](docs/CONFIGURATION.zh-CN.md#command-line) |
| 理解 Reasoning / Instant 模式，添加游戏 | [模式说明](docs/CONFIGURATION.zh-CN.md#modes) · [提示词](docs/CONFIGURATION.zh-CN.md#prompts) |
| 查看失焦处理、重试与日志 | [运行备注](docs/INSTALL.zh-CN.md#step-4) · [日志](docs/INSTALL.zh-CN.md#step-5) |

客户端从服务端读取运行模式，无需额外传入模式参数。从 `client/` 启动时，日志默认保存在 `execution_data/`。

## 3. 代码导航

<details>
<summary>展开目录与模块职责</summary>

```text
client/
├── install.ps1       环境与依赖安装（Windows）
├── install.sh        环境安装与桌面环境检查（Linux）
├── lumine2_client/
│   ├── run.py            入口：实时评测调度循环
│   ├── cli.py            命令行参数、提示词加载与占位符替换、启动流程
│   ├── paths.py          配置与资源定位
│   ├── config.py         读取、校验并应用 config.json
│   ├── step_log.py       异步 JSONL 日志
│   ├── model/
│   │   ├── client.py     HTTP 请求、服务配置校验、历史上下文缓存与连接清理
│   │   ├── inference.py  截图编码、单步推理、推理结果和中断记录
│   │   ├── interruptible.py  模型客户端的包装：按 Ctrl+F12 可中断请求，启动时只 reset 一次
│   │   └── action_protocol.py  模型动作格式：动作解析、鼠标拆分、按键名映射、与提示词一致的时序常量（OBS_FPS、ACTION_FPS、NUM_CHUNK）
│   └── env/
│       ├── game_env.py         Gymnasium 封装：截图、窗口焦点、动作执行（含高精度 ActionTimer）
│       ├── stop_hotkey.py      Ctrl+F12 停止热键，以及各线程共用的停止事件
│       ├── windows_desktop.py  Windows：截图、窗口焦点与按键状态
│       ├── windows_input.py    Windows：按键、鼠标按钮、相对移动和滚轮输入
│       ├── linux_desktop.py    Linux：窗口焦点、按键状态与后端入口
│       ├── linux_input.py      Linux：uinput 虚拟键盘和鼠标
│       ├── linux_capture.py    Linux：经 GStreamer 的 portal/PipeWire 与 X11 截图
│       └── linux_x11.py        Linux：经 libX11 查找 X11/XWayland 窗口
├── prompts/          游戏提示词与模式结尾
├── config.json       用户配置
├── docs/             安装与配置指南
├── tests/            包结构与启动脚本测试
└── run.py            Python 命令行入口
```

依赖方向为 `run` → `cli` → `config` / `model` / `env`；`lumine2_client/model/action_protocol.py` 被 `run`、`cli`、`config`、`model` 共用，并定义与提示词一致的 `OBS_FPS`、`ACTION_FPS` 和 `NUM_CHUNK` 时序常量；`env` 不依赖其他模块，由 `env/__init__.py` 选择 Windows 或 Linux 后端。`game_env.py` 包含高精度的 `ActionTimer`。

修改包结构或命令行入口后，请重新执行 `python -m pip install -e .`。

</details>

## 4. 许可证

本项目的代码与文档采用 [Apache License 2.0](../LICENSE)。第三方依赖保留各自许可证及版权声明。
