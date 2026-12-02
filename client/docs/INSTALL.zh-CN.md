<h1 align="center">客户端安装指南</h1>
<p align="center">从安装依赖到运行游戏，按顺序完成以下五步。</p>
<p align="center"><a href="INSTALL.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../../README.zh-CN.md#quick-start">快速开始</a> · <a href="../README.zh-CN.md">客户端首页</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../../server/docs/INSTALL.zh-CN.md">服务端安装</a></p>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="20%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装依赖</strong></a><br><sub>Python</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>连接服务</strong></a><br><sub>HTTP</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>配置游戏</strong></a><br><sub>配置</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>04</sub><br><a href="#step-4"><strong>开始运行</strong></a><br><sub>游戏</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>05</sub><br><a href="#step-5"><strong>停止记录</strong></a><br><sub>JSONL</sub></p></td>
  </tr>
</table>

> 以下命令在 Windows 的 `client/` 目录执行。需要 Windows 和 Python 3.10+；默认在同一台电脑的 WSL2 中按[服务端指南](../../server/docs/INSTALL.zh-CN.md)启动 Server，游戏和 Client 在 Windows 中运行。

<a id="step-1"></a>

## 1. 安装依赖

在 Windows PowerShell 中运行安装脚本，自动准备 Python 环境和客户端依赖：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

> **完成标志**
>
> 帮助信息列出 `--game` 等选项，最后显示 `Client installation complete`。

<details>
<summary>备注：安装方式与截图</summary>

脚本使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 自动准备 Python 3.13，在 `client/.venv` 创建 Windows 环境；已有有效的 Windows Python 3.10+ 环境时会复用。每个安装命令失败都会立即停止。也可自行准备 Python 后手动安装：

```powershell
python --version
python -m pip install -e .
lumine2-client --help
```

安装后提供 `lumine2-client` 命令。包结构或命令行入口发生变化后，重新执行 `python -m pip install -e .`。

截图仅使用 Windows Graphics Capture（WGC），不提供截图后端切换参数。先手动打开游戏，再运行评测。

源码与可编辑安装从 `client/` 读取默认配置和提示词，切换工作目录不会改变它们的位置。单独安装 wheel 时，提示词随包提供，配置从当前目录的 `config.json` 读取，也可用 `--config` 指定。

</details>

<a id="step-2"></a>

## 2. 连接服务

默认连接同一台电脑中已启动的服务：

```powershell
$env:MODEL_BASE_URL="http://localhost:8000"
Invoke-RestMethod "$env:MODEL_BASE_URL/health"
```

> **完成标志**
>
> 返回服务状态，包含 `reasoning`、`action_window_frames` 等字段。

分机部署时再替换服务地址；环境变量、`.env` 与连接排查见[配置附录 A](CONFIGURATION.zh-CN.md#connection)。

<details>
<summary>备注：服务端运行模式与空闲超时</summary>

先在本机 WSL2 中完成[服务端安装](../../server/docs/INSTALL.zh-CN.md)，设置 `MODEL_PATH`，并进入 `server/` 目录（`start.sh` 默认监听 8000 端口）。两种模式的启动命令：

```bash
# Reasoning 模式（服务端默认：--action-window-frames 120 --force-thinking-steps 120）
bash start.sh --reasoning --reasoning-history-rounds 15 --idle-reset-secs 3600

# Instant 模式
bash start.sh --no-reasoning --action-window-frames 135 --idle-reset-secs 3600
```

服务端默认 `--idle-reset-secs 10`：超过 10 秒没有请求就会清空历史，评测时中途切走窗口等情况容易触发，建议设为 3600。

</details>

<a id="step-3"></a>

## 3. 配置游戏

打开 [config.json](../config.json)，确认当前任务。使用 `process_name` 自动聚焦时，填写游戏实际的 exe 名；不需要自动聚焦时可省略该项。

游戏名对应 `prompts/games/` 下不含 `.txt` 的文件名；也可在启动时省略 `--game`，交互选择。

> **完成标志**
>
> 已选定游戏，任务指令与进程名符合当前游戏。

完整字段、优先级与按键交接规则见[配置附录 B](CONFIGURATION.zh-CN.md#games)。

<a id="step-4"></a>

## 4. 开始运行

以《赛博朋克 2077》为例，先手动打开游戏并进入可操作的场景，再执行：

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

倒计时内切到游戏窗口；配置了进程名时，客户端会尝试自动聚焦。使用自己已激活的 Python 环境时，`python run.py` 和 `python -m lumine2_client` 也可启动，参数相同。

> **完成标志**
>
> 终端显示实际任务和服务配置，游戏开始执行动作并产生逐步日志。

启动参数见[配置附录 C](CONFIGURATION.zh-CN.md#command-line)。

<details>
<summary>备注：窗口焦点、重试与退出</summary>

1. 启动时打印本次实际使用的任务指令、交接按键、提示词文件和日志路径，可据此确认配置是否生效。
2. 连接模型服务并检查服务配置，不符合要求时直接报错。
3. 倒计时 `--start-delay` 秒：有进程名时，倒计时结束后自动聚焦游戏窗口（自动聚焦失败会提示你在 10 秒内手动切回）；没有进程名时，需要在倒计时内手动切到游戏，程序把当时的前台窗口当作游戏窗口。
4. 开始实时评测。游戏中途失去焦点时会松开所有按键并暂停输入，10 秒内切回游戏即继续，超时则退出。遇到瞬时网络/服务错误（含超时、5xx 及服务端推理槽位繁忙的 409）或解析错误时会自动退避重试，连续 5 次无效动作后自动调用 `/reset` 清空服务端上下文并恢复。
5. 按 Ctrl+F12 或 Ctrl+C 停止。停止或异常退出时会释放模型控制的按键。尚未完成的 HTTP 请求由后台线程等待返回或超时，再关闭连接；停止操作不会等待该请求完成。

</details>

<a id="step-5"></a>

## 5. 停止与日志

按 **Ctrl+F12** 或 **Ctrl+C** 停止。客户端会释放模型控制的按键。

运行日志默认保存在 `execution_data/`，对应的服务配置保存在 `.server.jsonl` 文件中。

> **完成标志**
>
> 控制已停止，`execution_data/` 中可查看本次 JSONL 日志和对应的 `.server.jsonl` 服务配置记录。

<details>
<summary>备注：日志格式与时间字段</summary>

每一步写一条记录到 JSONL 日志（默认在 `execution_data/`），服务配置保存在日志旁的 `.server.jsonl` 文件中。可读时间字段使用运行机器的本地时区并带 UTC 偏移（如 `2026-11-29T15:36:38.443+08:00`），`log_timezone` 记录该偏移；`*_at_unix` 字段是与时区无关的 Unix 时间戳。

</details>

## 遇到问题时

| 步骤 | 问题 | 建议处理 |
|:---:|---|---|
| [01](#step-1) | 安装中断 | 查看最后一条错误，修复后重新运行 `install.ps1`；手动安装方式见本步骤备注 |
| [02](#step-2) | 连接失败 | 确认 Server 已启动、地址和端口一致；见[连接排查](CONFIGURATION.zh-CN.md#connection) |
| [04](#step-4) | 游戏未获得焦点 | 核对 `process_name`，或在倒计时内手动切到游戏窗口 |
| [05](#step-5) | 找不到运行日志 | 查看启动时打印的日志路径；日志与服务配置记录默认在 `execution_data/` |
