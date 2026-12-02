<h1 align="center">客户端配置附录</h1>
<p align="center">连接、游戏配置、命令行与提示词</p>
<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">客户端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a></p>

[A. 连接](#connection) · [B. 游戏配置](#games) · [C. 命令行](#command-line) · [D. 运行模式](#modes) · [E. 提示词](#prompts)

<a id="connection"></a>

## A. 连接服务

默认连接同一台电脑的 `http://localhost:8000`：游戏与 Client 在 Windows 中运行，Server 在本机 WSL2 中运行。Windows 可通过 `localhost` 访问 WSL2 内的网络服务，见 [Microsoft WSL 网络说明](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost)。

<details>
<summary>分机部署与连接排查</summary>

- **使用另一台 GPU 主机**：将 `MODEL_BASE_URL` 改为 `http://<服务端地址>:8000`，并确认客户端能访问该主机的监听端口。
- **本机连不上**：先在 WSL2 中运行 `curl -s http://localhost:8000/health`，确认服务已就绪，再在 Windows 中检查同一地址。WSL 网络设置异常时，按上方官方说明检查 localhost 转发或使用 WSL 实例地址。
- **已有配置**：`MODEL_API_URL` 优先于 `MODEL_BASE_URL`。切换部署方式时，应同步更新或清除旧的完整 API 地址。

</details>

评测端通过环境变量连接服务。`client/` 目录和当前工作目录的 `.env` 会自动加载，已有环境变量优先：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">环境变量</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务地址</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>http:/<wbr>/<wbr>localhost:8000</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">完整的 <code>/<wbr>v1/<wbr>chat/<wbr>completions</code> 地址（设置后优先于 <code>MODEL_<wbr>BASE_<wbr>URL</code>）</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>NAME</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">模型名</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>Lumine2</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>KEY</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">API Key</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>MAX_<wbr>TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">单次生成的最大 token 数</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>512</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>TIMEOUT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">请求超时（秒）</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>60</code></td>
    </tr>
  </tbody>
</table>

采样参数（temperature、top-p）由服务端配置，客户端不发送。服务需要提供 `/health`、`/reset` 和 `/v1/chat/completions`，并在 `/health` 中返回上下文与思考配置。

<a id="games"></a>

## B. 游戏配置

启动时必须读取到配置文件：默认是 `client/` 目录的 `config.json`，也可以用 `--config` 指定其他路径。所有默认值都只写在配置文件里，代码中没有内置默认值。

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="30%" align="left">配置项</th>
    <th width="22%" align="left">位置</th>
    <th width="48%" align="left">说明</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认任务指令，替换提示词中的 <code>&lt;instruction&gt;</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的任务指令，覆盖 <code>default_<wbr>instruction</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认的批次交接时先松开的按键</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的交接按键，整个替换 <code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名，用于自动聚焦窗口；不写则需手动切回游戏</td>
    </tr>
  </tbody>
</table>

优先级：命令行参数（`--instruction`、`--process-name`）> `games.<游戏>` > 顶层。`games` 可以省略；它的键必须与 `prompts/games/` 下的文件名完全一致（不含 `.txt`，`_cn` / `_en` 后缀也要一致，中英文版为独立条目）。名字对不上时只打印警告，该游戏使用顶层默认值。

`process_name` 是任务管理器“详细信息”里的 exe 名，同一游戏的不同版本可能不同，例如原神国服为 `YuanShen.exe`、国际服为 `GenshinImpact.exe`。填写后游戏必须已经打开，否则启动时报错找不到窗口。示例：

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "games": {
    "genshin_impact_cn": {"instruction": "推进游戏主线剧情，逐步探索和解锁地图"},
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe"},
    "my_game_cn": {"handoff_release_keys": ["Up", "Down", "Left", "Right"]}
  }
}
```

交接按键（`default_handoff_release_keys` / `handoff_release_keys`）：一批动作执行完、下一批还在推理时，这些按键会立即松开（一般填移动键，避免角色继续走）；其他仍按住的按键最多再保持 100 ms，等下一批接手。下一批已经推理好时，不会提前松开任何按键。按键名与模型动作协议相同（见 `lumine2_client/model/action_protocol.py` 的 `FORMAT_MAPPING`，不区分大小写），例如 `Up`、`Shift`、`Space`、`LB`。

配置项名写错、类型不对或按键名不支持时，启动时会直接报错。

<a id="command-line"></a>

## C. 命令行参数

`lumine2-client`、`python run.py` 和 `python -m lumine2_client` 接受相同参数。所有参数都可省略：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">参数</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏名，即 <code>prompts/<wbr>games/<wbr></code> 下的文件名（不含 <code>.txt</code>）</td>
      <td valign="top" style="overflow-wrap: anywhere;">不传时列出所有游戏供选择</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">任务指令，覆盖 <code>config.json</code> 中的指令</td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名（如 <code>GTA5.exe</code>），用于自动聚焦窗口，覆盖 <code>config.json</code> 中的 <code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code>；都没有时手动切回游戏</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--start-delay</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">启动后等待多少秒再开始控制游戏</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>5</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--monitor-index</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截图的显示器编号，从 1 开始；只有一块屏幕时不用设置</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--max-steps</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">最多推理次数，<code>0</code> 表示持续运行</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--execution-data-path</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">JSONL 日志路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>execution_<wbr>data/<wbr>general_<wbr>game_<wbr>async_<wbr>&lt;时间&gt;.jsonl</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--config</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">配置文件路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>client/<wbr></code> 目录的 <code>config.json</code></td>
    </tr>
  </tbody>
</table>

截图截的是整块显示器，不是单个窗口；多块屏幕时用 `--monitor-index` 选游戏所在的那块（编号顺序由 Windows 决定，通常 1 是主显示器）。

<a id="modes"></a>

## D. 运行模式

评测模式由服务端 `/health` 返回的 `reasoning`（服务端启动参数 `--reasoning` / `--no-reasoning`）决定，客户端不需要传模式参数：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="28%" align="left">服务端模式</th>
    <th width="22%" align="left">客户端模式</th>
    <th width="50%" align="left">提示词结尾</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: true</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Reasoning</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>reasoning.txt</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: false</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Instant</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>instant.txt</code></td>
    </tr>
  </tbody>
</table>

**Reasoning**

Adaptive Thinking：需要重新规划时输出思考与动作，其他帧只输出动作。服务端保留最近 `reasoning_history_rounds` 轮思考；默认 `force_thinking_steps` 与 `action_window_frames` 均为 `120`，连续 119 帧未思考时在第 120 帧强制思考并清空全部动作帧（锯齿式重置）；若关闭强制思考（`--force-thinking-steps -1`）或设为大于 `action_window_frames`，超出的动作帧在窗口内滑动，出现新的思考时清空。响应中必须包含 `reasoning_context`。

**Instant**

只输出动作，不保留历史思考。服务端按 `action_window_frames` 维护最近帧的滑动窗口，满了就淘汰最旧的一帧。请求带 `action_only: true`，由服务端在解码时禁止思考标记，保证只输出动作。

两种模式下 `/health` 都需要提供 `reasoning`、`force_thinking_steps`、`action_window_frames` 和 `max_len`；Reasoning 模式还需要 `reasoning_history_rounds`。配置不符合要求时会在启动时直接报错。

<a id="prompts"></a>

## E. 提示词与新增游戏

系统提示词由两部分组成：

- `prompts/games/<游戏>.txt` 是两种模式共用的部分（模式说明、输出格式、按键和玩法），写到 `**运行模式**`（英文模板为 `**Operating Mode**`）之前为止。内置提示词采用 `<game>_cn.txt` / `<game>_en.txt` 命名（如 `cyberpunk_2077_cn.txt`、`genshin_impact_en.txt`、`spider_man_2_cn.txt`）。
- `prompts/modes/<模式>.txt` 是对应模式的结尾（运行模式、目标，以及 Adaptive Thinking / `reasoning` 模式的历史思考说明）。文件名以 `_en` 结尾时自动匹配英文结尾 `<模式>.en.txt`。

拼接后只替换占位符：`<instruction>` 替换为任务目标，`<history_rounds>` 替换为服务端返回的 `reasoning_history_rounds`。

**新增与自定义提示词：** 新增游戏时，复制 `prompts/games/` 中已有的文件为 `prompts/games/<game>_cn.txt`（或 `_en.txt`），修改按键与玩法部分即可。推荐使 system prompt 的语言与游戏内使用的语言保持一致。你也可以自由添加或修改任意游戏的 system prompt，例如补充游戏背景知识、机制说明、注意事项或游玩策略，来引导模型行为并进一步提升其能力。
