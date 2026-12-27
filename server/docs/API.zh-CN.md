<h1 align="center">API 使用指南</h1>
<p align="center">请求格式、动作输出与会话管理</p>
<p align="center"><a href="API.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">服务端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a></p>

以下示例在 `server/` 目录执行，需先完成安装并启动服务。

<a id="using-the-server"></a>

## 1. 发送当前帧

服务端维护一个会话及其历史和 KV 缓存。每次请求只需发送**系统提示词和当前用户轮次（一帧）**；`messages` 中更早的轮次会被忽略。

在 `server/` 目录准备 `frame.jpg`，等待服务就绪后运行以下示例。[训练时的提示词模板](../sash/assets/default_prompt.txt)需要替换两处占位符：默认模式将 `<thinking_mode>` 设为 `Adaptive Thinking`，`--no-reasoning` 模式设为 `Instant`；`<instruction>` 填写当前任务。

```python
import base64, json, urllib.request
from pathlib import Path

system = (Path("sash/assets/default_prompt.txt").read_text(encoding="utf-8")
          .replace("<thinking_mode>", "Adaptive Thinking")
          .replace("<instruction>", "Find the car."))
frame = base64.b64encode(Path("frame.jpg").read_bytes()).decode()
body = {
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame}},
        ]},
    ],
    "max_tokens": 512,
}
request = urllib.request.Request("http://localhost:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

## 2. 解析回复

回复由可选的思考内容和一组动作构成，动作覆盖接下来的 **6 个 33 ms 时间片**：

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` 表示六个时间片内的鼠标总位移，每个时间片列出保持按下的按键。`sash.protocol.action_validation.parse_output(reply)` 返回 `(thought, actions)`；回复格式不合法时抛出 `ValueError`。

<a id="output-format"></a>

### Special Token 与输出格式

Lumine 2 在 Qwen3.5 词表上新增了 5 个特殊 token。图像和对话轮次沿用 Qwen3.5 自带的 token（`<|vision_start|>`、`<|image_pad|>`、`<|vision_end|>`、`<|im_start|>`、`<|im_end|>`）。

| Token | 作用 |
|---|---|
| `<\|thought_start\|>` / `<\|thought_end\|>` | 包裹思考内容（仅 Adaptive Thinking 模式） |
| `<\|action_start\|>` / `<\|action_end\|>` | 包裹动作；每一步都以且仅以一个动作结束，`<\|action_end\|>` 同时作为解码终止符 |
| `<\|action_sep\|>` | 分隔鼠标字段和 6 个按键切片 |

每一步生成的**第一个 token** 决定模式：输出 `<|thought_start|>` 表示先思考再行动，输出 `<|action_start|>` 表示直接行动。

**直接行动**（大多数步；Instant 模式下的每一步）：

```text
<|action_start|>24 -6 0<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W<|action_sep|> W<|action_end|>
```

**先思考，再行动**（局势变化或需要调整计划时）：

```text
<|thought_start|>对话已结束，任务标记指向右侧的电梯。先向右转身走到电梯面板前，再按 F 呼叫电梯。<|thought_end|><|action_start|>180 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>
```

以上两例为模型在《赛博朋克 2077》中的示意输出。Lumine2 即使在英文界面的游戏中也通常用中文思考；如需英文思考，请使用 Lumine2-EN。第一个例子中，视角略向右上转动，同时前 4 个切片（133 ms）按住 W 和 Shift 冲刺前进，后 2 个切片（67 ms）只按 W 步行前进。

**两种输出分别在什么情况下出现：**

| 服务端模式 | 直接行动 | 先思考，再行动 |
|---|---|---|
| **Adaptive Thinking**（默认，`--reasoning`） | 默认情况；模型自行选择以 `<\|action_start\|>` 开头 | 模型自行选择以 `<\|thought_start\|>` 开头；若连续 `--force-thinking-steps − 1` 步（默认 119 步，约 24 秒）没有思考，服务端也会强制触发 |
| **Instant**（`--no-reasoning`，或请求中设置 `action_only: true`） | 始终如此；服务端将首个 token 固定为 `<\|action_start\|>` | 不会出现；思考 token 被禁止 |

思考的那一步会作为片段（episode）存入情节记忆（默认最多 15 个），在后续步骤中作为上下文输入，详见 [SASH](ARCHITECTURE.zh-CN.md)。

<a id="action-space"></a>

### 动作空间与按键

每个动作覆盖接下来的 200 ms：`dx dy wheel` 是这一步内鼠标的相对位移和滚轮量，之后是 6 个 33 ms 的按键切片，实现 30 Hz 键盘控制。每个切片列出按住的键，以空格开头；空切片表示不按任何键。连续切片中出现的键保持按住，未列出的键则松开。Client 以系统级键鼠事件执行。

动作词表共 85 个键：

| 类别 | 支持的按键 |
|---|---|
| 鼠标移动 | 相对位移 `dx` / `dy`（每步 ±10,000；dx > 0 向右，dy > 0 向下），滚轮（±120；> 0 向上滚） |
| 鼠标按键 | `LB` `RB` `MB`（左键 / 右键 / 中键） |
| 字母与数字 | `A`–`Z`、`Zero`–`Nine`（数字键 0–9） |
| 功能键 | `F1`–`F12` |
| 控制键 | `Esc` `Tab` `Caps` `Shift` `Ctrl` `Alt` `RShift` `RCtrl` `RAlt` `Space` `Enter` `Backspace` |
| 编辑与导航键 | `Insert` `Delete` `Home` `End` `PageUp` `PageDown` `Up` `Down` `Left` `Right` `PrintScreen` |
| 符号键 | `;` `=` `,` `-` `.` `/` `` ` `` `[` `\` `]` `'` |

- **游戏键位：** 各键在游戏中的作用由该游戏的 system prompt 给出（[client/prompts/games/](../../client/prompts/games/) 中的按键说明部分）。内置提示词均基于游戏的**默认键位**；若在游戏中改过键位，请同步修改提示词。新增游戏时，请用上表中的按键名称写明操作方式（见[新增游戏指南](../../client/docs/CONFIGURATION.zh-CN.md#prompts)）。
- **操作者按键：** 按 **Ctrl+F12**（全局热键）或在客户端终端按 **Ctrl+C** 即可停止。模型本身不需要这两个组合键；若模型自己按下 Ctrl+F12，运行会安全停止。
- **协议细节：** 按键名不区分大小写，定义见 [action_protocol.py](../../client/lumine2_client/model/action_protocol.py)；格式不合法的动作不会被部分执行：该步不发送任何输入，连续多次不合法时客户端会重置模型上下文。

## 3. 管理会话

系统提示词发生变化、调用 `POST /reset`，或达到空闲超时（默认 10 秒）时，会开始新会话。空闲超时可配置。服务一次处理一个请求，并发请求返回 **HTTP 409**。

<details>
<summary><strong>API 接口与请求选项</strong></summary>

| 接口 / 字段 | 说明 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 风格的对话补全；`stream: true` 使用 SSE，但会先校验完整轮次再发送内容 |
| `max_tokens` / `max_completion_tokens` | 输出 token 预算，默认 512 |
| `action_only` | 设为 `true` 时，本次请求跳过思考；`--no-reasoning` 模式下始终启用 |
| `include_reasoning_context` | 设为 `true` 时，响应包含保留的思考历史；仅用于思考模式 |
| `POST /reset` | 清空当前会话 |
| `GET /health` | 查看引擎、模式、缓存与内核状态 |

`/health` 与启动日志报告 HTTP 服务所在的推理进程（`tp_rank`）使用的显卡，包括 `gpu`（名称）、`gpu_device_index`（进程内 CUDA 或 HIP 设备编号）、`gpu_uuid` 和 `gpu_pci_address`（PCI 域、总线和设备槽位）。运行时未提供 UUID 或 PCI 地址时，对应字段为 `null`。

</details>
