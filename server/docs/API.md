<h1 align="center">API Guide</h1>
<p align="center">Requests, action output and session management</p>
<p align="center"><strong>English</strong> · <a href="API.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server</a> · <a href="INSTALL.md">Installation</a> · <a href="CONFIGURATION.md">Configuration</a></p>

Run the examples from `server/` after installing and starting the service.

<a id="using-the-server"></a>

## 1. Send the Current Frame

The server owns one session and its history/KV cache. Send the **system prompt and current user turn (one frame)** with each request; earlier turns in `messages` are ignored.

Prepare `frame.jpg` in the `server/` directory and run this example after the server is ready. The [training prompt template](../sash/assets/default_prompt.txt) requires two replacements: `<thinking_mode>` is `Adaptive Thinking` for the default mode or `Instant` for `--no-reasoning`; `<instruction>` is your task.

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

## 2. Read the Response

A reply contains an optional thought followed by one action covering **six 33 ms slices**:

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` is the total mouse movement over the six slices; each slice lists the keys held. `sash.protocol.action_validation.parse_output(reply)` returns `(thought, actions)` or raises `ValueError` for an invalid reply.

<a id="output-format"></a>

### Special Tokens & Output Format

Lumine 2 adds five special tokens to the Qwen3.5 vocabulary. Images and chat turns use Qwen3.5's own tokens (`<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`, `<|im_start|>`, `<|im_end|>`).

| Token | Role |
|---|---|
| `<\|thought_start\|>` / `<\|thought_end\|>` | Wrap a thought (Adaptive Thinking mode only) |
| `<\|action_start\|>` / `<\|action_end\|>` | Wrap the action; every step ends with exactly one action, and `<\|action_end\|>` also stops decoding |
| `<\|action_sep\|>` | Separates the mouse field and the six key chunks |

The **first token** of each step decides the mode: `<|thought_start|>` means the model reasons before acting, and `<|action_start|>` means it acts directly.

**Acting directly** (most steps; every step in Instant mode):

```text
<|action_start|>24 -6 0<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W<|action_sep|> W<|action_end|>
```

**Reasoning, then acting** (when the situation changes or the plan needs updating):

```text
<|thought_start|>The dialogue has ended and the quest marker points to the elevator on the right. Turn right, walk to the elevator panel, then press F to call it.<|thought_end|><|action_start|>180 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>
```

Both examples are illustrative outputs from *Cyberpunk 2077*. Lumine2 usually thinks in Chinese even in games with an English UI; for English thoughts, use Lumine2-EN. In the first example, the view turns slightly right and up while W and Shift are held for the first four chunks (133 ms, sprinting forward) and only W for the last two (67 ms, walking forward).

**When each format is produced:**

| Server mode | Acting directly | Reasoning, then acting |
|---|---|---|
| **Adaptive Thinking** (default, `--reasoning`) | Default; the model chooses `<\|action_start\|>` as its first token | The model chooses `<\|thought_start\|>`; also forced by the server when no thought has occurred in the last `--force-thinking-steps − 1` steps (default 119 steps, ≈ 24 s) |
| **Instant** (`--no-reasoning`, or a request with `action_only: true`) | Always; the server fixes the first token to `<\|action_start\|>` | Never; thought tokens are forbidden |

Each reasoning step is stored as an episode in episodic memory (up to 15 by default) and fed back as context for later steps; see [SASH](ARCHITECTURE.md).

<a id="action-space"></a>

### Action Space & Controls

Each action covers the next 200 ms: `dx dy wheel` is the relative mouse movement and scroll over the step, followed by six key chunks of 33 ms each, giving 30 Hz keyboard control. Each chunk lists the keys held, starting with a space; an empty chunk means no key is held. A key in consecutive chunks stays pressed, and a key not listed is released. Client executes the action as OS-level input.

The vocabulary has 85 keys:

| Category | Supported keys |
|---|---|
| Mouse movement | Relative `dx` / `dy` (±10,000 per step; dx > 0 right, dy > 0 down), wheel (±120; > 0 scrolls up) |
| Mouse buttons | `LB` `RB` `MB` (left / right / middle) |
| Letters & numbers | `A`–`Z`, `Zero`–`Nine` (number keys 0–9) |
| Function keys | `F1`–`F12` |
| Control keys | `Esc` `Tab` `Caps` `Shift` `Ctrl` `Alt` `RShift` `RCtrl` `RAlt` `Space` `Enter` `Backspace` |
| Editing & navigation | `Insert` `Delete` `Home` `End` `PageUp` `PageDown` `Up` `Down` `Left` `Right` `PrintScreen` |
| Symbols | `;` `=` `,` `-` `.` `/` `` ` `` `[` `\` `]` `'` |

- **Game key bindings:** What each key does in a game comes from that game's system prompt (the controls section in [client/prompts/games/](../../client/prompts/games/)). The built-in prompts assume each game's **default key bindings**; if you remap keys in-game, update the prompt to match. When adding a new game, list its controls using the key names above (see [adding a game](../../client/docs/CONFIGURATION.md#prompts)).
- **Operator controls:** Press **Ctrl+F12** (global hotkey) or **Ctrl+C** in the client terminal to stop. The model never needs these; if it ever presses Ctrl+F12 itself, the run stops safely.
- **Protocol details:** Key names are case-insensitive and are defined in [action_protocol.py](../../client/lumine2_client/model/action_protocol.py); an invalid action is never partially executed: that step sends no input, and repeated invalid actions trigger a model context reset.

## 3. Manage the Session

A changed system prompt, `POST /reset`, or 10 seconds of inactivity by default starts a new session. The idle timeout is configurable. One request runs at a time; a concurrent request receives **HTTP 409**.

<details>
<summary><strong>API endpoints and request options</strong></summary>

| Endpoint / field | Meaning |
|---|---|
| `POST /v1/chat/completions` | OpenAI-style chat completion; `stream: true` returns SSE after the entire turn has been validated |
| `max_tokens` / `max_completion_tokens` | Output budget; default 512 |
| `action_only` | `true` skips thinking for this request; always on with `--no-reasoning` |
| `include_reasoning_context` | `true` includes the retained reasoning history in the response; reasoning mode only |
| `POST /reset` | Drop the session |
| `GET /health` | Engine, mode, cache and kernel status |

For the rank serving the HTTP API (`tp_rank`), `/health` and the startup log report `gpu` (name), `gpu_device_index` (process-local CUDA or HIP index), `gpu_uuid`, and `gpu_pci_address` (PCI domain, bus and slot). The UUID and PCI address can be `null` when the runtime does not provide them.

</details>
