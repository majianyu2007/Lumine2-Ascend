<h1 align="center">Lumine2 Client</h1>
<p align="center">Game interaction and real-time evaluation on Windows and Linux</p>
<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Overview</a> · <a href="#quick-start">Quick start</a> · <a href="docs/INSTALL.md">Installation</a> · <a href="docs/CONFIGURATION.md">Configuration</a> · <a href="../server/README.md">Server</a></p>

Capture the current game screen, request the next action from the model server, and execute the returned keyboard and mouse input. The game keeps running while inference and execution overlap; each step is logged with its result and timing.

**Requirements:** Windows, or a Linux desktop ([experimental](docs/INSTALL.md#linux)) · Python 3.10+ · An open game · A reachable model server.

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Install&nbsp;Client</strong></a><br><sub>Python&nbsp;environment</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Prepare&nbsp;game</strong></a><br><sub>Server&nbsp;&amp;&nbsp;window</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>Start&nbsp;playing</strong></a><br><sub>Launch&nbsp;&amp;&nbsp;stop</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. Quick Start

<a id="step-1"></a>

### 1.1 Install Client

In **Windows PowerShell**, enter the checkout’s `client/` directory and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Installer steps: **prepare Python → install Client → check the entry point**, with bilingual step comments and progress messages. On Linux, run `bash install.sh` instead and follow the [Linux notes](docs/INSTALL.md#linux).

Continue after `Client installation complete` appears.

<a id="step-2"></a>

### 1.2 Prepare Your Game

Choose a game with an existing system prompt in [prompts/games/](prompts/games/). For another game, first write its `prompts/games/<game>.txt`; see [adding a game](docs/CONFIGURATION.md#prompts) for the format.

Start Server using the [root guide](../README.md#server-setup). Open your game and enter a playable scene. You can save the task and game process name in [config.json](config.json) beforehand.

<a id="step-3"></a>

### 1.3 Start Playing

Return to the same Windows PowerShell terminal and run from `client/`:

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_en" `
  --instruction "Progress through the main storyline" `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

Match the API port to Server in step 2. `--start-delay 5` waits five seconds before control begins; `--max-steps 0` runs until you stop it manually. `--execution-data-path` selects the log file. Use a new filename for each test; reusing one appends records.

**Ready when:** the terminal shows the task and server configuration, and the game starts executing actions.

Client connects to the already-running service specified by `MODEL_API_URL` and loads the Cyberpunk 2077 prompt. Switch to the game window during the countdown; stop with **Ctrl+F12** or **Ctrl+C**. Set tasks and process names in [config.json](config.json), or use `--game`, `--instruction` and `--process-name`.

### Connect to an alternative inference service

Use `--model-api-url` to select a compatible service for one run. The standard setup starts and connects to the official SASH Server. The option accepts a server root, a `/v1` root, or a complete `/v1/chat/completions` or `/chat/completions` URL. This command connects to a compatible local service already running on port 8765.

```powershell
python run.py --game cyberpunk_2077_en --model-api-url http://127.0.0.1:8765
```

The option takes precedence over `MODEL_API_URL` and `MODEL_BASE_URL` for that invocation. The service must provide Lumine actions and expose `/health` and `/reset`. Instant mode sends `action_only`. Reasoning mode also expects `reasoning_context.history`. The service controls sampling and context policy. Use the final service URL because the client treats redirects as errors. [Lumine API](../server/docs/API.md) · [Connection settings](docs/CONFIGURATION.md#connection)

For a separate Linux server, replace `MODEL_API_URL` in the example with `http://<server-address>:<port>/v1/chat/completions`, matching the server port. See [installation](docs/INSTALL.md) for the full workflow and logs, and [connection settings](docs/CONFIGURATION.md#connection) for connection options.

### Optional adaptive movement handoff

The default handoff uses the existing release-key configuration. To continue a held movement while the next action is pending, merge these settings into your game's configuration.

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

Only explicitly profiled `continuous` movement keys can stay held after the last slice. The adaptive timeout defaults to 180 ms and is capped at 250 ms. Replies containing a thought are excluded from the latency estimate and release any continued movement when received. The client logs six-slice completion and the handoff interval separately. [Adaptive handoff settings and log fields](docs/CONFIGURATION.md#adaptive-handoff)

## 2. Find the Details

| Your task | Documentation |
|---|---|
| Install, connect, start and stop | [Five-step installation guide](docs/INSTALL.md) |
| Set the server address, task and keys | [Connection](docs/CONFIGURATION.md#connection) · [Game settings](docs/CONFIGURATION.md#games) |
| Look up all startup options | [Command-line arguments](docs/CONFIGURATION.md#command-line) |
| Understand Reasoning / Instant or add a game | [Modes](docs/CONFIGURATION.md#modes) · [Prompts](docs/CONFIGURATION.md#prompts) |
| Inspect focus handling, retries and logs | [Runtime notes](docs/INSTALL.md#step-4) · [Logs](docs/INSTALL.md#step-5) |

The client reads the operating mode from the server; no extra mode flag is needed. Logs default to `execution_data/` when run from `client/`.

## 3. Source Map

<details>
<summary>Expand directories and module responsibilities</summary>

```text
client/
├── install.ps1       Environment and dependency setup (Windows)
├── install.sh        Environment setup and desktop checks (Linux)
├── lumine2_client/
│   ├── run.py                Real-time evaluation scheduler
│   ├── cli.py                Arguments, prompt assembly, placeholder replacement and startup
│   ├── paths.py              Configuration and resource paths
│   ├── config.py             Read, validate and apply config.json
│   ├── step_log.py           Asynchronous JSONL logging
│   ├── model/
│   │   ├── client.py         HTTP, server validation, history cache and connection cleanup
│   │   ├── inference.py      Frame encoding, single-step inference, results and interruptions
│   │   ├── interruptible.py  Interruptible client wrapper; resets once at startup
│   │   └── action_protocol.py  Action parsing, mouse splitting, key mapping and timing constants
│   └── env/
│       ├── game_env.py         Gymnasium wrapper: capture, focus and timed action execution
│       ├── stop_hotkey.py      Ctrl+F12 and the shared stop event
│       ├── windows_desktop.py  Windows: capture, window focus and key state
│       ├── windows_input.py    Windows: keyboard, mouse buttons, relative movement and scrolling
│       ├── linux_desktop.py    Linux: window focus, key state and backend entry points
│       ├── linux_input.py      Linux: uinput virtual keyboard and mouse
│       ├── linux_capture.py    Linux: portal/PipeWire and X11 capture through GStreamer
│       └── linux_x11.py        Linux: X11/XWayland window lookup through libX11
├── prompts/          Game prompts and mode endings
├── config.json       User configuration
├── docs/             Installation and configuration
├── tests/            Package and installer tests
└── run.py            Python command-line entry
```

Dependencies flow from `run` → `cli` → `config` / `model` / `env`. `lumine2_client/model/action_protocol.py` is shared by `run`, `cli`, `config` and `model`, and defines the prompt-aligned `OBS_FPS`, `ACTION_FPS` and `NUM_CHUNK` timing constants. `env` does not depend on the other project modules; `env/__init__.py` selects the Windows or Linux backend. `game_env.py` includes the high-precision `ActionTimer`.

After restructuring the package or changing its command entry point, rerun `python -m pip install -e .`.

</details>

## 4. License

Original Lumine 2 code and documentation are licensed under the [Apache License 2.0](../LICENSE). Third-party dependencies retain their respective licenses and copyright notices.
