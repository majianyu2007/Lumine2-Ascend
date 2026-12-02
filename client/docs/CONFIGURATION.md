<h1 align="center">Client Configuration</h1>
<p align="center">Connection, game settings, command line and prompts</p>
<p align="center"><strong>English</strong> · <a href="CONFIGURATION.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Client</a> · <a href="INSTALL.md">Installation</a></p>

[A. Connection](#connection) · [B. Game settings](#games) · [C. Command line](#command-line) · [D. Modes](#modes) · [E. Prompts](#prompts)

<a id="connection"></a>

## A. Connection

The default address is `http://localhost:8000` on the same PC: the game and Client run on Windows, and Server runs in local WSL2. Windows can reach WSL2 networking applications through `localhost`; see [Microsoft's WSL networking guide](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost).

<details>
<summary>Remote hosts and connection troubleshooting</summary>

- **Separate GPU host:** set `MODEL_BASE_URL` to `http://<server-address>:8000` and make sure its listening port is reachable from the client.
- **Local connection fails:** first run `curl -s http://localhost:8000/health` inside WSL2 to confirm readiness, then check the same URL from Windows. For WSL networking issues, use the official guide above to check localhost forwarding or connect through the WSL instance address.
- **Existing settings:** `MODEL_API_URL` overrides `MODEL_BASE_URL`. Update or remove an old full API URL when switching deployments.

</details>

The client reads connection settings from environment variables. It also loads `.env` from `client/` and the current working directory; existing environment variables take precedence.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">Environment variable</th>
    <th width="50%" align="left">Meaning</th>
    <th width="24%" align="left">Default</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Server base URL</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>http:/<wbr>/<wbr>localhost:8000</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Full <code>/<wbr>v1/<wbr>chat/<wbr>completions</code> URL; overrides <code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Unset</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>NAME</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Model name</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>Lumine2</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>KEY</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">API key</td>
      <td valign="top" style="overflow-wrap: anywhere;">Unset</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>MAX_<wbr>TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Maximum generated tokens per request</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>512</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>TIMEOUT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Request timeout in seconds</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>60</code></td>
    </tr>
  </tbody>
</table>

Temperature and top-p are configured on the server; the client does not send sampling parameters. The service must expose `/health`, `/reset` and `/v1/chat/completions`, with context and reasoning settings reported by `/health`.

<a id="games"></a>

## B. Game Settings

The configuration file is required. It defaults to `config.json` in `client/`; use `--config` to select another path. Defaults for these configuration fields live in that file rather than being built into the code.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="30%" align="left">Field</th>
    <th width="22%" align="left">Location</th>
    <th width="48%" align="left">Meaning</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Top level only, required</td>
      <td valign="top" style="overflow-wrap: anywhere;">Default task objective, substituted for <code>&lt;instruction&gt;</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Per-game objective; overrides <code>default_<wbr>instruction</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Top level only, required</td>
      <td valign="top" style="overflow-wrap: anywhere;">Keys released immediately during a batch handoff</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Replaces the entire default handoff-key list for that game</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Executable name for automatic window focus; omit to switch manually</td>
    </tr>
  </tbody>
</table>

Precedence is **CLI arguments** (`--instruction`, `--process-name`) **> per-game settings > top-level settings**. The `games` object is optional. Its keys must exactly match prompt filenames in `prompts/games/` without `.txt`, including the `_cn` / `_en` suffix; the English version is a separate game entry. Unmatched names produce a warning, and the game uses the top-level defaults.

`process_name` is the executable name shown in Task Manager's Details tab. It can differ between releases: the Chinese Genshin Impact client uses `YuanShen.exe`, while the international client uses `GenshinImpact.exe`. If a process name is configured, the game must already be running; otherwise startup fails because no matching window is found.

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "games": {
    "genshin_impact_cn": {"instruction": "推进游戏主线剧情，逐步探索和解锁地图"},
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe"},
    "my_game_en": {"handoff_release_keys": ["Up", "Down", "Left", "Right"]}
  }
}
```

**Batch-handoff keys** (`default_handoff_release_keys` / `handoff_release_keys`): if an action batch finishes while the next batch is still being inferred, these keys are released immediately. Movement keys are typical choices to prevent continued movement. Other held keys remain pressed for up to another 100 ms while awaiting the next batch. If the next batch is already ready, no keys are released early.

Key names follow `FORMAT_MAPPING` in `lumine2_client/model/action_protocol.py` and are case-insensitive, for example `Up`, `Shift`, `Space` and `LB`. Unknown settings, incorrect types and unsupported key names cause startup errors.

<a id="command-line"></a>

## C. Command-Line Arguments

`lumine2-client`, `python run.py` and `python -m lumine2_client` accept the same arguments. Every argument is optional:

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">Argument</th>
    <th width="50%" align="left">Meaning</th>
    <th width="24%" align="left">Default</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Prompt filename under <code>prompts/<wbr>games/<wbr></code>, without <code>.txt</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Choose interactively from the available games</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Task instruction; overrides <code>config.json</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Read from <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Game executable name, such as <code>GTA5.exe</code>, for automatic window focus; overrides <code>process_<wbr>name</code> in the config</td>
      <td valign="top" style="overflow-wrap: anywhere;">Read from <code>config.json</code>; if absent, switch to the game manually</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--start-delay</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Seconds to wait before controlling the game</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>5</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--monitor-index</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Display to capture, numbered from 1</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--max-steps</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Maximum inference steps; 0 runs continuously</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--execution-data-path</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">JSONL log path</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>execution_<wbr>data/<wbr>general_<wbr>game_<wbr>async_<wbr>&lt;timestamp&gt;.jsonl</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--config</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Configuration file path</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>client/<wbr>config.json</code></td>
    </tr>
  </tbody>
</table>

Capture covers an entire display, not a single window. With multiple displays, use `--monitor-index` to select the one containing the game. Windows determines the numbering; display 1 is usually the primary display.

<a id="modes"></a>

## D. Operating Modes

The server's `/health` response selects the mode through its `reasoning` field, controlled by `--reasoning` / `--no-reasoning`. No client-side mode flag is needed.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="28%" align="left">Server mode</th>
    <th width="22%" align="left">Client mode</th>
    <th width="50%" align="left">Prompt ending</th>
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

Adaptive Thinking produces thoughts and actions when replanning is needed, and actions only otherwise. The server retains the latest `reasoning_history_rounds` thoughts. By default, `force_thinking_steps` and `action_window_frames` are both 120: after 119 frames without a thought, frame 120 forces one and clears all action frames, producing a sawtooth reset. If forced thinking is disabled (`--force-thinking-steps -1`) or its interval exceeds the action window, excess frames slide out; any new thought clears the action frames. Responses must include `reasoning_context`.

**Instant**

Instant produces actions only, with no retained thought history. The server keeps the latest `action_window_frames` frames and evicts the oldest when full. Requests carry `action_only: true`; the server blocks thought markers during decoding.

Both modes require `/health` to provide `reasoning`, `force_thinking_steps`, `action_window_frames` and `max_len`. Reasoning mode additionally requires `reasoning_history_rounds`. Invalid server configuration causes an error at startup.

<a id="prompts"></a>

## E. Prompts and New Games

The system prompt has two parts:

- `prompts/games/<game>.txt` is shared by both modes and contains the mode description, output format, controls, and gameplay instructions (ending before the `**Operating Mode**` / `**运行模式**` section). Built-in prompts follow the `<game>_en.txt` / `<game>_cn.txt` convention (e.g., `cyberpunk_2077_en.txt`, `genshin_impact_cn.txt`, `spider_man_2_en.txt`).
- `prompts/modes/<mode>.txt` supplies the mode-specific ending: operating mode, objective, and—for Adaptive Thinking (`reasoning`)—history instructions. Prompts ending in `_en` automatically pair with `<mode>.en.txt`.

After joining them, `<instruction>` is replaced with the task objective and `<history_rounds>` with the server's `reasoning_history_rounds`.

**Adding or customizing prompts:** To add a new game, copy an existing file in `prompts/games/` to `prompts/games/<game>_en.txt` (or `_cn.txt`) and adapt its controls and gameplay section. We recommend matching the system prompt language to the game's in-game language. You can also freely customize or expand any system prompt—for example, by adding game-specific knowledge, mechanics, tips, or strategies—to steer the agent's behavior and improve its performance.
