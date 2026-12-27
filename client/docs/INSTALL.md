<h1 align="center">Client Installation Guide</h1>
<p align="center">From dependency setup to running your game, in five steps.</p>
<p align="center"><strong>English</strong> · <a href="INSTALL.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../../README.md#quick-start">Quick start</a> · <a href="../README.md">Client</a> · <a href="CONFIGURATION.md">Configuration</a> · <a href="../../server/docs/INSTALL.md">Server installation</a></p>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="20%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Install</strong></a><br><sub>Python</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Connect</strong></a><br><sub>HTTP</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>Configure</strong></a><br><sub>Config</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>04</sub><br><a href="#step-4"><strong>Run</strong></a><br><sub>Game</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>05</sub><br><a href="#step-5"><strong>Stop</strong></a><br><sub>JSONL</sub></p></td>
  </tr>
</table>

> Run these commands from `client/` on Windows with Python 3.10+. By default, start Server in WSL2 on this same PC using the [server guide](../../server/docs/INSTALL.md); run the game and Client on Windows. For a Linux desktop, see [Linux (experimental)](#linux).

<a id="step-1"></a>

## 1. Install

Run the installer in Windows PowerShell to prepare Python and the client dependencies:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

> **Completion check**
>
> Help lists `--game` and other options, followed by `Client installation complete`.

<details>
<summary>Notes: installation and capture</summary>

The installer uses [uv](https://docs.astral.sh/uv/getting-started/installation/) to prepare Python 3.13 and a Windows environment in `client/.venv`. It reuses an existing valid Windows Python 3.10+ environment. A failed installation command stops the script immediately. Alternatively, prepare your own Python environment and install manually:

```powershell
python --version
python -m pip install -e .
lumine2-client --help
```

This installs `lumine2-client`. Reinstall with `python -m pip install -e .` after changing the package structure or command entry point.

Screen capture uses Windows Graphics Capture (WGC) exclusively; there is no capture-backend option. Open the game manually before starting the client.

Source and editable installs read default configuration and prompts from the checkout, even from another working directory. A standalone wheel includes prompts; provide `config.json` in your working directory or select it with `--config`.

</details>

<a id="step-2"></a>

## 2. Connect

Connect to the server running on this same PC:

```powershell
$env:MODEL_BASE_URL="http://localhost:8000"
Invoke-RestMethod "$env:MODEL_BASE_URL/health"
```

> **Completion check**
>
> The response reports server status, including `reasoning` and `action_window_frames`.

For a separate host, change the server address. See [configuration A](CONFIGURATION.md#connection) for environment variables, `.env` and connection troubleshooting.

<details>
<summary>Notes: server modes and idle timeout</summary>

In local WSL2, complete [server installation](../../server/docs/INSTALL.md), set `MODEL_PATH`, and enter `server/`. The launcher listens on port 8000 by default. Choose one mode:

```bash
# Reasoning mode: defaults to --action-window-frames 120 --force-thinking-steps 120
bash start.sh --reasoning --reasoning-history-rounds 15 --idle-reset-secs 3600

# Instant mode
bash start.sh --no-reasoning --action-window-frames 135 --idle-reset-secs 3600
```

The server's default idle timeout is 10 seconds. Switching away from the game can exceed it and clear history, so 3600 seconds is recommended for evaluation sessions.

</details>

<a id="step-3"></a>

## 3. Configure

Open [config.json](../config.json) and confirm the task. To focus the game automatically, set `process_name` to its actual executable name; omit it for manual focus.

Game names match filenames in `prompts/games/` without `.txt`. Omit `--game` at startup to choose interactively.

> **Completion check**
>
> The game is selected and its instruction and process name match your setup.

See [configuration B](CONFIGURATION.md#games) for fields, precedence and batch-handoff keys.

<a id="step-4"></a>

## 4. Run

For Cyberpunk 2077, open the game and enter a playable scene, then run:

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

Switch to the game during the countdown; with a process name configured, the client attempts automatic focus. With your own Python environment activated, `python run.py` and `python -m lumine2_client` accept the same arguments.

> **Completion check**
>
> The terminal reports the effective task and server settings, and the game starts receiving actions with per-step logs.

See [configuration C](CONFIGURATION.md#command-line) for startup arguments.

<details>
<summary>Notes: focus, retries and shutdown</summary>

1. Startup prints the effective instruction, handoff keys, prompt files and log path so you can confirm the selected configuration.
2. The client connects to the server and checks its configuration, failing immediately if it does not meet the requirements.
3. After the `--start-delay` countdown, a configured process name is used to focus the game. If automatic focus fails, you have 10 seconds to switch manually. Without a process name, switch during the countdown; the foreground window at its end becomes the game window.
4. Evaluation starts. If the game loses focus, all keys are released and input pauses; switching back within 10 seconds resumes execution, otherwise the client exits. During injected input, the client makes a best-effort attempt to keep the cursor inside the game's visible client area (including a scoped `ClipCursor` during relative moves on Windows); set `POINTER_CONFINE=0` to disable. Transient network/server failures—including timeouts, HTTP 5xx and HTTP 409 when the inference slot is busy—and parsing failures trigger retries with backoff. After five consecutive invalid actions, the client calls `/reset` to clear server context and recover.
5. Press Ctrl+F12 or Ctrl+C to stop. Normal stops and error exits release model-controlled keys. An unfinished HTTP request is allowed to return or time out in the background before its connection closes; stopping does not wait for it.

</details>

<a id="step-5"></a>

## 5. Stop & Logs

Press **Ctrl+F12** or **Ctrl+C** to stop. The client releases model-controlled keys.

Run logs are saved under `execution_data/` by default, with server settings in the accompanying `.server.jsonl` file.

> **Completion check**
>
> Control has stopped, and `execution_data/` contains the JSONL run log and its `.server.jsonl` configuration record.

<details>
<summary>Notes: log format and timestamps</summary>

Each step writes a JSONL record, by default under `execution_data/`. Server configuration is saved beside the log in a `.server.jsonl` file. Human-readable timestamps use the runtime machine's local timezone and include the UTC offset, for example `2026-11-29T15:36:38.443+08:00`. `log_timezone` records that offset; `*_at_unix` fields are timezone-independent Unix timestamps.

</details>

<a id="linux"></a>

## Linux (experimental)

The client also runs on Linux desktops such as CachyOS and Bazzite, for games started through Proton/Wine or natively. Steps 2–5 above apply unchanged; installation and the points below differ. The Linux backend is new: please report what works and what does not on your system.

**Requirements:** a regular desktop session (KDE Plasma, GNOME and others, Wayland or X11) · GStreamer · write access to `/dev/uinput` · Python 3.10+. Steam Gaming Mode (the gamescope session) is not supported; use Desktop Mode.

### Install

```bash
cd client
bash install.sh
```

The installer prepares `client/.venv` like `install.ps1`, then checks screen capture and input access and prints what is missing. It does not change system packages or permissions.

> **Completion check**
>
> `Client installation complete` appears without desktop warnings.

<details>
<summary>Notes: GStreamer packages and input permission</summary>

Screen capture runs `gst-launch-1.0` with the base and good plugins; a Wayland session also needs the PipeWire plugin (`pipewiresrc`) and an `xdg-desktop-portal` backend with screen sharing, which KDE Plasma and GNOME include.

| Distribution | Install if reported missing |
|---|---|
| CachyOS / Arch | `sudo pacman -S --needed gstreamer gst-plugins-base gst-plugins-good gst-plugin-pipewire` |
| Bazzite / Fedora Atomic | `rpm-ostree install gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer`, then reboot |
| Fedora | `sudo dnf install gstreamer1 gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer` |
| Debian / Ubuntu | `sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-pipewire` |

Keyboard and mouse input goes through a virtual device named `Lumine2 virtual input`, created with `/dev/uinput`. Systems with Steam's udev rules usually grant the logged-in user access already. Otherwise add a rule:

```bash
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-lumine2-uinput.rules
sudo modprobe uinput && sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
```

This lets every program of the logged-in user create input devices, which is one more reason to follow the [host safety advice](../../README.md#safety--responsible-use).

</details>

### Compatibility notes

- **KDE Plasma:** KWin capture is used directly; it does not show the portal dialog. Tested on Plasma 6. Where KWin does not hand out frames to the client, the client says so and uses the portal; set `CAPTURE_BACKEND=portal` to always use it. This API does not ask for consent; use it only on a trusted desktop.
- **GNOME (Ubuntu 22.04/24.04):** uses the portal; install `gstreamer1.0-pipewire` and `xdg-desktop-portal-gnome`. Focus is tracked through XWayland; native Wayland games cannot be tracked. Mutter may ignore `XWarpPointer`; if the pointer confinement warning appears, set `POINTER_CONFINE=0` or disable the screen-edge hot corner.
- **Fedora / Bazzite:** install `pipewire-gstreamer` (or the `rpm-ostree` equivalent). Flatpak Steam runs games in its own process namespace, so use manual focus instead of `process_name`.
- **X11:** captures through `ximagesrc`; `--monitor-index` selects the monitor.
- **NixOS:** not supported out of the box; `ctypes` needs the X11/GStreamer libraries on the loader path, so use a wrapper at your own risk.
- **Steam Gaming Mode / gamescope:** not supported; use Desktop Mode and an X11/XWayland game window.
- **FPS / pointer lock:** set `POINTER_CONFINE=0` if the game needs the pointer outside the selected window.

### Run

Open the game, enter a playable scene, then run from `client/`:

```bash
export MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
./.venv/bin/python run.py \
  --process-name "Cyberpunk2077.exe" \
  --game "cyberpunk_2077_en" \
  --instruction "Progress through the main storyline" \
  --start-delay 5 \
  --max-steps 0 \
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

For a Proton/Wine game, `--process-name` is the same Windows executable name as on Windows; for a native game it is the name of its binary.

### Differences from Windows

| Topic | Linux behavior |
|---|---|
| Screen capture | **KDE Plasma:** captures the monitor that contains the selected game window through `org.kde.KWin.ScreenShot2`, and follows the window if it moves to another monitor; no screen-sharing dialog appears and `--monitor-index` has no effect. If KWin refuses, the portal is used as on other Wayland desktops. Set `CAPTURE_BACKEND=portal` to force the portal instead. This screenshot API does not ask for consent, so use it only on a trusted desktop. **Other Wayland desktops:** before the countdown, the desktop asks which monitor to share; select the one showing the game. The choice is remembered in `~/.local/state/lumine2-client/`, and `--monitor-index` has no effect. To change it later, remove `~/.local/state/lumine2-client/screencast-restore-token` before starting. A monitor capture includes every window on it, so keep the client terminal and other windows off that monitor or minimize them. **X11:** the X server is captured directly and `--monitor-index` selects the monitor, primary first. |
| Focus | Focus is tracked for X11 and XWayland windows, which covers Proton/Wine games by default. A native Wayland window, including a nested gamescope, cannot be tracked: the client then refuses to start, because input would keep going to whichever window is in front. Set `LUMINE_ALLOW_UNTRACKED_FOCUS=1` to run anyway under supervision. |
| Pointer | Linux warps the pointer via X11 (which also avoids KDE screen-edge hot corners; Wayland compositors such as Mutter may ignore `XWarpPointer`), whereas Windows clamps to the visible client area and applies a scoped `ClipCursor` during injected relative movement. Both platforms support `POINTER_CONFINE=0` to disable. |
| Stopping | **Ctrl+C** in the client terminal always works. **Ctrl+F12** works while an X11/XWayland window such as the game has focus. It works in every window if your user may read keyboard devices (the `input` group); startup prints which case applies. |
| Recommended settings | 1080p and 100% display scaling, as on Windows. Instead of disabling "Enhance pointer precision", set the pointer acceleration profile to **flat** with default speed. The virtual mouse appears in the desktop's mouse settings as `Lumine2 virtual input` while the client is running. |

<details>
<summary>Notes: process names, the stop hotkey and known limits</summary>

- **Process names:** the kernel shortens process names to 15 characters, so `ps` shows `Cyberpunk2077.e`; keep the full executable name in `config.json`. Windows that do not publish `_NET_WM_PID` are matched by `WM_CLASS` or their exact title instead. If the game window is still not found (for example with Flatpak Steam, whose games run in their own process namespace), remove `process_name` for that game from `config.json` and switch to the game during the countdown.
- **Ctrl+F12 everywhere:** `sudo usermod -aG input "$USER"`, then log in again. On Fedora Atomic systems such as Bazzite, first run `grep -E '^input:' /usr/lib/group | sudo tee -a /etc/group`. Members of this group can read all keyboard input, so decide whether that fits your machine.
- **Display scaling:** with scaling other than 100%, the captured monitor is resized to its logical size before the usual resize to 1280×720. If the desktop does not report the monitor size, the picture is fitted into a 1920×1080 frame with black borders; it is never stretched.
- **Screen sharing (portal):** stopping the share from the desktop's indicator ends capture, and the client exits with a capture error. KDE Plasma's direct KWin backend has no share indicator and no consent dialog.

</details>

## If a Step Fails

| Step | Problem | What to check |
|:---:|---|---|
| [01](#step-1) | Installation stops | Read the last error, fix it and rerun `install.ps1`; see this step's notes for manual installation |
| [02](#step-2) | Connection failure | Confirm Server is running and the address and port match; see [connection troubleshooting](CONFIGURATION.md#connection) |
| [04](#step-4) | Game is not focused | Check `process_name` or switch to the game manually during the countdown |
| [05](#step-5) | Run logs not found | Check the log path printed at startup; logs and server settings default to `execution_data/` |
| [Linux](#linux) | Capture or input does not start | Rerun `install.sh` and resolve its desktop warnings; the error names the missing GStreamer part or the `/dev/uinput` permission |
