<h1 align="center">Lumine2-Ascend: Huawei Ascend 910 Port of Lumine 2</h1>

<p align="center">
  <a href="https://www.lumine2-ai.org/"><img src="https://img.shields.io/badge/Upstream_Project-0077ff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Model-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Model Weights"></a>
  <a href="server/docs/ASCEND910.zh-CN.md"><img src="https://img.shields.io/badge/Ascend_910_Guide-e60012?style=for-the-badge" alt="Ascend 910 Guide"></a>
  <a href="https://arxiv.org/abs/2612.02332"><img src="https://img.shields.io/badge/Technical_Report-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Technical Report"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="server/docs/ASCEND910.zh-CN.md">昇腾 910 移植指南</a></p>

> **Huawei Ascend 910 (`d801` / `dav-c100`, 32 GB HBM) Multi-NPU Native Port (`TP=1 / 2 / 4`)**
>
> **Lumine2-Ascend** ports the [Lumine 2](https://github.com/LumineResearch/Lumine2) SASH real-time serving engine (`server/`) to run natively on **1 / 2 / 4 × 1st-gen Huawei Ascend 910 NPUs** (CANN 8.0.0 + Python 3.10 + `torch==2.4.0` + `torch-npu==2.4.0.post2`, zero CUDA / Triton / `transformers 5.x` dependencies), synced with the latest upstream `vision_preprocess.py`, `sash.bench`, and Windows `client/`, and 100% compatible with official `LumineResearch/Lumine2` weights.
>
> - **Tier 6 Engineering (22 Custom Ascend C `dav-c100` Kernels + C++ Multi-Thread Direct PCIe P2P Engine):** Unified extension (`_lumine_ascendc*.so`) with zero HBM retention leak and dynamic `rtGetAiCoreCount()` dispatch:
>   - **Native FP16 Cube GEMM & W8A8 Cube (`fp16_gemm_kernels.cpp`, `w8a8_kernels.cpp`):** Hardware `Mmad<float, half, half>` FP16 Cube GEMM (Decode **1,078–1,430 GB/s**, Prefill **1.35×–2.0×** vs. `torch_npu` FRACTAL_NZ, **`max_diff=0.000000`**) plus INT8×INT8 W8A8 Cube GEMM (`Mmad<int32_t, int8_t, int8_t>`, up to **1,020 GB/s** decode / **285 TOPS** prefill).
>   - **C++ Direct PCIe P2P Tensor Parallelism (`tp_engine.cpp`):** Single-process multi-thread **`TpEngine` (LLM `TP=1/2/4`)** and **`VitTpEngine` (ViT `TP=1/2`)** running 100% on pure ACL streams with fused AllReduce+Residual+RMSNorm / AllReduce+Residual+Bias+FP32-LayerNorm and pure-ACL KV spinback (`k_cache_spinback_kernel`).
>   - **Attention, Vision & GDN Kernels:** Fused **ViT FlashAttention-2 + 2D RoPE** (27 blocks in **`82.5–86.5 ms`** at `ViT TP=2`), **GQA Prefill FA2** with fused FP32 `* sigmoid(gate)`, parameterized **GQA Split-KV FlashDecoding** (`kv_h=4/2/1`), **GDN Prefill 3-Stage Chunked WY** (`TP=4 HV=8` aligned), **GDN T=4 UB-resident Decode**, single-pass **Causal Conv1d Prefill + SiLU** (`max_diff=0.000000`), and fused **QK-Norm + M-RoPE + BNSD KV-Write**.
> - **Measured on 4× Ascend 910 (`d801`, `TP=4` Full FP16, zero quantization loss, `cos=0.999991`, 720p Genshin Impact CN):**
>   - **64K E2E (`test_npu_e2e.py`):** Warm Prefill **`213.6–218.9 ms`**, 3-step MTP Decode **`60.5–62.7 ms` (`20.6 ms/step`)**, NPU wall **`275.1–281.3 ms` (3.6 Hz)**, Server `total_ms` **`337.3–349.9 ms`**, Client HTTP avg **`359.9 ms` (~2.8 Hz, `2.7×` faster than initial FP16 port)**; Thinking **`36.8 ms/step`** (`1.47 s`), SASH compaction **`167.6 ms`**, peak HBM **`9.32 GiB`** (`9.16 / 4.26 / 3.81 / 3.81 GiB`), 0 grammar retries.
>   - **128K `sash.bench --smoke` (`MAX_LEN=131072`):** Peak HBM **`10.06 / 32.00 GiB`**, `Golden First-Token = PASS` (`cos=0.999052, top1=True, top5=1.00`), `Zero-JIT = PASS`; Action E2E p50 **`372.0 ms` (1K) / `361.6 ms` (32K) / `438.7 ms` (120K)**; Reasoning **`10.68–13.07 ms/tok` (76–94 tok/s)**.
>   - **Live *Genshin Impact* Gameplay Verification (347 continuous steps, KV `3.2K→56.6K`, 0 errors / 0 grammar retries):** Warm Action pure NPU **`269.8 ms` min / `350.7 ms` p50**, Server **`411.2 ms` p50** (incl. ~53 ms CPU JPEG decode); 13 live Adaptive Thinking turns averaged **`858.1 ms` (<1 s)**, autonomously opening the map (`M`), clicking the Dragonspine waypoint to teleport, exploring camps, and navigating cliffs/enemies.
> - **Quick Start (Ascend 910):** `cd server && bash install_npu.sh && MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ./start_npu.sh` (set `TP_SIZE=1`, `2`, or `4`). See full details and 6-config benchmarks in [server/docs/ASCEND910.zh-CN.md](server/docs/ASCEND910.zh-CN.md).

---

<p align="center">
  <a href="docs/teaser.jpg"><img src="docs/teaser.jpg" width="100%" alt="Lumine 2: real-time generalist agent completing full-length AAA games"></a>
</p>

**Lumine 2** is an open-source generalist game agent that watches the screen, plays with a keyboard and mouse, and thinks adaptively when needed just like a human. It completes full-length modern AAA games in real time and plays games it never saw during training. Built on **Qwen3.5-9B**, it observes 720p gameplay at 5 Hz and outputs keyboard and mouse actions at 30 Hz, using **SASH** two-timescale memory to combine the last 24 seconds of frames with thoughts from minutes ago. Powered by our custom real-time serving engine, it runs smoothly alongside the game on a **single RTX 5090 D v2** GPU.

<a id="overview"></a>
<a id="highlights"></a>

## Overview

- **First Agent to Complete Full AAA Main Storylines:** Completes the entire main storylines of *Cyberpunk 2077* (**23.7 h**, faster than the average human player) and *Marvel’s Spider-Man 2* (**~23 h**) autonomously from start to finish. Starting from a fresh account, it completes the Mondstadt storyline of *Genshin Impact* in **14.3 h** (Adventure Rank 19) and levels a new *World of Warcraft* character to **Level 31 in 21 h**.
- **Zero-Shot Cross-Game Generalization:** Finishes the main storyline of the *Cyberpunk 2077: Phantom Liberty* expansion without having seen it during training. Across **35 evaluated games** (including **14 unseen titles** such as *Honkai: Star Rail* and *Phantom Blade Zero*), Lumine 2 sustains hours of progression.
- **Runs on a Single Consumer GPU:** Runs stably in real time (5 Hz observation, 30 Hz actions within a 200 ms budget) on a **single RTX 5090 D v2 (24 GB)** shared with the game itself, peaking at **14.1 GB VRAM** and averaging **136 ms** per action turn while co-running *Genshin Impact*.
- **Two-Timescale Memory & Dual Modes:** [SASH](server/docs/ARCHITECTURE.md) maintains up to **24 s of recent frames** and **15 reasoning episodes** spanning minutes within a 128K context window. Supports both **Adaptive Thinking** (thinks when needed before acting) and **Instant** (action-only) modes.
- **Fully Open Foundation:** Releases the inference engine (`server/`), real-time evaluation client for Windows and, experimentally, Linux (`client/`), **8,788 hours** of [gameplay data](https://huggingface.co/datasets/LumineResearch/Lumine2-data) across **134 games**, and two sets of model weights, [Lumine2](https://huggingface.co/LumineResearch/Lumine2) and [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN).

## Components & System Requirements

<table align="center" width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <h3 align="center">Lumine 2 Server</h3>
      <p align="center">Real-time FP8 serving engine<br>SASH context management · OpenAI API<br><sub>Linux / WSL2 / Native Windows · Python 3.13</sub></p>
      <p align="center"><a href="server/README.md">Overview</a> · <a href="server/docs/INSTALL.md">Installation</a> · <a href="server/docs/API.md">API</a></p>
    </td>
    <td width="50%" align="center" valign="top">
      <h3 align="center">Lumine 2 Client</h3>
      <p align="center">Screen capture &amp; OS-level input<br>Editable game prompts<br><sub>Windows · Linux (experimental) · Python 3.10+</sub></p>
      <p align="center"><a href="client/README.md">Overview</a> · <a href="client/docs/INSTALL.md">Installation</a> · <a href="client/docs/CONFIGURATION.md">Configuration</a></p>
    </td>
  </tr>
</table>

| Component | OS | Python | Hardware & Runtime |
|---|---|---|---|
| **Server** (`server/`) | Linux `x86_64` (Ubuntu 22.04/24.04 or WSL2), or [Native Windows `x64`](server/docs/INSTALL.md#native-windows) (zero C++ build) | 3.13 | NVIDIA **RTX 50-series (SM120)**, **H100 (SM90)**, or **RTX 40-series (SM89)**; Linux/WSL2 needs CUDA **13.0 / 13.3** (not needed on native Windows); ≥16 GB VRAM (24 GB+ recommended). |
| **Client** (`client/`) | Windows 10 / 11; Linux desktop ([experimental](client/docs/INSTALL.md#linux)) | 3.10+ | Running PC game + reachable Server (`localhost` via native Windows, WSL2 or Linux, or a remote Linux host). |

**Real-Time Inference Speed & VRAM** (one new frame every 200 ms; routine actions must respond within **200 ms**):

| Deployment Tier | Full-Context Step Time | Speedup vs. Baseline | Peak VRAM / HBM | Live Gameplay Experience |
|---|---:|---:|---:|---|
| **Local 1× RTX 5090 D v2 (24 GB)** | 156 ms | 4.79× | 14.1 GB | Game and model on one GPU, playing while inferring: **136 ms** avg per step, **99.6%** of actions respond within 200 ms |
| **Remote 1× H100 (TP=1)** | 100 ms | 5.55× | 14.2 GB | Game on PC, model deployed remotely: **77–100 ms** per step (+~7 ms network), smooth real-time play |
| **Remote 2× H100 (TP=2)** | 73 ms | 7.59× | 9.0 GB / GPU | Game on PC, model across 2 remote GPUs: **69–73 ms** per step, **100%** of actions respond within 200 ms |
| **Remote 4× Ascend 910 `d801` (TP=4, Full FP16)** | 275 ms NPU / 360 ms E2E | **2.72×** *(vs. NPU baseline)* | 9.3 GiB *(64K)* / 10.1 GiB *(128K)* | 1st-gen 2019 NPU (`TpEngine` PCIe P2P, zero quantization loss `cos=0.999991`): **275 ms** NPU (3.6 Hz) / **360 ms** HTTP (~2.8 Hz, ~61 ms CPU JPEG decode); fits **128K** easily |
| **Remote 2× Ascend 910 `d801` (TP=2, Full FP16)** | 300 ms NPU / 385 ms E2E | **2.55×** *(vs. NPU baseline)* | 13.2 GiB *(64K)* | 2-card Direct PCIe P2P + ViT TP=2: **300 ms** NPU / **384.5 ms** HTTP (~2.6 Hz), thinking **1.39 s** |
| **Remote 1× Ascend 910 `d801` (TP=1, W8A8 / FP16)** | 354–449 ms / 403–489 ms | **2.18× / 2.00×** *(vs. NPU baseline)* | 15.9 / 21.0 GiB *(64K)* | Single-card C++ `TpEngine` + 22 Ascend C kernels (~2.0–2.5 Hz) |

<a id="quick-start"></a>

## Quick Start

<a id="native-windows-server"></a>
<a id="remote-server"></a>

**Choose your setup.** The steps below describe the default: one Windows PC with Server in WSL2. For another setup, follow its row.

| Setup | Server | Client | Status | Steps |
|---|---|---|---|---|
| One Windows PC (default) | WSL2 | Windows | Supported | Steps 1–3 below |
| One Windows PC, no WSL2 | Native Windows | Windows | Not yet fully tested across different hardware; if you run into problems, use the default setup | [Native Windows installation](server/docs/INSTALL.md#native-windows) instead of step 2 |
| Windows PC + separate Linux GPU host (LAN or remote) | Linux, no WSL2 | Windows | Supported | Step 2 on the Linux host and step 3 on Windows with the host's address in `MODEL_API_URL`; see [deployment options](server/README.md#deployment) and [connection settings](client/docs/CONFIGURATION.md#connection) |
| Linux desktop | Linux, local or remote | Linux (Wayland / X11) | Experimental | Follow the [Linux guide](client/docs/INSTALL.md#linux) instead of step 3. For a remote server, replace `127.0.0.1` in `MODEL_API_URL` with the server's IP address or hostname. |

On a single **RTX 5090 D v2 Windows PC**, the game and Client run natively on Windows while Server runs in WSL2. **Install once, then start Server and launch Client with Python.**

<a id="prepare"></a>

### 1. Clone and Prepare

With Git installed, open **Windows PowerShell** in your preferred parent directory and clone the repository:

```powershell
git clone https://github.com/LumineResearch/Lumine2.git
cd Lumine2
```

- **GPU driver:** Install an [NVIDIA Windows driver with CUDA on WSL support](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Do **not** install a Linux GPU driver inside WSL2. When running on one PC, the game and Server share VRAM; see [environment and VRAM notes](server/docs/INSTALL.md#step-1).
- **Model weights:** Download [Lumine2](https://huggingface.co/LumineResearch/Lumine2) or [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) from Hugging Face and enter its directory when installing Server. Lumine2 is the model in the technical report (all reported results come from it) and usually thinks in Chinese, even in games with an English UI. Lumine2-EN uses the same recipe and data with a higher share of English: with an English system prompt and English HUD, it thinks in English. It has not been as thoroughly evaluated as Lumine2 and is recommended for English-speaking users. Both share the same Server and Client. For example, with the Hugging Face CLI (requires `huggingface_hub`): `hf download LumineResearch/Lumine2-EN --local-dir ~/models/Lumine2-EN`.
- **WSL2 (default setup only):** Run in **Windows PowerShell as administrator** (skip if Ubuntu 24.04 already runs under WSL2):

```powershell
wsl --install -d Ubuntu-24.04
```

Restart if prompted, open **Ubuntu 24.04**, and set up its username and password. For custom WSL storage locations or migration, see [paths and storage](server/docs/INSTALL.md#storage).

<a id="install"></a>
<a id="server-setup"></a>

### 2. Install and Start Server

In the **WSL2 Ubuntu terminal**, navigate to the checkout’s `server/` directory (on a separate Linux GPU host, run directly in its `server/` directory):

```bash
# Install the environment once (you will be prompted for the local model path)
bash install.sh

# Start the server (default: Adaptive Thinking mode, port 8000)
bash start.sh --idle-reset-secs 3600
```

Wait until you see **`Uvicorn running on ...:8000`** and keep this terminal open.

To reproduce the full gameplay performance reported in the technical report, set the following environment variable before starting Server. Compared with the default FP8 KV cache, BF16 KV cache can slightly improve gameplay performance, but uses more VRAM and increases inference time, typically requiring a professional-grade GPU:

```ini
KV_CACHE_DTYPE=bf16
```

For example: `KV_CACHE_DTYPE=bf16 bash start.sh --idle-reset-secs 3600`.

<details>
<summary>Notes: startup parameters, modes, and speed tuning</summary>

- **Recommended mode:** `start.sh` defaults to **Adaptive Thinking** mode (`--reasoning`, up to 15 episodic thoughts, 120 recent frames, `--force-thinking-steps 120`), which is **recommended for gameplay**. `--no-reasoning` (**Instant** action-only mode, 135 recent frames) is intended **for testing only**.
- **Speed vs. capability trade-off:** To further speed up inference, you can lower `--force-thinking-steps` or `--action-window-frames` to keep the active context shorter, though this will trade off long-horizon memory and gameplay capability.
- **Port & more options:** To use a different port, pass `--port <PORT>` and update `MODEL_API_URL` on the client to match. See [startup parameters and examples](server/docs/CONFIGURATION.md#startup-examples) and the [configuration appendix](server/docs/CONFIGURATION.md).

</details>

<a id="play"></a>
<a id="client-setup"></a>

### 3. Install Client and Run a Game Test

> **Recommended Game & Windows Settings:**
> For optimal performance, set the resolution to **1080p (1920×1080)**, Windows display scaling to **100%**, and mouse settings to **default pointer sensitivity** with **"Enhance pointer precision" disabled**. Setting the in-game UI/HUD language to **Chinese or English** is also recommended.

Return to **Windows PowerShell** in the project root, enter `client/`, and install Client once:

```powershell
cd client
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Once `Client installation complete` appears, start playing in two steps:

1. **Prepare the game’s system prompt:** [client/prompts/games/](client/prompts/games/) includes ready-to-use Chinese and English prompts for *Genshin Impact*, *Cyberpunk 2077*, and *Marvel’s Spider-Man 2*. To play another game, copy an existing template to `client/prompts/games/<game>_en.txt` (or `_cn.txt`) and fill in its controls and gameplay instructions (see [adding a game](client/docs/CONFIGURATION.md#prompts)). We recommend matching the system prompt language to the game’s in-game language; with an English system prompt and English UI, we recommend Lumine2-EN. You can also freely customize or expand the system prompt (for example, by adding game-specific knowledge, mechanics, or strategies) to steer the agent’s behavior and improve its performance.
2. **Open the game and start Client:** Launch the game (using **Cyberpunk 2077** as an example), enter a playable scene, confirm Server from Step 2 is running, and run (no venv activation needed):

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

Switch to the game window during the 5-second countdown. Press **Ctrl+F12** (global hotkey) or **Ctrl+C** in the client terminal at any time to stop immediately.

<details>
<summary>Notes: parameters, built-in prompts, and logs</summary>

- **Core arguments:** `--game` selects the prompt in [client/prompts/games/](client/prompts/games/), `--instruction` sets the task, and `--process-name` names the game executable for window focusing. `--start-delay` defaults to `5` seconds; `--max-steps 0` runs until stopped manually (set a positive integer to stop after N steps). Use a new `--execution-data-path` per run to avoid appending to an earlier log.
- **Built-in game prompts:** [client/prompts/games/](client/prompts/games/) includes ready-to-use Chinese and English prompts for *Genshin Impact* (`genshin_impact_cn` / `genshin_impact_en`), *Cyberpunk 2077* (`cyberpunk_2077_cn` / `cyberpunk_2077_en`), and *Marvel’s Spider-Man 2* (`spider_man_2_cn` / `spider_man_2_en`). Filenames ending in `_en` automatically pair with English mode templates. Omit `--game` to choose interactively, or add your own `client/prompts/games/<game>.txt` following [adding a game](client/docs/CONFIGURATION.md#prompts).
- **Defaults & modes:** Per-game instructions, process names, and release keys can be stored in [client/config.json](client/config.json) (CLI flags take priority). Client automatically adapts to Server’s Adaptive Thinking or Instant mode.
- **Stopping & logs:** Stopping Client leaves Server running for your next session; press **Ctrl+C** in the Server terminal to release GPU memory. Execution logs are saved to `client/execution_data/` as JSONL files recording each step’s input frame, reasoning thought, executed keyboard/mouse actions, and timing, making it easy to replay, inspect, and debug runs. Note that long sessions can accumulate large log files; you can safely delete them if they are no longer needed.

</details>

<a id="output-format"></a>
<a id="action-space"></a>
<a id="special-tokens--output-format"></a>
<a id="action-space--controls"></a>

## Output Format & Action Space

At every step the model returns an optional thought and exactly one action, which covers the next 200 ms: the relative mouse movement and scroll, then six key chunks of 33 ms each from a vocabulary of 85 keys. The special tokens, both output formats and the full key list are in the [API guide](server/docs/API.md#output-format).

<a id="documentation"></a>

## Documentation

| Guide | Contents |
|---|---|
| [01 · Server installation](server/docs/INSTALL.md) | Environment, weights, startup, VRAM and verification |
| [02 · Client installation](client/docs/INSTALL.md) | Connection, gameplay, stopping and logs |
| [03 · Server configuration](server/docs/CONFIGURATION.md) | Inference parameters, SASH windows and backends |
| [04 · Client configuration](client/docs/CONFIGURATION.md) | Tasks, keys, modes and adding new game prompts |
| [05 · Architecture & implementation](server/docs/ARCHITECTURE.md) | SASH diagrams, cache reuse and the inference engine |
| [06 · API reference](server/docs/API.md) | Request formats, response examples, output format, action space and custom client integration |

<details>
<summary>Directory structure</summary>

```text
Lumine2/
├── README.md / README.zh-CN.md
├── LICENSE
├── docs/                         Logo · Teaser (teaser.jpg)
├── server/                       GPU inference server (SASH)
│   ├── docs/                     Installation · Configuration · Architecture · API
│   ├── sash/                     Serving implementation & custom kernels
│   ├── tests/                    Unit, kernel and server regression tests
│   ├── install.sh
│   ├── start.sh
│   └── LICENSE                   Apache 2.0
└── client/                       Windows and Linux game client
    ├── docs/                     Installation · Configuration
    ├── lumine2_client/           Capture, focus, input and evaluation loop
    ├── prompts/                  Game prompts (games/) & mode templates (modes/)
    ├── tests/                    Package and installer tests
    ├── config.json               Task and game settings
    ├── install.ps1
    ├── install.sh
    └── run.py                    Python command-line entry
```

</details>

## Safety & Responsible Use

> [!WARNING]
> **Host Machine Safety:** Because Lumine 2 controls games through **OS-level keyboard and mouse events** rather than a game-specific API, its actions are not strictly confined to the game window. Unexpected clicks, key combinations, or interactions with system dialogs could affect other applications or OS files. We recommend running Client only in an **isolated or dedicated environment** (such as a VM or dedicated test machine with no personal or sensitive data), under a **restricted user account**, and under **continuous human supervision** ready to interrupt execution via **Ctrl+F12** or **Ctrl+C**.

- **Fair Play & Responsible Use:** Lumine 2 is intended for research, single-player experimentation, automated game testing, and interactive assistance. Do not use it for cheating, gaining unfair competitive advantage in online multiplayer games, or deploying automation that violates a game’s terms of service.
- **Network Exposure:** Server has no authentication, and `start.sh` listens on `0.0.0.0` by default, so anyone who can reach its port can send requests. Run it only on a trusted network. For a remote Linux server, prefer `SERVER_HOST=127.0.0.1 bash start.sh ...` plus an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 <user>@<server>`), keeping the client's `MODEL_API_URL` at `http://127.0.0.1:8000/v1/chat/completions`; otherwise restrict the port with a firewall.

## License

- **Code & Model Weights:** Original Lumine 2 code, documentation, and model weights are licensed under the [Apache License 2.0](LICENSE).
- **Dataset & Annotations:** Original dataset materials and annotations in [Lumine2-data](https://huggingface.co/datasets/LumineResearch/Lumine2-data) are licensed under **CC BY 4.0**.
- **Third-Party Rights:** These licenses apply only to materials created by the Lumine 2 authors. Commercial video games depicted in gameplay recordings and third-party dependencies remain the intellectual property of their respective owners.

---

> Looking for our previous work? See **Lumine 1** ([Project Page](https://www.lumine-ai.org/) · [Technical Report](https://arxiv.org/abs/2511.08892)).

## FAQ

### The model performs well in the open world but struggles to click buttons in GUI screens, especially when the mouse moves very quickly. What should I check?

First, make sure your runtime settings are correct:

1. **Resolution: 1080p (1920×1080).**
2. **Windows display scaling: 100%.**
3. **Use the default mouse sensitivity in both Windows and the game.** If you have changed either setting, restore it to its default.
4. **Disable Windows “Enhance pointer precision.”** On Windows 11, open **Settings → Bluetooth & devices → Mouse** and set **Enhance pointer precision** to **Off**.

> [!IMPORTANT]
> **The last step is especially easy to overlook—make sure this setting is Off!** Restoring the default mouse sensitivity in Windows and the game does not replace disabling this option separately. It adjusts pointer displacement based on mouse movement speed, which can cause the model to overshoot GUI targets and struggle to click buttons accurately.

On Linux, the equivalent is a **flat** pointer acceleration profile for the client's virtual mouse; see the [Linux guide](client/docs/INSTALL.md#linux).
