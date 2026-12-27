# Contributing to Lumine 2

Thank you for contributing to Lumine 2! To keep the core inference engine and game client fast and maintainable, please follow these guidelines:

## General Rules

1. **Keep PRs Small and Focused:** Changes to core `server/` or `client/` directories should generally stay under **~500 lines** and address one clear concern. Large GUIs, desktop launchers, control panels, or alternative runtimes should live in independent community repositories (we are happy to link them in `README.md`).
2. **Disclose AI Assistance & Verify on Real Hardware:** Disclose significant AI-assisted code generation in the PR description. Contributors must run end-to-end verification on the target OS/GPU hardware—including Windows regression checks for cross-platform `client/` changes and latency/VRAM measurements for `server/` changes. Do not submit untested blind cross-platform code.
3. **Zero Performance Regression (`server/`):** PRs touching `server/` must not regress default NVIDIA (SM90/SM120) hot-path latency, alter default CUDA Graph capture behavior, introduce post-warmup Triton JIT compilations (`STRICT_NO_POST_WARMUP_JIT=1`), or add unchunked/unbounded fallback paths. If you change `server/sash/config.py`, regenerate `server/docs/CONFIGURATION*.md` (`python -m sash.config`) and pass `test_config.py`.
4. **License:** All contributions must be original work submitted under this repository's [Apache License 2.0](LICENSE).

## Hardware & PR Verification (`server/` and Hardware Backends)

Any pull request touching `server/` or hardware backends (CUDA/Triton/ROCm kernels, KV cache, attention, TP2, or Windows WDDM support) **must** attach the Markdown output of `python -m sash.bench --smoke --json-out bench_report.json` run on the target GPU in the PR description.
The self-contained suite runs in under 3 minutes with zero external game/dataset dependencies and audits VRAM/WDDM paging, post-warmup zero-JIT compliance, a golden first-token smoke check (ViT checksum, KL over top-16 + tail bucket, cosine over 48 logits), and 4-part in-process engine stage latency (`1K` / `32K` / `120K`, excluding HTTP/JSON).
Ensure **VRAM & WDDM Spill**, **Post-Warmup Zero-JIT**, and **Golden First-Token Smoke** all report `PASS` (or explicitly justify any `WARN`, e.g. for experimental low-bit quantization branches).
For cards with ≤16 GB VRAM or tighter latency targets, you may pass `--sash-budget 32k` and report the exact flags used.
Run the CPU/unit test suite (`python -m unittest discover -s server/tests`) alongside `--smoke` before requesting review.
