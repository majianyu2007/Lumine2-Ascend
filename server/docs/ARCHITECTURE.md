<h1 align="center">Architecture and implementation</h1>
<p align="center"><strong>English</strong> · <a href="ARCHITECTURE.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server overview</a> · <a href="INSTALL.md">Installation</a> · <a href="CONFIGURATION.md">Configuration</a></p>

<a id="architecture"></a>

## Architecture

SASH maintains two histories in one context: **episodic history** holds reasoning episodes spanning minutes, each retaining an observation, reasoning and action; **recent history** holds consecutive observation–action pairs, up to 120 frames by default, covering 24 seconds at a 5 Hz observation rate. The former preserves past decisions and their visual evidence; the latter provides short-term visual information for immediate control. The left diagram shows the context structure; the right follows its updates over time.

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="figures/history_sliding_a_v9.pdf"><img src="figures/history_sliding_a_v9.png" width="100%" alt="Two-level context: protected reasoning episodes above recent observation/action frames, with promotion and sawtooth resets."></a>
      <p align="center"><strong>(a) SASH context window</strong><br><sub>Episodic history + recent history</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="figures/history_sliding_b_v9.pdf"><img src="figures/history_sliding_b_v9.png" width="100%" alt="Timeline showing recent frames accumulating, a new thought becoming an episode, and the oldest episode sliding out."></a>
      <p align="center"><strong>(b) History updates</strong><br><sub>Accumulate → reason → compact</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = observation · R = reasoning · A = action · E = reasoning episode. Click either figure to open its original PDF.</sub></p>

1. **Accumulate recent history.** Add observations and generated actions as the model adaptively chooses whether to reason before acting or act directly.
2. **Sawtooth reset.** When the model generates explicit reasoning, preserve that step's observation, reasoning and action as a new episode. After the response, compact it into episodic history and clear the accumulated recent history.
3. **Sliding retention.** Keep up to 15 reasoning episodes in episodic history, removing the oldest when the limit is exceeded. The default forced-thinking interval and recent-history window are both 120 frames; if configuration changes cause recent history to reach its window limit first, recent frames slide instead.

The figures illustrate **reasoning mode**, which is enabled by default. In **action-only mode** (`--no-reasoning`), the model keeps a rolling window of recent frames without generating thoughts. See [operating modes](INSTALL.md#step-4) for defaults and examples.

| Capability | Implementation |
|---|---|
| Model | Qwen3.5-9B with 24 GatedDeltaNet layers + 8 GQA layers |
| Decoding | T=4 Multi-Token Prediction (MTP), fused kernels and CUDA graphs |
| Memory | Architecture-aware FP8 KV cache, optional BF16 KV, default 128K context capacity |
| Parallelism | Single GPU or lock-free TP2 over a supported NVLink pair |
| Serving | Stateful chat completions, SSE streaming and validated action output |

<a id="execution"></a>

## Execution Stack

- **Arch-aware FP8 & Portable BF16 KV / Attention** (`sash/kernels/arch_profile.py`, `sash/kernels/kv_backend.py`):
  - **SM120 Blackwell (`paged_fp8`)**: Unconditional FP8 E4M3 (`float8_e4m3fn`) paged-HND KV cache (`sash/kernels/paged_kv.py`), vendored CuTeDSL FP8 TMA paged split-KV prefill (`sash/kernels/sm120_fmha.py`, `sash/kernels/sm120_fmha_prefill_fp8_tma.py` + `paged_kv.merge_split_kv`, available on both Linux and native Windows via official PyPI wheels), and fused `T=4` decode attention (`paged_kv.fused_decode_attn_fp8_paged`).
  - **SM89 Ada & no-CuTeDSL fallback (`paged_fp8`)**: GQA-packed paged-FP8 split-KV Triton prefill (`paged_kv.fused_prefill_attn_fp8_paged`, 57 KB shared memory, native `m16n8k32` FP8 Tensor Cores, zero BF16 KV gather and zero post-warmup Triton JIT) paired with `paged_kv.fused_decode_attn_fp8_paged` and fused `fp8_epilogue_scale` linear scaling where cuBLASLt row-wise FP8 is unavailable.
  - **SM90 Hopper (`sm90_fp8_kv`)**: Wave-aligned contiguous FP8 E4M3 KV cache (`sash/kernels/sm90_fp8_kv.py`) with native TMA FP8 WGMMA prefill / FA3 (`ATTENTION_BACKEND=fa3`), Split-KV `T=4` decode, and fused FP8 ViT (`sash/kernels/vit_fp8.py`).
  - **Portable zero-build fallback (`ATTENTION_BACKEND=portable`)**: Auto-selected when `flash_attn` is absent (including native Windows `win_amd64` with `triton-windows`). Provides PyTorch Flash/cuDNN SDPA + tuned Triton FA2 prefill + CUDA-graph-safe split-K GQA `flash_attn_with_kvcache` (`sash/kernels/attention_portable.py`) and fused Triton `causal_conv1d` (`sash/kernels/causal_conv1d_triton.py`). Explicit `ATTENTION_BACKEND` choices in `sash/kernels/attention_backend.py` never silently fall back.
  - **Portable BF16 KV (`KV_CACHE_DTYPE=bf16`, `ContigBF16Backend`)**: Contiguous BF16 KV cache with FlashAttention/portable decode and low-overhead chunked slide/RoPE rotation on any GPU.
- **Linear projections & Fused Triton / CUDA kernels**: Block/row-scaled FP8 GEMMs across LLM prefill (`torch._scaled_mm`), ViT (`sash/kernels/vit_fp8.py`), and Split-K `T=4` decode (`sash/kernels/kernels.py`, `sash/kernels/decode_gemm_bk.py`); fused RMSNorm+FP8 quant, SiLU/Sigmoid-mul+FP8 quant, QK-norm+M-RoPE, GDN gating/conv/recurrence/norm (`sash/kernels/gdn_t4.py`, `sash/kernels/gdn_prefill_gva.py`), and parallel Gumbel-max speculative rejection sampling (`sash/kernels/spec_sampler_exact_parallel.py`).
- **Lock-Free 2-GPU Tensor Parallelism (`TP_SIZE=2`)**: Custom CUDA P2P extension (`sash/kernels/tp2_p2p_ext.cu`, `sash/kernels/tp2_p2p.py`) and dual-process lockstep SHM worker runtime (`sash/kernels/tp2_runtime.py`) providing 1-shot P2P AllReduce + fused RMSNorm + FP8 quant with `.acquire.sys`/`.release.sys` ordering directly inside captured CUDA graphs across NVLink pairs (`NV12` on H100 NVL; `NV18` NVSwitch on H100 SXM5 via `TP2_ALLOW_ANY_PAIR=1`).
- **Zero-JIT Orthogonal Warmup & Speculative Decoding**: Orthogonal Triton warmup matrix and post-warmup JIT guard (`sash/kernels/triton_jit_guard.py`, `python -m sash.check_install --verify-warmup`, `STRICT_NO_POST_WARMUP_JIT=1`) guaranteeing `0` post-warmup Triton/CUDA specializations across full 128K multi-turn runs. ViT CUDA graphs, post-norm multi-hop MTP draft head (`sash/kernels/phase_draft_head.py`, `MTP_REASONING_TEMPERATURE=0.75`) + chained `T=4` verification graph + device-driven speculative preamble graph (`sash/kernels/decode_preamble_graph.py`), with bounded local-window MTP KV prefill (`MTP_LOCAL_PREFILL=1`) and exact cursor rollback (`MTP_ROLLBACK=1`).
- **Clean-GDN Context Management, Async Compaction & Sampling**: Two modes (`--reasoning`, the default, or `--no-reasoning`): `--no-reasoning` decodes every request action-only and keeps a constant window of the newest frames (`--action-window-frames 135`); `--reasoning` (`sash/protocol/reasoning_history.py`) keeps a protected prefix of up to 15 thought rounds behind a clean 24L GDN boundary snapshot/rewind, defaults to `--force-thinking-steps 120` matching `--action-window-frames 120` (pure sawtooth reset on every organic or forced thought; if forced thinking is disabled or larger than `--action-window-frames`, excess action frames slide within the window), clears all action frames at every new thought, and folds that thought into the prefix via post-response async cached-vision incremental `R_new` compaction (`ASYNC_CONTEXT_COMPACT=1`), with hot-core CPU affinity inheritance on the background compaction worker (`ctx-compact_0`). Stateful OpenAI-style chat completions & SSE streaming server (`sash/server.py`, fast `torchvision.io.decode_jpeg` preprocessing with PIL fallback), GPU action grammar masking (`sash/kernels/action_grammar_gpu.py`, `ACTION_GRAMMAR=1`), and phase-aware sampling (`sash/kernels/phase_temperature.py`, `sash/kernels/phase_bf16_top_p.py`) combining BF16 weighted-radix nucleus filtering inside thoughts (`REASONING_TOP_P=0.95`) with a register-resident sparse Triton nucleus kernel over the grammar-legal action tokens (`ACTION_TOP_P=0.99`, zero full-vocab sort overhead), plus a zero-sort fast path when both top-p values are `1.0`.

<a id="source-map"></a>

## Source Map

| Location | Role |
|---|---|
| [sash/server.py](../sash/server.py) · [sash/engine.py](../sash/engine.py) | HTTP/session handling; model loading, prefill and speculative decode |
| [sash/config.py](../sash/config.py) · [sash/check_install.py](../sash/check_install.py) | Settings registry; dependency, kernel and warmup checks |
| [sash/assets/](../sash/assets/) | Training prompt and MTP draft vocabularies |
| [sash/protocol/](../sash/protocol/) | Action grammar, output validation, action-only decoding and episodic history |
| [sash/kernels/](../sash/kernels/) · [sash/diagnostics/](../sash/diagnostics/) | Architecture-specific attention, GDN, sampling and TP2; decode metrics and diagnostics |
| [sash/special_tokens.py](../sash/special_tokens.py) · [sash/vision_cache.py](../sash/vision_cache.py) · [sash/cpu_layout.py](../sash/cpu_layout.py) | Protocol tokens, vision caching and CPU affinity |
| [tests/](../tests/) · [docs/]() | Unit/GPU/server regression suites; bilingual guides and figures |

Developer checks and test commands are listed in [installation step 5](INSTALL.md#step-5), including `python -m unittest discover -s tests -v` and warmup verification.

Environment variables and CLI flags are documented in the appendix. Invalid environment values stop startup, and explicit flags override their matching environment defaults. TP2 workers inherit the environment settings.

## Acknowledgments

We thank the **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** and **[NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass)** teams for the warp-specialized SM120 FP8 TMA FMHA implementation vendored in `sash/kernels/sm120_fmha.py` and `sash/kernels/sm120_fmha_prefill_fp8_tma.py`. It enables high-utilization FP8 paged split-KV prefill on Blackwell SM120. Third-party copyright and attribution are included at the end of [LICENSE](../LICENSE).
