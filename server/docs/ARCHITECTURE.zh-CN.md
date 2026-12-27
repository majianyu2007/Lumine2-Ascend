<h1 align="center">架构与实现</h1>
<p align="center"><a href="ARCHITECTURE.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">服务端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a></p>

<a id="architecture"></a>

## 核心结构

SASH 在同一上下文中维护两类历史：**情节历史（episodic history）**保存跨越数分钟的推理片段，每个片段包含当时的观察、推理与动作；**近期历史（recent history）**保存连续的观察—动作对，默认最多 120 帧，对应 5 Hz 观察频率下的 24 秒。前者保留过去的决策及其视觉依据，后者提供即时控制所需的短期视觉信息。左图展示上下文结构，右图展示历史更新过程。

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="figures/history_sliding_a_v9.pdf"><img src="figures/history_sliding_a_v9.png" width="100%" alt="SASH 上下文窗口：上层为情节历史，下层为近期历史；新的推理片段保留到上层，并触发下层的锯齿式重置。"></a>
      <p align="center"><strong>（a）SASH 上下文窗口</strong><br><sub>情节历史 + 近期历史</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="figures/history_sliding_b_v9.pdf"><img src="figures/history_sliding_b_v9.png" width="100%" alt="历史更新时序：累积近期历史，将新的推理片段保留到情节历史，并在超出保留上限时移除最早片段。"></a>
      <p align="center"><strong>（b）历史更新时序</strong><br><sub>累积 → 推理 → 整理</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = 观察 · R = 推理 · A = 动作 · E = 推理片段。点击图片可查看原始 PDF。</sub></p>

1. **累积近期历史**：持续加入当前观察与模型生成的动作，模型自适应选择先推理再行动或直接行动。
2. **锯齿式重置（Sawtooth）**：产生显式推理时，将该步的观察、推理与动作保留为新的推理片段，在回复发出后整理到情节历史中，并清空此前累积的近期历史。
3. **滑动保留（Sliding）**：情节历史最多保留 15 个推理片段，超出上限时移除最早的片段。默认强制思考间隔与近期窗口均为 120 帧；若调整配置使近期历史先达到窗口上限，则对近期帧进行滑动。

两张图展示的是默认启用的**思考模式**。**纯动作模式**（`--no-reasoning`）不生成思考，只保留近期帧的滑动窗口。默认值与启动示例见[运行模式说明](INSTALL.zh-CN.md#step-4)。

| 能力 | 实现 |
|---|---|
| 模型结构 | Qwen3.5-9B：24 层 GatedDeltaNet + 8 层 GQA |
| 解码加速 | T=4 多 token 预测（MTP）、融合内核与 CUDA 图 |
| 显存管理 | 按架构选择 FP8 KV 缓存，可选 BF16 KV，默认 128K 上下文容量 |
| 并行方式 | 单卡，或受支持 NVLink 双卡上的无锁 TP2 |
| 服务接口 | 有状态对话补全、SSE 流式响应与动作输出校验 |

<a id="execution"></a>

## 执行栈

- **按架构选择 FP8 / BF16 KV 缓存与注意力**（`sash/kernels/arch_profile.py`、`sash/kernels/kv_backend.py`）：
  - **SM120 Blackwell（`paged_fp8`）**：使用 FP8 E4M3（`float8_e4m3fn`）分页 HND KV 缓存（`sash/kernels/paged_kv.py`）、引入的 CuTeDSL FP8 TMA 分页 split-KV 预填充（`sash/kernels/sm120_fmha.py`、`sash/kernels/sm120_fmha_prefill_fp8_tma.py` 与 `paged_kv.merge_split_kv`，Linux 与原生 Windows 均可经官方 PyPI wheel 运行），以及融合的 T=4 解码注意力（`paged_kv.fused_decode_attn_fp8_paged`）。
  - **SM89 Ada 及无 CuTeDSL 回退（`paged_fp8`）**：使用 GQA 打包的分页 FP8 split-KV Triton 预填充（`paged_kv.fused_prefill_attn_fp8_paged`，57 KB 共享内存、原生 `m16n8k32` FP8 Tensor Core、免 BF16 KV gather 且预热后零 Triton JIT），配合 `paged_kv.fused_decode_attn_fp8_paged` 与融合 `fp8_epilogue_scale` 线性缩放。
  - **SM90 Hopper（`sm90_fp8_kv`）**：使用按 wave 对齐的连续 FP8 E4M3 KV 缓存（`sash/kernels/sm90_fp8_kv.py`）、原生 TMA FP8 WGMMA 预填充 / FA3（`ATTENTION_BACKEND=fa3`）、split-KV T=4 解码及融合 FP8 ViT（`sash/kernels/vit_fp8.py`）。
  - **免编译便携后端（`ATTENTION_BACKEND=portable`）**：未安装 `flash_attn` 时（包括搭配 `triton-windows` 的原生 Windows `win_amd64`）自动选用，提供 PyTorch Flash/cuDNN SDPA + 调优 Triton FA2 预填充 + 支持 CUDA 图的 split-K GQA `flash_attn_with_kvcache`（`sash/kernels/attention_portable.py`）和融合 Triton `causal_conv1d`（`sash/kernels/causal_conv1d_triton.py`）。在 `sash/kernels/attention_backend.py` 中显式指定后端时不会静默回退。
  - **通用 BF16 KV（`KV_CACHE_DTYPE=bf16`、`ContigBF16Backend`）**：连续 BF16 KV 缓存，使用 FlashAttention / portable 解码和低开销的分块滑动 / RoPE 旋转。
- **线性投影与融合 Triton / CUDA 内核**：LLM 预填充（`torch._scaled_mm`）、ViT（`sash/kernels/vit_fp8.py`）与 split-K T=4 解码（`sash/kernels/kernels.py`、`sash/kernels/decode_gemm_bk.py`）使用按块 / 行缩放的 FP8 GEMM；融合 RMSNorm + FP8 量化、SiLU / Sigmoid-mul + FP8 量化、QK-norm + M-RoPE、GDN 门控 / 卷积 / 递推 / 归一化（`sash/kernels/gdn_t4.py`、`sash/kernels/gdn_prefill_gva.py`），以及并行 Gumbel-max 推测拒绝采样（`sash/kernels/spec_sampler_exact_parallel.py`）。
- **无锁双卡张量并行（`TP_SIZE=2`）**：自定义 CUDA P2P 扩展（`sash/kernels/tp2_p2p_ext.cu`、`sash/kernels/tp2_p2p.py`）与双进程同步 SHM 运行时（`sash/kernels/tp2_runtime.py`），在捕获的 CUDA 图中完成单次 P2P AllReduce + 融合 RMSNorm + FP8 量化，使用 `.acquire.sys` / `.release.sys` 保证顺序。支持 H100 NVL 的 `NV12`；H100 SXM5 的 `NV18` NVSwitch 组合需设置 `TP2_ALLOW_ANY_PAIR=1`。
- **预热后零 JIT 与推测解码**：正交 Triton 预热矩阵配合预热后 JIT 守卫（`sash/kernels/triton_jit_guard.py`、`python -m sash.check_install --verify-warmup`、`STRICT_NO_POST_WARMUP_JIT=1`），用于保障完整 128K 多轮运行中预热后不再产生 Triton / CUDA 特化编译。使用 ViT CUDA 图、归一化后的多跳 MTP 草稿头（`sash/kernels/phase_draft_head.py`、`MTP_REASONING_TEMPERATURE=0.75`）、链式 T=4 验证图与设备驱动的推测前导图（`sash/kernels/decode_preamble_graph.py`），并提供有界局部窗口 MTP KV 预填充（`MTP_LOCAL_PREFILL=1`）和精确游标回滚（`MTP_ROLLBACK=1`）。
- **干净 GDN 边界、异步上下文整理与采样**：支持默认思考模式（`--reasoning`）和纯动作模式（`--no-reasoning`）。纯动作模式保留最近 135 帧；思考模式（`sash/protocol/reasoning_history.py`）在干净的 24 层 GDN 边界快照 / 回退保护下，保留最多 15 轮思考前缀。默认强制思考间隔与动作帧窗口均为 120；自然或强制产生的新思考清空全部动作帧，形成锯齿式重置。禁用强制思考，或将间隔设为大于窗口时，超出的动作帧会滑出。回复发出后，使用缓存的视觉表示增量整理 `R_new`（`ASYNC_CONTEXT_COMPACT=1`），后台线程 `ctx-compact_0` 继承热点 CPU 核心的亲和性。服务提供有状态 OpenAI 风格对话补全与 SSE（`sash/server.py`），JPEG 优先使用 `torchvision.io.decode_jpeg`，失败时回退到 PIL；GPU 动作语法掩码（`sash/kernels/action_grammar_gpu.py`、`ACTION_GRAMMAR=1`）与分阶段采样（`sash/kernels/phase_temperature.py`、`sash/kernels/phase_bf16_top_p.py`）配合，思考阶段采用 BF16 加权 radix nucleus 过滤（`REASONING_TOP_P=0.95`），动作阶段在合法 token 上使用驻留寄存器的稀疏 Triton nucleus 内核（`ACTION_TOP_P=0.99`），无需对完整词表排序；两个 top-p 均为 `1.0` 时走免排序快速路径。

<a id="source-map"></a>

## 代码导航

| 位置 | 职责 |
|---|---|
| [sash/server.py](../sash/server.py) · [sash/engine.py](../sash/engine.py) | HTTP 与会话管理；模型加载、预填充与推测解码 |
| [sash/config.py](../sash/config.py) · [sash/check_install.py](../sash/check_install.py) | 参数注册；依赖、内核与预热检查 |
| [sash/assets/](../sash/assets/) | 训练提示词与 MTP 草稿词表 |
| [sash/protocol/](../sash/protocol/) | 动作语法、输出校验、纯动作解码与情节历史 |
| [sash/kernels/](../sash/kernels/) · [sash/diagnostics/](../sash/diagnostics/) | 各架构的注意力、GDN、采样和 TP2 内核；解码指标与诊断 |
| [sash/special_tokens.py](../sash/special_tokens.py) · [sash/vision_cache.py](../sash/vision_cache.py) · [sash/cpu_layout.py](../sash/cpu_layout.py) | 协议 token、视觉缓存与 CPU 亲和性 |
| [tests/](../tests/) · [docs/]() | 单元 / GPU / 服务回归测试；双语指南与结构图 |

开发检查与测试命令见[安装指南第 5 步](INSTALL.zh-CN.md#step-5)，包括 `python -m unittest discover -s tests -v` 和预热验证。

环境变量与命令行选项统一收录在配置附录中。环境变量取值不合法时会在启动阶段报错；显式命令行选项会覆盖对应环境变量提供的默认值，TP2 工作进程会继承环境变量。

## 致谢

感谢 **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** 与 **[NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass)** 团队提供采用 warp 专门化的 SM120 FP8 TMA FMHA 实现。本项目在 `sash/kernels/sm120_fmha.py` 与 `sash/kernels/sm120_fmha_prefill_fp8_tma.py` 中引入该实现，用于 Blackwell SM120 上高利用率的 FP8 分页 split-KV 预填充。第三方版权与署名收录在 [LICENSE](../LICENSE) 末尾。
