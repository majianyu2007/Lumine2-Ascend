# 华为昇腾 910（第一代 d801 / dav-c100）移植与部署指南

本文档记录 **Lumine2-Ascend** 将 [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) 实时游戏智能体服务端（SASH 引擎 + Qwen3.5-9B）原生移植到 **单卡第一代华为昇腾 910（`d801` / `dav-c100`，32 GB HBM）** 的技术架构、实测数据、安装部署与 Windows 端《原神》联调方案。

---

## 1. 硬件与软件兼容矩阵

| 项目 | 实测验证环境 | 说明 |
|---|---|---|
| NPU 硬件 | **1 × 昇腾 910（第一代 `d801` / `dav-c100`，32 GB HBM）** | 非二代 Atlas A2（`d802`）；架构预留 `tp_rank` / `tp_size` 钩子便于后续多卡扩展 |
| CPU / OS | Linux `aarch64`（Ubuntu 22.04 LTS） | `x86_64` + CANN 8.0.0 同样适用 |
| CANN | **CANN 8.0.0** | 必须先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| Python & 框架 | Python **3.10** + `torch==2.4.0` + `torch-npu==2.4.0.post2` + `torchvision==0.19.0` | 严格锁定 `numpy<2`（实测 `1.26.4`），零 `transformers` / CUDA / Triton 依赖 |
| 模型权重 | [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2)（19.3 GB） | 支持中英文主权重及 `Lumine2-EN` |
| 客户端 | 官方未修改的 [`client/`](../../client/)（Windows 10 / 11） | 通过标准 OpenAI 兼容 `/v1/chat/completions` 接口远程连接 |

---

## 2. 第一代昇腾 910（`d801`）关键工程适配

上游 Lumine 2 服务端面向 NVIDIA RTX 5090 / H100（CUDA 13 + FP8 + Triton + FlashAttention-3 + PyTorch 2.7+ / Python 3.13 / `transformers 5.x`）。针对第一代昇腾 910（`d801`）的硬件特性与 CANN 8.0.0 算子边界，我们在 `server/sash/npu/` 中实现了完整原生后端，并仅对 `server/sash/server.py` 做了 4 处极简后端切换补丁，完整复用上游 SASH 双时间尺度记忆、锯齿淘汰、动作文法与 OpenAI/SSE 协议层：

1. **FP16 + 昇腾私有格式 `FRACTAL_NZ`（format 29）**
   - 第一代 `d801` 硬件不原生加速 `bfloat16`（实测软件模拟比 FP16 慢 **145×**），也不支持 `d802` 专属的 W8A16 / `aclnnSwiGlu` / `aclnnPromptFlashAttentionV3`。
   - 所有线性权重在加载时预转置并转换为 `FRACTAL_NZ`（`torch_npu.npu_format_cast(w.t().contiguous(), 29)`），大矩阵访存带宽达 **~846 GB/s**，且 `T=4` 与 `T=1` 线性投影耗时几乎一致，使 MTP T=4 投机验证在线性层接近零额外开销。
2. **零 `transformers` 原生处理器（`sash/npu/processor.py`）**
   - 绕过 `transformers 5.x` 对 PyTorch ≥ 2.6 / Python 3.13 的强依赖，基于 `tokenizers` + `jinja2` + `Pillow` 实现与 Qwen3.5 比特级兼容的 `Qwen35Processor`、`Qwen35Tokenizer` 与 `Qwen35ImageProcessor`。
3. **数值稳定的 3D 扁平递归块三角求逆（`sash/npu/ops.py`）**
   - GDN chunked prefill（`C=64`）中，相似的 720p 游戏图像块会让严格下三角矩阵元素趋近 `0.8+`，Euler 展开 `(I-A)(I+A^2)...(I+A^{32})` 会发生严重灾难性抵消（残差高达 `1.90e+06`）。
   - 改为 3D 扁平化递归二路分块求逆，残差降至 **`5.05e-05`**（精度提升 10 个数量级），同时将张量维度严格限制在 ≤ 3D（避开 CANN `aclnnMatmul` 6D 维度上限）。
4. **混合精度护栏（FP32 ViT LayerNorm & GDN 递推状态）**
   - ViT 末层（Block 26）激活值实测 `max_abs ≈ 12,024`，FP16 方差计算存在溢出风险；预存 FP32 LayerNorm 权重并在 FP32 计算归一化，GDN 递推状态 `[1, 32, 128, 128]` 与 WY 变换亦保持 FP32。
5. **Channel-Last 因果 Conv1d + 惰性回滚缓冲**
   - 将 `conv_state` 调整为 `[B, 3, DIM]` 配合 7 槽工作缓冲与预拆分 4 抽头权重，消除 CANN `storage_offset` 告警，Conv1d T=4 耗时从 `1.338 ms` 降至 **`0.325 ms`**（**4.1×** 提速）。
6. **475 词稀疏动作头 + `scatter_` 加速草稿采样（`sash/npu/grammar.py`, `engine.py`）**
   - 复用上游字节级 BPE 动作 DFA，将非思考态输出头从全词表 `248,320` 行（2,034 MB）压缩为 475 行（对齐 480 行 `FRACTAL_NZ`，仅 **3.9 MB**，单步投影 `0.055 ms`）。
   - 思考态 MTP 投机草稿将 `index_copy_(65K→248K)`（`24.46 ms`）替换为 `scatter_`（**`0.56 ms`，提速 43.9×**），配合 `topk(512)` 核采样与精确两级分层采样（`248,320 = 485 × 512`，`0.373 ms`）。
7. **全量自研 Ascend C（`dav-c100`）TaskQueue 安全融合算子库（`sash/npu/csrc/`，共 15 个融合核）**
   - 统一编译为单一 PyTorch C++ 扩展 `_lumine_ascendc*.so`，通过**仅捕获裸指针的 `at_npu::native::OpCommand::RunOpApi`** 原生入队 `torch_npu` 异步 TaskQueue（彻底避免环形 TaskQueue 持有 `at::Tensor` 导致的 HBM 滞留泄漏，连续 150 次调用实测增量 **`+0.00 MB`**），并通过 `rtGetAiCoreCount()` 动态匹配芯片物理 AI Core 数（实测 910B 为 30 核，彻底消除 `blockDim=32` 的双波次尾块惩罚）。
   - **ViT FlashAttention-2 + 2D RoPE 融合核（`flash_attn_kernels.cpp`）**：
     - 加载期对 ViT `qkv`（`3456→4352`，每头 Q/K 按 `[x0(36), 0(12), x1(36), 0(12)]` 对齐到 96、V 按 `[72, 0(8)]` 对齐到 80）与 `proj`（`1152→1280`）零填充，实现 100% 32B 对齐且数学严格等价；
     - `vit_qkv_rope_pack_kernel` + `vit_flash_attn_kernel`（`Br=128, Bc=128`，全向量化 `TransDataTo5HD<half>` 转置/广播 Softmax + 硬件 `CRMODE_F32toF16_NONE` L0C→UB 直转 + 双缓冲 `L0C_S`/`B1_KV` + FP32 累加）；27 层注意力耗时 **`172.08 ms → 54.09 ms`（`3.18×`，余弦相似度 `0.9999999`）**，720p 整网 ViT 降至 **`100.73 ms`**。
   - **GQA Prefill FlashAttention-2 + Split-KV FlashDecoding（`gqa_flash_kernels.cpp`）**：
     - `gqa_decode_split_kernel` + `gqa_decode_reduce_kernel`：4 KV 头 × ≤7 分片 ≤ 28 核单波次吃满 30 核，`M=16=G×T`、Q 常驻 L0A、双缓冲 `B1` 预取；8 层 Decode@20.9K 提速 **`5.24×`**（`9.99 ms → 1.91 ms`，含 QKV/O 整层仅 **`2.37 ms`**）；
     - `gqa_prefill_flash_kernel`：`Br_tok=32 → Br=128, Bc=128, D=256`，全历史块无掩码快路径 + 边界精确因果掩码 + `K[kb+1]` 重叠预取，8 层 Prefill@20K **`115.55 ms → 68.82 ms`（`1.68×`）**。
   - **GDN Prefill 全融合分块 WY 流水线（`gdn_prefill_kernels.cpp`）**：
     - `gdn_prefill_preproc_kernel`（批量 16 行 DMA + 向量化 L2-norm / GVA 扩展 / cumsum / 分块缩放）、`gdn_build_a_inv_kernel`（8-float 子掩码向量化衰减 + 零同步 16×16 FP32 对角前代 + 3 级 FP16 Cube `16→32→64→128` 分块合并求逆）、`gdn_prefill_wy_loop_kernel`（64 KB FP32 状态 `S` 全程驻留片上 UB 跨越全部 `nc` 个分块，硬件 `LoadData(..., ifTranspose=true)` 转置并直写输出）；24 层 GDN 核心 **`126.44 ms → 31.75 ms`（`3.98×`，`cos_sim=0.9999999`）**。
   - **GDN Decode 融合核群（`gdn_kernels.cpp`）**：
     - `gdn_step_t4_fused`（64 KB FP32 状态驻留 UB 跨 4 步递推并异步写出 `rec0/rec1/rec2`，24 层 **`38.97 ms → 7.21 ms`，`5.4×`**）、`causal_conv1d_step_t4_fused`（24 层 **`18.25 ms → 6.09 ms`，`3.0×`**）、`plain_rms_norm_gated_fused`（`11.50 ms → 3.97 ms`）与 `swiglu_fused`。
   - **高频逐元素与融合小算子（`fused_small_ops.cpp`）**：
     - `gqa_qk_norm_rope_kvwrite`（一次启动完成 Q/K RMSNorm + 部分 M-RoPE + 直写 BNSD KV Cache，Decode 8 层 **`7.02 ms → 0.55 ms`，`12.8×`**；Prefill **`1.75×`**）、`swiglu_wide`（32 层 Prefill `10.37 ms → 6.76 ms`，`1.53×`）、`vit_gelu_tanh`（27 层 `10.21 ms → 7.71 ms`，`1.33×`）与 `vit_fp32_layernorm`（54 层 `6.38 ms`，Block 26 极值 `1e4` 零溢出）。
   - **W8A8 INT8×INT8 Cube 线性算子（`w8a8_kernels.cpp`，绕开 CANN 8.0 无 `d801` `aclnnQuantMatmul` 二进制的限制）**：
     - 基于 `dav-c100` 硬件 `Mmad<int32_t, int8_t, int8_t>`（512 TOPS 单元）与离线打包权重 `[N/128, K/32, 8, 16, 32]`，实现每 token 动态对称量化 + 每通道 INT8 权重 + L0C→UB INT32 反量化；
     - Decode 单核融合零 workspace（冷 L2 实测 **1.64×–2.58×**，高达 **1,020 GB/s**）；Prefill 2D 双缓冲 `B1` 流水（冷 L2 实测 **3.46×–3.83×**，端到端 **263–285 TOPS**）。
     - 默认启用 `ASCEND_W8A8_SKIP_DOWN=1` 将 `mlp.down_proj` 保持 FP16（32 层实测 `min_cos=0.9868`、仍省 **5.1 GiB** HBM）；若设 `ASCEND_W8A8_SKIP_DOWN=0` 全量量化，自动启用零校准 **SmoothQuant-lite 对角缩放**（`ASCEND_W8A8_SMOOTH_DOWN=1`，将 `min_cos` 从 `0.708` 拉升至 **`0.978`** 且零运行期额外算力开销）。
8. **零同步 MTP 投机验证、硬件屏障与 CANN 维度兼容**
   - 将 `kv_seq`/`mtp_seq`/`temperature_phase`/`grammar.state` 迁移至 CPU 避免每步数十次 NPU `fill_`/`.item()` 管线停顿；动作态 475 词 4 行验证合并为单次 7.6 KB D2H + CPU 精确采样（`kv=35K` 稳态仅 **`~28.2 ms/步`**）；思考态合并为单次批量 `topk(512)` + 稀疏草稿 O(1) 查表，彻底移除每步 3× `zeros/scatter_(248K)`，全精度 FP16 思考轮降至 **`1.29 s`**。
   - `gqa_prefill_flash_kernel` 补齐跨迭代显式 `M_MTE1` 硬件屏障，实测 `kv=34K` 连续迭代 `max_diff=3e-6~6e-6`、`cos=0.9999998`。
   - 启用 `torch.npu.set_compile_mode(jit_compile=False)` 杜绝 TBE 运行时 JIT 卡顿；将 `server.py::_image_preprocess` 中 9D `unsqueeze` 展平为 5D（避开 CANN 8D 上限）；无 `bisheng` 编译器时所有 15 个 Ascend C 算子均自动无缝回退至 PyTorch 等价实现。

---

## 3. 单卡昇腾 910 实测性能（`Lumine2` 19.3 GB，720p 原神提示词）

### 3.1 端到端演进（`server/test_npu_e2e.py`，720p 画面）

| 指标 | 初版基线 (FP16 NZ) | Tier 1 (算法/掩码/scatter_) | Tier 3 (+ GDN/Conv/RMS Ascend C) | Tier 4 (+ W8A8 Cube) | **Tier 5 (全量 15 核 Ascend C，当前默认)** |
|---|---:|---:|---:|---:|---:|
| 权重 HBM / 就绪常驻 / 峰值 | `18.53 / 19.77 / 21.76 GiB` | `18.53 / 19.77 / 21.76 GiB` | `18.53 / 19.77 / 20.73 GiB` | `13.41 / 14.65 / 18.95 GiB` | **`13.49 / 15.73* / 16.88 GiB`** |
| Warm Prefill（893 tok + ViT 720p） | `582–634 ms` | `476–488 ms` | `499–504 ms` | `446–500 ms` | **`232.6–240.2 ms` (`2.5×`)** |
| **3 步 MTP 动作解码 (`decode_ms`)** | `~325 ms` (`~108 ms/步`) | `~255 ms` (`~85 ms/步`) | `160.4 ms` (`53.5 ms/步`) | `142.0 ms` (`47.3 ms/步`) | **`102.2–104.2 ms` (`34.1 ms/步`)** |
| **Warm 动作步（NPU 墙钟 / HTTP 均耗）** | `~910 ms` / `980.3 ms` | `~732 ms` / `849.0 ms` | `665 ms` / `760 ms` | `608–673 ms` / `715.6 ms` | **`339.0 ms` / `410.5 ms` (`2.39×`)** |
| **Adaptive Thinking 单步（MTP T=4）** | `161.2 ms/步` | `88.5 ms/步` | `65.7 ms/步` | `55.9 ms/步` (`1.97 s`) | **`42.8 ms/步`（43 tok 共 `1.48 s`，`3.77×`）** |
| SASH 异步压缩（`compact_ms`） | `401.6 ms` | `290.7 ms` | `308.1 ms` | `274.5 ms` | **`165.3 ms` (`2.43×`)** |
| 精度一致性 | CPU FP32 `cos=0.999987` | 同左 | 算子误差 `1.5e-5` | 32 层 `min_cos=0.987` | **FP16 5/5 精确一致 (`min_cos=0.999978`)；W8A8 `0.9868`** |

> \* Tier 5 的 `test_npu_e2e.py` 在 **`MAX_LEN=65536`** 下实测（就绪 `15.73 GiB`，峰值 `16.88 GiB`）；在 `MAX_LEN=32768` 下就绪仅 **`14.78 GiB`**、峰值 **`15.07 GiB`**。3 步满接收动作步总延迟已低至 **`374.8–380.8 ms`**（NPU 墙钟 **`339.0 ms`**，约 **2.5–2.9 Hz**）。

### 3.2 模块级耗时对比（19.3 GB 实重，720p，`kv=20,000`）

| 阶段 / 模块 | Tier 4 (W8A8 + 部分 Ascend C) | **Tier 5 (全量 Ascend C)** | 提速比 / 节省 |
|---|---:|---:|---:|
| **ViT 720p 整网**（`N=3520`，27 层） | `216.4 ms` | **`100.73 ms`** | **`2.15×` (`-115.7 ms`)** |
| └ 其中 27× ViT Attention + 2D RoPE | `172.08 ms` | **`54.09 ms`** | **`3.18×` (`-118.0 ms`)** |
| **LLM Prefill 32 层**（`T=893, kv=20,000`） | `305.1 ms` | **`178.88 ms`** | **`1.71×` (`-126.2 ms`)** |
| └ 24× GDN 层（含 in/conv/WY/norm/out） | `~155 ms` | **`59.00 ms`** | **`~2.6×` (`-96 ms`)** |
| └ 8× GQA 层（含 QKV/QK-Norm+RoPE/FA2/O） | `~123 ms` | **`74.96 ms`** | **`~1.64×` (`-48 ms`)** |
| └ 32× MLP（W8A8 gate_up + SwiGLU + down） | `~46 ms` | **`42.04 ms`** | **`1.10×`** |
| **LLM Decode Trunk 32 层**（`T=4, kv=20,893`） | `31.33 ms` | **`20.77 ms`** | **`1.51×` (`-10.6 ms/步`)** |
| └ 8× GQA 层（含 QKV + 融合 QK/RoPE/KV + Split-KV + O） | `~17.5 ms` | **`2.37 ms`** | **`~7.4×`** |
| └ 24× GDN 层 / 32× MLP 层 | `7.2 / 7.7 ms` | **`6.96 / 7.67 ms`** | 接近 HBM 物理带宽极限 |

> **实时体验说明**：经过 5 阶段全量 Ascend C 优化 + 零同步 MTP 采样改造，单卡第一代 910（`d801`）在 10,000+ 轮《原神》连续实玩中实现了 0 崩溃、0 语法重试与 0 显存泄漏；全精度 FP16 下 `kv=35K` 动作单步稳态仅 **`~28.2 ms/步`**，整步实机均耗 **`~525–540 ms`**（离线 3 步 `375–450 ms`），思考轮压至 **`1.29–1.56 秒`**。

### 3.3 与 RTX 5090 D v2 / H100 的跨硬件对比与 Roofline 上限分析

| 平台 | 硬件代际与关键规格 | 720p 常规动作步耗时 | 峰值显存 | 实机控制频率 | 备注 |
|---|---|---:|---:|---:|---|
| **2× H100 (TP=2)** | 2023 · FP8 ~3,958 TFLOPS · 6.7 TB/s HBM3 | `69–73 ms` | `9.0 GB/卡` | **5.0 Hz** (100% <200ms) | 官方顶配 |
| **1× H100 (TP=1)** | 2023 · FP8 ~1,979 TFLOPS · 3.35 TB/s HBM3 | `77–100 ms` | `14.2 GB` | **5.0 Hz** | 官方远端单卡 |
| **1× RTX 5090 D v2** | 2025 · FP8 ~1,600+ TFLOPS · 1.79 TB/s GDDR7 | `136–156 ms` | `14.1 GB` | **5.0 Hz** (99.6% <200ms) | 官方本地同卡 |
| **1× 昇腾 910 `d801` (W8A8)** | 2019 · FP16 ~240 TFLOPS / INT8 ~480 TOPS · ~1.05 TB/s HBM2 | **`410–525 ms`** | **`16.9 GiB`** *(64K)* | **~1.8–2.4 Hz** | 全量 15 核 Ascend C |
| **1× 昇腾 910 `d801` (全精度 FP16)** | 同上（`start_npu.sh` 实玩默认） | **`450–540 ms`** | **`22.0 GiB`** *(64K)* | **~1.8–2.2 Hz** | 零量化损 `min_cos=0.999978` |

**为什么单卡第一代 910（`d801`）已逼近物理极限、无法追平 5090 / H100？**
- **硬算力与带宽鸿沟**：RTX 5090 / H100 具备原生 FP8 Tensor Core（`1,600–1,979 TFLOPS`，为 `d801` FP16 的 **6.5×–8.2×**、INT8 的 **3.3×–4.1×**）与 `1.79–3.35 TB/s` 显存带宽，且支持 FP8 KV Cache + CUDA Graph 零调度开销。
- **已贴近 `d801` 硬件 Roofline**：
  - Decode 阶段读取 18 GB FP16 权重在 `1.05 TB/s` HBM2 上的**纯物理下限即 `17.1 ms`**，当前 32 层 `_decode_trunk` 实测已达 **`21.35 ms`（FP16）/ `19.32 ms`（W8A8，带宽利用率 97%）**；
  - 即使继续做极限优化（INT8 KV Cache 反量化 FA2、ViT W8A8、C++ ACL Graph 去 Python 调度），单卡 `d801` 在全 720p 分辨率下的理论地板也仅在 **`~320–350 ms`（~3 Hz）** 左右，无法压进 200 ms（5 Hz）。
- **在昇腾生态追平 5090 / H100 的可行路径**：
  1. **多卡张量并行（TP=2 / TP=4）**：`engine.py` 已预留 `tp_rank/tp_size` 钩子；双卡 910 `d801` 预计可达 `~220–260 ms`，**4× 910 `d801`** 可逼近 RTX 5090 水平（`~140–170 ms`）；
  2. **升级至二代昇腾 910B（Atlas 800T A2 / `d802`）**：具备 `1.6 TB/s` HBM、原生 `BF16`/`aclnnPromptFlashAttentionV3`/`aclnnQuantMatmul` 与 ACL Graph，单卡 A2 预计 `~200–250 ms`，**双卡 A2** 即可跑满 5 Hz（`~110–150 ms`）。

---

## 4. 服务端安装与启动（昇腾服务器 / 容器内）

### 4.1 安装隔离 Python 环境（使用清华源 + 锁定 `numpy<2`）

```bash
cd /path/to/Lumine2-Ascend/server
bash install_npu.sh
```

脚本会自动创建 `.venv`（默认位于仓库根目录，可通过 `VENV_DIR` 指定数据盘路径）、安装固定版本依赖并写入 `sash_editable.pth`（**切勿手动覆盖 CANN 的 `PYTHONPATH`**）。

### 4.2 下载模型权重（国内推荐 `hf-mirror.com`）

```bash
export HF_ENDPOINT=https://hf-mirror.com
../.venv/bin/huggingface-cli download LumineResearch/Lumine2 \
    --local-dir ../models/Lumine2
```

### 4.3 运行端到端离线自检（可选）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /path/to/Lumine2-Ascend/server
MODEL_PATH=/path/to/Lumine2 ../.venv/bin/python test_npu_e2e.py
```

### 4.4 启动推理服务

推荐在 `tmux` 中启动，`start_npu.sh` 默认启用 **Adaptive Thinking 动态思考模式（`--reasoning`，搭配 `--action-window-frames 48 --reasoning-history-rounds 12 --force-thinking-steps 48` 纯锯齿窗口）**、**全精度 Tier 5 FP16 NZ（`ASCEND_W8A8=0`，32 层 `min_cos=0.999978`，64K 峰值仅 `21.99 GiB / 32 GiB`）**，动作端保持上游原版采样（`ACTION_TEMPERATURE=1.0 / TOP_P=0.99`，避免静止帧模态坍塌），思考端适度收紧（`REASONING_TEMPERATURE=0.8 / TOP_P=0.90`）监听 `0.0.0.0:8000`：

```bash
tmux new -s lumine2
cd /path/to/Lumine2-Ascend/server

# 默认：Adaptive Thinking 模式（实玩推荐，每步常规动作 ~0.38~0.45s，偶发思考步 ~1.5s）
MODEL_PATH=/path/to/Lumine2 ./start_npu.sh

# 如需仅测纯动作吞吐（Instant 测试模式）：
# MODEL_PATH=/path/to/Lumine2 ./start_npu.sh --no-reasoning
```

看到 `Uvicorn running on http://0.0.0.0:8000` 且 `curl http://127.0.0.1:8000/health` 返回 `"status": "ok"` 即就绪。

#### 常用环境变量调优

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MODEL_PATH` | `<仓库根目录>/models/Lumine2` | 模型权重目录（可覆盖为任意路径） |
| `ASCEND_RT_VISIBLE_DEVICES` | `0` | 容器内可见 NPU 卡号 |
| `ASCEND_USE_ASCENDC` | `1` | `1` 启用自研 Ascend C TaskQueue 安全融合算子扩展；`0` 回退纯 PyTorch |
| `ASCEND_W8A8` | `0`（`start_npu.sh` 实玩默认） | `0` 使用全精度 Tier 5 FP16 NZ（最高精度、64K 峰值 22 GiB）；`1` 开启 W8A8 INT8 Cube 省 5 GiB 显存、Prefill 再快 ~30 ms |
| `REASONING_TEMPERATURE` / `REASONING_TOP_P` | `0.8` / `0.90` | 抑制长会话思考尾部异常 token（可覆盖回上游 `1.0 / 0.95`） |
| `ACTION_TEMPERATURE` / `ACTION_TOP_P` | `1.0` / `0.99` | 保持上游原版动作采样（**切勿调低**，否则静止帧易触发 `0 0 0` / `Alt` 重复死循环） |
| `ASCEND_W8A8_SKIP_DOWN` | `1` | `1` 将 `mlp.down_proj` 保留 FP16 避开离群值（推荐默认）；`0` 全量 W8A8 再省 1.5 GiB 显存 |
| `ASCEND_W8A8_SMOOTH_DOWN` | `1` | 当 `ASCEND_W8A8_SKIP_DOWN=0` 时自动启用零校准 SmoothQuant-lite 对角缩放（`min_cos 0.708→0.978`） |
| `ASCEND_GDN_CHUNK` | `128` | GDN Prefill 块大小（`128` 速度最优，`64` 为保守对照） |
| `ASCEND_USE_MTP` | `1` | `1` 启用 MTP T=4 投机解码，`0` 退回 T=1 |
| `ASCEND_USE_NZ` | `1` | `1` 启用 `FRACTAL_NZ` 私有格式加速（FP16 层强烈建议开启） |
| `MAX_LEN` | `32768` | KV Cache 最大长度（32 GB HBM 稳妥值，W8A8 下也可放心开到 `65536`） |
| `MTP_KV_LEN` | `8192` | MTP 局部 KV 长度 |
| `MTP_LOCAL_MAX_CHUNK` | `256` | 每步注入 MTP 的预填充尾部 token 上限 |
| `SASH_BACKEND` | 自动检测 | 可显式指定 `npu` 或 `cuda` |

---

## 5. 容器端口暴露与 Windows《原神》联调

### 5.1 宿主机端口转发（在昇腾宿主机上按需执行）

若服务运行在 Docker 容器内（未在创建容器时 `-p` 映射 8000 端口），可在宿主机上使用临时前景转发（玩完直接 `Ctrl+C` 停止，避免长期暴露端口）：

```bash
# 方式 A：使用 socat 将宿主机 18000 转发到容器的 8000（推荐，随时 Ctrl+C 关闭）
CONTAINER_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' <你的容器名>)
socat TCP-LISTEN:18000,bind=0.0.0.0,fork,reuseaddr TCP:${CONTAINER_IP}:8000
```

若宿主机未安装 `socat`，也可在 **Windows 本地 PowerShell** 直接使用 SSH 隧道将远端服务映射回本机 `127.0.0.1:8000`（无需在宿主机开放公网/校园网端口，更安全）：

```powershell
# 方式 B：Windows 本地直接走 SSH 端口转发（假设已有到容器或宿主机的 SSH 入口）
# 映射到本机 127.0.0.1:8000 后，客户端直接连 http://127.0.0.1:8000/v1/chat/completions
ssh -N -L 8000:127.0.0.1:8000 <容器SSH地址或别名>
```

### 5.2 Windows 客户端安装与运行（《原神》国服）

1. **推荐游戏与系统设置**：
   - 《原神》窗口分辨率设为 **1920×1080（1080p）**，中文界面。
   - Windows 显示缩放设为 **100%**，关闭鼠标设置中的「提高指针精确度」。
   - **权限提示**：《原神》（`YuanShen.exe`）反作弊/提权窗口通常要求客户端以 **管理员身份运行 PowerShell**，否则系统级键鼠注入可能无法生效。

2. **首次安装客户端（Windows PowerShell）**：

```powershell
cd client
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

3. **启动《原神》进入大世界可操作画面，然后运行客户端**：

```powershell
# 若走宿主机转发，替换为 http://<宿主机IP>:18000/v1/chat/completions
# 若走本机 SSH 隧道，保持 http://127.0.0.1:8000/v1/chat/completions
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"

.\.venv\Scripts\python.exe run.py `
  --process-name "YuanShen.exe" `
  --game "genshin_impact_cn" `
  --instruction "推进游戏主线剧情，逐步探索和解锁地图" `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/genshin_ascend_run1.jsonl"
```

在 5 秒倒计时内切回《原神》窗口即可开始接管；任何时候按 **`Ctrl+F12`**（全局热键）或在终端按 **`Ctrl+C`** 即可立即停止接管。

---

## 6. 代码结构总览

```text
server/
├── install_npu.sh            # 昇腾 910 一键环境安装脚本（uv + 清华源 + numpy<2）
├── requirements-npu.txt      # 昇腾 910 锁定依赖清单
├── start_npu.sh              # 昇腾 910 服务启动脚本（默认 --reasoning + 48 帧窗口，支持 --no-reasoning）
├── test_npu_e2e.py           # 19.3 GB 全模型端到端验收脚本（Instant/T=1/Thinking/SSE）
├── docs/
│   └── ASCEND910.zh-CN.md    # 本文档
└── sash/
    ├── server.py             # 上游 SASH 服务端（仅 4 处极简 NPU 切换补丁）
    └── npu/
        ├── __init__.py       # NPU 后端自动检测与 SASH_BACKEND 覆盖
        ├── processor.py      # 零 transformers 的 Qwen3.5 Tokenizer & ImageProcessor
        ├── ops.py            # FRACTAL_NZ/W8A8 分发、Gemma RMSNorm、C=128 块求逆 GDN、FP16 BNSD GQA
        ├── ascendc_ops.py    # 统一 Ascend C 扩展加载与 W8A8 权重离线打包接口
        ├── csrc/             # 全量 Ascend C 融合核源码（15 核 + 裸指针 OpCommand 绑定）
        │   ├── all_kernels.cpp        # 统一单翻译单元入口与动态物理 AI Core 调度
        │   ├── flash_attn_kernels.cpp # ViT FlashAttention-2 + 2D RoPE 融合核
        │   ├── gqa_flash_kernels.cpp  # GQA Prefill FA2 + Split-KV FlashDecoding
        │   ├── gdn_prefill_kernels.cpp# GDN Prefill 3 阶段分块 WY 流水线
        │   ├── gdn_kernels.cpp        # GDN T=4 Decode / Conv1d T=4 / RMSNorm+SiLU / SwiGLU
        │   ├── fused_small_ops.cpp    # QK-Norm+RoPE+KVWrite / SwiGLU-wide / ViT GELU & FP32 LN
        │   ├── w8a8_kernels.cpp       # W8A8 INT8×INT8 Cube GEMM（Decode + 2D Prefill）
        │   ├── torch_bindings.cpp     # TaskQueue 安全裸指针 OpCommand PyTorch 绑定
        │   └── build_ascendc.sh       # bisheng + aarch64/x86_64 统一一键构建脚本
        ├── grammar.py        # 475 词稀疏动作头、topk(512) 核采样、精确两级分层采样
        └── engine.py         # ViT + M-RoPE + 24 GDN / 8 GQA + MTP T=4 + SASH 完整执行器
```
