# 华为昇腾 910（第一代 d801 / dav-c100）多卡移植与部署指南

本文档记录 **Lumine2-Ascend** 将 [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) 实时游戏智能体服务端（SASH 引擎 + Qwen3.5-9B）原生移植到 **1 / 2 / 4 卡第一代华为昇腾 910（`d801` / `dav-c100`，32 GB HBM/卡）** 的技术架构、Tier 6 多卡 C++ 引擎与全量 Ascend C 算子实测数据、安装部署与 Windows 端《原神》联调方案。

---

## 1. 硬件与软件兼容矩阵

| 项目 | 实测验证环境 | 说明 |
|---|---|---|
| NPU 硬件 | **1 / 2 / 4 × 昇腾 910（第一代 `d801` / `dav-c100`，32 GB HBM/卡）** | 支持 `TP=1` 单卡、`TP=2` 双卡、`TP=4` 四卡（含 ViT `TP=2`）直连 PCIe P2P 张量并行 |
| CPU / OS | Linux `aarch64`（Ubuntu 22.04 LTS / 鲲鹏 920） | `x86_64` + CANN 8.0.0 同样适用 |
| CANN | **CANN 8.0.0** | 必须先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`（或容器内 `/etc/profile.d/ascend-env.sh`） |
| Python & 框架 | Python **3.10** + `torch==2.4.0` + `torch-npu==2.4.0.post2` + `torchvision==0.19.0` | 严格锁定 `numpy<2`（实测 `1.26.4`），零 `transformers` / CUDA / Triton 依赖 |
| 模型权重 | [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2)（19.3 GB） | 支持中英文主权重及 `Lumine2-EN` |
| 客户端 | 同步至最新上游的 [`client/`](../../client/)（Windows 10 / 11） | 含 `action_continuity`、`mouse_guard`、零拷贝裁剪缩放与窗口指针约束 |

---

## 2. 第一代昇腾 910（`d801`）核心工程架构（Tier 6）

上游 Lumine 2 服务端面向 NVIDIA RTX 5090 / H100（CUDA 13 + FP8 + Triton + FlashAttention-3 + PyTorch 2.7+ / Python 3.13 / `transformers 5.x`）。我们在 `server/sash/npu/` 中构建了面向第一代昇腾 910（`d801`）的全栈原生后端，完整复用上游 `server/sash/vision_preprocess.py` 视觉预处理模块、`server/sash/bench.py` 标准基准框架、SASH 双时间尺度记忆、锯齿淘汰、动作文法与 OpenAI/SSE 协议层：

1. **原生 FP16 Cube GEMM + `FRACTAL_NZ` 离线重排（`fp16_gemm_kernels.cpp`）**
   - 第一代 `d801` 不原生加速 `bfloat16`，也不支持 `d802` 专属的 `aclnnSwiGlu` / `aclnnPromptFlashAttentionV3` / `aclnnQuantMatmul`。
   - 我们在 Ascend C 中手写了硬件 `Mmad<float, half, half>` + `CRMODE_F32toF16_NONE` 原生 FP16 Cube GEMM（含 Decode 路径与 Prefill 双缓冲路径）：
     - Decode (`M ≤ 16`) 实测带宽达 **1,078–1,430 GB/s**，较 `torch_npu` FRACTAL_NZ 快 **1.08×–1.67×**；
     - Prefill (`M > 16`) 在 ViT 形状上较 `torch_npu` FRACTAL_NZ 快 **1.35×–2.0×**；
     - 全形状数值校验 **`max_diff = 0.000000`、`cos = 1.000000`**。
2. **单进程 C++ 多线程直连 PCIe P2P 张量并行引擎（`tp_engine.cpp`）**
   - **`TpEngine`（LLM `TP=1 / 2 / 4`）与 `VitTpEngine`（ViT `TP=1 / 2`）**：整段 32 层 LLM 前向与 27 层 ViT 前向在单进程 C++ 中按 `tp_size` 启动常驻工作线程，每个线程绑定独立物理 NPU 与纯 ACL Stream，通过 `aclrtDeviceEnablePeerAccess` + `aclrtMemcpyAsync(ACL_MEMCPY_DEVICE_TO_DEVICE)` 执行直连 PCIe P2P AllReduce，并将 AllReduce 归约直接融合进下游 Ascend C 算子（`gemma_rms_norm_fused_kernel` / `vit_res_bias_layernorm_fused_kernel`），彻底消除 Python 逐层调度开销。
   - **纯 ACL 多卡状态管理**：规避 `torch_npu 2.4.0` 单全局 TaskQueue 在开启 PeerAccess 后操作副卡引发的设备上下文错乱，运行期所有多卡状态维护（`restore_slot`、`reset_gdn`、`save/load_gdn_bank`、`evict_kv` 含自研 `k_cache_spinback_kernel` 逆向 M-RoPE 自旋）全部在纯 C++ ACL Stream 上完成，启动完成后 `npu:1..3` 零 `torch_npu` 调入。
3. **全量自研 Ascend C（`dav-c100`）融合算子库（`sash/npu/csrc/`，22 个融合核）**
   - 统一编译为单一扩展 `_lumine_ascendc*.so`，通过裸指针 `OpCommand::RunOpApi` 或纯 ACL Stream 调度（0 字节 HBM 滞留泄漏），并按 `rtGetAiCoreCount()` 动态适配 30 AI Cores：
   - **线性与量化核（`fp16_gemm_kernels.cpp`、`w8a8_kernels.cpp`）**：原生 FP16 Cube GEMM（Decode + Prefill）与 W8A8 INT8×INT8 Cube GEMM（`Mmad<int32_t, int8_t, int8_t>`，Decode 达 1,020 GB/s、Prefill 285 TOPS；自动适配 `TP=4` 下 `K=3072` 分块）。
   - **视觉与注意力核（`flash_attn_kernels.cpp`、`gqa_flash_kernels.cpp`）**：ViT FlashAttention-2 + 2D RoPE、GQA Prefill FlashAttention-2（融合 FP32 `* sigmoid(gate)` 尾声）、GQA Split-KV FlashDecoding（参数化 `kv_h=4/2/1` + 动态 `maxSplits` 吃满 30 核，支持 `TP=1/2/4`）。
   - **GDN 与卷积核（`gdn_prefill_kernels.cpp`、`gdn_kernels.cpp`）**：GDN Prefill 3 阶段分块 WY 流水线（64 KB FP32 状态常驻 UB，支持 `TP=4` `HV=8` 的 16 字节对齐）、GDN T=4 Decode 片上递推、单遍 `causal_conv1d_prefill_silu_kernel`（`max_diff=0.000000`）、`causal_conv1d_step_t4_fused`、`plain_rms_norm_gated_fused`。
   - **融合小算子与通信融合核（`fused_small_ops.cpp`）**：`gemma_rms_norm_fused_kernel`（支持 `mode=0/1/2/4` 将 TP2/TP4 AllReduce + Residual + GemmaRMSNorm 合为单核）、`vit_res_bias_layernorm_fused_kernel`（TP2 AllReduce + Residual + Bias + FP32 LayerNorm 合为单核）、`fp16_add_bias_inplace_kernel`（支持融合精确 tanh-GELU）、`gqa_qk_norm_rope_kvwrite`（参数化 `16/4`、`8/2`、`4/1`）、`swiglu_wide`、`k_cache_spinback_kernel`（SASH 淘汰原位逆旋转）。
4. **零 `transformers` 原生处理器与零同步 MTP 投机验证（`processor.py`、`grammar.py`、`engine.py`）**
   - 绕过 `transformers 5.x` 依赖，原生兼容 Qwen3.5 分词、多模态模板与 475 词稀疏动作头（仅 3.9 MB）。
   - 动作态 475 词验证与思考态 `topk(512)` + O(1) 稀疏草稿查表全程零多余 D2H 同步，实测 `sash.bench --smoke` `Post-Warmup Zero-JIT = PASS`、`Golden First-Token = PASS`。

---

## 3. 多卡实测性能（Tier 6，`Lumine2` 19.3 GB，720p《原神》）

### 3.1 端到端 6 配置全矩阵实测（`server/test_npu_e2e.py`，`MAX_LEN=65536`，0 报错、0 语法重试）

| 配置（`TP` × 精度） | Warm Prefill (893tok+ViT) | 3 步 MTP Decode (`decode_ms`) | 纯 NPU 耗时 (`gpu_wall`) | Server `total_ms` | 端到端 HTTP 均值 | Thinking 单步 / 总耗时 | SASH `compact_ms` | 64K 显存占用（各卡 / 峰值） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 初版单卡基线（改算子前） | `~720 ms` | `~190 ms` | `~910 ms` | `~960 ms` | `~980 ms` | `161.2 ms/步` | `401.6 ms` | `21.76 GiB` |
| **TP=1 全精度 FP16** | `304.6–312.1 ms` | `95.4–99.1 ms` (`32.5 ms/步`) | `402.8–410.3 ms` | `464.6–477.6 ms` | **`489.3 ms`** | `49.7 ms/步` (`1.56 s`) | `235.7 ms` | `20.89 GiB` (峰 `21.04`) |
| **TP=2 全精度 FP16** | `227.4–229.7 ms` | `69.9–72.9 ms` (`23.9 ms/步`) | `299.8–301.9 ms` | `361.4–366.0 ms` | **`384.5 ms`** | `35.9 ms/步` (`1.39 s`) | `200.9 ms` | `13.01 / 8.12 GiB` (峰 `13.17`) |
| **TP=4 全精度 FP16（推荐默认）** | **`213.6–218.9 ms`** | **`60.5–62.7 ms` (`20.6 ms/步`)** | **`275.1–281.3 ms` (3.6 Hz)** | **`337.3–349.9 ms`** | **`359.9 ms` (~2.8 Hz)** | **`36.8 ms/步` (`1.47 s`)** | **`167.6 ms`** | **`9.16 / 4.26 / 3.81 / 3.81 GiB` (峰 `9.32`)** |
| TP=1 W8A8 量化 | `264.8–271.3 ms` | `82.4 ms` (3步) | `354.1–376.7 ms` | `421.7–436.8 ms` | `449.1 ms` | `38.8 ms/步` (`1.67 s`) | `195.4 ms` | `15.74 GiB` (峰 `15.89`) |
| TP=2 W8A8 量化 | `203.4–212.0 ms` | `80.6–83.3 ms` (4步, `20.5 ms/步`) | `285.1–295.0 ms` | `352.0–362.2 ms` | `374.2 ms` | `36.4 ms/步` (`1.19 s`) | `150.0 ms` | `10.32 / 5.60 GiB` (峰 `10.47`) |
| TP=4 W8A8 量化 | `201.3–214.5 ms` | `63.9 ms` (3步) / `77.3–79.1 ms` (4步) | `269.1–299.7 ms` | `329.7–369.4 ms` | `361.7 ms` | `33.8 ms/步` (`1.24 s`) | `162.0 ms` | `7.72 / 2.99 / 2.55 / 2.55 GiB` (峰 `7.88`) |

> **选型结论**：在 4 卡环境下，**`TP=4` 全精度 FP16（`ASCEND_W8A8=0`）为综合最优解**——端到端速度与 `TP=4 W8A8` 持平（`359.9 ms` vs `361.7 ms`），具备 **零量化精度损失**（`cos = 0.999991`、Top-1 100% 一致）、启动更快（~45 秒），且 64K 峰值显存仅 **`9.32 GiB`**，即使拉满 **128K 上下文** 也仅占 **`9.71 / 4.76 / 4.31 / 4.31 GiB`**（峰值 `10.06 GiB / 32 GiB`）。

### 3.2 模块级多卡加速与精度校验（全精度 FP16，720p）

| 核心模块 | TP=1 (PyTorch 调度) | TP=1 (C++ `TpEngine`) | TP=2 (C++ P2P) | **TP=4 (C++ P2P)** | 加速比 & 精度校验 |
|---|---:|---:|---:|---:|---|
| **32 层 LLM Decode(4) Trunk** | `22.89 ms` | `18.02 ms` | `15.26 ms` | **`12.74 ms`** | **`1.80×`** (`dec_min_cos = 0.999991`，Top-1 100% 一致) |
| **32 层 LLM Prefill(893)** | `~195 ms` | `184.38 ms` | `132.57 ms` | **`121.67 ms`** | **`1.52×`** vs TP=1 C++ (`pf_cos = 0.999991`) |
| **27 层 ViT 720p (`3528` patches)** | `106.81 ms` | `99.13 ms` | **`86.53 ms`** *(VitTp=2)* | **`86.53 ms`** *(VitTp=2)* | **`1.23×`** (`cos = 1.000000`) |

### 3.3 上游标准 `sash.bench --smoke` 128K 上下文实测（`TP=4` 全精度 FP16，`MAX_LEN=131072`）

实测环境：4× Ascend 910B (`d801`)，鲲鹏 920（`1.0 GHz conservative`），峰值显存 **`10.06 / 32.00 GiB`**，**`Golden First-Token = PASS`**（`cos = 0.999052, KL = 0.000154, top1 = True, top5 = 1.00`），**`Post-Warmup Zero-JIT = PASS`**（`0` 编译）：

| 上下文长度 | 模式 | ViT (ms) | Prefill (ms) | Decode (ms) | Norm20 / ms·tok | Host (ms) | 引擎 E2E p50 / p95 (ms) | 步数 / 每步 token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1K** | Action (`n=20`) | `83.2` | `122.4` | `133.0` | `368.0` (p95 `431.8`) | `31.0` | **`372.0` / `421.8`** | `6.4` / `3.15` |
| **1K** | Reasoning (`n=5`) | `82.9` | `121.9` | `752.8` | **`12.31 ms/tok`** (~81 tok/s) | `32.2` | `989.8` / `1138.9` | `29.8` / `1.98` |
| **32K** | Action (`n=20`) | `83.4` | `145.5` | `101.3` | `372.6` (p95 `417.6`) | `30.4` | **`361.6` / `417.9`** | `5.8` / `3.24` |
| **32K** | Reasoning (`n=5`) | `82.7` | `146.4` | `565.8` | **`10.68 ms/tok`** (~94 tok/s) | `31.4` | `826.5` / `858.1` | `21.4` / `2.27` |
| **120K** | Action (`n=20`) | `82.5` | `219.1` | `104.9` | `450.1` (p95 `455.4`) | `31.0` | **`438.7` / `443.8`** | `5.0` / `3.60` |
| **120K** | Reasoning (`n=5`) | `82.6` | `220.6` | `823.8` | **`13.07 ms/tok`** (~76 tok/s) | `32.5` | `1159.5` / `1436.4` | `30.0` / `1.97` |

### 3.4 《原神》实机联调统计（`TP=4` 全精度 FP16，347 步连续自主探索）

在真实 Windows 客户端远程连入 4× 昇腾 910（Adaptive Thinking 模式、`MAX_LEN=65536`）的 3 分 11 秒连续《原神》大世界实机探索中，智能体全程 0 人工干预、0 崩溃、0 语法重试，自主完成**环顾选定雪山目标 → 按 `M` 开地图精准点击“胜雪之路”传送锚点并点击传送 → 抵达龙脊雪山探索营地与 NPC → 山崖窄路导航 → 遇丘丘人/火斧暴徒评估无宝箱后主动规避**的完整闭环：

| 实机指标（KV 动态增长 `3.2K → 56.6K`） | 暖态动作步 (`n=334`) | 动态思考步 (`n=13`，均 `53.8 tok`) |
|---|---:|---:|
| **纯 NPU 耗时 (`gpu_wall_ms`)** | 最低 **`269.8 ms`** / 中位 **`350.7 ms`** / 均值 **`345.0 ms`** | 中位 **`792.3 ms`** / 均值 **`801.1 ms`** |
| **服务端总耗时 (`total_ms`，含 ~53 ms CPU 解图)** | 最低 **`321.6 ms`** / 中位 **`411.2 ms`** / 均值 **`407.0 ms`** | 中位 **`851.8 ms`** / 均值 **`858.1 ms`**（**< 1 秒**） |
| **客户端端到端（含跨网双跳 SSH 隧道）** | 最低 **`377.8 ms`** / 中位 **`504.8 ms`** | 中位 **`1022.7 ms`** / 均值 **`963.9 ms`** |
| **可靠性与精度** | **347 步 0 崩溃 / 0 语法重试**，全精度 FP16 零量化损 | 13 次连贯中文推理，精准触发地图 GUI 点击 |

### 3.5 与 NVIDIA 平台横向定位与物理瓶颈分析

| 平台 | 硬件代际与关键规格 | 720p 常规动作步耗时 | 峰值显存 | 实机控制频率 | 备注 |
|---|---|---:|---:|---:|---|
| **2× H100 (TP=2, FP8)** | 2023 · FP8 ~3,958 TFLOPS · 6.7 TB/s HBM3 | `69–73 ms` | `9.0 GB/卡` | **5.0 Hz** | 官方顶配 |
| **1× H100 (TP=1, FP8)** | 2023 · FP8 ~1,979 TFLOPS · 3.35 TB/s HBM3 | `77–100 ms` | `14.2 GB` | **5.0 Hz** | 官方远端单卡 |
| **1× RTX 5090 D v2 (FP8)** | 2025 · FP8 ~1,600+ TFLOPS · 1.79 TB/s GDDR7 | `136–156 ms` | `14.1 GB` | **5.0 Hz** | 官方本地单卡 |
| **4× 昇腾 910 `d801` (TP=4, FP16)** | 2019 · 4×30 核 · PCIe Gen4 x16 (PHB) | **`275 ms` NPU / `337–360 ms` E2E** | **`9.3 GiB`** *(64K)* / **`10.1 GiB`** *(128K)* | **~2.8–3.6 Hz** | 全精度零损，相当于单张 RTX 3090 Ti / 4090 / A100 的 FP16 档位 |
| **2× 昇腾 910 `d801` (TP=2, FP16)** | 同上（双卡） | **`300 ms` NPU / `361–385 ms` E2E** | **`13.2 GiB`** *(64K)* | **~2.6–3.3 Hz** | 双卡性价比特优 |
| **1× 昇腾 910 `d801` (TP=1, FP16 / W8A8)** | 同上（单卡） | `403–489 ms` (FP16) / `354–449 ms` (W8A8) | `21.0 GiB` / `15.9 GiB` | **~2.0–2.5 Hz** | 单卡全 Ascend C |

**当前 `TP=4` 的剩余物理上限（已非算子瓶颈）**：
1. **鲲鹏 CPU 图像解码（~61 ms）**：端到端 `337–360 ms` 中，约 `48 ms` 为 720p JPEG 解码、`13 ms` 为预处理（实测宿主机 CPU 运行在 `1.0 GHz conservative` 策略下）；纯 NPU 耗时其实已达 **`275 ms`（3.6 Hz）**。
2. **第一代 PCIe P2P 通信（~55–65 ms）**：`d801` 无 NVLink/HCCS 全互联，整网 118 次 AllReduce 经 PCIe `PHB` 互联已贴近硬件传输极限；迁移至带 HCCS 全互联的 910B（Atlas 800T A2）即可直接释放进一步加速。

---

## 4. 服务端安装与启动（昇腾服务器 / 容器内）

### 4.1 安装隔离 Python 环境与编译 Ascend C 扩展

```bash
cd /path/to/Lumine2-Ascend/server
bash install_npu.sh
```

脚本会自动创建 `.venv`、安装锁定版本依赖、写入 `sash_editable.pth`，并调用 `sash/npu/csrc/build_ascendc.sh` 编译全量 22 核 Ascend C 与多卡 `TpEngine` 扩展（若需手动重编：`source /usr/local/Ascend/ascend-toolkit/set_env.sh && bash sash/npu/csrc/build_ascendc.sh`）。

### 4.2 下载模型权重（国内推荐 `hf-mirror.com`）

```bash
export HF_ENDPOINT=https://hf-mirror.com
../.venv/bin/huggingface-cli download LumineResearch/Lumine2 \
    --local-dir ../models/Lumine2
```

### 4.3 运行端到端验收与标准基准（可选）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /path/to/Lumine2-Ascend/server

# 4 卡全精度 FP16 端到端验收（Instant / T=1 / Thinking / SSE）
MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ASCEND_W8A8=0 OMP_NUM_THREADS=8 \
  ../.venv/bin/python test_npu_e2e.py

# 上游标准 128K smoke 基准（含 Golden First-Token / Zero-JIT / 1K·32K·120K 延迟剖析）
SASH_BACKEND=npu MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ASCEND_W8A8=0 MAX_LEN=131072 OMP_NUM_THREADS=8 \
  ../.venv/bin/python -m sash.bench --smoke
```

### 4.4 启动推理服务

推荐在 `tmux` 中启动，`start_npu.sh` 默认启用 **Adaptive Thinking 动态思考模式（`--reasoning`，搭配 `--action-window-frames 48 --reasoning-history-rounds 12 --force-thinking-steps 48`）** 与 **全精度 FP16（`ASCEND_W8A8=0`）**，通过 `TP_SIZE=4`（或 `TP_SIZE=2` / `1`）一键切换多卡张量并行：

```bash
tmux new -s lumine2
cd /path/to/Lumine2-Ascend/server

# 4 卡全精度 FP16 实时服务（实玩最推荐：纯 NPU 275 ms / 峰值仅 9.3 GiB / 零量化损）
MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ./start_npu.sh

# 双卡全精度 FP16：
# MODEL_PATH=/path/to/Lumine2 TP_SIZE=2 ./start_npu.sh

# 单卡启动（默认 TP_SIZE=1）：
# MODEL_PATH=/path/to/Lumine2 ./start_npu.sh

# 如需仅测纯动作吞吐（Instant 测试模式）：
# MODEL_PATH=/path/to/Lumine2 TP_SIZE=4 ./start_npu.sh --no-reasoning
```

看到 `Uvicorn running on http://0.0.0.0:8000` 且 `curl http://127.0.0.1:8000/health` 返回 `"status": "ok"` 即就绪。

#### 常用环境变量调优

| 变量 | 默认值 | 说明 |
|---|---|---|
| `TP_SIZE` | `1`（多卡机推荐设 `4` 或 `2`） | 张量并行卡数（`1` / `2` / `4`），自动匹配 `ASCEND_RT_VISIBLE_DEVICES` 与 ViT `TP=2` |
| `MODEL_PATH` | `<仓库根目录>/models/Lumine2` | 模型权重目录（可覆盖为任意路径） |
| `ASCEND_RT_VISIBLE_DEVICES` | 按 `TP_SIZE` 自动映射（`0` / `0,1` / `0,1,2,3`） | 容器内可见 NPU 卡号 |
| `ASCEND_W8A8` | `0`（全精度 FP16，**多卡最推荐**） | `0` 全精度 Ascend C FP16 Cube（零损、4 卡与 W8A8 同速）；`1` 开启 W8A8 INT8 Cube（单卡省 5 GiB 显存） |
| `ASCEND_USE_ASCENDC` | `1` | `1` 启用全量 22 核 Ascend C 与 C++ `TpEngine`；`0` 回退纯 PyTorch |
| `MAX_LEN` | `65536` | KV Cache 最大长度（`TP=4` 下也可轻松开到 `131072`，峰值仅 `10.1 GiB`） |
| `OMP_NUM_THREADS` | `8` | 控制主机 OpenMP 线程数，避免多卡 C++ 线程池与 CPU 争抢 |
| `REASONING_TEMPERATURE` / `REASONING_TOP_P` | `0.8` / `0.90` | 抑制长会话思考尾部异常 token |
| `ACTION_TEMPERATURE` / `ACTION_TOP_P` | `1.0` / `0.99` | 保持上游原版动作采样（**切勿调低**，避免静止帧死循环） |
| `ASCEND_USE_MTP` | `1` | `1` 启用 MTP T=4 投机解码，`0` 退回 T=1 |
| `MTP_KV_LEN` / `MTP_LOCAL_MAX_CHUNK` | `8192` / `256` | MTP 局部 KV 长度 / 预填充尾部注入上限 |
| `SASH_BACKEND` | 自动检测 | 可显式指定 `npu` 或 `cuda` |

---

## 5. 容器端口暴露与 Windows《原神》联调

### 5.1 打通 Windows 与容器的 8000 端口

- **方式 A（推荐）：Windows 本机 SSH 隧道**（无需在宿主机开放端口）：
  ```powershell
  ssh -N -L 8000:127.0.0.1:8000 <容器SSH地址或别名>
  ```
- **方式 B：宿主机临时前台 `socat` 转发**（玩完按 `Ctrl+C` 关闭）：
  ```bash
  CONTAINER_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' <你的容器名>)
  socat TCP-LISTEN:18000,bind=0.0.0.0,fork,reuseaddr TCP:${CONTAINER_IP}:8000
  ```

### 5.2 Windows 客户端安装与运行（《原神》国服）

1. **推荐游戏与系统设置**：
   - 《原神》分辨率设为 **1920×1080（1080p）**，中文界面；关闭 MSI Afterburner / RTSS 等左上角 OSD。
   - Windows 显示缩放设为 **100%**，关闭鼠标设置中的「提高指针精确度」。
   - **权限提示**：《原神》（`YuanShen.exe`）要求以 **管理员身份运行 PowerShell**，否则键鼠注入可能无法生效。
2. **首次安装客户端（Windows PowerShell）**：
   ```powershell
   cd client
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```
3. **启动《原神》进入大世界可操作画面，然后运行客户端**：
   ```powershell
   $env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"

   .\.venv\Scripts\python.exe run.py `
     --process-name "YuanShen.exe" `
     --game "genshin_impact_cn" `
     --instruction "推进游戏主线剧情，逐步探索和解锁地图" `
     --start-delay 5 `
     --max-steps 0 `
     --execution-data-path "execution_data/genshin_ascend_run1.jsonl"
   ```

在 5 秒倒计时内切回《原神》窗口即可开始接管；随时按 **`Ctrl+F12`**（全局热键）或在终端按 **`Ctrl+C`** 立即停止。

---

## 6. 代码结构总览

```text
server/
├── install_npu.sh            # 昇腾 910 一键环境安装与 Ascend C 编译脚本
├── requirements-npu.txt      # 昇腾 910 锁定依赖清单
├── start_npu.sh              # 昇腾 910 服务启动脚本（支持 TP_SIZE=1/2/4，默认全精度 FP16 + --reasoning）
├── test_npu_e2e.py           # 19.3 GB 全模型端到端验收脚本（Instant/T=1/Thinking/SSE）
├── docs/
│   └── ASCEND910.zh-CN.md    # 本文档
└── sash/
    ├── server.py             # 上游 SASH 服务端（极简 NPU 后端切换）
    ├── vision_preprocess.py  # 上游视觉预处理独立模块（完整复用）
    ├── bench.py              # 上游标准硬件与延迟剖析基准（支持 NPU + TP=1/2/4）
    └── npu/
        ├── __init__.py       # NPU 后端自动检测与 SASH_BACKEND 覆盖
        ├── processor.py      # 零 transformers 的 Qwen3.5 Tokenizer & ImageProcessor
        ├── ops.py            # FRACTAL_NZ / W8A8 / Ascend C 分发与数值稳定块求逆
        ├── ascendc_ops.py    # 统一 Ascend C 扩展加载与权重离线打包接口
        ├── csrc/             # 全量 Ascend C 融合核与 C++ 多卡引擎源码（22 核）
        │   ├── all_kernels.cpp        # 统一单翻译单元入口与动态物理 AI Core 调度
        │   ├── fp16_gemm_kernels.cpp  # 原生 FP16 Cube GEMM（Decode + Prefill，cos=1.000000）
        │   ├── w8a8_kernels.cpp       # W8A8 INT8×INT8 Cube GEMM（适配 TP=1/2/4）
        │   ├── flash_attn_kernels.cpp # ViT FlashAttention-2 + 2D RoPE 融合核
        │   ├── gqa_flash_kernels.cpp  # GQA Prefill FA2 (融合 Gate) + 参数化 Split-KV Decode
        │   ├── gdn_prefill_kernels.cpp# GDN Prefill 3 阶段分块 WY 流水线（支持 TP=4 HV=8）
        │   ├── gdn_kernels.cpp        # GDN T=4 Decode / Conv1d T=4 / RMSNorm+SiLU / SwiGLU
        │   ├── fused_small_ops.cpp    # AR+Residual+RMSNorm / ViT AR+Bias+LN / Conv1d Prefill / KV Spinback 等
        │   ├── tp_engine.cpp          # 单进程 C++ 多线程直连 PCIe P2P TpEngine (TP=1/2/4) & VitTpEngine (TP=1/2)
        │   ├── torch_bindings.cpp     # 裸指针 OpCommand + TpEngine/VitTpEngine PyTorch 绑定
        │   └── build_ascendc.sh       # bisheng + aarch64/x86_64 统一构建脚本
        ├── grammar.py        # 475 词稀疏动作头、topk(512) 核采样、精确两级分层采样
        └── engine.py         # ViT + M-RoPE + 24 GDN / 8 GQA + MTP T=4 + TP=1/2/4 + SASH 完整执行器
```
