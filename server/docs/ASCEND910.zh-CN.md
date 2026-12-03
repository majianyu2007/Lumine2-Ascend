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
7. **自研 Ascend C（`dav-c100`）TaskQueue 安全融合算子库（`sash/npu/csrc/`）**
   - 统一编译为单一 PyTorch C++ 扩展 `_lumine_ascendc*.so`，通过 `at_npu::native::OpCommand::RunOpApi` 原生入队 `torch_npu` 异步 TaskQueue（零 `TASK_QUEUE_ENABLE=0` 降速、零流顺序竞争），并通过 `rtGetAiCoreCount()` 动态匹配芯片物理 AI Core 数（实测 910B 为 30 核，彻底消除 `blockDim=32` 的双波次尾块惩罚）。
   - **GDN Decode 融合核群（`gdn_kernels.cpp`）**：
     - `gdn_step_t4_fused`：1 Core = 1 Value Head，64 KB FP32 状态 `S[128,128]` 全程驻留片上 UB 跑完 4 步递推并异步 `MTE3` 写出 `rec0/rec1/rec2` 回滚快照，24 层耗时 **`38.97 ms → 7.21 ms`（5.4×，输出误差 `1.5e-5`）**；
     - `causal_conv1d_step_t4_fused`：零拷贝直读非连续 `in_out` 切片并同步写回 `conv_buf`/`conv_state`，24 层 **`18.25 ms → 6.09 ms`（3.0×）**；
     - `plain_rms_norm_gated_fused`（24 层 `11.50 ms → 3.97 ms`）与 `swiglu_fused`（32 层 Decode 提速 `1.19×`）。
   - **W8A8 INT8×INT8 Cube 线性算子（`w8a8_kernels.cpp`，绕开 CANN 8.0 无 `d801` `aclnnQuantMatmul` 二进制的限制）**：
     - 基于 `dav-c100` 硬件 `Mmad<int32_t, int8_t, int8_t>`（512 TOPS 单元）与离线打包权重 `[N/128, K/32, 8, 16, 32]`，实现每 token 动态对称量化 + 每通道 INT8 权重 + L0C→UB INT32 反量化；
     - Decode 单核融合零 workspace（冷 L2 实测 **1.64×–2.58×**，高达 **1,020 GB/s**，达 HBM 峰值 98%）；Prefill 2D 双缓冲 `B1` 流水（冷 L2 实测 **3.46×–3.83×**，端到端 **263–285 TOPS**）。
     - 默认启用 `ASCEND_W8A8_SKIP_DOWN=1` 将 `mlp.down_proj` 保持 FP16，避开 Qwen3.5 SwiGLU 激活离群值（32 层 **5/5 步贪婪 token 与 FP16 完全一致**，同时仍省 **5.12 GiB** HBM）。
8. **Prefill 与注意力优化 & CANN 维度兼容**
   - ViT 27 层 SDPA 将 `HD=72` 零填充至 `128`（保持 `scale=72^-0.5` 数学等价，省 ~31 ms）；GDN Prefill 升级至 `C=128` 混合精度（Cube FP16 + 块求逆与状态 FP32，`9.61 ms → 5.09 ms/层`）；GQA Prefill/Decode 采用预缩放 FP16 分数与缓存掩码（提速 1.9–2.5×）。
   - 启用 `torch.npu.set_compile_mode(jit_compile=False)`；将 `server.py::_image_preprocess` 中 9D `unsqueeze` 展平为 5D（避开 CANN 8D 上限）。

---

## 3. 单卡昇腾 910 实测性能（`Lumine2` 19.3 GB，720p 原神提示词）

以下数据均在单卡第一代昇腾 910（`d801`，`MAX_LEN=32768`，`MTP_KV_LEN=8192`，720p 画面）上通过 `server/test_npu_e2e.py` 实测获得，展示从初版 FP16 移植到完整 Ascend C + W8A8 优化的演进：

| 指标 | 初版基线 (FP16 NZ) | Tier 1 (算法/掩码/scatter_) | Tier 3 (+ Ascend C GDN/Conv/RMS/SwiGLU) | **Tier 4 默认 (`W8A8` + `SKIP_DOWN=1`)** | **全量 W8A8 (`SKIP_DOWN=0`)** |
|---|---:|---:|---:|---:|---:|
| 权重 HBM / 就绪常驻 / 峰值 | `18.53 / 19.77 / 21.76 GiB` | `18.53 / 19.77 / 21.76 GiB` | `18.53 / 19.77 / 20.73 GiB` | **`13.41 / 14.65 / 18.95 GiB`** | **`11.87 / 13.10 / 18.53 GiB`** |
| Warm Prefill（893 tok + ViT 720p） | `582–634 ms` | `476–488 ms` | `499–504 ms` | **`446–500 ms`** | **`449–505 ms`** |
| **3 步 MTP 动作解码 (`decode_ms`)** | `~325 ms` (`~108 ms/步`) | `~255 ms` (`~85 ms/步`) | `160.4 ms` (`53.5 ms/步`) | **`142.0 ms` (`47.3 ms/步`)** | **`135.1 ms` (`45.0 ms/步`)** |
| **Warm 动作步（NPU 墙钟 / HTTP 均耗）** | `~910 ms` / `980.3 ms` | `~732 ms` / `849.0 ms` | `665 ms` / `760 ms` | **`608–673 ms` / `715.6 ms`** | **`616–645 ms` / `688.7 ms`** |
| **Adaptive Thinking 单步（MTP T=4）** | `161.2 ms/步` | `88.5 ms/步` | `65.7 ms/步` | **`55.9 ms/步`（38 tok 共 `1.97 s`）** | **`53.0 ms/步`（42 tok 共 `2.09 s`）** |
| SASH 异步压缩（`compact_ms`） | `401.6 ms` | `290.7 ms` | `308.1 ms` | **`274.5 ms`** | **`273.0 ms`** |
| 精度一致性 | CPU FP32 `cos=0.999987` | 同左 | 算子误差 `1.5e-5` | **32 层 5/5 贪婪一致 (`cos≤0.9967`)** | 32 层 4/5 贪婪一致 |

> **实时体验说明**：经过 4 阶段优化，单卡第一代 910（`d801`）的 720p 常规动作步已压至 **~0.61–0.71 秒**（约 1.5 Hz），思考步提速 **~3×** 至 ~2 秒内完成，显存常驻仅 **14.65 GiB**。官方 Windows 客户端内置动作边界键位自动释放（`default_handoff_release_keys` 含 `W/A/S/D`），在《原神》大世界探索、对话推进、菜单交互与轻度战斗中不会卡键。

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

推荐在 `tmux` 中启动，`start_npu.sh` 默认启用 **Adaptive Thinking 动态思考模式（`--reasoning`，搭配 `--action-window-frames 48 --reasoning-history-rounds 12 --force-thinking-steps 48`）** 监听 `0.0.0.0:8000`——既与上游官方实玩推荐保持一致，又保证在单卡 32 GB HBM（`MAX_LEN=65536`）内平滑滑动不溢出：

```bash
tmux new -s lumine2
cd /path/to/Lumine2-Ascend/server

# 默认：Adaptive Thinking 模式（实玩推荐，每步常规动作 ~0.9s，偶发思考步 ~2.5~4s）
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
| `ASCEND_W8A8` | `1` | `1` 启用自研 Ascend C W8A8 INT8 Cube 线性层（需已编译扩展）；`0` 使用 FP16 `FRACTAL_NZ` |
| `ASCEND_W8A8_SKIP_DOWN` | `1` | `1` 将 `mlp.down_proj` 保留 FP16 避开离群值（推荐默认）；`0` 全量 W8A8 再省 1.5 GiB 显存 |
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
        ├── csrc/             # Ascend C 融合核源码（GDN/Conv1d/RMSNorm/SwiGLU/W8A8 Cube + OpCommand 绑定）
        │   ├── all_kernels.cpp
        │   ├── gdn_kernels.cpp
        │   ├── w8a8_kernels.cpp
        │   ├── torch_bindings.cpp
        │   └── build_ascendc.sh
        ├── grammar.py        # 475 词稀疏动作头、topk(512) 核采样、精确两级分层采样
        └── engine.py         # ViT + M-RoPE + 24 GDN / 8 GQA + MTP T=4 + SASH 完整执行器
```
