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
6. **475 词稀疏动作头 + 精确两级分层采样（`sash/npu/grammar.py`）**
   - 复用上游字节级 BPE 动作 DFA，将非思考态输出头从全词表 `248,320` 行（2,034 MB）压缩为 475 行（对齐 480 行 `FRACTAL_NZ`，仅 **3.9 MB**，单步投影 `0.055 ms`）。
   - 思考态全词表采样加入数学完全等价的 `topk(512)` 核采样快路径（`0.116 ms` vs `sort(248K)` `1.506 ms`）以及精确两级分层块采样（`248,320 = 485 × 512`，**`0.373 ms`** vs `aclnnMultinomial(248K)` `6.516 ms`，提速 **17.5×**），使思考模式单 token 解码耗时从 `114.0 ms/tok` 降至 **`52.5 ms/tok`**（**2.17×** 提速）。
7. **禁用在线 TBE 编译 & CANN 维度兼容**
   - 启用 `torch.npu.set_compile_mode(jit_compile=False)` 消除数分钟级 TBE 在线编译卡顿；将 `server.py::_image_preprocess` 中 9D `unsqueeze` 展平为 5D（避开 CANN `aclnnInplaceCopy` 8D 上限）。

---

## 3. 单卡昇腾 910 实测性能（`Lumine2` 19.3 GB，720p 原神提示词）

以下数据均在单卡第一代昇腾 910（`d801`，`MAX_LEN=65536`，`MTP_KV_LEN=8192`，`MTP_LOCAL_MAX_CHUNK=256`）上通过 `server/test_npu_e2e.py` 实测获得：

| 指标 | 实测结果 | 备注 |
|---|---|---|
| 权重加载 + Warmup | **53.2 s**（Warmup **2.23 s**） | `post_warmup_jit_compiles=0` |
| 显存占用（HBM） | 权重 **18.53 GiB** / 引擎常驻 **20.78 GiB** / 全程峰值 **21.74 GiB** | 32 GiB HBM 剩余 ~10 GiB 裕量 |
| **Instant 模式（MTP T=4，推荐日常联调）** | Warm 单步 **843–973 ms**（NPU 墙钟），HTTP 均耗 **940–980 ms** | Prefill 893 tok: `582–634 ms`；Decode 13 tok: **`248–261 ms`**（3 步，接受率 100%，~19–20 ms/tok），0 重试 |
| **Instant 模式（T=1 对照，`ASCEND_USE_MTP=0`）** | Warm HTTP 均耗 **1297–1319 ms** | Decode 13 tok: `633–646 ms`（12 步）；MTP T=4 解码提速 **~2.4–2.5×** |
| **Adaptive Thinking 模式（`--reasoning`，MTP T=4）** | 思考+动作 45 tok：Prefill `1099 ms` + Decode **`2361 ms`**（**`52.5 ms/tok`**） | 接受率 `0.529` `[0.824, 0.529, 0.235]`；SASH 异步压缩 **`401.6 ms`**；后续动作步 NPU 仅 **`843 ms`** |
| **SSE 流式输出（`stream=True`）** | 通过 | `stream_buffered=True`，动作校验 0 重试 |

> **实时体验说明**：受限于第一代 910（`d801`）无原生 FP8 Tensor Core，720p 单步延迟约 **0.9–1.0 秒**（约 1 Hz，相比 RTX 5090 FP8 的 5 Hz 较慢）。但官方 Windows 客户端内置动作边界键位自动释放（`default_handoff_release_keys` 含 `W/A/S/D`），在《原神》大世界探索、对话推进、菜单交互与轻度战斗中不会卡键，具备完整可玩性。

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
| `ASCEND_USE_MTP` | `1` | `1` 启用 MTP T=4 投机解码，`0` 退回 T=1 |
| `ASCEND_USE_NZ` | `1` | `1` 启用 `FRACTAL_NZ` 私有格式加速（强烈建议开启） |
| `MAX_LEN` | `65536` | KV Cache 最大长度（32 GB HBM 稳妥值） |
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
        ├── ops.py            # FRACTAL_NZ 线性层、Gemma RMSNorm、3D 块求逆 GDN、BNSD GQA、Conv1d
        ├── grammar.py        # 475 词稀疏动作头、topk(512) 核采样、精确两级分层采样
        └── engine.py         # ViT + M-RoPE + 24 GDN / 8 GQA + MTP T=4 + SASH 完整执行器
```
