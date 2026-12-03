// Ascend C fused small operators for Lumine2-Ascend on Huawei Ascend 910 (dav-c100, CANN 8.0.0).
//
// Kernels:
//   1. gqa_qk_norm_rope_kvwrite_kernel : Fuses QKV de-interleave (q, gate, k, v) + Gemma RMSNorm
//                                        on Q & K (D=256) + partial M-RoPE (rot_dims=64) + direct
//                                        write of K & V into BNSD KV cache [4, MAX_LEN, 256].
//                                        Replaces ~18 tiny PyTorch/aclnn launches per GQA layer!
//   2. swiglu_wide_kernel              : Wide-tile (4096) FP32-compute SwiGLU for LLM Prefill.
//   3. vit_gelu_tanh_kernel            : Exact tanh-approx GELU via x / (1 + exp(-2*u)) with
//                                        4096-element tiles for ViT MLP (27 blocks + merger).
//   4. vit_fp32_layernorm_kernel       : Fused FP16->FP32->FP16 LayerNorm (D=1152 = 18*64)
//                                        avoiding intermediate [N, 1152] FP32 HBM traffic.

#include "kernel_operator.h"

using namespace AscendC;

namespace {

// ============================================================================
// Kernel 1: gqa_qk_norm_rope_kvwrite_kernel
// ============================================================================
// Q_H = 16, KV_H = 4, D = 256, ROT_DIMS = 64 (half = 32 floats = 128B, 32B aligned!)
// qkv layout per token (row stride = 10240 halfs):
//   [0 .. 8192)     : 16 heads of [q(256), gate(256)] interleaved (each head = 512 halfs)
//   [8192 .. 9216)  : 4 heads of k(256)
//   [9216 .. 10240) : 4 heads of v(256)
extern "C" __global__ __aicore__ void gqa_qk_norm_rope_kvwrite_kernel(
    GM_ADDR qkv_addr,
    GM_ADDR qn_p1_addr,
    GM_ADDR kn_p1_addr,
    GM_ADDR cos_addr,
    GM_ADDR sin_addr,
    GM_ADDR q_out_addr,
    GM_ADDR gate_out_addr,
    GM_ADDR k_cache_addr,
    GM_ADDR v_cache_addr,
    uint32_t T,
    uint32_t kv_start,
    uint32_t max_len,
    float eps)
{
    constexpr uint32_t QH = 16;
    constexpr uint32_t KVH = 4;
    constexpr uint32_t D = 256;
    constexpr uint32_t ROT = 64;
    constexpr uint32_t ROT_HALF = 32;
    constexpr uint32_t ITEMS_PER_TOK = QH + KVH; // 20 (0..15: Q+gate, 16..19: K+V)
    constexpr uint32_t QKV_STRIDE = QH * 2 * D + 2 * KVH * D; // 10240
    constexpr float INV_D = 1.0f / 256.0f;

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalItems = T * ITEMS_PER_TOK;
    const uint32_t baseItems = totalItems / coreNum;
    const uint32_t remItems = totalItems % coreNum;
    const uint32_t itemStart = coreIdx * baseItems + (coreIdx < remItems ? coreIdx : remItems);
    const uint32_t itemCount = baseItems + (coreIdx < remItems ? 1 : 0);
    if (itemCount == 0) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 24 * 1024);

    GlobalTensor<half> qkvGm, qnGm, knGm, cosGm, sinGm, qOutGm, gateOutGm, kCacheGm, vCacheGm;
    qkvGm.SetGlobalBuffer((__gm__ half*)qkv_addr, (uint64_t)T * QKV_STRIDE);
    qnGm.SetGlobalBuffer((__gm__ half*)qn_p1_addr, D);
    knGm.SetGlobalBuffer((__gm__ half*)kn_p1_addr, D);
    cosGm.SetGlobalBuffer((__gm__ half*)cos_addr, (uint64_t)T * ROT);
    sinGm.SetGlobalBuffer((__gm__ half*)sin_addr, (uint64_t)T * ROT);
    qOutGm.SetGlobalBuffer((__gm__ half*)q_out_addr, (uint64_t)T * QH * D);
    gateOutGm.SetGlobalBuffer((__gm__ half*)gate_out_addr, (uint64_t)T * QH * D);
    kCacheGm.SetGlobalBuffer((__gm__ half*)k_cache_addr, (uint64_t)KVH * max_len * D);
    vCacheGm.SetGlobalBuffer((__gm__ half*)v_cache_addr, (uint64_t)KVH * max_len * D);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  qnH     = ub[0].ReinterpretCast<half>();        //  512 B
    LocalTensor<half>  knH     = ub[512].ReinterpretCast<half>();      //  512 B
    LocalTensor<half>  xH      = ub[1024].ReinterpretCast<half>();     //  512 B
    LocalTensor<half>  auxH    = ub[1536].ReinterpretCast<half>();     //  512 B (gate or V)
    LocalTensor<half>  cosH    = ub[2048].ReinterpretCast<half>();     //  128 B
    LocalTensor<half>  sinH    = ub[2176].ReinterpretCast<half>();     //  128 B
    LocalTensor<half>  outH    = ub[2560].ReinterpretCast<half>();     //  512 B
    LocalTensor<float> qnF     = ub[4096].ReinterpretCast<float>();    // 1024 B
    LocalTensor<float> knF     = ub[5120].ReinterpretCast<float>();    // 1024 B
    LocalTensor<float> xF      = ub[6144].ReinterpretCast<float>();    // 1024 B
    LocalTensor<float> sqF     = ub[7168].ReinterpretCast<float>();    // 1024 B
    LocalTensor<float> workF   = ub[8192].ReinterpretCast<float>();    //  256 B
    LocalTensor<float> sumBuf  = ub[8448].ReinterpretCast<float>();    //   64 B
    LocalTensor<float> ones8   = ub[8512].ReinterpretCast<float>();    //   64 B
    LocalTensor<float> cosF    = ub[8704].ReinterpretCast<float>();    //  256 B (64 floats)
    LocalTensor<float> sinF    = ub[8960].ReinterpretCast<float>();    //  256 B
    LocalTensor<float> y0F     = ub[9216].ReinterpretCast<float>();    //  128 B (32 floats)
    LocalTensor<float> y1F     = ub[9344].ReinterpretCast<float>();    //  128 B
    LocalTensor<float> tmp32   = ub[9472].ReinterpretCast<float>();    //  128 B

    // Load norm weights once per core
    DataCopy(qnH, qnGm, D);
    DataCopy(knH, knGm, D);
    Duplicate(ones8, 1.0f, 8);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(qnF, qnH, RoundMode::CAST_NONE, D);
    Cast(knF, knH, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    uint32_t cachedTok = 0xFFFFFFFFu;

    for (uint32_t idx = 0; idx < itemCount; ++idx) {
        const uint32_t item = itemStart + idx;
        const uint32_t tok = item / ITEMS_PER_TOK;
        const uint32_t slot = item % ITEMS_PER_TOK;
        const bool isQ = (slot < QH);

        if (idx > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        const bool loadRope = (tok != cachedTok);
        if (loadRope) {
            cachedTok = tok;
            DataCopy(cosH, cosGm[(uint64_t)tok * ROT], ROT);
            DataCopy(sinH, sinGm[(uint64_t)tok * ROT], ROT);
        }

        const uint64_t rowBase = (uint64_t)tok * QKV_STRIDE;
        if (isQ) {
            // slot = q head h in 0..15; interleaved [q(256), gate(256)]
            const uint64_t qOff = rowBase + (uint64_t)slot * (2 * D);
            DataCopy(xH, qkvGm[qOff], D);
            DataCopy(auxH, qkvGm[qOff + D], D);
        } else {
            // kh = slot - 16 in 0..3
            const uint32_t kh = slot - QH;
            const uint64_t kOff = rowBase + (uint64_t)(QH * 2 * D) + (uint64_t)kh * D;
            const uint64_t vOff = rowBase + (uint64_t)(QH * 2 * D + KVH * D) + (uint64_t)kh * D;
            DataCopy(xH, qkvGm[kOff], D);
            DataCopy(auxH, qkvGm[vOff], D);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (loadRope) {
            Cast(cosF, cosH, RoundMode::CAST_NONE, ROT);
            Cast(sinF, sinH, RoundMode::CAST_NONE, ROT);
        }
        Cast(xF, xH, RoundMode::CAST_NONE, D);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        // Gemma RMSNorm in FP32 (weight already pre-shifted to 1 + w)
        Duplicate(sumBuf, 0.0f, 8);
        Mul(sqF, xF, xF, D);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(workF, sqF, 64, 4, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sumBuf, workF, 4, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(sumBuf, sumBuf, INV_D, 8);
        PipeBarrier<PIPE_V>();
        Adds(sumBuf, sumBuf, eps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(sumBuf, sumBuf, 8);
        PipeBarrier<PIPE_V>();
        Div(sumBuf, ones8, sumBuf, 8);

        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float invRms = sumBuf.GetValue(0);

        Muls(xF, xF, invRms, D);
        PipeBarrier<PIPE_V>();
        Mul(xF, xF, isQ ? qnF : knF, D);
        PipeBarrier<PIPE_V>();

        // Partial M-RoPE on first 64 dims (x0 = xF[0..31], x1 = xF[32..63])
        // y0 = x0 * cos - x1 * sin, y1 = x1 * cos + x0 * sin
        Mul(y0F, xF[0], cosF[0], ROT_HALF);
        Mul(tmp32, xF[ROT_HALF], sinF[0], ROT_HALF);
        PipeBarrier<PIPE_V>();
        Sub(y0F, y0F, tmp32, ROT_HALF);
        PipeBarrier<PIPE_V>();

        Mul(y1F, xF[ROT_HALF], cosF[0], ROT_HALF);
        Mul(tmp32, xF[0], sinF[0], ROT_HALF);
        PipeBarrier<PIPE_V>();
        Add(y1F, y1F, tmp32, ROT_HALF);
        PipeBarrier<PIPE_V>();

        DataCopy(xF[0], y0F, ROT_HALF);
        DataCopy(xF[ROT_HALF], y1F, ROT_HALF);
        PipeBarrier<PIPE_V>();

        Cast(outH, xF, RoundMode::CAST_NONE, D);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);

        if (isQ) {
            const uint64_t outOff = ((uint64_t)tok * QH + slot) * D;
            DataCopy(qOutGm[outOff], outH, D);
            DataCopy(gateOutGm[outOff], auxH, D);
        } else {
            const uint32_t kh = slot - QH;
            const uint64_t kvOff = ((uint64_t)kh * max_len + (kv_start + tok)) * D;
            DataCopy(kCacheGm[kvOff], outH, D);
            DataCopy(vCacheGm[kvOff], auxH, D);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 2: swiglu_wide_kernel (Tile = 4096 for Prefill M > 16)
// ============================================================================
extern "C" __global__ __aicore__ void swiglu_wide_kernel(
    GM_ADDR gu_addr,
    GM_ADDR out_addr,
    uint32_t M,
    uint32_t H)
{
    constexpr uint32_t TILE = 4096;
    const uint32_t tilesPerRow = (H + TILE - 1) / TILE;
    const uint64_t totalTiles = (uint64_t)M * tilesPerRow;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t tileStart = static_cast<uint32_t>((totalTiles * coreIdx) / coreNum);
    const uint32_t tileEnd = static_cast<uint32_t>((totalTiles * (coreIdx + 1)) / coreNum);
    if (tileStart >= tileEnd) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    GlobalTensor<half> guGm, outGm;
    const uint64_t outElems = (uint64_t)M * H;
    guGm.SetGlobalBuffer((__gm__ half*)gu_addr, outElems * 2);
    outGm.SetGlobalBuffer((__gm__ half*)out_addr, outElems);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  gH     = ub[0].ReinterpretCast<half>();        //  8192 B
    LocalTensor<half>  uH     = ub[8192].ReinterpretCast<half>();     //  8192 B
    LocalTensor<half>  oH     = ub[16384].ReinterpretCast<half>();    //  8192 B
    LocalTensor<float> gF     = ub[24576].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> uF     = ub[40960].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> tmpF   = ub[57344].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> cap80F = ub[73728].ReinterpretCast<float>();   // 16384 B

    Duplicate(cap80F, 80.0f, TILE);
    PipeBarrier<PIPE_V>();

    for (uint32_t ti = tileStart; ti < tileEnd; ++ti) {
        if (ti > tileStart) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        const uint32_t row = ti / tilesPerRow;
        const uint32_t col = (ti - row * tilesPerRow) * TILE;
        const uint32_t rem = H - col;
        const uint32_t cnt = (rem < TILE) ? rem : TILE;

        const uint64_t rowBase = (uint64_t)row * H;
        const uint64_t gOff = rowBase * 2 + col;
        const uint64_t uOff = gOff + H;
        const uint64_t oOff = rowBase + col;

        DataCopy(gH, guGm[gOff], cnt);
        DataCopy(uH, guGm[uOff], cnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(gF, gH, RoundMode::CAST_NONE, cnt);
        Cast(uF, uH, RoundMode::CAST_NONE, cnt);
        if (ti + 1 < tileEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        Muls(tmpF, gF, -1.0f, cnt);
        PipeBarrier<PIPE_V>();
        Min(tmpF, tmpF, cap80F, cnt);
        PipeBarrier<PIPE_V>();
        Exp(tmpF, tmpF, cnt);
        PipeBarrier<PIPE_V>();
        Adds(tmpF, tmpF, 1.0f, cnt);
        PipeBarrier<PIPE_V>();
        Div(gF, gF, tmpF, cnt);
        PipeBarrier<PIPE_V>();
        Mul(gF, gF, uF, cnt);
        PipeBarrier<PIPE_V>();

        if (ti > tileStart) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(oH, gF, RoundMode::CAST_NONE, cnt);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[oOff], oH, cnt);
        if (ti + 1 < tileEnd) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 3: vit_gelu_tanh_kernel
// ============================================================================
// Exact tanh-approximation GELU:
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//   = x / (1 + exp(-2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2)))
// Uses 4096-element tiles with exact FP32 arithmetic, zero overflow via Min/Max [-80, 80].
extern "C" __global__ __aicore__ void vit_gelu_tanh_kernel(
    GM_ADDR x_addr,
    GM_ADDR out_addr,
    uint64_t total_elems)
{
    constexpr uint32_t TILE = 4096;
    constexpr float NEG_TWO_SQRT_2_PI = -1.5957691216057308f; // -2 * sqrt(2/pi)
    constexpr float GELU_C = 0.044715f;

    const uint64_t totalTiles = (total_elems + TILE - 1) / TILE;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint64_t tileStart = (totalTiles * coreIdx) / coreNum;
    const uint64_t tileEnd = (totalTiles * (coreIdx + 1)) / coreNum;
    if (tileStart >= tileEnd) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    GlobalTensor<half> xGm, outGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_addr, total_elems);
    outGm.SetGlobalBuffer((__gm__ half*)out_addr, total_elems);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  xH     = ub[0].ReinterpretCast<half>();        //  8192 B
    LocalTensor<half>  oH     = ub[8192].ReinterpretCast<half>();     //  8192 B
    LocalTensor<float> xF     = ub[16384].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> tmpF   = ub[32768].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> capPos = ub[49152].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> capNeg = ub[65536].ReinterpretCast<float>();   // 16384 B

    Duplicate(capPos, 80.0f, TILE);
    Duplicate(capNeg, -80.0f, TILE);
    PipeBarrier<PIPE_V>();

    for (uint64_t ti = tileStart; ti < tileEnd; ++ti) {
        if (ti > tileStart) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        const uint64_t off = ti * TILE;
        const uint64_t rem = total_elems - off;
        const uint32_t cnt = (rem < TILE) ? static_cast<uint32_t>(rem) : TILE;

        DataCopy(xH, xGm[off], cnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(xF, xH, RoundMode::CAST_NONE, cnt);
        if (ti + 1 < tileEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        // tmp = -2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2)
        Mul(tmpF, xF, xF, cnt);
        PipeBarrier<PIPE_V>();
        Muls(tmpF, tmpF, GELU_C, cnt);
        PipeBarrier<PIPE_V>();
        Adds(tmpF, tmpF, 1.0f, cnt);
        PipeBarrier<PIPE_V>();
        Mul(tmpF, tmpF, xF, cnt);
        PipeBarrier<PIPE_V>();
        Muls(tmpF, tmpF, NEG_TWO_SQRT_2_PI, cnt);
        PipeBarrier<PIPE_V>();
        Min(tmpF, tmpF, capPos, cnt);
        PipeBarrier<PIPE_V>();
        Max(tmpF, tmpF, capNeg, cnt);
        PipeBarrier<PIPE_V>();
        Exp(tmpF, tmpF, cnt);
        PipeBarrier<PIPE_V>();
        Adds(tmpF, tmpF, 1.0f, cnt);
        PipeBarrier<PIPE_V>();
        Div(xF, xF, tmpF, cnt);
        PipeBarrier<PIPE_V>();

        if (ti > tileStart) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(oH, xF, RoundMode::CAST_NONE, cnt);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[off], oH, cnt);
        if (ti + 1 < tileEnd) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 4: vit_fp32_layernorm_kernel (D divisible by 64, e.g., D=1152 = 18*64)
// ============================================================================
// Fused FP16 -> FP32 LayerNorm -> FP16 (handles ViT Block 26 max_abs ~ 12,024 cleanly!).
extern "C" __global__ __aicore__ void vit_fp32_layernorm_kernel(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR b_addr,
    GM_ADDR out_addr,
    uint32_t N,
    uint32_t D,
    float eps)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t rowStart = (N * coreIdx) / coreNum;
    const uint32_t rowEnd = (N * (coreIdx + 1)) / coreNum;
    if (rowStart >= rowEnd) {
        return;
    }

    const uint32_t dRep64 = D / 64; // 18 for D=1152
    const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(D));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    GlobalTensor<half> xGm, outGm;
    GlobalTensor<float> wGm, bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_addr, (uint64_t)N * D);
    outGm.SetGlobalBuffer((__gm__ half*)out_addr, (uint64_t)N * D);
    wGm.SetGlobalBuffer((__gm__ float*)w_addr, D);
    bGm.SetGlobalBuffer((__gm__ float*)b_addr, D);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  xH     = ub[0].ReinterpretCast<half>();        // 2304 B (<= 4096 B)
    LocalTensor<half>  oH     = ub[4096].ReinterpretCast<half>();     // 2304 B
    LocalTensor<float> wF     = ub[8192].ReinterpretCast<float>();    // 4608 B (<= 8192 B)
    LocalTensor<float> bF     = ub[16384].ReinterpretCast<float>();   // 4608 B
    LocalTensor<float> xF     = ub[22528].ReinterpretCast<float>();   // 4608 B
    LocalTensor<float> sqF    = ub[27136].ReinterpretCast<float>();   // 4608 B -> 31744 B!
    LocalTensor<float> workF  = ub[31744].ReinterpretCast<float>();   //  256 B (<= 64 floats)
    LocalTensor<float> sumBuf = ub[32000].ReinterpretCast<float>();   //   64 B
    LocalTensor<float> ones8  = ub[32064].ReinterpretCast<float>();   //   64 B

    DataCopy(wF, wGm, D);
    DataCopy(bF, bGm, D);
    Duplicate(ones8, 1.0f, 8);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t r = rowStart; r < rowEnd; ++r) {
        if (r > rowStart) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        const uint64_t off = (uint64_t)r * D;
        DataCopy(xH, xGm[off], D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(xF, xH, RoundMode::CAST_NONE, D);
        if (r + 1 < rowEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        // 1. mean = sum(x) / D
        Duplicate(sumBuf, 0.0f, 8);
        WholeReduceSum<float>(workF, xF, 64, dRep64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sumBuf, workF, dRep64, 1, 1, 1, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float negMean = -sumBuf.GetValue(0) * invD;

        // 2. xc = x - mean; var = sum(xc^2) / D
        Adds(xF, xF, negMean, D);
        PipeBarrier<PIPE_V>();
        Mul(sqF, xF, xF, D);
        PipeBarrier<PIPE_V>();
        Duplicate(sumBuf, 0.0f, 8);
        WholeReduceSum<float>(workF, sqF, 64, dRep64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sumBuf, workF, dRep64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(sumBuf, sumBuf, invD, 8);
        PipeBarrier<PIPE_V>();
        Adds(sumBuf, sumBuf, eps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(sumBuf, sumBuf, 8);
        PipeBarrier<PIPE_V>();
        Div(sumBuf, ones8, sumBuf, 8);

        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float invStd = sumBuf.GetValue(0);

        // 3. y = xc * invStd * w + b -> FP16
        Muls(xF, xF, invStd, D);
        PipeBarrier<PIPE_V>();
        Mul(xF, xF, wF, D);
        PipeBarrier<PIPE_V>();
        Add(xF, xF, bF, D);
        PipeBarrier<PIPE_V>();

        if (r > rowStart) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(oH, xF, RoundMode::CAST_NONE, D);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[off], oH, D);
        if (r + 1 < rowEnd) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" void gqa_qk_norm_rope_kvwrite_fused_do(
    void* stream,
    void* qkv,
    void* qn_p1,
    void* kn_p1,
    void* cos,
    void* sin,
    void* q_out,
    void* gate_out,
    void* k_cache,
    void* v_cache,
    uint32_t T,
    uint32_t kv_start,
    uint32_t max_len,
    float eps)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t totalItems = T * 20;
    const uint32_t blockDim = (totalItems < cores) ? totalItems : cores;

    gqa_qk_norm_rope_kvwrite_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(qkv),
        static_cast<uint8_t*>(qn_p1),
        static_cast<uint8_t*>(kn_p1),
        static_cast<uint8_t*>(cos),
        static_cast<uint8_t*>(sin),
        static_cast<uint8_t*>(q_out),
        static_cast<uint8_t*>(gate_out),
        static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(v_cache),
        T, kv_start, max_len, eps);
}

extern "C" void swiglu_wide_fused_do(
    void* stream,
    void* gu,
    void* out,
    uint32_t M,
    uint32_t H)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint64_t tiles = (uint64_t)M * ((H + 4095) / 4096);
    const uint32_t blockDim = (tiles < cores) ? static_cast<uint32_t>(tiles) : cores;

    swiglu_wide_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(gu),
        static_cast<uint8_t*>(out),
        M, H);
}

extern "C" void vit_gelu_tanh_fused_do(
    void* stream,
    void* x,
    void* out,
    uint64_t total_elems)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint64_t tiles = (total_elems + 4095) / 4096;
    const uint32_t blockDim = (tiles < cores) ? static_cast<uint32_t>(tiles) : cores;

    vit_gelu_tanh_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(x),
        static_cast<uint8_t*>(out),
        total_elems);
}

extern "C" void vit_fp32_layernorm_fused_do(
    void* stream,
    void* x,
    void* w,
    void* b,
    void* out,
    uint32_t N,
    uint32_t D,
    float eps)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (N < cores) ? N : cores;

    vit_fp32_layernorm_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(x),
        static_cast<uint8_t*>(w),
        static_cast<uint8_t*>(b),
        static_cast<uint8_t*>(out),
        N, D, eps);
}
