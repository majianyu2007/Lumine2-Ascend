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
    uint32_t q_h,
    uint32_t kv_h,
    float eps)
{
    constexpr uint32_t D = 256;
    constexpr uint32_t ROT = 64;
    constexpr uint32_t ROT_HALF = 32;
    const uint32_t ITEMS_PER_TOK = q_h + kv_h;
    const uint32_t QKV_STRIDE = q_h * 2 * D + 2 * kv_h * D;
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
    qOutGm.SetGlobalBuffer((__gm__ half*)q_out_addr, (uint64_t)T * q_h * D);
    gateOutGm.SetGlobalBuffer((__gm__ half*)gate_out_addr, (uint64_t)T * q_h * D);
    kCacheGm.SetGlobalBuffer((__gm__ half*)k_cache_addr, (uint64_t)kv_h * max_len * D);
    vCacheGm.SetGlobalBuffer((__gm__ half*)v_cache_addr, (uint64_t)kv_h * max_len * D);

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
        const bool isQ = (slot < q_h);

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
            // slot = q head h in 0..q_h-1; interleaved [q(256), gate(256)]
            const uint64_t qOff = rowBase + (uint64_t)slot * (2 * D);
            DataCopy(xH, qkvGm[qOff], D);
            DataCopy(auxH, qkvGm[qOff + D], D);
        } else {
            // kh = slot - q_h in 0..kv_h-1
            const uint32_t kh = slot - q_h;
            const uint64_t kOff = rowBase + (uint64_t)(q_h * 2 * D) + (uint64_t)kh * D;
            const uint64_t vOff = rowBase + (uint64_t)(q_h * 2 * D + kv_h * D) + (uint64_t)kh * D;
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
            const uint64_t outOff = ((uint64_t)tok * q_h + slot) * D;
            DataCopy(qOutGm[outOff], outH, D);
            DataCopy(gateOutGm[outOff], auxH, D);
        } else {
            const uint32_t kh = slot - q_h;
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


// ============================================================================
// Kernel 5: gemma_rms_norm_fused_kernel (D = 4096, mode = 0/1/2/4)
// ============================================================================
// Unified fused residual + TP2/TP4 allreduce sum + Gemma RMSNorm in exact FP32:
//   mode == 0 : h_out = GemmaRMSNorm(x, w_p1)
//   mode == 1 : x += p0;                 if (h_out) h_out = GemmaRMSNorm(x, w_p1)
//   mode == 2 : x += p0 + p1;            if (h_out) h_out = GemmaRMSNorm(x, w_p1)
//   mode == 4 : x += p0 + p1 + p2 + p3;  if (h_out) h_out = GemmaRMSNorm(x, w_p1)
extern "C" __global__ __aicore__ void gemma_rms_norm_fused_kernel(
    GM_ADDR x_addr,
    GM_ADDR p0_addr,
    GM_ADDR p1_addr,
    GM_ADDR p2_addr,
    GM_ADDR p3_addr,
    GM_ADDR w_p1_addr,
    GM_ADDR h_out_addr,
    uint32_t M,
    uint32_t D,
    uint32_t mode,
    float eps)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseRows = M / coreNum;
    const uint32_t remRows = M % coreNum;
    const uint32_t rowStart = coreIdx * baseRows + (coreIdx < remRows ? coreIdx : remRows);
    const uint32_t rowEnd = rowStart + baseRows + (coreIdx < remRows ? 1 : 0);
    if (rowStart >= rowEnd) {
        return;
    }

    const bool doNorm = (w_p1_addr != nullptr && h_out_addr != nullptr);
    const uint32_t dRep64 = D / 64; // 64 for D=4096
    const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(D));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 100 * 1024);

    GlobalTensor<half> xGm, p0Gm, p1Gm, p2Gm, p3Gm, wGm, hOutGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_addr, (uint64_t)M * D);
    if (mode >= 1 && p0_addr != nullptr) p0Gm.SetGlobalBuffer((__gm__ half*)p0_addr, (uint64_t)M * D);
    if (mode >= 2 && p1_addr != nullptr) p1Gm.SetGlobalBuffer((__gm__ half*)p1_addr, (uint64_t)M * D);
    if (mode >= 4 && p2_addr != nullptr) p2Gm.SetGlobalBuffer((__gm__ half*)p2_addr, (uint64_t)M * D);
    if (mode >= 4 && p3_addr != nullptr) p3Gm.SetGlobalBuffer((__gm__ half*)p3_addr, (uint64_t)M * D);
    if (doNorm) {
        wGm.SetGlobalBuffer((__gm__ half*)w_p1_addr, D);
        hOutGm.SetGlobalBuffer((__gm__ half*)h_out_addr, (uint64_t)M * D);
    }

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  xH     = ub[0].ReinterpretCast<half>();        //  8192 B (D=4096)
    LocalTensor<half>  pH     = ub[8192].ReinterpretCast<half>();     //  8192 B
    LocalTensor<half>  wH     = ub[16384].ReinterpretCast<half>();    //  8192 B
    LocalTensor<half>  oH     = ub[24576].ReinterpretCast<half>();    //  8192 B
    LocalTensor<float> xF     = ub[32768].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> pF     = ub[49152].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> wF     = ub[65536].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> sqF    = ub[81920].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> workF  = ub[98304].ReinterpretCast<float>();   //   512 B (<= 128 floats)
    LocalTensor<float> sumBuf = ub[98816].ReinterpretCast<float>();   //    64 B
    LocalTensor<float> ones8  = ub[98880].ReinterpretCast<float>();   //    64 B

    if (doNorm) {
        DataCopy(wH, wGm, D);
        Duplicate(ones8, 1.0f, 8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(wF, wH, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
    }

    for (uint32_t r = rowStart; r < rowEnd; ++r) {
        const uint64_t rowOff = (uint64_t)r * D;
        DataCopy(xH, xGm[rowOff], D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(xF, xH, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        if (mode >= 1) {
            // Sequential loads into pH -> FP32 accumulate into xF (with strict V_MTE2 before reusing pH!)
            DataCopy(pH, p0Gm[rowOff], D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(pF, pH, RoundMode::CAST_NONE, D);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            Add(xF, xF, pF, D);
            PipeBarrier<PIPE_V>();

            if (mode >= 2) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(pH, p1Gm[rowOff], D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(pF, pH, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                Add(xF, xF, pF, D);
                PipeBarrier<PIPE_V>();
            }
            if (mode >= 4) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(pH, p2Gm[rowOff], D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(pF, pH, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                Add(xF, xF, pF, D);
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(pH, p3Gm[rowOff], D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(pF, pH, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                Add(xF, xF, pF, D);
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // Store updated residual x back to GM in FP16
            Cast(xH, xF, RoundMode::CAST_NONE, D);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(xGm[rowOff], xH, D);
            if (doNorm) {
                // Re-cast FP16 residual to FP32 so norm input matches exact FP16 x
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                Cast(xF, xH, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
            } else {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        } else {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        if (doNorm) {
            Duplicate(sumBuf, 0.0f, 8);
            Mul(sqF, xF, xF, D);
            PipeBarrier<PIPE_V>();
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
            const float invRms = sumBuf.GetValue(0);

            Muls(xF, xF, invRms, D);
            PipeBarrier<PIPE_V>();
            Mul(xF, xF, wF, D);
            PipeBarrier<PIPE_V>();
            Cast(oH, xF, RoundMode::CAST_NONE, D);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(hOutGm[rowOff], oH, D);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            if (mode >= 1) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 6: fp16_add2_inplace_kernel (Exact FP32 dst += src, 4096-elem tiles)
// ============================================================================
extern "C" __global__ __aicore__ void fp16_add2_inplace_kernel(
    GM_ADDR dst_addr,
    GM_ADDR src_addr,
    uint64_t total_elems)
{
    constexpr uint32_t TILE = 4096;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint64_t totalTiles = (total_elems + TILE - 1) / TILE;
    const uint64_t baseTiles = totalTiles / coreNum;
    const uint64_t remTiles = totalTiles % coreNum;
    const uint64_t tStart = coreIdx * baseTiles + (coreIdx < remTiles ? coreIdx : remTiles);
    const uint64_t tEnd = tStart + baseTiles + (coreIdx < remTiles ? 1 : 0);
    if (tStart >= tEnd) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 56 * 1024);

    GlobalTensor<half> dstGm, srcGm;
    dstGm.SetGlobalBuffer((__gm__ half*)dst_addr, total_elems);
    srcGm.SetGlobalBuffer((__gm__ half*)src_addr, total_elems);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  aH = ub[0].ReinterpretCast<half>();      //  8192 B
    LocalTensor<half>  bH = ub[8192].ReinterpretCast<half>();   //  8192 B
    LocalTensor<float> aF = ub[16384].ReinterpretCast<float>(); // 16384 B
    LocalTensor<float> bF = ub[32768].ReinterpretCast<float>(); // 16384 B

    for (uint64_t ti = tStart; ti < tEnd; ++ti) {
        const uint64_t off = ti * TILE;
        const uint32_t n = (total_elems - off >= TILE) ? TILE : static_cast<uint32_t>(total_elems - off);
        const uint32_t nPad = (n + 15) & ~15u;
        DataCopy(aH, dstGm[off], nPad);
        DataCopy(bH, srcGm[off], nPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(aF, aH, RoundMode::CAST_NONE, nPad);
        Cast(bF, bH, RoundMode::CAST_NONE, nPad);
        PipeBarrier<PIPE_V>();
        Add(aF, aF, bF, nPad);
        PipeBarrier<PIPE_V>();
        Cast(aH, aF, RoundMode::CAST_NONE, nPad);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dstGm[off], aH, nPad);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 7: causal_conv1d_prefill_silu_kernel (width=4, single-pass + state)
// ============================================================================
// Replaces PyTorch causal_conv1d_prefill (~2.1 GB HBM temp traffic across 24 layers).
// Reads strided qkv [T, qkv_stride], conv_state [3, dim], weights w0..w3 [dim],
// writes SiLU-activated conv output [T, dim] AND updates conv_state [3, dim] in-place.
extern "C" __global__ __aicore__ void causal_conv1d_prefill_silu_kernel(
    GM_ADDR qkv_addr,
    GM_ADDR conv_state_addr,
    GM_ADDR w0_addr,
    GM_ADDR w1_addr,
    GM_ADDR w2_addr,
    GM_ADDR w3_addr,
    GM_ADDR out_addr,
    uint32_t T,
    uint32_t dim,
    uint32_t qkv_stride)
{
    constexpr uint32_t TILE_C = 256; // 512 B in FP16, 1024 B in FP32
    constexpr uint32_t ROW_B = 16;   // process 16 tokens per DMA burst
    const uint32_t numTiles = dim / TILE_C;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    if (coreIdx >= numTiles) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 84 * 1024);

    GlobalTensor<half> qkvGm, csGm, w0Gm, w1Gm, w2Gm, w3Gm, outGm;
    qkvGm.SetGlobalBuffer((__gm__ half*)qkv_addr, (uint64_t)T * qkv_stride);
    csGm.SetGlobalBuffer((__gm__ half*)conv_state_addr, (uint64_t)3 * dim);
    w0Gm.SetGlobalBuffer((__gm__ half*)w0_addr, dim);
    w1Gm.SetGlobalBuffer((__gm__ half*)w1_addr, dim);
    w2Gm.SetGlobalBuffer((__gm__ half*)w2_addr, dim);
    w3Gm.SetGlobalBuffer((__gm__ half*)w3_addr, dim);
    outGm.SetGlobalBuffer((__gm__ half*)out_addr, (uint64_t)T * dim);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  wH     = ub[0].ReinterpretCast<half>();       //  2048 B (4 * 256)
    LocalTensor<half>  csH    = ub[2048].ReinterpretCast<half>();    //  1536 B (3 * 256)
    LocalTensor<half>  inH    = ub[4096].ReinterpretCast<half>();    //  8192 B (16 * 256)
    LocalTensor<half>  outH   = ub[12288].ReinterpretCast<half>();   //  8192 B (16 * 256)
    LocalTensor<float> wF     = ub[20480].ReinterpretCast<float>();  //  4096 B (4 * 256)
    // Sliding window of 3 state rows + 16 input rows = 19 rows * 256 floats = 19456 B
    LocalTensor<float> winF   = ub[24576].ReinterpretCast<float>();  // 19456 B (19 * 256)
    LocalTensor<float> yF     = ub[45056].ReinterpretCast<float>();  // 16384 B (16 * 256)
    LocalTensor<float> tmpF   = ub[61440].ReinterpretCast<float>();  //  1024 B (256 floats)
    LocalTensor<float> tmp2F  = ub[62464].ReinterpretCast<float>();  //  1024 B (256 floats)
    LocalTensor<float> cap80F = ub[65536].ReinterpretCast<float>();  // 16384 B (16 * 256 floats)

    Duplicate(cap80F, 80.0f, ROW_B * TILE_C);
    PipeBarrier<PIPE_V>();

    const uint16_t dimStride16 = static_cast<uint16_t>((dim - TILE_C) / 16);
    const uint16_t qkvStride16 = static_cast<uint16_t>((qkv_stride - TILE_C) / 16);

    for (uint32_t tile = coreIdx; tile < numTiles; tile += coreNum) {
        const uint32_t cOff = tile * TILE_C;

        // Load 4 tap weights + 3 initial conv_state rows
        DataCopy(wH[0 * TILE_C], w0Gm[cOff], TILE_C);
        DataCopy(wH[1 * TILE_C], w1Gm[cOff], TILE_C);
        DataCopy(wH[2 * TILE_C], w2Gm[cOff], TILE_C);
        DataCopy(wH[3 * TILE_C], w3Gm[cOff], TILE_C);
        DataCopyParams csP;
        csP.blockCount = 3;
        csP.blockLen = 16; // 256 halfs = 16 * 32B
        csP.srcStride = dimStride16;
        csP.dstStride = 0;
        DataCopy(csH, csGm[cOff], csP);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(wF, wH, RoundMode::CAST_NONE, 4 * TILE_C);
        Cast(winF, csH, RoundMode::CAST_NONE, 3 * TILE_C);
        PipeBarrier<PIPE_V>();

        for (uint32_t t0 = 0; t0 < T; t0 += ROW_B) {
            const uint32_t curB = (T - t0 >= ROW_B) ? ROW_B : (T - t0);
            DataCopyParams inP;
            inP.blockCount = static_cast<uint16_t>(curB);
            inP.blockLen = 16;
            inP.srcStride = qkvStride16;
            inP.dstStride = 0;
            DataCopy(inH, qkvGm[(uint64_t)t0 * qkv_stride + cOff], inP);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Cast(winF[3 * TILE_C], inH, RoundMode::CAST_NONE, curB * TILE_C);
            PipeBarrier<PIPE_V>();

            // Compute 4-tap depthwise conv for curB rows
            for (uint32_t r = 0; r < curB; ++r) {
                LocalTensor<float> dstRow = yF[r * TILE_C];
                Mul(dstRow, winF[(r + 0) * TILE_C], wF[0 * TILE_C], TILE_C);
                Mul(tmpF,   winF[(r + 1) * TILE_C], wF[1 * TILE_C], TILE_C);
                PipeBarrier<PIPE_V>();
                Add(dstRow, dstRow, tmpF, TILE_C);
                PipeBarrier<PIPE_V>();
                Mul(tmpF,   winF[(r + 2) * TILE_C], wF[2 * TILE_C], TILE_C);
                Mul(tmp2F,  winF[(r + 3) * TILE_C], wF[3 * TILE_C], TILE_C);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmp2F, TILE_C);
                PipeBarrier<PIPE_V>();
                Add(dstRow, dstRow, tmpF, TILE_C);
                PipeBarrier<PIPE_V>();
            }

            // Vectorized exact FP32 SiLU across all curB * 256 elements (reuse winF[3*TILE_C] after shifting state!)
            // First shift final 3 rows into winF[0..3*TILE_C) before overwriting winF[3*TILE_C..]
            for (uint32_t s = 0; s < 3; ++s) {
                Adds(winF[s * TILE_C], winF[(curB + s) * TILE_C], 0.0f, TILE_C);
                PipeBarrier<PIPE_V>();
            }

            const uint32_t totalE = curB * TILE_C;
            LocalTensor<float> sigF = winF[3 * TILE_C];
            Muls(sigF, yF, -1.0f, totalE);
            PipeBarrier<PIPE_V>();
            Min(sigF, sigF, cap80F, totalE);
            PipeBarrier<PIPE_V>();
            Exp(sigF, sigF, totalE);
            PipeBarrier<PIPE_V>();
            Adds(sigF, sigF, 1.0f, totalE);
            PipeBarrier<PIPE_V>();
            Div(yF, yF, sigF, totalE);
            PipeBarrier<PIPE_V>();
            Cast(outH, yF, RoundMode::CAST_NONE, totalE);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyParams outP;
            outP.blockCount = static_cast<uint16_t>(curB);
            outP.blockLen = 16;
            outP.srcStride = 0;
            outP.dstStride = dimStride16;
            DataCopy(outGm[(uint64_t)t0 * dim + cOff], outH, outP);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        // Write updated conv_state (winF[0..3*TILE_C)) back to GM
        Cast(csH, winF, RoundMode::CAST_NONE, 3 * TILE_C);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyParams csOutP;
        csOutP.blockCount = 3;
        csOutP.blockLen = 16;
        csOutP.srcStride = 0;
        csOutP.dstStride = dimStride16;
        DataCopy(csGm[cOff], csH, csOutP);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 8: fp16_add_bias_inplace_kernel (optional fused exact tanh-GELU)
// ============================================================================
// In-place x[r, c] = x[r, c] + bias[c] (apply_gelu=0) or gelu_tanh(x + bias) (apply_gelu=1).
// Requires D % 16 == 0.
extern "C" __global__ __aicore__ void fp16_add_bias_inplace_kernel(
    GM_ADDR x_addr,
    GM_ADDR bias_addr,
    uint32_t N,
    uint32_t D,
    uint32_t apply_gelu)
{
    constexpr uint32_t TILE = 2048;
    constexpr float NEG_TWO_SQRT_2_PI = -1.5957691216057308f;
    constexpr float GELU_C = 0.044715f;

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseRows = N / coreNum;
    const uint32_t remRows = N % coreNum;
    const uint32_t rowStart = coreIdx * baseRows + (coreIdx < remRows ? coreIdx : remRows);
    const uint32_t rowEnd = rowStart + baseRows + (coreIdx < remRows ? 1 : 0);
    if (rowStart >= rowEnd) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 56 * 1024);

    GlobalTensor<half> xGm, bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_addr, (uint64_t)N * D);
    bGm.SetGlobalBuffer((__gm__ half*)bias_addr, D);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  bH     = ub[0].ReinterpretCast<half>();       // 4096 B
    LocalTensor<half>  xH0    = ub[4096].ReinterpretCast<half>();    // 4096 B
    LocalTensor<half>  oH0    = ub[8192].ReinterpretCast<half>();    // 4096 B
    LocalTensor<float> bF     = ub[12288].ReinterpretCast<float>();  // 8192 B
    LocalTensor<float> xF     = ub[20480].ReinterpretCast<float>();  // 8192 B
    LocalTensor<float> tmpF   = ub[28672].ReinterpretCast<float>();  // 8192 B
    LocalTensor<float> capPos = ub[36864].ReinterpretCast<float>();  // 8192 B
    LocalTensor<float> capNeg = ub[45056].ReinterpretCast<float>();  // 8192 B

    if (apply_gelu) {
        Duplicate(capPos, 80.0f, TILE);
        Duplicate(capNeg, -80.0f, TILE);
        PipeBarrier<PIPE_V>();
    }

    for (uint32_t c0 = 0; c0 < D; c0 += TILE) {
        const uint32_t cnt = (D - c0 >= TILE) ? TILE : (D - c0);
        DataCopy(bH, bGm[c0], cnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(bF, bH, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();

        for (uint32_t r = rowStart; r < rowEnd; ++r) {
            if (r > rowStart) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            const uint64_t off = (uint64_t)r * D + c0;
            DataCopy(xH0, xGm[off], cnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(xF, xH0, RoundMode::CAST_NONE, cnt);
            if (r + 1 < rowEnd) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            Add(xF, xF, bF, cnt);
            PipeBarrier<PIPE_V>();

            if (apply_gelu) {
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
            }

            if (r > rowStart) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
            Cast(oH0, xF, RoundMode::CAST_NONE, cnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(xGm[off], oH0, cnt);
            if (r + 1 < rowEnd) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 9: vit_res_bias_layernorm_fused_kernel (D divisible by 64, <= 1536)
// ============================================================================
// Fuses TP1/TP2 AllReduce + Residual + Bias + exact FP32 LayerNorm in one kernel:
//   mode == 1 : x += p0 + bias;      if (out) out = LayerNorm(x, w, b)
//   mode == 2 : x += p0 + p1 + bias; if (out) out = LayerNorm(x, w, b)
extern "C" __global__ __aicore__ void vit_res_bias_layernorm_fused_kernel(
    GM_ADDR x_addr,
    GM_ADDR p0_addr,
    GM_ADDR p1_addr,
    GM_ADDR bias_addr,
    GM_ADDR w_addr,
    GM_ADDR b_addr,
    GM_ADDR out_addr,
    uint32_t N,
    uint32_t D,
    uint32_t mode,
    float eps)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseRows = N / coreNum;
    const uint32_t remRows = N % coreNum;
    const uint32_t rowStart = coreIdx * baseRows + (coreIdx < remRows ? coreIdx : remRows);
    const uint32_t rowEnd = rowStart + baseRows + (coreIdx < remRows ? 1 : 0);
    if (rowStart >= rowEnd) return;

    const bool doNorm = (w_addr != nullptr && b_addr != nullptr && out_addr != nullptr);
    const uint32_t dRep64 = D / 64;
    const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(D));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    GlobalTensor<half> xGm, p0Gm, p1Gm, biasGm, outGm;
    GlobalTensor<float> wGm, bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_addr, (uint64_t)N * D);
    p0Gm.SetGlobalBuffer((__gm__ half*)p0_addr, (uint64_t)N * D);
    if (mode >= 2 && p1_addr != nullptr) p1Gm.SetGlobalBuffer((__gm__ half*)p1_addr, (uint64_t)N * D);
    biasGm.SetGlobalBuffer((__gm__ half*)bias_addr, D);
    if (doNorm) {
        wGm.SetGlobalBuffer((__gm__ float*)w_addr, D);
        bGm.SetGlobalBuffer((__gm__ float*)b_addr, D);
        outGm.SetGlobalBuffer((__gm__ half*)out_addr, (uint64_t)N * D);
    }

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  xH     = ub[0].ReinterpretCast<half>();        // 3072 B (D<=1536)
    LocalTensor<half>  p0H    = ub[3072].ReinterpretCast<half>();     // 3072 B
    LocalTensor<half>  p1H    = ub[6144].ReinterpretCast<half>();     // 3072 B
    LocalTensor<half>  xOutH  = ub[9216].ReinterpretCast<half>();     // 3072 B
    LocalTensor<half>  oH     = ub[12288].ReinterpretCast<half>();    // 3072 B
    LocalTensor<float> biasF  = ub[16384].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> wF     = ub[22528].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> bF     = ub[28672].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> xF     = ub[34816].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> pF     = ub[40960].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> sqF    = ub[47104].ReinterpretCast<float>();   // 6144 B
    LocalTensor<float> workF  = ub[53248].ReinterpretCast<float>();   //  256 B
    LocalTensor<float> sumBuf = ub[53504].ReinterpretCast<float>();   //   64 B
    LocalTensor<float> ones8  = ub[53568].ReinterpretCast<float>();   //   64 B

    DataCopy(p0H, biasGm, D);
    if (doNorm) {
        DataCopy(wF, wGm, D);
        DataCopy(bF, bGm, D);
        Duplicate(ones8, 1.0f, 8);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(biasF, p0H, RoundMode::CAST_NONE, D);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    for (uint32_t r = rowStart; r < rowEnd; ++r) {
        if (r > rowStart) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        const uint64_t off = (uint64_t)r * D;
        // Single fused MTE2 burst for x, p0, and (mode==2) p1!
        DataCopy(xH, xGm[off], D);
        DataCopy(p0H, p0Gm[off], D);
        if (mode >= 2) {
            DataCopy(p1H, p1Gm[off], D);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(xF, xH, RoundMode::CAST_NONE, D);
        Cast(pF, p0H, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Add(xF, xF, pF, D);
        PipeBarrier<PIPE_V>();
        if (mode >= 2) {
            Cast(pF, p1H, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(xF, xF, pF, D);
            PipeBarrier<PIPE_V>();
        }
        if (r + 1 < rowEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Add(xF, xF, biasF, D);
        PipeBarrier<PIPE_V>();

        // Store updated FP16 residual x back to GM (pipelined via separate xOutH!)
        if (r > rowStart) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        Cast(xOutH, xF, RoundMode::CAST_NONE, D);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(xGm[off], xOutH, D);
        if (r + 1 < rowEnd) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        if (doNorm) {
            // Re-cast FP16 residual to FP32 so LayerNorm matches exact FP16 residual
            Cast(xF, xOutH, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();

            // Exact FP32 LayerNorm
            Duplicate(sumBuf, 0.0f, 8);
            WholeReduceSum<float>(workF, xF, 64, dRep64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(sumBuf, workF, dRep64, 1, 1, 1, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float negMean = -sumBuf.GetValue(0) * invD;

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
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(outGm[off], oH, D);
            if (r + 1 < rowEnd) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 10: k_cache_spinback_kernel (In-place inverse M-RoPE on BNSD K cache)
// ============================================================================
// k_cache: [1, kv_h, max_len, 256] FP16; rotates first 64 dims in FP32 for pos in [offset, new_seq).
extern "C" __global__ __aicore__ void k_cache_spinback_kernel(
    GM_ADDR k_cache_addr,
    GM_ADDR cos_f32_addr,
    GM_ADDR sin_f32_addr,
    uint32_t kv_h,
    uint32_t max_len,
    uint32_t offset,
    uint32_t new_seq)
{
    if (new_seq <= offset) return;
    const uint32_t nPos = new_seq - offset;
    const uint32_t totalRows = kv_h * nPos;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseRows = totalRows / coreNum;
    const uint32_t remRows = totalRows % coreNum;
    const uint32_t rowStart = coreIdx * baseRows + (coreIdx < remRows ? coreIdx : remRows);
    const uint32_t rowEnd = rowStart + baseRows + (coreIdx < remRows ? 1 : 0);
    if (rowStart >= rowEnd) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 8 * 1024);

    GlobalTensor<half> kGm;
    GlobalTensor<float> cGm, sGm;
    kGm.SetGlobalBuffer((__gm__ half*)k_cache_addr, (uint64_t)kv_h * max_len * 256);
    cGm.SetGlobalBuffer((__gm__ float*)cos_f32_addr, 64);
    sGm.SetGlobalBuffer((__gm__ float*)sin_f32_addr, 64);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  kH   = ub[0].ReinterpretCast<half>();     // 128 B (64 halfs)
    LocalTensor<half>  oH   = ub[256].ReinterpretCast<half>();   // 128 B
    LocalTensor<float> cF   = ub[512].ReinterpretCast<float>();  // 256 B (64 floats)
    LocalTensor<float> sF   = ub[768].ReinterpretCast<float>();  // 256 B (64 floats)
    LocalTensor<float> kF   = ub[1024].ReinterpretCast<float>(); // 256 B
    LocalTensor<float> krF  = ub[1280].ReinterpretCast<float>(); // 256 B
    LocalTensor<float> t0F  = ub[1536].ReinterpretCast<float>(); // 256 B
    LocalTensor<float> t1F  = ub[1792].ReinterpretCast<float>(); // 256 B

    DataCopy(cF, cGm, 64);
    DataCopy(sF, sGm, 64);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t r = rowStart; r < rowEnd; ++r) {
        if (r > rowStart) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        const uint32_t h = r / nPos;
        const uint32_t p = offset + (r - h * nPos);
        const uint64_t off = ((uint64_t)h * max_len + p) * 256;

        DataCopy(kH, kGm[off], 64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(kF, kH, RoundMode::CAST_NONE, 64);
        if (r + 1 < rowEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        // k_rot = [-k[32..63], k[0..31]]
        Muls(krF[0],  kF[32], -1.0f, 32);
        Adds(krF[32], kF[0],   0.0f, 32);
        PipeBarrier<PIPE_V>();
        // out = k * c - k_rot * s
        Mul(t0F, kF,  cF, 64);
        Mul(t1F, krF, sF, 64);
        PipeBarrier<PIPE_V>();
        Sub(t0F, t0F, t1F, 64);
        PipeBarrier<PIPE_V>();

        if (r > rowStart) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(oH, t0F, RoundMode::CAST_NONE, 64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(kGm[off], oH, 64);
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
    uint32_t q_h,
    uint32_t kv_h,
    float eps)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t totalItems = T * (q_h + kv_h);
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
        T, kv_start, max_len, q_h, kv_h, eps);
}

extern "C" void gemma_rms_norm_fused_do(
    void* stream,
    void* x,
    void* p0,
    void* p1,
    void* p2,
    void* p3,
    void* w_p1,
    void* h_out,
    uint32_t M,
    uint32_t D,
    uint32_t mode,
    float eps)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (M < cores) ? M : cores;

    gemma_rms_norm_fused_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(x),
        static_cast<uint8_t*>(p0),
        static_cast<uint8_t*>(p1),
        static_cast<uint8_t*>(p2),
        static_cast<uint8_t*>(p3),
        static_cast<uint8_t*>(w_p1),
        static_cast<uint8_t*>(h_out),
        M, D, mode, eps);
}

extern "C" void fp16_add2_inplace_do(
    void* stream,
    void* dst,
    void* src,
    uint64_t total_elems)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint64_t tiles = (total_elems + 4095) / 4096;
    const uint32_t blockDim = (tiles < cores) ? static_cast<uint32_t>(tiles) : cores;

    fp16_add2_inplace_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(dst),
        static_cast<uint8_t*>(src),
        total_elems);
}

extern "C" void causal_conv1d_prefill_silu_do(
    void* stream,
    void* qkv,
    void* conv_state,
    void* w0,
    void* w1,
    void* w2,
    void* w3,
    void* out,
    uint32_t T,
    uint32_t dim,
    uint32_t qkv_stride)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t tiles = dim / 256;
    const uint32_t blockDim = (tiles < cores) ? tiles : cores;

    causal_conv1d_prefill_silu_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(qkv),
        static_cast<uint8_t*>(conv_state),
        static_cast<uint8_t*>(w0),
        static_cast<uint8_t*>(w1),
        static_cast<uint8_t*>(w2),
        static_cast<uint8_t*>(w3),
        static_cast<uint8_t*>(out),
        T, dim, qkv_stride);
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

extern "C" void fp16_add_bias_inplace_do(
    void* stream,
    void* x,
    void* bias,
    uint32_t N,
    uint32_t D,
    uint32_t apply_gelu)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (N < cores) ? N : cores;

    fp16_add_bias_inplace_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(x),
        static_cast<uint8_t*>(bias),
        N, D, apply_gelu);
}

extern "C" void vit_res_bias_layernorm_fused_do(
    void* stream,
    void* x,
    void* p0,
    void* p1,
    void* bias,
    void* w,
    void* b,
    void* out,
    uint32_t N,
    uint32_t D,
    uint32_t mode,
    float eps)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (N < cores) ? N : cores;

    vit_res_bias_layernorm_fused_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(x),
        static_cast<uint8_t*>(p0),
        static_cast<uint8_t*>(p1),
        static_cast<uint8_t*>(bias),
        static_cast<uint8_t*>(w),
        static_cast<uint8_t*>(b),
        static_cast<uint8_t*>(out),
        N, D, mode, eps);
}

extern "C" void k_cache_spinback_do(
    void* stream,
    void* k_cache,
    void* cos_f32,
    void* sin_f32,
    uint32_t kv_h,
    uint32_t max_len,
    uint32_t offset,
    uint32_t new_seq)
{
    if (new_seq <= offset) return;
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t totalRows = kv_h * (new_seq - offset);
    const uint32_t blockDim = (totalRows < cores) ? totalRows : cores;

    k_cache_spinback_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(cos_f32),
        static_cast<uint8_t*>(sin_f32),
        kv_h, max_len, offset, new_seq);
}
