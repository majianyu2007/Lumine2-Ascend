// Ascend C GQA FlashAttention (Prefill + Split-KV FlashDecoding) for Lumine2-Ascend
// on Huawei Ascend 910 (dav-c100, CANN 8.0.0, 30 physical AI Cores).
//
// Geometry:
//   Q_H = 16, KV_H = 4 (G = 4), D = 256 (16 x 16), BNSD FP16 KV cache [1, 4, MAX_LEN, 256].
//
// Kernels:
//   1. gqa_decode_split_kernel  : Split-KV FlashDecoding (4 KV heads x <=7 splits <= 28 cores = 1 wave!)
//                                 M=16 (G=4 x T<=4), Bc=64, D=256, resident Q in L0A, double-buffered
//                                 K/V prefetch in L1 (B1) overlapping MTE2/MTE3 with Cube/Vector.
//   2. gqa_decode_reduce_kernel : FP32 online-softmax reduction across splits (4 blocks, < 20 us).
//   3. gqa_prefill_flash_kernel : Causal GQA FlashAttention-2 (Br_tok=32 -> Br=128 = G*32, Bc=128, D=256)
//                                 halving L0C->UB O transfers and oAcc vector traffic, with overlapped
//                                 O_half0 / O_half1 accumulation and zero-mask fast path on past blocks.

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t GQA_G = 4;
constexpr uint32_t GQA_D = 256;
constexpr uint32_t GQA_D_BLKS = 16;      // 256 / 16
constexpr uint32_t GQA_DEC_BC = 64;
constexpr uint32_t GQA_DEC_BC_BLKS = 4;  // 64 / 16
constexpr uint32_t GQA_PRE_BC = 128;
constexpr uint32_t GQA_PRE_BC_BLKS = 8;  // 128 / 16
constexpr uint32_t GQA_MAX_SPLITS_CAP = 30; // fits allM/allL [32*16] UB; TP1=7, TP2=15, TP4=30

// Copy [rows, 256] FP16 ND in UB -> [16(d1), dstRows, 16(d0)] FP16 NZ in L1 at row offset `dstRowOff`
__aicore__ inline void CopyNd256UbToNzL1Strided(
    const LocalTensor<half>& dstL1,
    const LocalTensor<half>& srcUb,
    uint32_t rows,
    uint32_t dstRows,
    uint32_t dstRowOff)
{
    DataCopyParams p;
    p.blockCount = static_cast<uint16_t>(rows);
    p.blockLen = 1;       // 16 halfs = 32B
    p.srcStride = 15;     // 256/16 - 1 = 15
    p.dstStride = 0;
    const uint32_t sliceStride = dstRows * 16;
    const uint32_t rowBaseElems = dstRowOff * 16;
    for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
        DataCopy(dstL1[d1 * sliceStride + rowBaseElems], srcUb[d1 * 16], p);
    }
}

__aicore__ inline void CopyNd256UbToNzL1(
    const LocalTensor<half>& dstL1,
    const LocalTensor<half>& srcUb,
    uint32_t rows)
{
    CopyNd256UbToNzL1Strided(dstL1, srcUb, rows, rows, 0);
}

// ============================================================================
// Kernel 1A: gqa_decode_split_kernel (Split-KV FlashDecoding Stage 1, Pipelined)
// ============================================================================
extern "C" __global__ __aicore__ void gqa_decode_split_kernel(
    GM_ADDR q_gm_addr,
    GM_ADDR k_cache_addr,
    GM_ADDR v_cache_addr,
    GM_ADDR part_o_addr,
    GM_ADDR part_m_addr,
    GM_ADDR part_l_addr,
    uint32_t T,
    uint32_t kv_seq,
    uint32_t max_len,
    uint32_t num_splits,
    uint32_t kv_h,
    float scale)
{
    const uint32_t q_h = kv_h * GQA_G;
    const uint32_t bid = GetBlockIdx();
    const uint32_t kvH = bid / num_splits;
    const uint32_t splitIdx = bid % num_splits;
    if (kvH >= kv_h) {
        return;
    }

    const uint32_t kvEnd = kv_seq + T;
    const uint32_t totalKvBlks = (kvEnd + GQA_DEC_BC - 1) / GQA_DEC_BC;
    const uint32_t baseBlks = totalKvBlks / num_splits;
    const uint32_t remBlks = totalKvBlks % num_splits;
    const uint32_t kbStart = splitIdx * baseBlks + (splitIdx < remBlks ? splitIdx : remBlks);
    const uint32_t kbCount = baseBlks + (splitIdx < remBlks ? 1 : 0);

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    // L1: a1Q (8 KB) + a1P (2 KB) = 10 KB; double-buffered b1 (2 x 64 KB = 128 KB)
    pipe.InitBuffer(a1Buf, (16 * GQA_D + 16 * GQA_DEC_BC) * 2);
    pipe.InitBuffer(b1Buf, 2 * 2 * GQA_DEC_BC * GQA_D * 2);
    pipe.InitBuffer(l0aBuf, (16 * GQA_D + 16 * GQA_DEC_BC) * 2);
    pipe.InitBuffer(l0bBuf, 2 * GQA_DEC_BC * GQA_D * 2);
    pipe.InitBuffer(l0cBuf, (16 * GQA_DEC_BC + 16 * GQA_D) * 4);
    pipe.InitBuffer(ubBuf, 112 * 1024);

    GlobalTensor<half> qGm, kCacheGm, vCacheGm;
    GlobalTensor<float> partOGm, partMGm, partLGm;
    qGm.SetGlobalBuffer((__gm__ half*)q_gm_addr, (uint64_t)T * q_h * GQA_D);
    kCacheGm.SetGlobalBuffer((__gm__ half*)k_cache_addr, (uint64_t)kv_h * max_len * GQA_D);
    vCacheGm.SetGlobalBuffer((__gm__ half*)v_cache_addr, (uint64_t)kv_h * max_len * GQA_D);
    partOGm.SetGlobalBuffer((__gm__ float*)part_o_addr, (uint64_t)kv_h * num_splits * 16 * GQA_D);
    partMGm.SetGlobalBuffer((__gm__ float*)part_m_addr, (uint64_t)kv_h * num_splits * 16);
    partLGm.SetGlobalBuffer((__gm__ float*)part_l_addr, (uint64_t)kv_h * num_splits * 16);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  kvStageK      = ub[0].ReinterpretCast<half>();        // 32768 B
    LocalTensor<half>  kvStageV      = ub[32768].ReinterpretCast<half>();    // 32768 B
    LocalTensor<float> oAcc          = ub[65536].ReinterpretCast<float>();   // 16384 B
    LocalTensor<float> oBlk          = ub[81920].ReinterpretCast<float>();   // 16384 B
    LocalTensor<half>  sF16          = ub[98304].ReinterpretCast<half>();    //  2048 B
    LocalTensor<half>  pF16          = ub[100352].ReinterpretCast<half>();   //  2048 B
    LocalTensor<half>  causalMaskH   = ub[102400].ReinterpretCast<half>();   //  2048 B
    LocalTensor<half>  rMax16H       = ub[104448].ReinterpretCast<half>();   //   512 B
    LocalTensor<half>  rMaxTH        = ub[104960].ReinterpretCast<half>();   //   512 B
    LocalTensor<half>  rSum16H       = ub[105472].ReinterpretCast<half>();   //   512 B
    LocalTensor<half>  mNewBcastH    = ub[105984].ReinterpretCast<half>();   //   512 B
    LocalTensor<half>  alphaBcastH   = ub[106496].ReinterpretCast<half>();   //   512 B
    LocalTensor<float> alphaBcastF32 = ub[107008].ReinterpretCast<float>();  //  1024 B
    LocalTensor<half>  mOldH         = ub[108032].ReinterpretCast<half>();   //    64 B
    LocalTensor<half>  mBlkH         = ub[108096].ReinterpretCast<half>();   //    64 B
    LocalTensor<half>  mNewH         = ub[108160].ReinterpretCast<half>();   //    64 B
    LocalTensor<half>  mDiffH        = ub[108224].ReinterpretCast<half>();   //    64 B
    LocalTensor<half>  alphaH        = ub[108288].ReinterpretCast<half>();   //    64 B
    LocalTensor<half>  lBlkH         = ub[108352].ReinterpretCast<half>();   //    64 B
    LocalTensor<float> alphaF32      = ub[108544].ReinterpretCast<float>();  //    64 B
    LocalTensor<float> lOldF32       = ub[108608].ReinterpretCast<float>();  //    64 B
    LocalTensor<float> lBlkF32       = ub[108672].ReinterpretCast<float>();  //    64 B
    LocalTensor<float> mOldF32       = ub[108736].ReinterpretCast<float>();  //    64 B
    LocalTensor<half>  qRawH         = ub[0].ReinterpretCast<half>();
    LocalTensor<float> partONd       = ub[0].ReinterpretCast<float>();

    const uint64_t partSlot = (uint64_t)kvH * num_splits + splitIdx;
    if (kbCount == 0) {
        Duplicate(partONd, 0.0f, 16 * GQA_D);
        Duplicate(mOldF32, -10000.0f, 16);
        Duplicate(lOldF32, 0.0f, 16);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(partOGm[partSlot * 16 * GQA_D], partONd, 16 * GQA_D);
        DataCopy(partMGm[partSlot * 16], mOldF32, 16);
        DataCopy(partLGm[partSlot * 16], lOldF32, 16);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    LocalTensor<half> a1All = a1Buf.Get<half>();
    LocalTensor<half> a1Q = a1All[0];
    LocalTensor<half> a1P = a1All[16 * GQA_D];

    LocalTensor<half> b1All = b1Buf.Get<half>();
    constexpr uint32_t B1_HALF_ELEMS = GQA_DEC_BC * GQA_D;      // 16384 halfs (32 KB)
    constexpr uint32_t B1_SLOT_ELEMS = 2 * B1_HALF_ELEMS;       // 32768 halfs (64 KB)

    LocalTensor<half> l0aAll = l0aBuf.Get<half>();
    LocalTensor<half> l0aQ = l0aAll[0];
    LocalTensor<half> l0aP = l0aAll[16 * GQA_D];

    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    LocalTensor<half> l0bK = l0bAll[0];
    LocalTensor<half> l0bV = l0bAll[B1_HALF_ELEMS];

    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    LocalTensor<float> l0cS = l0cAll[0];
    LocalTensor<float> l0cO = l0cAll[16 * GQA_DEC_BC];

    // 1. Load & pack Q [16, 256] once into L0A (resident across the entire split!)
    Duplicate(qRawH, static_cast<half>(0.0f), 16 * GQA_D);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t g = 0; g < GQA_G; ++g) {
            const uint32_t r = g * 4 + t;
            const uint64_t qOff = ((uint64_t)t * q_h + kvH * GQA_G + g) * GQA_D;
            DataCopy(qRawH[r * GQA_D], qGm[qOff], GQA_D);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Muls(qRawH, qRawH, static_cast<half>(scale), 16 * GQA_D);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    CopyNd256UbToNzL1(a1Q, qRawH, 16);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

    LoadData(l0aQ, a1Q, LoadData2DParams(0, GQA_D_BLKS, 1, 0, 0, false, 0));
    SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);

    const uint64_t kvHeadBase = (uint64_t)kvH * max_len * GQA_D;
    DataCopyEnhancedParams enhMatrix;
    enhMatrix.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    constexpr uint32_t SLICE_ELEMS = 16 * 16;

    // Prologue: load block 0 into b1[0] and start HBM prefetch of block 1 into kvStage
    {
        const uint32_t kvPos0 = kbStart * GQA_DEC_BC;
        const uint32_t validKv = (kvEnd - kvPos0 >= GQA_DEC_BC) ? GQA_DEC_BC : (kvEnd - kvPos0);
        const uint64_t kvOff = kvHeadBase + (uint64_t)kvPos0 * GQA_D;
        DataCopy(kvStageK, kCacheGm[kvOff], validKv * GQA_D);
        DataCopy(kvStageV, vCacheGm[kvOff], validKv * GQA_D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (validKv < GQA_DEC_BC) {
            const uint32_t tailElems = (GQA_DEC_BC - validKv) * GQA_D;
            Duplicate(kvStageK[validKv * GQA_D], static_cast<half>(0.0f), tailElems);
            Duplicate(kvStageV[validKv * GQA_D], static_cast<half>(0.0f), tailElems);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        CopyNd256UbToNzL1(b1All[0], kvStageK, GQA_DEC_BC);
        CopyNd256UbToNzL1(b1All[B1_HALF_ELEMS], kvStageV, GQA_DEC_BC);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);

    // 2. Pipelined KV loop: MTE2/MTE3 loads ki+1 into b1[pong] WHILE Cube + Vector process ki from b1[ping]!
    for (uint32_t ki = 0; ki < kbCount; ++ki) {
        const uint32_t ping = ki & 1;
        const uint32_t pong = ping ^ 1;
        const event_t curEv = ping ? EVENT_ID1 : EVENT_ID0;
        const event_t nxtEv = pong ? EVENT_ID1 : EVENT_ID0;
        const uint32_t kvPos0 = (kbStart + ki) * GQA_DEC_BC;

        // Kick off HBM load of ki+1 into kvStage (runs in parallel with Cube & Vector!)
        if (ki + 1 < kbCount) {
            const uint32_t nxtPos0 = (kbStart + ki + 1) * GQA_DEC_BC;
            const uint32_t nxtValid = (kvEnd - nxtPos0 >= GQA_DEC_BC) ? GQA_DEC_BC : (kvEnd - nxtPos0);
            const uint64_t nxtOff = kvHeadBase + (uint64_t)nxtPos0 * GQA_D;
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(kvStageK, kCacheGm[nxtOff], nxtValid * GQA_D);
            DataCopy(kvStageV, vCacheGm[nxtOff], nxtValid * GQA_D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        // Load K[ki] -> l0bK and V[ki] -> l0bV from b1[ping]
        LocalTensor<half> b1K = b1All[ping * B1_SLOT_ELEMS];
        LocalTensor<half> b1V = b1All[ping * B1_SLOT_ELEMS + B1_HALF_ELEMS];
        WaitFlag<HardEvent::MTE3_MTE1>(curEv);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        LoadData(l0bK, b1K, LoadData2DParams(0, GQA_D_BLKS * GQA_DEC_BC_BLKS, 1, 0, 0, false, 0));
        for (uint32_t bi = 0; bi < GQA_DEC_BC_BLKS; ++bi) {
            LoadData(l0bV[bi * GQA_D_BLKS * 256], b1V[bi * 256],
                     LoadData2DParams(0, GQA_D_BLKS, GQA_DEC_BC_BLKS, 0, 0, true, 0));
        }
        SetFlag<HardEvent::MTE1_MTE3>(curEv); // b1[ping] now free for ki+2!
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        // Cube 1: S [16, 64] = Q [16, 256] @ K^T [256, 64]
        MmadParams pS;
        pS.m = 16; pS.n = GQA_DEC_BC; pS.k = GQA_D;
        pS.isBias = false; pS.cmatrixSource = false; pS.cmatrixInitVal = true;
        Mmad(l0cS, l0aQ, l0bK, pS);
        SetFlag<HardEvent::M_V>(EVENT_ID0);

        // Copy S -> UB FP16
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        copy_matrix_cc_to_ubuf(
            (__ubuf__ half*)sF16.GetPhyAddr(),
            (__cc__ float*)l0cS.GetPhyAddr(),
            0, GQA_DEC_BC_BLKS, 1, 0, 0, CRMODE_F32toF16_NONE);
        PipeBarrier<PIPE_V>();

        // Causal mask only on final boundary block
        if (kvPos0 + GQA_DEC_BC > kv_seq) {
            for (uint32_t j = 0; j < GQA_DEC_BC_BLKS; ++j) {
                for (uint32_t g = 0; g < GQA_G; ++g) {
                    for (uint32_t t = 0; t < 4; ++t) {
                        const uint32_t r = g * 4 + t;
                        const uint32_t maxAllowed = (t < T) ? (kv_seq + t) : kv_seq;
                        for (uint32_t c = 0; c < 16; ++c) {
                            const uint32_t kvPos = kvPos0 + j * 16 + c;
                            const bool visible = (kvPos <= maxAllowed) && (kvPos < kvEnd);
                            causalMaskH.SetValue(j * 256 + r * 16 + c,
                                static_cast<half>(visible ? 0.0f : -10000.0f));
                        }
                    }
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Add(sF16, sF16, causalMaskH, GQA_DEC_BC_BLKS * SLICE_ELEMS);
            PipeBarrier<PIPE_V>();
        }

        // Vector Softmax
        Max(rMax16H, sF16[0], sF16[SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();
        Max(rMax16H, rMax16H, sF16[2 * SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();
        Max(rMax16H, rMax16H, sF16[3 * SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();

        Transpose16x16Half(rMaxTH, rMax16H, 1);
        PipeBarrier<PIPE_V>();
        Max(rMaxTH[0], rMaxTH[0], rMaxTH[8 * 16], 128);
        PipeBarrier<PIPE_V>();
        Max(rMaxTH[0], rMaxTH[0], rMaxTH[4 * 16], 64);
        PipeBarrier<PIPE_V>();
        Max(rMaxTH[0], rMaxTH[0], rMaxTH[2 * 16], 32);
        PipeBarrier<PIPE_V>();
        Max(mBlkH, rMaxTH[0], rMaxTH[1 * 16], 16);
        PipeBarrier<PIPE_V>();

        if (ki == 0) {
            DataCopy(mNewH, mBlkH, 16);
            DataCopy(mOldH, mBlkH, 16);
            PipeBarrier<PIPE_V>();
        } else {
            Max(mNewH, mOldH, mBlkH, 16);
            PipeBarrier<PIPE_V>();
            Sub(mDiffH, mOldH, mNewH, 16);
            DataCopy(mOldH, mNewH, 16);
            PipeBarrier<PIPE_V>();
            Exp(alphaH, mDiffH, 16);
            PipeBarrier<PIPE_V>();
            Cast(alphaF32, alphaH, RoundMode::CAST_NONE, 16);
            PipeBarrier<PIPE_V>();
            Mul(lOldF32, lOldF32, alphaF32, 16);
        }

        BroadcastVec16Half(mNewBcastH, mNewH, 1);
        PipeBarrier<PIPE_V>();

        for (uint32_t j = 0; j < GQA_DEC_BC_BLKS; ++j) {
            Sub(sF16[j * SLICE_ELEMS], sF16[j * SLICE_ELEMS], mNewBcastH, SLICE_ELEMS);
        }
        PipeBarrier<PIPE_V>();
        Exp(pF16, sF16, GQA_DEC_BC_BLKS * SLICE_ELEMS);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);

        // Row-sum l_blk -> FP32 lOldF32
        Add(rSum16H, pF16[0], pF16[SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();
        Add(rSum16H, rSum16H, pF16[2 * SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();
        Add(rSum16H, rSum16H, pF16[3 * SLICE_ELEMS], SLICE_ELEMS);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<half>(lBlkH, rSum16H, 16, 16, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Cast(lBlkF32, lBlkH, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_V>();
        if (ki == 0) {
            DataCopy(lOldF32, lBlkF32, 16);
        } else {
            Add(lOldF32, lOldF32, lBlkF32, 16);
        }

        // Send P -> a1P -> l0aP -> Cube O = P @ V
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(a1P, pF16, GQA_DEC_BC_BLKS * SLICE_ELEMS);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
        LoadData(l0aP, a1P, LoadData2DParams(0, GQA_DEC_BC_BLKS, 1, 0, 0, false, 0));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        MmadParams pO;
        pO.m = 16; pO.n = GQA_D; pO.k = GQA_DEC_BC;
        pO.isBias = false; pO.cmatrixSource = false; pO.cmatrixInitVal = true;
        Mmad(l0cO, l0aP, l0bV, pO);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // l0bK & l0bV now free for ki+1!
        SetFlag<HardEvent::M_V>(EVENT_ID1);

        // Overlap 1: finish packing ki+1 from kvStage -> b1[pong] WHILE Cube runs O = P @ V!
        if (ki + 1 < kbCount) {
            const uint32_t nxtPos0 = (kbStart + ki + 1) * GQA_DEC_BC;
            const uint32_t nxtValid = (kvEnd - nxtPos0 >= GQA_DEC_BC) ? GQA_DEC_BC : (kvEnd - nxtPos0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            if (nxtValid < GQA_DEC_BC) {
                const uint32_t tailElems = (GQA_DEC_BC - nxtValid) * GQA_D;
                Duplicate(kvStageK[nxtValid * GQA_D], static_cast<half>(0.0f), tailElems);
                Duplicate(kvStageV[nxtValid * GQA_D], static_cast<half>(0.0f), tailElems);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE3>(nxtEv);
            CopyNd256UbToNzL1(b1All[pong * B1_SLOT_ELEMS], kvStageK, GQA_DEC_BC);
            CopyNd256UbToNzL1(b1All[pong * B1_SLOT_ELEMS + B1_HALF_ELEMS], kvStageV, GQA_DEC_BC);
            SetFlag<HardEvent::MTE3_MTE1>(nxtEv);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }

        // Overlap 2: rescale oAcc *= alphaBcastF32
        if (ki > 0) {
            BroadcastVec16Half(alphaBcastH, alphaH, 1);
            PipeBarrier<PIPE_V>();
            Cast(alphaBcastF32, alphaBcastH, RoundMode::CAST_NONE, SLICE_ELEMS);
            PipeBarrier<PIPE_V>();
            for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
                Mul(oAcc[d1 * SLICE_ELEMS], oAcc[d1 * SLICE_ELEMS], alphaBcastF32, SLICE_ELEMS);
            }
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::M_V>(EVENT_ID1);
        DataCopyParams dcO;
        dcO.blockCount = GQA_D_BLKS;
        dcO.blockLen = 1;
        dcO.srcStride = 0;
        dcO.dstStride = 0;
        DataCopy(oBlk, l0cO, dcO, enhMatrix);
        PipeBarrier<PIPE_V>();

        if (ki == 0) {
            DataCopy(oAcc, oBlk, GQA_D_BLKS * SLICE_ELEMS);
        } else {
            Add(oAcc, oAcc, oBlk, GQA_D_BLKS * SLICE_ELEMS);
        }
        PipeBarrier<PIPE_V>();
    }

    // Drain flags from pipelined loop
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();

    // 3. Epilogue: unpack oAcc NZ -> ND [16, 256] FP32 and store
    Cast(mOldF32, mOldH, RoundMode::CAST_NONE, 16);
    PipeBarrier<PIPE_V>();

    DataCopyParams nz2nd;
    nz2nd.blockCount = 16;
    nz2nd.blockLen = 2;
    nz2nd.srcStride = 0;
    nz2nd.dstStride = 30;
    for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
        DataCopy(partONd[d1 * 16], oAcc[d1 * SLICE_ELEMS], nz2nd);
    }

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    DataCopy(partOGm[partSlot * 16 * GQA_D], partONd, 16 * GQA_D);
    DataCopy(partMGm[partSlot * 16], mOldF32, 16);
    DataCopy(partLGm[partSlot * 16], lOldF32, 16);
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 1B: gqa_decode_reduce_kernel (Split-KV FlashDecoding Stage 2)
// ============================================================================
extern "C" __global__ __aicore__ void gqa_decode_reduce_kernel(
    GM_ADDR part_o_addr,
    GM_ADDR part_m_addr,
    GM_ADDR part_l_addr,
    GM_ADDR gate_gm_addr,
    GM_ADDR out_gm_addr,
    uint32_t T,
    uint32_t num_splits,
    uint32_t kv_h)
{
    const uint32_t q_h = kv_h * GQA_G;
    const uint32_t kvH = GetBlockIdx();
    if (kvH >= kv_h) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    GlobalTensor<float> partOGm, partMGm, partLGm;
    GlobalTensor<half> gateGm, outGm;
    partOGm.SetGlobalBuffer((__gm__ float*)part_o_addr, (uint64_t)kv_h * num_splits * 16 * GQA_D);
    partMGm.SetGlobalBuffer((__gm__ float*)part_m_addr, (uint64_t)kv_h * num_splits * 16);
    partLGm.SetGlobalBuffer((__gm__ float*)part_l_addr, (uint64_t)kv_h * num_splits * 16);
    if (gate_gm_addr != nullptr) {
        gateGm.SetGlobalBuffer((__gm__ half*)gate_gm_addr, (uint64_t)T * q_h * GQA_D);
    }
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)T * q_h * GQA_D);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<float> accO     = ub[0].ReinterpretCast<float>();
    LocalTensor<float> curO     = ub[16384].ReinterpretCast<float>();
    LocalTensor<half>  outH     = ub[32768].ReinterpretCast<half>();
    LocalTensor<float> allM     = ub[40960].ReinterpretCast<float>();
    LocalTensor<float> allL     = ub[43008].ReinterpretCast<float>();
    LocalTensor<float> maxM     = ub[45056].ReinterpretCast<float>();
    LocalTensor<float> sumL     = ub[45184].ReinterpretCast<float>();
    LocalTensor<float> wCur     = ub[45312].ReinterpretCast<float>();
    LocalTensor<float> tmp16    = ub[45440].ReinterpretCast<float>();
    LocalTensor<float> ones16   = ub[45568].ReinterpretCast<float>();

    const uint64_t headSlotBase = (uint64_t)kvH * num_splits;

    DataCopy(allM, partMGm[headSlotBase * 16], num_splits * 16);
    DataCopy(allL, partLGm[headSlotBase * 16], num_splits * 16);
    Duplicate(accO, 0.0f, 16 * GQA_D);
    Duplicate(sumL, 0.0f, 16);
    Duplicate(ones16, 1.0f, 16);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    DataCopy(maxM, allM[0], 16);
    PipeBarrier<PIPE_V>();
    for (uint32_t s = 1; s < num_splits; ++s) {
        Max(maxM, maxM, allM[s * 16], 16);
        PipeBarrier<PIPE_V>();
    }

    for (uint32_t s = 0; s < num_splits; ++s) {
        DataCopy(curO, partOGm[(headSlotBase + s) * 16 * GQA_D], 16 * GQA_D);
        Sub(tmp16, allM[s * 16], maxM, 16);
        PipeBarrier<PIPE_V>();
        Exp(wCur, tmp16, 16);
        PipeBarrier<PIPE_V>();
        Mul(tmp16, allL[s * 16], wCur, 16);
        PipeBarrier<PIPE_V>();
        Add(sumL, sumL, tmp16, 16);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (uint32_t g = 0; g < GQA_G; ++g) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t r = g * 4 + t;
                const float w = wCur.GetValue(r);
                Axpy(accO[r * GQA_D], curO[r * GQA_D], w, GQA_D);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    Div(wCur, ones16, sumL, 16);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for (uint32_t g = 0; g < GQA_G; ++g) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t r = g * 4 + t;
            const float invL = wCur.GetValue(r);
            Muls(accO[r * GQA_D], accO[r * GQA_D], invL, GQA_D);
        }
    }
    PipeBarrier<PIPE_V>();
    if (gate_gm_addr != nullptr) {
        Duplicate(outH, static_cast<half>(0.0f), 16 * GQA_D);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t g = 0; g < GQA_G; ++g) {
                const uint32_t r = g * 4 + t;
                const uint64_t gOff = ((uint64_t)t * q_h + kvH * GQA_G + g) * GQA_D;
                DataCopy(outH[r * GQA_D], gateGm[gOff], GQA_D);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(curO, outH, RoundMode::CAST_NONE, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Mins(curO, curO, 80.0f, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Maxs(curO, curO, -80.0f, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Muls(curO, curO, -1.0f, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Exp(curO, curO, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Adds(curO, curO, 1.0f, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
        Div(accO, accO, curO, 16 * GQA_D);
        PipeBarrier<PIPE_V>();
    }
    Cast(outH, accO, RoundMode::CAST_NONE, 16 * GQA_D);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t g = 0; g < GQA_G; ++g) {
            const uint32_t r = g * 4 + t;
            const uint64_t outOff = ((uint64_t)t * q_h + kvH * GQA_G + g) * GQA_D;
            DataCopy(outGm[outOff], outH[r * GQA_D], GQA_D);
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 2: gqa_prefill_flash_kernel V2 (Br=128, Bc=128, D=256, Overlapped)
// ============================================================================
// Halves L0C->UB O transfers and oAcc vector traffic vs Bc=64, and overlaps
// Cube(O_half1) with Vector(oAcc_half0) and MTE2(V) with Cube(S).
extern "C" __global__ __aicore__ void gqa_prefill_flash_kernel(
    GM_ADDR q_gm_addr,
    GM_ADDR k_cache_addr,
    GM_ADDR v_cache_addr,
    GM_ADDR gate_gm_addr,
    GM_ADDR out_gm_addr,
    uint32_t T,
    uint32_t kv_start,
    uint32_t max_len,
    uint32_t kv_h,
    float scale)
{
    constexpr uint32_t BR_TOK = 32;
    constexpr uint32_t BR_MAX = GQA_G * BR_TOK; // 128
    const uint32_t q_h = kv_h * GQA_G;

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t numQBlks = (T + BR_TOK - 1) / BR_TOK;
    const uint32_t totalTiles = kv_h * numQBlks;

    const uint32_t baseTiles = totalTiles / coreNum;
    const uint32_t remTiles = totalTiles % coreNum;
    const uint32_t tileStart = coreIdx * baseTiles + (coreIdx < remTiles ? coreIdx : remTiles);
    const uint32_t tileCount = baseTiles + (coreIdx < remTiles ? 1 : 0);
    if (tileCount == 0) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    // L1: a1Q (64 KB) + a1P (32 KB) = 96 KB; double-buffered b1K (2 x 64 KB) + b1V (64 KB) = 192 KB
    pipe.InitBuffer(a1Buf, (BR_MAX * GQA_D + BR_MAX * GQA_PRE_BC) * 2);
    pipe.InitBuffer(b1Buf, 3 * GQA_PRE_BC * GQA_D * 2);
    // L0A: l0aQHalf (32 KB) + l0aP (32 KB) = 64 KB
    pipe.InitBuffer(l0aBuf, (BR_MAX * (GQA_D / 2) + BR_MAX * GQA_PRE_BC) * 2);
    // L0B: l0bHalf0 (32 KB) + l0bHalf1 (32 KB) = 64 KB
    pipe.InitBuffer(l0bBuf, 2 * GQA_PRE_BC * (GQA_D / 2) * 2);
    // L0C: l0cS (64 KB) + l0cO (128 KB) = 192 KB <= 256 KB
    pipe.InitBuffer(l0cBuf, (BR_MAX * GQA_PRE_BC + BR_MAX * GQA_D) * 4);
    // UB: 244 KB <= 256 KB
    pipe.InitBuffer(ubBuf, 244 * 1024);

    GlobalTensor<half> qGm, kCacheGm, vCacheGm, gateGm, outGm;
    qGm.SetGlobalBuffer((__gm__ half*)q_gm_addr, (uint64_t)T * q_h * GQA_D);
    kCacheGm.SetGlobalBuffer((__gm__ half*)k_cache_addr, (uint64_t)kv_h * max_len * GQA_D);
    vCacheGm.SetGlobalBuffer((__gm__ half*)v_cache_addr, (uint64_t)kv_h * max_len * GQA_D);
    if (gate_gm_addr != nullptr) {
        gateGm.SetGlobalBuffer((__gm__ half*)gate_gm_addr, (uint64_t)T * q_h * GQA_D);
    }
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)T * q_h * GQA_D);

    LocalTensor<half> a1All = a1Buf.Get<half>();
    constexpr uint32_t A1_QHALF_ELEMS = BR_MAX * (GQA_D / 2); // 16384 halfs (32 KB)
    LocalTensor<half> a1Q0 = a1All[0];
    LocalTensor<half> a1Q1 = a1All[A1_QHALF_ELEMS];
    LocalTensor<half> a1P  = a1All[2 * A1_QHALF_ELEMS];

    LocalTensor<half> b1All = b1Buf.Get<half>();
    constexpr uint32_t B1_KV_ELEMS = GQA_PRE_BC * GQA_D; // 32768 halfs (64 KB)
    LocalTensor<half> b1K0 = b1All[0];
    LocalTensor<half> b1K1 = b1All[B1_KV_ELEMS];
    LocalTensor<half> b1V  = b1All[2 * B1_KV_ELEMS];

    LocalTensor<half> l0aAll = l0aBuf.Get<half>();
    LocalTensor<half> l0aQHalf = l0aAll[0];
    LocalTensor<half> l0aP = l0aAll[A1_QHALF_ELEMS];

    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    constexpr uint32_t L0B_HALF_ELEMS = GQA_PRE_BC * (GQA_D / 2); // 16384 halfs (32 KB)
    LocalTensor<half> l0bHalf0 = l0bAll[0];
    LocalTensor<half> l0bHalf1 = l0bAll[L0B_HALF_ELEMS];

    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    LocalTensor<float> l0cS = l0cAll[0];
    LocalTensor<float> l0cO = l0cAll[BR_MAX * GQA_PRE_BC];

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<float> oAcc          = ub[0].ReinterpretCast<float>();       // 131072 B (16 * 128 * 16)
    LocalTensor<float> oBlkQtr       = ub[131072].ReinterpretCast<float>();  //  32768 B (4 * 128 * 16)
    LocalTensor<half>  kvStage       = ub[131072].ReinterpretCast<half>();   //  32768 B (64 * 256, aliases oBlkQtr!)
    LocalTensor<half>  sF16          = ub[163840].ReinterpretCast<half>();   //  32768 B (8 * 128 * 16)
    LocalTensor<half>  pF16          = ub[196608].ReinterpretCast<half>();   //  32768 B (8 * 128 * 16)
    LocalTensor<half>  rMax16H       = ub[229376].ReinterpretCast<half>();   //   4096 B
    LocalTensor<half>  rMaxTH        = ub[233472].ReinterpretCast<half>();   //   4096 B
    LocalTensor<float> alphaBcastF32 = ub[229376].ReinterpretCast<float>();  //   8192 B (aliases rMax16H+rMaxTH)
    LocalTensor<half>  mNewBcastH    = ub[237568].ReinterpretCast<half>();   //   4096 B
    LocalTensor<half>  alphaBcastH   = ub[237568].ReinterpretCast<half>();   //   4096 B
    LocalTensor<half>  rSum16H       = ub[237568].ReinterpretCast<half>();   //   4096 B
    LocalTensor<half>  mOldH         = ub[241664].ReinterpretCast<half>();   //    256 B
    LocalTensor<half>  mBlkH         = ub[241920].ReinterpretCast<half>();   //    256 B
    LocalTensor<half>  mNewH         = ub[242176].ReinterpretCast<half>();   //    256 B
    LocalTensor<half>  mDiffH        = ub[242432].ReinterpretCast<half>();   //    256 B
    LocalTensor<half>  alphaH        = ub[242688].ReinterpretCast<half>();   //    256 B
    LocalTensor<half>  lBlkH         = ub[242944].ReinterpretCast<half>();   //    256 B
    LocalTensor<float> alphaF32      = ub[243200].ReinterpretCast<float>();  //    512 B
    LocalTensor<float> lOldF32       = ub[243712].ReinterpretCast<float>();  //    512 B
    LocalTensor<float> lBlkF32       = ub[244224].ReinterpretCast<float>();  //    512 B
    LocalTensor<float> onesF32       = ub[244736].ReinterpretCast<float>();  //    512 B
    // Aliases during prologue / causal boundary / epilogue
    LocalTensor<half>  qRow16        = ub[131072].ReinterpretCast<half>();   //   8192 B
    LocalTensor<half>  causal1H      = ub[131072].ReinterpretCast<half>();   //   8192 B (8 * 32 * 16)
    LocalTensor<half>  oF16Slice     = ub[163840].ReinterpretCast<half>();   //  16384 B
    LocalTensor<half>  oF16Nd16      = ub[196608].ReinterpretCast<half>();   //  16384 B

    Duplicate(onesF32, 1.0f, BR_MAX);
    PipeBarrier<PIPE_V>();

    DataCopyEnhancedParams enhMatrix;
    enhMatrix.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
        const uint32_t tileId = tileStart + tIdx;
        const uint32_t kvH = tileId / numQBlks;
        const uint32_t qb = tileId % numQBlks;

        const uint32_t qTokBase = qb * BR_TOK;
        const uint32_t validToks = (T - qTokBase >= BR_TOK) ? BR_TOK : (T - qTokBase);
        const uint32_t m1PerHead = (validToks <= 16) ? 1 : 2;
        const uint32_t rowsPerHead = m1PerHead * 16;
        const uint32_t m1Cur = GQA_G * m1PerHead;    // 4 or 8
        const uint32_t brCur = m1Cur * 16;           // 64 or 128
        const uint32_t sliceElems = brCur * 16;      // 1024 or 2048

        // 1. Load & pack Q into a1Q0 & a1Q1
        const uint32_t qRowStride = q_h * GQA_D;
        for (uint32_t g = 0; g < GQA_G; ++g) {
            for (uint32_t sub = 0; sub < m1PerHead; ++sub) {
                const uint32_t m1 = g * m1PerHead + sub;
                const uint32_t subTokBase = qTokBase + sub * 16;
                const uint32_t subValid = (T > subTokBase) ? ((T - subTokBase >= 16) ? 16 : (T - subTokBase)) : 0;

                if (subValid > 0) {
                    DataCopyParams qIn;
                    qIn.blockCount = static_cast<uint16_t>(subValid);
                    qIn.blockLen = 16;
                    qIn.srcStride = static_cast<uint16_t>((qRowStride - GQA_D) / 16);
                    qIn.dstStride = 0;
                    DataCopy(qRow16, qGm[(uint64_t)subTokBase * qRowStride + (kvH * GQA_G + g) * GQA_D], qIn);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                if (subValid < 16) {
                    Duplicate(qRow16[subValid * GQA_D], static_cast<half>(0.0f), (16 - subValid) * GQA_D);
                    PipeBarrier<PIPE_V>();
                }
                Muls(qRow16, qRow16, static_cast<half>(scale), 16 * GQA_D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                DataCopyParams packP;
                packP.blockCount = 16;
                packP.blockLen = 1;
                packP.srcStride = 15;
                packP.dstStride = 0;
                for (uint32_t d1 = 0; d1 < 8; ++d1) {
                    DataCopy(a1Q0[m1 * 8 * 256 + d1 * 256], qRow16[d1 * 16], packP);
                    DataCopy(a1Q1[m1 * 8 * 256 + d1 * 256], qRow16[(8 + d1) * 16], packP);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        PipeBarrier<PIPE_ALL>();

        // 2. Causal KV loop with Bc = 128 and overlapped K[kb+1] prefetch during Softmax[kb]
        const uint32_t maxKv = kv_start + qTokBase + validToks;
        const uint32_t numKvBlks = (maxKv + GQA_PRE_BC - 1) / GQA_PRE_BC;
        const uint64_t kvHeadBase = (uint64_t)kvH * max_len * GQA_D;

        // Prologue: stage K[0] into b1K0
        {
            const uint32_t validKv0 = (maxKv >= GQA_PRE_BC) ? GQA_PRE_BC : maxKv;
            for (uint32_t halfIdx = 0; halfIdx < 2; ++halfIdx) {
                const uint32_t rowOff = halfIdx * 64;
                const uint32_t hValid = (validKv0 > rowOff) ? ((validKv0 - rowOff >= 64) ? 64 : (validKv0 - rowOff)) : 0;
                if (hValid > 0) {
                    DataCopy(kvStage, kCacheGm[kvHeadBase + (uint64_t)rowOff * GQA_D], hValid * GQA_D);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                if (hValid < 64) {
                    Duplicate(kvStage[hValid * GQA_D], static_cast<half>(0.0f), (64 - hValid) * GQA_D);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyNd256UbToNzL1Strided(b1K0, kvStage, 64, GQA_PRE_BC, rowOff);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2); // l0bHalf0/l0bHalf1 & l0aQHalf free for kb=0

        for (uint32_t kb = 0; kb < numKvBlks; ++kb) {
            const uint32_t kvPos0 = kb * GQA_PRE_BC;
            const uint32_t validKv = (maxKv - kvPos0 >= GQA_PRE_BC) ? GQA_PRE_BC : (maxKv - kvPos0);
            const uint32_t kPing = kb & 1;
            const uint32_t kPong = kPing ^ 1;
            const event_t kCurEv = kPing ? EVENT_ID3 : EVENT_ID0;
            const event_t kNxtEv = kPong ? EVENT_ID3 : EVENT_ID0;
            LocalTensor<half> b1KCur = kPing ? b1K1 : b1K0;
            LocalTensor<half> b1KNxt = kPong ? b1K1 : b1K0;

            WaitFlag<HardEvent::MTE3_MTE1>(kCurEv);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2); // ensure previous Mmad(O) finished reading l0bHalf0/1

            // Load K0 (d=0..127) -> l0bHalf0 and Q0 -> l0aQHalf -> Cube S0
            LoadData(l0bHalf0, b1KCur[0], LoadData2DParams(0, 8 * GQA_PRE_BC_BLKS, 1, 0, 0, false, 0));
            LoadData(l0aQHalf, a1Q0, LoadData2DParams(0, m1Cur * 8, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

            // Start loading V half 0 in parallel with Cube S0!
            const uint32_t vValid0 = (validKv >= 64) ? 64 : validKv;
            if (vValid0 > 0) {
                DataCopy(kvStage, vCacheGm[kvHeadBase + (uint64_t)kvPos0 * GQA_D], vValid0 * GQA_D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams pS;
            pS.m = brCur; pS.n = GQA_PRE_BC; pS.k = GQA_D / 2;
            pS.isBias = false; pS.cmatrixSource = false; pS.cmatrixInitVal = true;
            Mmad(l0cS, l0aQHalf, l0bHalf0, pS);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            // Load K1 (d=128..255) -> l0bHalf1 and Q1 -> l0aQHalf -> Cube S1
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0bHalf1, b1KCur[8 * GQA_PRE_BC_BLKS * 256],
                     LoadData2DParams(0, 8 * GQA_PRE_BC_BLKS, 1, 0, 0, false, 0));
            LoadData(l0aQHalf, a1Q1, LoadData2DParams(0, m1Cur * 8, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            pS.cmatrixInitVal = false;
            Mmad(l0cS, l0aQHalf, l0bHalf1, pS);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_V>(EVENT_ID0);

            // Finish packing V half 0 -> b1V, then V half 1 -> b1V
            if (vValid0 > 0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (vValid0 < 64) {
                Duplicate(kvStage[vValid0 * GQA_D], static_cast<half>(0.0f), (64 - vValid0) * GQA_D);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            CopyNd256UbToNzL1Strided(b1V, kvStage, 64, GQA_PRE_BC, 0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

            const uint32_t vValid1 = (validKv > 64) ? (validKv - 64) : 0;
            if (vValid1 > 0) {
                DataCopy(kvStage, vCacheGm[kvHeadBase + (uint64_t)(kvPos0 + 64) * GQA_D], vValid1 * GQA_D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (vValid1 < 64) {
                Duplicate(kvStage[vValid1 * GQA_D], static_cast<half>(0.0f), (64 - vValid1) * GQA_D);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            CopyNd256UbToNzL1Strided(b1V, kvStage, 64, GQA_PRE_BC, 64);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

            // Load V0 & V1 into L0B
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            for (uint32_t bi = 0; bi < GQA_PRE_BC_BLKS; ++bi) {
                LoadData(l0bHalf0[bi * 8 * 256], b1V[bi * 256],
                         LoadData2DParams(0, 8, GQA_PRE_BC_BLKS, 0, 0, true, 0));
                LoadData(l0bHalf1[bi * 8 * 256], b1V[8 * GQA_PRE_BC_BLKS * 256 + bi * 256],
                         LoadData2DParams(0, 8, GQA_PRE_BC_BLKS, 0, 0, true, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

            // Copy S [8, brCur, 16] L0C FP32 -> UB FP16
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            copy_matrix_cc_to_ubuf(
                (__ubuf__ half*)sF16.GetPhyAddr(),
                (__cc__ float*)l0cS.GetPhyAddr(),
                0, GQA_PRE_BC_BLKS, static_cast<uint16_t>(m1Cur), 0, 0, CRMODE_F32toF16_NONE);
            PipeBarrier<PIPE_V>();

            // Overlap: if not causal boundary AND kb+1 < numKvBlks, prefetch K_half0[kb+1] during Softmax!
            const bool isCausalBlk = (kvPos0 + GQA_PRE_BC > kv_start + qTokBase);
            const bool prefetchNextK = (!isCausalBlk) && (kb + 1 < numKvBlks);
            if (prefetchNextK) {
                const uint32_t nxtPos0 = (kb + 1) * GQA_PRE_BC;
                const uint32_t nxtValid0 = (maxKv - nxtPos0 >= 64) ? 64 : (maxKv - nxtPos0);
                if (nxtValid0 > 0) {
                    DataCopy(kvStage, kCacheGm[kvHeadBase + (uint64_t)nxtPos0 * GQA_D], nxtValid0 * GQA_D);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            }

            if (isCausalBlk) {
                const uint32_t headSlice = rowsPerHead * 16;
                for (uint32_t j = 0; j < GQA_PRE_BC_BLKS; ++j) {
                    for (uint32_t tl = 0; tl < rowsPerHead; ++tl) {
                        const uint32_t qPos = (tl < validToks) ? (kv_start + qTokBase + tl) : (kv_start + qTokBase);
                        for (uint32_t c = 0; c < 16; ++c) {
                            const uint32_t kvPos = kvPos0 + j * 16 + c;
                            const bool visible = (kvPos <= qPos) && (kvPos < maxKv);
                            causal1H.SetValue(j * headSlice + tl * 16 + c,
                                static_cast<half>(visible ? 0.0f : -10000.0f));
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                for (uint32_t j = 0; j < GQA_PRE_BC_BLKS; ++j) {
                    for (uint32_t g = 0; g < GQA_G; ++g) {
                        Add(sF16[j * sliceElems + g * headSlice],
                            sF16[j * sliceElems + g * headSlice],
                            causal1H[j * headSlice], headSlice);
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            // Online Softmax on sF16 [8, brCur, 16] (100% vectorized!)
            Max(rMax16H, sF16[0], sF16[sliceElems], sliceElems);
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 2; j < GQA_PRE_BC_BLKS; ++j) {
                Max(rMax16H, rMax16H, sF16[j * sliceElems], sliceElems);
                PipeBarrier<PIPE_V>();
            }

            Transpose16x16Half(rMaxTH, rMax16H, m1Cur);
            PipeBarrier<PIPE_V>();

            BinaryRepeatParams foldP;
            foldP.dstBlkStride = 1; foldP.src0BlkStride = 1; foldP.src1BlkStride = 1;
            foldP.dstRepStride = 16; foldP.src0RepStride = 16; foldP.src1RepStride = 16;
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[8 * 16], 128, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[4 * 16],  64, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[2 * 16],  32, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams foldLastP;
            foldLastP.dstBlkStride = 1; foldLastP.src0BlkStride = 1; foldLastP.src1BlkStride = 1;
            foldLastP.dstRepStride = 1; foldLastP.src0RepStride = 16; foldLastP.src1RepStride = 16;
            Max(mBlkH, rMaxTH[0], rMaxTH[1 * 16], 16, static_cast<uint8_t>(m1Cur), foldLastP);
            PipeBarrier<PIPE_V>();

            if (kb == 0) {
                DataCopy(mNewH, mBlkH, brCur);
                DataCopy(mOldH, mBlkH, brCur);
                PipeBarrier<PIPE_V>();
            } else {
                Max(mNewH, mOldH, mBlkH, brCur);
                PipeBarrier<PIPE_V>();
                Sub(mDiffH, mOldH, mNewH, brCur);
                DataCopy(mOldH, mNewH, brCur);
                PipeBarrier<PIPE_V>();
                Exp(alphaH, mDiffH, brCur);
                PipeBarrier<PIPE_V>();
                Cast(alphaF32, alphaH, RoundMode::CAST_NONE, brCur);
                PipeBarrier<PIPE_V>();
                Mul(lOldF32, lOldF32, alphaF32, brCur);
            }

            BroadcastVec16Half(mNewBcastH, mNewH, m1Cur);
            PipeBarrier<PIPE_V>();

            for (uint32_t j = 0; j < GQA_PRE_BC_BLKS; ++j) {
                Sub(sF16[j * sliceElems], sF16[j * sliceElems], mNewBcastH, sliceElems);
            }
            PipeBarrier<PIPE_V>();
            Exp(pF16, sF16, GQA_PRE_BC_BLKS * sliceElems);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);

            // Row-sum l_blk -> FP32 lOldF32
            Add(rSum16H, pF16[0], pF16[sliceElems], sliceElems);
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 2; j < GQA_PRE_BC_BLKS; ++j) {
                Add(rSum16H, rSum16H, pF16[j * sliceElems], sliceElems);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum<half>(lBlkH, rSum16H, 16, brCur, 1, 1, 1);
            PipeBarrier<PIPE_V>();
            Cast(lBlkF32, lBlkH, RoundMode::CAST_NONE, brCur);
            PipeBarrier<PIPE_V>();
            if (kb == 0) {
                DataCopy(lOldF32, lBlkF32, brCur);
            } else {
                Add(lOldF32, lOldF32, lBlkF32, brCur);
            }

            // Send P -> a1P -> l0aP
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(a1P, pF16, GQA_PRE_BC_BLKS * sliceElems);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
            for (uint32_t m1 = 0; m1 < m1Cur; ++m1) {
                LoadData(l0aP[m1 * GQA_PRE_BC_BLKS * 256], a1P[m1 * 256],
                         LoadData2DParams(0, GQA_PRE_BC_BLKS, m1Cur, 0, 0, false, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2); // V0 & V1 ready!

            // Cube O_half0 (d=0..127) and Cube O_half1 (d=128..255)
            MmadParams pO;
            pO.m = brCur; pO.n = GQA_D / 2; pO.k = GQA_PRE_BC;
            pO.isBias = false; pO.cmatrixSource = false; pO.cmatrixInitVal = true;
            Mmad(l0cO[0], l0aP, l0bHalf0, pO);
            SetFlag<HardEvent::M_V>(EVENT_ID1);
            Mmad(l0cO[8 * sliceElems], l0aP, l0bHalf1, pO);
            SetFlag<HardEvent::M_V>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2); // l0bHalf0/1 & l0aP free for next kb

            // Overlap: pack prefetched K[kb+1] into b1KNxt WHILE Cube runs O_half0 & O_half1!
            if (kb + 1 < numKvBlks) {
                const uint32_t nxtPos0 = (kb + 1) * GQA_PRE_BC;
                const uint32_t nxtValid = (maxKv - nxtPos0 >= GQA_PRE_BC) ? GQA_PRE_BC : (maxKv - nxtPos0);
                const uint32_t nxtV0 = (nxtValid >= 64) ? 64 : nxtValid;
                if (prefetchNextK) {
                    if (nxtV0 > 0) {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    }
                } else if (nxtV0 > 0) {
                    DataCopy(kvStage, kCacheGm[kvHeadBase + (uint64_t)nxtPos0 * GQA_D], nxtV0 * GQA_D);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                if (nxtV0 < 64) {
                    Duplicate(kvStage[nxtV0 * GQA_D], static_cast<half>(0.0f), (64 - nxtV0) * GQA_D);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                CopyNd256UbToNzL1Strided(b1KNxt, kvStage, 64, GQA_PRE_BC, 0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);

                const uint32_t nxtV1 = (nxtValid > 64) ? (nxtValid - 64) : 0;
                if (nxtV1 > 0) {
                    DataCopy(kvStage, kCacheGm[kvHeadBase + (uint64_t)(nxtPos0 + 64) * GQA_D], nxtV1 * GQA_D);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                if (nxtV1 < 64) {
                    Duplicate(kvStage[nxtV1 * GQA_D], static_cast<half>(0.0f), (64 - nxtV1) * GQA_D);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                CopyNd256UbToNzL1Strided(b1KNxt, kvStage, 64, GQA_PRE_BC, 64);
                SetFlag<HardEvent::MTE3_MTE1>(kNxtEv);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }

            // Rescale oAcc[0..7] and accumulate O_half0 (qtr 0, 1)
            if (kb > 0) {
                BroadcastVec16Half(alphaBcastH, alphaH, m1Cur);
                PipeBarrier<PIPE_V>();
                Cast(alphaBcastF32, alphaBcastH, RoundMode::CAST_NONE, sliceElems);
                PipeBarrier<PIPE_V>();
                for (uint32_t d1 = 0; d1 < 8; ++d1) {
                    Mul(oAcc[d1 * sliceElems], oAcc[d1 * sliceElems], alphaBcastF32, sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }

            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            DataCopyParams dcQtr;
            dcQtr.blockCount = 4;
            dcQtr.blockLen = static_cast<uint16_t>(m1Cur);
            dcQtr.srcStride = 0;
            dcQtr.dstStride = 0;
            for (uint32_t qtr = 0; qtr < 2; ++qtr) {
                const uint32_t d1Base = qtr * 4;
                DataCopy(oBlkQtr, l0cO[d1Base * sliceElems], dcQtr, enhMatrix);
                PipeBarrier<PIPE_V>();
                if (kb == 0) {
                    DataCopy(oAcc[d1Base * sliceElems], oBlkQtr, 4 * sliceElems);
                } else {
                    Add(oAcc[d1Base * sliceElems], oAcc[d1Base * sliceElems], oBlkQtr, 4 * sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }

            if (kb > 0) {
                for (uint32_t d1 = 8; d1 < 16; ++d1) {
                    Mul(oAcc[d1 * sliceElems], oAcc[d1 * sliceElems], alphaBcastF32, sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::M_V>(EVENT_ID2);
            for (uint32_t qtr = 2; qtr < 4; ++qtr) {
                const uint32_t d1Base = qtr * 4;
                DataCopy(oBlkQtr, l0cO[d1Base * sliceElems], dcQtr, enhMatrix);
                PipeBarrier<PIPE_V>();
                if (kb == 0) {
                    DataCopy(oAcc[d1Base * sliceElems], oBlkQtr, 4 * sliceElems);
                } else {
                    Add(oAcc[d1Base * sliceElems], oAcc[d1Base * sliceElems], oBlkQtr, 4 * sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

        // 3. Epilogue: O_acc /= lOldF32 -> FP16 -> scatter [G=4, validToks, 256] to outGm [T, 16, 256]
        Div(alphaF32, onesF32, lOldF32, brCur);
        PipeBarrier<PIPE_V>();
        Cast(alphaH, alphaF32, RoundMode::CAST_NONE, brCur);
        PipeBarrier<PIPE_V>();
        BroadcastVec16Half(alphaBcastH, alphaH, m1Cur);
        PipeBarrier<PIPE_V>();
        Cast(alphaBcastF32, alphaBcastH, RoundMode::CAST_NONE, sliceElems);
        PipeBarrier<PIPE_V>();

        for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
            Mul(oAcc[d1 * sliceElems], oAcc[d1 * sliceElems], alphaBcastF32, sliceElems);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t g = 0; g < GQA_G; ++g) {
            const uint32_t headRowOff = g * rowsPerHead * 16;
            const uint32_t headElems = validToks * 16;
            for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
                Cast(oF16Slice[d1 * headElems], oAcc[d1 * sliceElems + headRowOff], RoundMode::CAST_NONE, headElems);
            }
            PipeBarrier<PIPE_V>();

            DataCopyParams nz2nd;
            nz2nd.blockCount = static_cast<uint16_t>(validToks);
            nz2nd.blockLen = 1;
            nz2nd.srcStride = 0;
            nz2nd.dstStride = 15;
            for (uint32_t d1 = 0; d1 < GQA_D_BLKS; ++d1) {
                DataCopy(oF16Nd16[d1 * 16], oF16Slice[d1 * headElems], nz2nd);
            }
            if (gate_gm_addr != nullptr) {
                PipeBarrier<PIPE_ALL>();
                LocalTensor<half>  gateH = ub[131072].ReinterpretCast<half>();  // <= 16384 B (validToks * 256)
                LocalTensor<float> oF    = ub[163840].ReinterpretCast<float>(); // 16384 B (4096 floats)
                LocalTensor<float> gF    = ub[180224].ReinterpretCast<float>(); // 16384 B (4096 floats)
                DataCopyParams gIn;
                gIn.blockCount = static_cast<uint16_t>(validToks);
                gIn.blockLen = 16;
                gIn.srcStride = static_cast<uint16_t>((qRowStride - GQA_D) / 16);
                gIn.dstStride = 0;
                DataCopy(gateH, gateGm[(uint64_t)qTokBase * qRowStride + (kvH * GQA_G + g) * GQA_D], gIn);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                const uint32_t nElems = validToks * GQA_D;
                for (uint32_t off = 0; off < nElems; off += 4096) {
                    const uint32_t cnt = (nElems - off >= 4096) ? 4096 : (nElems - off);
                    Cast(oF, oF16Nd16[off], RoundMode::CAST_NONE, cnt);
                    Cast(gF, gateH[off], RoundMode::CAST_NONE, cnt);
                    PipeBarrier<PIPE_V>();
                    Mins(gF, gF, 80.0f, cnt);
                    PipeBarrier<PIPE_V>();
                    Maxs(gF, gF, -80.0f, cnt);
                    PipeBarrier<PIPE_V>();
                    Muls(gF, gF, -1.0f, cnt);
                    PipeBarrier<PIPE_V>();
                    Exp(gF, gF, cnt);
                    PipeBarrier<PIPE_V>();
                    Adds(gF, gF, 1.0f, cnt);
                    PipeBarrier<PIPE_V>();
                    Div(oF, oF, gF, cnt);
                    PipeBarrier<PIPE_V>();
                    Cast(oF16Nd16[off], oF, RoundMode::CAST_NONE, cnt);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopyParams outP;
            outP.blockCount = static_cast<uint16_t>(validToks);
            outP.blockLen = 16;
            outP.srcStride = 0;
            outP.dstStride = static_cast<uint16_t>((qRowStride - GQA_D) / 16);
            DataCopy(outGm[(uint64_t)qTokBase * qRowStride + (kvH * GQA_G + g) * GQA_D], oF16Nd16, outP);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace

extern "C" void gqa_flash_decode_fused_do(
    void* stream,
    void* q_gm,
    void* k_cache,
    void* v_cache,
    void* ws_part_o,
    void* ws_part_m,
    void* ws_part_l,
    void* gate_gm,
    void* out_gm,
    uint32_t T,
    uint32_t kv_seq,
    uint32_t max_len,
    uint32_t kv_h,
    float scale)
{
    const uint32_t cores = GetPhysicalCoreCount();
    uint32_t maxSplits = cores / kv_h;
    if (maxSplits > GQA_MAX_SPLITS_CAP) maxSplits = GQA_MAX_SPLITS_CAP;
    if (maxSplits < 1) maxSplits = 1;
    const uint32_t kvEnd = kv_seq + T;
    const uint32_t totalKvBlks = (kvEnd + GQA_DEC_BC - 1) / GQA_DEC_BC;
    const uint32_t numSplits = (totalKvBlks < maxSplits) ? totalKvBlks : maxSplits;
    const uint32_t splitDim = kv_h * numSplits;

    gqa_decode_split_kernel<<<splitDim, nullptr, stream>>>(
        static_cast<uint8_t*>(q_gm),
        static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(v_cache),
        static_cast<uint8_t*>(ws_part_o),
        static_cast<uint8_t*>(ws_part_m),
        static_cast<uint8_t*>(ws_part_l),
        T, kv_seq, max_len, numSplits, kv_h, scale);

    gqa_decode_reduce_kernel<<<kv_h, nullptr, stream>>>(
        static_cast<uint8_t*>(ws_part_o),
        static_cast<uint8_t*>(ws_part_m),
        static_cast<uint8_t*>(ws_part_l),
        static_cast<uint8_t*>(gate_gm),
        static_cast<uint8_t*>(out_gm),
        T, numSplits, kv_h);
}

extern "C" void gqa_flash_prefill_fused_do(
    void* stream,
    void* q_gm,
    void* k_cache,
    void* v_cache,
    void* gate_gm,
    void* out_gm,
    uint32_t T,
    uint32_t kv_start,
    uint32_t max_len,
    uint32_t kv_h,
    float scale)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t numQBlks = (T + 31) / 32;
    const uint32_t totalTiles = kv_h * numQBlks;
    const uint32_t blockDim = (totalTiles < cores) ? totalTiles : cores;

    gqa_prefill_flash_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(q_gm),
        static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(v_cache),
        static_cast<uint8_t*>(gate_gm),
        static_cast<uint8_t*>(out_gm),
        T, kv_start, max_len, kv_h, scale);
}
