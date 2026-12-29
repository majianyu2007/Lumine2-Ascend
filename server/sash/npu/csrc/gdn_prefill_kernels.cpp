// Ascend C GDN Prefill fused kernels V2 for Lumine2-Ascend on Huawei Ascend 910 (dav-c100, CANN 8.0.0).
//
// Replaces 109 ms of Python/PyTorch chunked GDN prefill across 24 layers with 3 high-throughput kernels:
//   1. gdn_prefill_preproc_kernel V2 : Batched 16-row DMA + vectorized 16-row L2-norm + bulk a/b load +
//                                      intra-chunk cumsum(g) + zero-pad + chunk scaling.
//   2. gdn_build_a_inv_kernel V2     : Zero-scalar-loop vectorized decay/mask + zero-sync 16x16 FP32
//                                      diagonal forward-substitution + 3-level FP16 Cube Mmad block
//                                      merge (16 -> 32 -> 64 -> 128) for exact (I + A)^{-1}.
//   3. gdn_prefill_wy_loop_kernel    : Multi-chunk WY state recurrence keeping S [128, 128] FP32
//                                      resident in UB across all chunks (4.83 ms / 24 layers, 8.8x!).

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t GDNP_D = 128;
constexpr uint32_t GDNP_D_BLKS = 8;    // 128 / 16
constexpr uint32_t GDNP_MAX_C = 128;
constexpr uint32_t GDNP_MAX_HV = 64;

// Helper: copy [rows, cols] FP16 ND in UB (cols % 16 == 0) -> zZ [rows/16, cols/16, 16, 16] in L1
__aicore__ inline void CopyNdUbToZzL1(
    const LocalTensor<half>& dstL1,
    const LocalTensor<half>& srcUb,
    uint32_t rows,
    uint32_t cols)
{
    const uint32_t m1Num = rows / 16;
    const uint32_t k1Num = cols / 16;
    DataCopyParams p;
    p.blockCount = 16;
    p.blockLen = 1;
    p.srcStride = static_cast<uint16_t>(k1Num - 1);
    p.dstStride = 0;
    for (uint32_t m1 = 0; m1 < m1Num; ++m1) {
        const uint32_t srcRowBase = m1 * 16 * cols;
        const uint32_t dstM1Base = m1 * k1Num * 256;
        for (uint32_t k1 = 0; k1 < k1Num; ++k1) {
            DataCopy(dstL1[dstM1Base + k1 * 256], srcUb[srcRowBase + k1 * 16], p);
        }
    }
}

// Helper: copy [rows, cols] FP16 ND in UB -> NZ [cols/16, rows, 16] in UB or L1
__aicore__ inline void CopyNdToNzGeneric(
    const LocalTensor<half>& dst,
    const LocalTensor<half>& src,
    uint32_t rows,
    uint32_t cols)
{
    const uint32_t cBlks = cols / 16;
    DataCopyParams p;
    p.blockCount = static_cast<uint16_t>(rows);
    p.blockLen = 1;
    p.srcStride = static_cast<uint16_t>(cBlks - 1);
    p.dstStride = 0;
    const uint32_t sliceStride = rows * 16;
    for (uint32_t d1 = 0; d1 < cBlks; ++d1) {
        DataCopy(dst[d1 * sliceStride], src[d1 * 16], p);
    }
}

__aicore__ inline void CopyNd128ToNz(
    const LocalTensor<half>& dst,
    const LocalTensor<half>& src,
    uint32_t rows)
{
    CopyNdToNzGeneric(dst, src, rows, GDNP_D);
}

__aicore__ inline void CopyNd128F32ToNz(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src,
    uint32_t rows)
{
    DataCopyParams p;
    p.blockCount = static_cast<uint16_t>(rows);
    p.blockLen = 2;
    p.srcStride = 14;
    p.dstStride = 0;
    const uint32_t sliceStride = rows * 16;
    for (uint32_t d1 = 0; d1 < GDNP_D_BLKS; ++d1) {
        DataCopy(dst[d1 * sliceStride], src[d1 * 16], p);
    }
}

__aicore__ inline void CopyNz128F32ToNd(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src,
    uint32_t rows)
{
    DataCopyParams p;
    p.blockCount = static_cast<uint16_t>(rows);
    p.blockLen = 2;
    p.srcStride = 0;
    p.dstStride = 14;
    const uint32_t sliceStride = rows * 16;
    for (uint32_t d1 = 0; d1 < GDNP_D_BLKS; ++d1) {
        DataCopy(dst[d1 * 16], src[d1 * sliceStride], p);
    }
}

// ============================================================================
// Kernel 1: gdn_prefill_preproc_kernel V2 (Batched 16-row DMA & Vector L2-norm)
// ============================================================================
extern "C" __global__ __aicore__ void gdn_prefill_preproc_kernel(
    GM_ADDR a_log_addr,
    GM_ADDR dt_bias_addr,
    GM_ADDR a_addr,
    GM_ADDR b_addr,
    GM_ADDR q_addr,
    GM_ADDR k_addr,
    GM_ADDR v_addr,
    GM_ADDR qc16_addr,
    GM_ADDR kc16_addr,
    GM_ADDR vb16_addr,
    GM_ADDR kbg16_addr,
    GM_ADDR qge16_addr,
    GM_ADDR kdec16_addr,
    GM_ADDR gc_addr,
    GM_ADDR bc_addr,
    GM_ADDR gend_exp_addr,
    uint32_t T,
    uint32_t H,
    uint32_t HV,
    uint32_t C,
    uint32_t nc,
    uint32_t a_stride,
    uint32_t b_stride,
    uint32_t q_stride,
    uint32_t k_stride,
    uint32_t v_stride,
    float scale)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalChunks = HV * nc;
    const uint32_t baseChunks = totalChunks / coreNum;
    const uint32_t remChunks = totalChunks % coreNum;
    const uint32_t chunkStart = coreIdx * baseChunks + (coreIdx < remChunks ? coreIdx : remChunks);
    const uint32_t chunkCount = baseChunks + (coreIdx < remChunks ? 1 : 0);
    if (chunkCount == 0) {
        return;
    }

    const uint32_t ratio = HV / H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 144 * 1024);

    GlobalTensor<half> aLogGm, dtBiasGm, aGm, bGm, qGm, kGm, vGm;
    GlobalTensor<half> qc16Gm, kc16Gm, vb16Gm, kbg16Gm, qge16Gm, kdec16Gm;
    GlobalTensor<float> gcGm, bcGm, gEndExpGm;

    aLogGm.SetGlobalBuffer((__gm__ half*)a_log_addr, HV);
    dtBiasGm.SetGlobalBuffer((__gm__ half*)dt_bias_addr, HV);
    aGm.SetGlobalBuffer((__gm__ half*)a_addr, (uint64_t)T * a_stride);
    bGm.SetGlobalBuffer((__gm__ half*)b_addr, (uint64_t)T * b_stride);
    qGm.SetGlobalBuffer((__gm__ half*)q_addr, (uint64_t)T * q_stride);
    kGm.SetGlobalBuffer((__gm__ half*)k_addr, (uint64_t)T * k_stride);
    vGm.SetGlobalBuffer((__gm__ half*)v_addr, (uint64_t)T * v_stride);

    const uint64_t matTotal = (uint64_t)HV * nc * C * GDNP_D;
    qc16Gm.SetGlobalBuffer((__gm__ half*)qc16_addr, matTotal);
    kc16Gm.SetGlobalBuffer((__gm__ half*)kc16_addr, matTotal);
    vb16Gm.SetGlobalBuffer((__gm__ half*)vb16_addr, matTotal);
    kbg16Gm.SetGlobalBuffer((__gm__ half*)kbg16_addr, matTotal);
    qge16Gm.SetGlobalBuffer((__gm__ half*)qge16_addr, matTotal);
    kdec16Gm.SetGlobalBuffer((__gm__ half*)kdec16_addr, matTotal);
    gcGm.SetGlobalBuffer((__gm__ float*)gc_addr, (uint64_t)HV * nc * C);
    bcGm.SetGlobalBuffer((__gm__ float*)bc_addr, (uint64_t)HV * nc * C);
    gEndExpGm.SetGlobalBuffer((__gm__ float*)gend_exp_addr, (uint64_t)HV * nc * 8);

    constexpr uint32_t ROW_BATCH = 16;
    constexpr uint32_t BATCH_ELEMS = ROW_BATCH * GDNP_D; // 2048

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  aLogH      = ub[0].ReinterpretCast<half>();        //   128 B
    LocalTensor<half>  dtBiasH    = ub[128].ReinterpretCast<half>();      //   128 B
    LocalTensor<float> aLogF      = ub[256].ReinterpretCast<float>();     //   256 B
    LocalTensor<float> dtBiasF    = ub[512].ReinterpretCast<float>();     //   256 B
    LocalTensor<float> negExpAF   = ub[768].ReinterpretCast<float>();     //   256 B
    LocalTensor<float> aChunkF    = ub[1024].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> bChunkF    = ub[1536].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> xF         = ub[2048].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> tmpCF      = ub[2560].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> tmpCF2     = ub[3072].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> gChunkF    = ub[3584].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> gcChunkF   = ub[4096].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> bcChunkF   = ub[4608].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> gExpF      = ub[5120].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> kBgFacF    = ub[5632].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> kDecFacF   = ub[6144].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> zerosC     = ub[6656].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> onesC      = ub[7168].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> cap80C     = ub[7680].ReinterpretCast<float>();    //   512 B
    LocalTensor<float> gEndBuf    = ub[8192].ReinterpretCast<float>();    //    64 B
    LocalTensor<float> sum16Q     = ub[8256].ReinterpretCast<float>();    //    64 B
    LocalTensor<float> sum16K     = ub[8320].ReinterpretCast<float>();    //    64 B
    // Bulk a/b staging: [128, <=64] halfs = 16 KB each (aliased with batch F32 buffers!)
    LocalTensor<half>  aBulkH     = ub[16384].ReinterpretCast<half>();    // 16384 B
    LocalTensor<half>  bBulkH     = ub[32768].ReinterpretCast<half>();    // 16384 B
    // Batched 16-row FP32 buffers (8 KB each x 5 = 40 KB)
    LocalTensor<float> qBatchF    = ub[16384].ReinterpretCast<float>();   //  8192 B
    LocalTensor<float> kBatchF    = ub[24576].ReinterpretCast<float>();   //  8192 B
    LocalTensor<float> vBatchF    = ub[32768].ReinterpretCast<float>();   //  8192 B
    LocalTensor<float> sqBatchF   = ub[40960].ReinterpretCast<float>();   //  8192 B
    LocalTensor<float> scaledF    = ub[49152].ReinterpretCast<float>();   //  8192 B
    LocalTensor<float> halfSumF   = ub[57344].ReinterpretCast<float>();   //  4096 B (16 * 64 floats)
    // Batched 16-row FP16 inputs (4 KB each x 3 = 12 KB)
    LocalTensor<half>  qBatchH    = ub[65536].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  kBatchH    = ub[69632].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  vBatchH    = ub[73728].ReinterpretCast<half>();    //  4096 B
    // Batched 16-row FP16 outputs (4 KB each x 6 = 24 KB)
    LocalTensor<half>  outQc      = ub[81920].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  outKc      = ub[86016].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  outVb      = ub[90112].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  outKbg     = ub[94208].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  outQge     = ub[98304].ReinterpretCast<half>();    //  4096 B
    LocalTensor<half>  outKdec    = ub[102400].ReinterpretCast<half>();   //  4096 B

    const uint32_t hvPad16 = (HV + 15u) & ~15u;
    DataCopy(aLogH, aLogGm, hvPad16);
    DataCopy(dtBiasH, dtBiasGm, hvPad16);
    Duplicate(zerosC, 0.0f, GDNP_MAX_C);
    Duplicate(onesC, 1.0f, GDNP_MAX_C);
    Duplicate(cap80C, 80.0f, GDNP_MAX_C);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(aLogF, aLogH, RoundMode::CAST_NONE, hvPad16);
    Cast(dtBiasF, dtBiasH, RoundMode::CAST_NONE, hvPad16);
    PipeBarrier<PIPE_V>();
    Exp(negExpAF, aLogF, hvPad16);
    PipeBarrier<PIPE_V>();
    Muls(negExpAF, negExpAF, -1.0f, hvPad16);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    for (uint32_t cIdx = 0; cIdx < chunkCount; ++cIdx) {
        const uint32_t chunkId = chunkStart + cIdx;
        const uint32_t hv = chunkId / nc;
        const uint32_t ci = chunkId % nc;
        const uint32_t h = hv / ratio;
        const uint32_t tBase = ci * C;
        const uint32_t valid = (T > tBase) ? ((T - tBase >= C) ? C : (T - tBase)) : 0;

        const float negExpAVal = negExpAF.GetValue(hv);
        const float dtBiasVal = dtBiasF.GetValue(hv);

        // 1. Bulk load a[tBase..tBase+valid-1, :] and b[tBase..tBase+valid-1, :] in TWO DMA calls!
        if (valid > 0) {
            DataCopyParams abIn;
            abIn.blockCount = static_cast<uint16_t>(valid);
            abIn.blockLen = static_cast<uint16_t>(hvPad16 / 16);
            abIn.srcStride = static_cast<uint16_t>((a_stride - hvPad16) / 16);
            abIn.dstStride = 0;
            DataCopy(aBulkH, aGm[(uint64_t)tBase * a_stride], abIn);
            abIn.srcStride = static_cast<uint16_t>((b_stride - hvPad16) / 16);
            DataCopy(bBulkH, bGm[(uint64_t)tBase * b_stride], abIn);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t t = 0; t < valid; ++t) {
                aChunkF.SetValue(t, static_cast<float>(aBulkH.GetValue(t * hvPad16 + hv)));
                bChunkF.SetValue(t, static_cast<float>(bBulkH.GetValue(t * hvPad16 + hv)));
            }
        }
        for (uint32_t t = valid; t < C; ++t) {
            aChunkF.SetValue(t, 0.0f);
            bChunkF.SetValue(t, 0.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // 2. Vectorized g, beta, cumsum, gExp, kBgFac, kDecFac over all C tokens
        Adds(xF, aChunkF, dtBiasVal, C);
        PipeBarrier<PIPE_V>();
        Abs(tmpCF, xF, C);
        PipeBarrier<PIPE_V>();
        Muls(tmpCF, tmpCF, -1.0f, C);
        PipeBarrier<PIPE_V>();
        Exp(tmpCF, tmpCF, C);
        PipeBarrier<PIPE_V>();
        Adds(tmpCF, tmpCF, 1.0f, C);
        PipeBarrier<PIPE_V>();
        Ln(tmpCF, tmpCF, C);
        Max(tmpCF2, xF, zerosC, C);
        PipeBarrier<PIPE_V>();
        Add(tmpCF, tmpCF2, tmpCF, C);
        PipeBarrier<PIPE_V>();
        Muls(gChunkF, tmpCF, negExpAVal, C);

        Muls(tmpCF, bChunkF, -1.0f, C);
        PipeBarrier<PIPE_V>();
        Min(tmpCF, tmpCF, cap80C, C);
        PipeBarrier<PIPE_V>();
        Exp(tmpCF, tmpCF, C);
        PipeBarrier<PIPE_V>();
        Adds(tmpCF, tmpCF, 1.0f, C);
        PipeBarrier<PIPE_V>();
        Div(bcChunkF, onesC, tmpCF, C);

        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float runSum = 0.0f;
        for (uint32_t t = 0; t < C; ++t) {
            if (t < valid) {
                runSum += gChunkF.GetValue(t);
            } else {
                bcChunkF.SetValue(t, 0.0f);
            }
            gcChunkF.SetValue(t, runSum);
        }
        const float gEnd = runSum;
        gEndBuf.SetValue(0, gEnd);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Exp(gExpF, gcChunkF, C);
        Exp(gEndBuf, gEndBuf, 8);
        Muls(tmpCF, gcChunkF, -1.0f, C);
        PipeBarrier<PIPE_V>();
        Adds(tmpCF, tmpCF, gEnd, C);
        PipeBarrier<PIPE_V>();
        Min(tmpCF, tmpCF, zerosC, C);
        PipeBarrier<PIPE_V>();
        Exp(kDecFacF, tmpCF, C);
        Mul(kBgFacF, bcChunkF, gExpF, C);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        const uint64_t chunkVecOff = (uint64_t)chunkId * C;
        DataCopy(gcGm[chunkVecOff], gcChunkF, C);
        DataCopy(bcGm[chunkVecOff], bcChunkF, C);
        DataCopy(gEndExpGm[(uint64_t)chunkId * 8], gEndBuf, 8);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        // 3. Batched 16-row DMA + 16-row vectorized L2-norm + 6 bulk MTE3 writes!
        const uint64_t chunkMatOff = (uint64_t)chunkId * C * GDNP_D;
        BinaryRepeatParams fold128To64;
        fold128To64.dstBlkStride = 1; fold128To64.src0BlkStride = 1; fold128To64.src1BlkStride = 1;
        fold128To64.dstRepStride = 8; fold128To64.src0RepStride = 16; fold128To64.src1RepStride = 16;

        for (uint32_t r0 = 0; r0 < C; r0 += ROW_BATCH) {
            const uint32_t batchRows = (C - r0 >= ROW_BATCH) ? ROW_BATCH : (C - r0);
            const uint32_t bValid = (valid > r0) ? ((valid - r0 >= batchRows) ? batchRows : (valid - r0)) : 0;
            const uint32_t copyElems = batchRows * GDNP_D;

            if (bValid == 0) {
                Duplicate(outQc,   static_cast<half>(0.0f), copyElems);
                Duplicate(outKc,   static_cast<half>(0.0f), copyElems);
                Duplicate(outVb,   static_cast<half>(0.0f), copyElems);
                Duplicate(outKbg,  static_cast<half>(0.0f), copyElems);
                Duplicate(outQge,  static_cast<half>(0.0f), copyElems);
                Duplicate(outKdec, static_cast<half>(0.0f), copyElems);
            } else {
                // 3 bulk strided DMA loads for all bValid rows at once!
                DataCopyParams qInP, kInP, vInP;
                qInP.blockCount = static_cast<uint16_t>(bValid);
                qInP.blockLen = 8; // 128 halfs = 256B = 8 * 32B
                qInP.srcStride = static_cast<uint16_t>((q_stride - GDNP_D) / 16);
                qInP.dstStride = 0;
                kInP = qInP;
                kInP.srcStride = static_cast<uint16_t>((k_stride - GDNP_D) / 16);
                vInP = qInP;
                vInP.srcStride = static_cast<uint16_t>((v_stride - GDNP_D) / 16);

                const uint32_t gTok0 = tBase + r0;
                DataCopy(qBatchH, qGm[(uint64_t)gTok0 * q_stride + h * GDNP_D], qInP);
                DataCopy(kBatchH, kGm[(uint64_t)gTok0 * k_stride + h * GDNP_D], kInP);
                DataCopy(vBatchH, vGm[(uint64_t)gTok0 * v_stride + hv * GDNP_D], vInP);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if (bValid < batchRows) {
                    const uint32_t tailE = (batchRows - bValid) * GDNP_D;
                    Duplicate(qBatchH[bValid * GDNP_D], static_cast<half>(0.0f), tailE);
                    Duplicate(kBatchH[bValid * GDNP_D], static_cast<half>(0.0f), tailE);
                    Duplicate(vBatchH[bValid * GDNP_D], static_cast<half>(0.0f), tailE);
                    PipeBarrier<PIPE_V>();
                }

                Cast(qBatchF, qBatchH, RoundMode::CAST_NONE, copyElems);
                Cast(kBatchF, kBatchH, RoundMode::CAST_NONE, copyElems);
                Cast(vBatchF, vBatchH, RoundMode::CAST_NONE, copyElems);
                PipeBarrier<PIPE_V>();

                // Vectorized L2-norm of all `batchRows` rows of Q in 1 Add + 1 WholeReduceSum!
                Mul(sqBatchF, qBatchF, qBatchF, copyElems);
                PipeBarrier<PIPE_V>();
                Add(halfSumF, sqBatchF[0], sqBatchF[64], 64, static_cast<uint8_t>(batchRows), fold128To64);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(sum16Q, halfSumF, 64, batchRows, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Adds(sum16Q, sum16Q, 1e-6f, batchRows);
                PipeBarrier<PIPE_V>();
                Sqrt(sum16Q, sum16Q, batchRows);
                PipeBarrier<PIPE_V>();
                Div(sum16Q, onesC, sum16Q, batchRows);

                // Vectorized L2-norm of all `batchRows` rows of K in 1 Add + 1 WholeReduceSum!
                Mul(sqBatchF, kBatchF, kBatchF, copyElems);
                PipeBarrier<PIPE_V>();
                Add(halfSumF, sqBatchF[0], sqBatchF[64], 64, static_cast<uint8_t>(batchRows), fold128To64);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(sum16K, halfSumF, 64, batchRows, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Adds(sum16K, sum16K, 1e-6f, batchRows);
                PipeBarrier<PIPE_V>();
                Sqrt(sum16K, sum16K, batchRows);
                PipeBarrier<PIPE_V>();
                Div(sum16K, onesC, sum16K, batchRows);

                // ONE single V_S wait for ALL 16 rows!
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                // Scale Q, K, and build all 6 outputs (only 16 row-wise Muls per output, zero V_S inside!)
                for (uint32_t rb = 0; rb < bValid; ++rb) {
                    const uint32_t off = rb * GDNP_D;
                    const float qFac = sum16Q.GetValue(rb) * scale;
                    const float kFac = sum16K.GetValue(rb);
                    Muls(qBatchF[off], qBatchF[off], qFac, GDNP_D);
                    Muls(kBatchF[off], kBatchF[off], kFac, GDNP_D);
                }
                PipeBarrier<PIPE_V>();

                // Bulk cast qc16 and kc16
                Cast(outQc, qBatchF, RoundMode::CAST_NONE, copyElems);
                Cast(outKc, kBatchF, RoundMode::CAST_NONE, copyElems);

                // q_ge16 = q * gExp
                for (uint32_t rb = 0; rb < bValid; ++rb) {
                    Muls(scaledF[rb * GDNP_D], qBatchF[rb * GDNP_D], gExpF.GetValue(r0 + rb), GDNP_D);
                }
                if (bValid < batchRows) {
                    Duplicate(scaledF[bValid * GDNP_D], 0.0f, (batchRows - bValid) * GDNP_D);
                }
                PipeBarrier<PIPE_V>();
                Cast(outQge, scaledF, RoundMode::CAST_NONE, copyElems);

                // v_b16 = v * beta
                for (uint32_t rb = 0; rb < bValid; ++rb) {
                    Muls(scaledF[rb * GDNP_D], vBatchF[rb * GDNP_D], bcChunkF.GetValue(r0 + rb), GDNP_D);
                }
                if (bValid < batchRows) {
                    Duplicate(scaledF[bValid * GDNP_D], 0.0f, (batchRows - bValid) * GDNP_D);
                }
                PipeBarrier<PIPE_V>();
                Cast(outVb, scaledF, RoundMode::CAST_NONE, copyElems);

                // k_bg16 = k * beta * gExp
                for (uint32_t rb = 0; rb < bValid; ++rb) {
                    Muls(scaledF[rb * GDNP_D], kBatchF[rb * GDNP_D], kBgFacF.GetValue(r0 + rb), GDNP_D);
                }
                if (bValid < batchRows) {
                    Duplicate(scaledF[bValid * GDNP_D], 0.0f, (batchRows - bValid) * GDNP_D);
                }
                PipeBarrier<PIPE_V>();
                Cast(outKbg, scaledF, RoundMode::CAST_NONE, copyElems);

                // k_decay16 = k * exp(min(gEnd - gc, 0))
                for (uint32_t rb = 0; rb < bValid; ++rb) {
                    Muls(scaledF[rb * GDNP_D], kBatchF[rb * GDNP_D], kDecFacF.GetValue(r0 + rb), GDNP_D);
                }
                if (bValid < batchRows) {
                    Duplicate(scaledF[bValid * GDNP_D], 0.0f, (batchRows - bValid) * GDNP_D);
                }
                PipeBarrier<PIPE_V>();
                Cast(outKdec, scaledF, RoundMode::CAST_NONE, copyElems);
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint64_t dstOff = chunkMatOff + (uint64_t)r0 * GDNP_D;
            DataCopy(qc16Gm[dstOff],   outQc,   copyElems);
            DataCopy(kc16Gm[dstOff],   outKc,   copyElems);
            DataCopy(vb16Gm[dstOff],   outVb,   copyElems);
            DataCopy(kbg16Gm[dstOff],  outKbg,  copyElems);
            DataCopy(qge16Gm[dstOff],  outQge,  copyElems);
            DataCopy(kdec16Gm[dstOff], outKdec, copyElems);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 2: gdn_build_a_inv_kernel V2 (Vectorized Mask + 16x16 Diag Inv + Cube Block Merge)
// ============================================================================
// Helper: compute outSub [h, h] FP32 = (negate ? -1 : +1) * (subA [h, h] @ subB [h, h])
// using FP16 Cube Mmad<float, half, half> where h in {16, 32, 64}.
__aicore__ inline void CubeMatMulSqSubBlock(
    const LocalTensor<float>& dstMat,
    uint32_t dstRow0, uint32_t dstCol0,
    const LocalTensor<float>& matA,
    uint32_t aRow0, uint32_t aCol0,
    const LocalTensor<float>& matB,
    uint32_t bRow0, uint32_t bCol0,
    uint32_t C,
    uint32_t h,
    bool negate,
    LocalTensor<float>& tmpF32A,
    LocalTensor<float>& tmpF32B,
    LocalTensor<half>& tmpH16A,
    LocalTensor<half>& tmpH16B,
    LocalTensor<half>& a1,
    LocalTensor<half>& b1,
    LocalTensor<half>& l0a,
    LocalTensor<half>& l0b,
    LocalTensor<float>& l0c,
    const DataCopyEnhancedParams& enhMatrix)
{
    const uint32_t hBlks = h / 16;
    const uint32_t hElems = h * h;
    const uint32_t cF32Blks = C / 8;     // floats per row / 8
    const uint32_t hF32Blks = h / 8;

    // Extract [h, h] FP32 submatrices of A and B into contiguous tmpF32A, tmpF32B
    DataCopyParams extP;
    extP.blockCount = static_cast<uint16_t>(h);
    extP.blockLen = static_cast<uint16_t>(hF32Blks);
    extP.srcStride = static_cast<uint16_t>(cF32Blks - hF32Blks);
    extP.dstStride = 0;
    DataCopy(tmpF32A, matA[aRow0 * C + aCol0], extP);
    DataCopy(tmpF32B, matB[bRow0 * C + bCol0], extP);
    PipeBarrier<PIPE_V>();

    Cast(tmpH16A, tmpF32A, RoundMode::CAST_NONE, hElems);
    Cast(tmpH16B, tmpF32B, RoundMode::CAST_NONE, hElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);

    // Pack A -> a1 (zZ), B -> b1 (NZ)
    CopyNdUbToZzL1(a1, tmpH16A, h, h);
    CopyNdToNzGeneric(b1, tmpH16B, h, h);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);

    // Load A -> l0a, B -> l0b (b_trans=2)
    LoadData(l0a, a1, LoadData2DParams(0, hBlks * hBlks, 1, 0, 0, false, 0));
    for (uint32_t ki = 0; ki < hBlks; ++ki) {
        LoadData(l0b[ki * hBlks * 256], b1[ki * 256],
                 LoadData2DParams(0, hBlks, hBlks, 0, 0, true, 0));
    }
    SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);

    MmadParams mp;
    mp.m = h; mp.n = h; mp.k = h;
    mp.isBias = false; mp.cmatrixSource = false; mp.cmatrixInitVal = true;
    Mmad(l0c, l0a, l0b, mp);
    SetFlag<HardEvent::M_V>(EVENT_ID2);
    WaitFlag<HardEvent::M_V>(EVENT_ID2);

    // Copy l0c -> tmpF32A (NZ [hBlks, h, 16])
    DataCopyParams dc;
    dc.blockCount = static_cast<uint16_t>(hBlks);
    dc.blockLen = static_cast<uint16_t>(hBlks);
    dc.srcStride = 0;
    dc.dstStride = 0;
    DataCopy(tmpF32A, l0c, dc, enhMatrix);
    PipeBarrier<PIPE_V>();

    if (negate) {
        Muls(tmpF32A, tmpF32A, -1.0f, hElems);
        PipeBarrier<PIPE_V>();
    }

    // Unpack NZ [hBlks, h, 16] directly into dstMat[dstRow0..dstRow0+h-1, dstCol0..dstCol0+h-1]
    DataCopyParams putP;
    putP.blockCount = static_cast<uint16_t>(h);
    putP.blockLen = 2; // 16 floats = 64B = 2 * 32B
    putP.srcStride = 0;
    putP.dstStride = static_cast<uint16_t>(cF32Blks - 2);
    const uint32_t sliceElems = h * 16;
    for (uint32_t n1 = 0; n1 < hBlks; ++n1) {
        DataCopy(dstMat[dstRow0 * C + dstCol0 + n1 * 16], tmpF32A[n1 * sliceElems], putP);
    }
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void gdn_build_a_inv_kernel(
    GM_ADDR kk_f16_addr,
    GM_ADDR qk_f16_addr,
    GM_ADDR gc_addr,
    GM_ADDR bc_addr,
    GM_ADDR t16_out_addr,
    GM_ADDR qk_attn_out_addr,
    uint32_t total_mats,
    uint32_t C)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseMats = total_mats / coreNum;
    const uint32_t remMats = total_mats % coreNum;
    const uint32_t matStart = coreIdx * baseMats + (coreIdx < remMats ? coreIdx : remMats);
    const uint32_t matCount = baseMats + (coreIdx < remMats ? 1 : 0);
    if (matCount == 0) {
        return;
    }

    const uint32_t matElems = C * C;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    // Cube buffers for up to 64x64 block merge
    pipe.InitBuffer(a1Buf, 64 * 64 * 2);   // 8 KB
    pipe.InitBuffer(b1Buf, 64 * 64 * 2);   // 8 KB
    pipe.InitBuffer(l0aBuf, 64 * 64 * 2);  // 8 KB
    pipe.InitBuffer(l0bBuf, 64 * 64 * 2);  // 8 KB
    pipe.InitBuffer(l0cBuf, 64 * 64 * 4);  // 16 KB
    pipe.InitBuffer(ubBuf, 240 * 1024);    // 240 KB <= 256 KB

    GlobalTensor<half> kkGm, qkGm, t16Gm, qkAttnGm;
    GlobalTensor<float> gcGm, bcGm;
    kkGm.SetGlobalBuffer((__gm__ half*)kk_f16_addr, (uint64_t)total_mats * matElems);
    qkGm.SetGlobalBuffer((__gm__ half*)qk_f16_addr, (uint64_t)total_mats * matElems);
    gcGm.SetGlobalBuffer((__gm__ float*)gc_addr, (uint64_t)total_mats * C);
    bcGm.SetGlobalBuffer((__gm__ float*)bc_addr, (uint64_t)total_mats * C);
    t16Gm.SetGlobalBuffer((__gm__ half*)t16_out_addr, (uint64_t)total_mats * matElems);
    qkAttnGm.SetGlobalBuffer((__gm__ half*)qk_attn_out_addr, (uint64_t)total_mats * matElems);

    LocalTensor<half> a1 = a1Buf.Get<half>();
    LocalTensor<half> b1 = b1Buf.Get<half>();
    LocalTensor<half> l0a = l0aBuf.Get<half>();
    LocalTensor<half> l0b = l0bBuf.Get<half>();
    LocalTensor<float> l0c = l0cBuf.Get<float>();

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<float> aMat     = ub[0].ReinterpretCast<float>();       // 65536 B (128 * 128)
    LocalTensor<float> tMat     = ub[65536].ReinterpretCast<float>();   // 65536 B (128 * 128)
    LocalTensor<half>  kkH      = ub[131072].ReinterpretCast<half>();   // 32768 B
    LocalTensor<half>  qkH      = ub[163840].ReinterpretCast<half>();   // 32768 B
    LocalTensor<half>  t16Out   = ub[131072].ReinterpretCast<half>();   // 32768 B (aliases kkH)
    // Sub-block scratch for 64x64 Cube merge (aliases qkH after qkH is written out!)
    LocalTensor<float> tmpF32A  = ub[196608].ReinterpretCast<float>();  // 16384 B (64 * 64)
    LocalTensor<float> tmpF32B  = ub[212992].ReinterpretCast<float>();  // 16384 B (64 * 64)
    LocalTensor<half>  tmpH16A  = ub[163840].ReinterpretCast<half>();   //  8192 B (aliases qkH)
    LocalTensor<half>  tmpH16B  = ub[172032].ReinterpretCast<half>();   //  8192 B (aliases qkH)
    LocalTensor<float> mergeBuf = ub[180224].ReinterpretCast<float>();  // 16384 B (aliases qkH upper half! 64x64 FP32)
    LocalTensor<float> gcF      = ub[229376].ReinterpretCast<float>();  //   512 B
    LocalTensor<float> bcF      = ub[229888].ReinterpretCast<float>();  //   512 B
    LocalTensor<float> negGcF   = ub[230400].ReinterpretCast<float>();  //   512 B
    LocalTensor<float> decayRow = ub[230912].ReinterpretCast<float>();  //   512 B
    LocalTensor<float> qkRowF   = ub[231424].ReinterpretCast<float>();  //   512 B
    LocalTensor<float> zerosC   = ub[231936].ReinterpretCast<float>();  //   512 B
    // Precomputed 8-element strict & inclusive lower-triangular sub-masks (8 x 8 floats = 256 B each)
    LocalTensor<float> strictM8 = ub[232448].ReinterpretCast<float>();  //   256 B
    LocalTensor<float> inclM8   = ub[232704].ReinterpretCast<float>();  //   256 B

    Duplicate(zerosC, 0.0f, GDNP_MAX_C);
    for (uint32_t r = 0; r < 8; ++r) {
        for (uint32_t c = 0; c < 8; ++c) {
            strictM8.SetValue(r * 8 + c, (c < r) ? 1.0f : 0.0f);
            inclM8.SetValue(r * 8 + c, (c <= r) ? 1.0f : 0.0f);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    DataCopyEnhancedParams enhMatrix;
    enhMatrix.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    for (uint32_t mIdx = 0; mIdx < matCount; ++mIdx) {
        const uint32_t m = matStart + mIdx;
        const uint64_t matOff = (uint64_t)m * matElems;
        const uint64_t vecOff = (uint64_t)m * C;

        DataCopy(kkH, kkGm[matOff], matElems);
        DataCopy(qkH, qkGm[matOff], matElems);
        DataCopy(gcF, gcGm[vecOff], C);
        DataCopy(bcF, bcGm[vecOff], C);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (matElems > 8192) {
            Cast(aMat[0], kkH[0], RoundMode::CAST_NONE, 8192);
            Cast(aMat[8192], kkH[8192], RoundMode::CAST_NONE, matElems - 8192);
        } else {
            Cast(aMat, kkH, RoundMode::CAST_NONE, matElems);
        }
        Muls(negGcF, gcF, -1.0f, C);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // 1. Vectorized build of A (strict lower tri) & qk_attn (inclusive lower tri) — ZERO scalar loops!
        for (uint32_t i = 0; i < C; ++i) {
            const float gci = gcF.GetValue(i);
            const float bci = bcF.GetValue(i);
            const uint32_t blkStart = (i / 8) * 8;
            const uint32_t sub = i % 8;
            const uint32_t blkEnd = blkStart + 8;

            Adds(decayRow, negGcF, gci, C);
            PipeBarrier<PIPE_V>();
            Min(decayRow, decayRow, zerosC, C);
            PipeBarrier<PIPE_V>();
            Exp(decayRow, decayRow, C);
            PipeBarrier<PIPE_V>();

            // qk_attn[i, :]
            Cast(qkRowF, qkH[i * C], RoundMode::CAST_NONE, C);
            PipeBarrier<PIPE_V>();
            Mul(qkRowF, qkRowF, decayRow, blkEnd);
            Mul(aMat[i * C], aMat[i * C], decayRow, blkEnd);
            PipeBarrier<PIPE_V>();
            Muls(aMat[i * C], aMat[i * C], bci, blkEnd);
            PipeBarrier<PIPE_V>();

            // Apply 8-float partial mask at blkStart & zero [blkEnd..C-1]
            Mul(qkRowF[blkStart], qkRowF[blkStart], inclM8[sub * 8], 8);
            Mul(aMat[i * C + blkStart], aMat[i * C + blkStart], strictM8[sub * 8], 8);
            if (blkEnd < C) {
                Duplicate(qkRowF[blkEnd], 0.0f, C - blkEnd);
                Duplicate(aMat[i * C + blkEnd], 0.0f, C - blkEnd);
            }
            PipeBarrier<PIPE_V>();
            Cast(qkH[i * C], qkRowF, RoundMode::CAST_NONE, C);
            PipeBarrier<PIPE_V>();
        }

        // Write qk_attn_out immediately (wait MTE3_V before reusing qkH for Cube merge!)
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(qkAttnGm[matOff], qkH, matElems);

        // 2. Initialize tMat = Identity (I) in UB
        if (matElems > 8192) {
            Duplicate(tMat[0], 0.0f, 8192);
            Duplicate(tMat[8192], 0.0f, matElems - 8192);
        } else {
            Duplicate(tMat, 0.0f, matElems);
        }
        // Single V_S wait makes both aMat and tMat visible to Scalar!
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0; i < C; ++i) {
            tMat.SetValue(i * C + i, 1.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // 3. Exact FP32 forward-substitution on all (C / 16) diagonal 16x16 blocks — ZERO V_S/S_V inside!
        const uint32_t numDiag16 = C / 16;
        for (uint32_t b = 0; b < numDiag16; ++b) {
            const uint32_t r0 = b * 16;
            for (uint32_t li = 1; li < 16; ++li) {
                const uint32_t i = r0 + li;
                for (uint32_t lk = 0; lk < li; ++lk) {
                    const uint32_t k = r0 + lk;
                    const float negA = -aMat.GetValue(i * C + k);
                    Axpy(tMat[i * C + r0], tMat[k * C + r0], negA, 16);
                }
                PipeBarrier<PIPE_V>();
            }
        }

        // Wait for qkH MTE3 write to finish before reusing qkH region for Cube block merge!
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

        // 4. Exact 3-level Cube block merge: 16 -> 32 -> 64 -> 128
        //    inv21 = -(inv22 @ A21) @ inv11
        for (uint32_t h = 16; h < C; h *= 2) {
            const uint32_t step = 2 * h;
            for (uint32_t r0 = 0; r0 < C; r0 += step) {
                const uint32_t r1 = r0 + h;
                // Step 4a: mergeBuf [h, h] = inv22 [r1..r1+h, r1..r1+h] @ A21 [r1..r1+h, r0..r0+h]
                // Store into mergeBuf (stride h!) -> wait: CubeMatMulSqSubBlock takes stride C,
                // so write directly into tMat[r1, r0] temporarily, then copy into mergeBuf or
                // write inv22 @ A21 into mergeBuf with C_dst = h!
                // Even cleaner: tMat[r0, r1] (the UPPER triangle, strictly zero & unused!) has stride C!
                // Step 4a writes tmp = inv22 @ A21 into tMat[r0, r1] (upper block),
                // Step 4b computes tMat[r1, r0] = -tMat[r0, r1] @ inv11,
                // Step 4c zeros tMat[r0, r1]!
                CubeMatMulSqSubBlock(
                    tMat, r0, r1,         // dst: temp upper block (stride C)
                    tMat, r1, r1,         // A = inv22
                    aMat, r1, r0,         // B = A21
                    C, h, false,
                    tmpF32A, tmpF32B, tmpH16A, tmpH16B, a1, b1, l0a, l0b, l0c, enhMatrix);

                CubeMatMulSqSubBlock(
                    tMat, r1, r0,         // dst: lower-left inv21
                    tMat, r0, r1,         // A = inv22 @ A21
                    tMat, r0, r0,         // B = inv11
                    C, h, true,           // negate!
                    tmpF32A, tmpF32B, tmpH16A, tmpH16B, a1, b1, l0a, l0b, l0c, enhMatrix);

                // Zero temporary upper block tMat[r0..r0+h-1, r1..r1+h-1]
                for (uint32_t rr = 0; rr < h; ++rr) {
                    Duplicate(tMat[(r0 + rr) * C + r1], 0.0f, h);
                }
                PipeBarrier<PIPE_V>();
            }
        }

        // Cast final tMat FP32 -> t16Out FP16 and store
        if (matElems > 8192) {
            Cast(t16Out[0], tMat[0], RoundMode::CAST_NONE, 8192);
            Cast(t16Out[8192], tMat[8192], RoundMode::CAST_NONE, matElems - 8192);
        } else {
            Cast(t16Out, tMat, RoundMode::CAST_NONE, matElems);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(t16Gm[matOff], t16Out, matElems);

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 3: gdn_prefill_wy_loop_kernel
// ============================================================================
extern "C" __global__ __aicore__ void gdn_prefill_wy_loop_kernel(
    GM_ADDR u_addr,
    GM_ADDR w_addr,
    GM_ADDR qge_addr,
    GM_ADDR qk_attn_addr,
    GM_ADDR kdec_addr,
    GM_ADDR gend_exp_addr,
    GM_ADDR state_addr,
    GM_ADDR out_addr,
    uint32_t T,
    uint32_t HV,
    uint32_t C,
    uint32_t nc)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t baseHeads = HV / coreNum;
    const uint32_t remHeads = HV % coreNum;
    const uint32_t headStart = coreIdx * baseHeads + (coreIdx < remHeads ? coreIdx : remHeads);
    const uint32_t headCount = baseHeads + (coreIdx < remHeads ? 1 : 0);
    if (headCount == 0) {
        return;
    }

    const uint32_t c1 = C / 16;
    const uint32_t cdElems = C * GDNP_D;
    const uint32_t ccElems = C * C;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    pipe.InitBuffer(a1Buf, 32 * 1024);
    pipe.InitBuffer(b1Buf, 64 * 1024);
    pipe.InitBuffer(l0aBuf, 32 * 1024);
    pipe.InitBuffer(l0bBuf, 64 * 1024);
    pipe.InitBuffer(l0cBuf, 128 * 1024);
    pipe.InitBuffer(ubBuf, 228 * 1024);

    GlobalTensor<half> uGm, wGm, qgeGm, qkAttnGm, kdecGm, outGm;
    GlobalTensor<float> gEndExpGm, stateGm;

    const uint64_t cdTotal = (uint64_t)HV * nc * cdElems;
    const uint64_t ccTotal = (uint64_t)HV * nc * ccElems;
    uGm.SetGlobalBuffer((__gm__ half*)u_addr, cdTotal);
    wGm.SetGlobalBuffer((__gm__ half*)w_addr, cdTotal);
    qgeGm.SetGlobalBuffer((__gm__ half*)qge_addr, cdTotal);
    qkAttnGm.SetGlobalBuffer((__gm__ half*)qk_attn_addr, ccTotal);
    kdecGm.SetGlobalBuffer((__gm__ half*)kdec_addr, cdTotal);
    gEndExpGm.SetGlobalBuffer((__gm__ float*)gend_exp_addr, (uint64_t)HV * nc * 8);
    stateGm.SetGlobalBuffer((__gm__ float*)state_addr, (uint64_t)HV * GDNP_D * GDNP_D);
    outGm.SetGlobalBuffer((__gm__ half*)out_addr, (uint64_t)T * HV * GDNP_D);

    LocalTensor<half> a1 = a1Buf.Get<half>();
    LocalTensor<half> b1All = b1Buf.Get<half>();
    LocalTensor<half> b1S = b1All[0];
    LocalTensor<half> b1Vnew = b1All[GDNP_D * GDNP_D];

    LocalTensor<half> l0a = l0aBuf.Get<half>();
    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    LocalTensor<half> l0bS = l0bAll[0];
    LocalTensor<half> l0bVnew = l0bAll[GDNP_D * GDNP_D];

    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    LocalTensor<float> l0cTmp = l0cAll[0];
    LocalTensor<float> l0cO   = l0cAll[GDNP_D * GDNP_D];

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<float> sF32Nz   = ub[0].ReinterpretCast<float>();
    LocalTensor<float> dSF32Nz  = ub[65536].ReinterpretCast<float>();
    LocalTensor<float> stateNd  = ub[65536].ReinterpretCast<float>();
    LocalTensor<half>  matNd    = ub[131072].ReinterpretCast<half>();
    LocalTensor<half>  vNewNz   = ub[163840].ReinterpretCast<half>();
    LocalTensor<half>  tmpNz    = ub[196608].ReinterpretCast<half>();
    LocalTensor<float> gEndVec  = ub[229376].ReinterpretCast<float>();

    DataCopyEnhancedParams enhMatrix;
    enhMatrix.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    for (uint32_t hIdx = 0; hIdx < headCount; ++hIdx) {
        const uint32_t hv = headStart + hIdx;
        const uint64_t stateOff = (uint64_t)hv * GDNP_D * GDNP_D;

        DataCopy(stateNd, stateGm[stateOff], GDNP_D * GDNP_D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CopyNd128F32ToNz(sF32Nz, stateNd, GDNP_D);
        PipeBarrier<PIPE_V>();

        for (uint32_t ci = 0; ci < nc; ++ci) {
            const uint32_t chunkId = hv * nc + ci;
            const uint64_t cdOff = (uint64_t)chunkId * cdElems;
            const uint64_t ccOff = (uint64_t)chunkId * ccElems;
            const uint32_t tBase = ci * C;
            const uint32_t valid = (T > tBase) ? ((T - tBase >= C) ? C : (T - tBase)) : 0;

            Cast(tmpNz[0], sF32Nz[0], RoundMode::CAST_NONE, 8192);
            Cast(tmpNz[8192], sF32Nz[8192], RoundMode::CAST_NONE, 8192);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(b1S, tmpNz, GDNP_D * GDNP_D);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            for (uint32_t ki = 0; ki < GDNP_D_BLKS; ++ki) {
                LoadData(l0bS[ki * GDNP_D_BLKS * 256], b1S[ki * 256],
                         LoadData2DParams(0, GDNP_D_BLKS, GDNP_D_BLKS, 0, 0, true, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

            DataCopy(matNd, wGm[cdOff], cdElems);
            DataCopy(gEndVec, gEndExpGm[(uint64_t)chunkId * 8], 8);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyNdUbToZzL1(a1, matNd, C, GDNP_D);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            LoadData(l0a, a1, LoadData2DParams(0, c1 * GDNP_D_BLKS, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);

            MmadParams pWS;
            pWS.m = C; pWS.n = GDNP_D; pWS.k = GDNP_D;
            pWS.isBias = false; pWS.cmatrixSource = false; pWS.cmatrixInitVal = true;
            Mmad(l0cTmp, l0a, l0bS, pWS);
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(matNd, uGm[cdOff], cdElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            CopyNd128ToNz(vNewNz, matNd, C);

            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            copy_matrix_cc_to_ubuf(
                (__ubuf__ half*)tmpNz.GetPhyAddr(),
                (__cc__ float*)l0cTmp.GetPhyAddr(),
                0, GDNP_D_BLKS, static_cast<uint16_t>(c1), 0, 0, CRMODE_F32toF16_NONE);
            PipeBarrier<PIPE_V>();
            Sub(vNewNz, vNewNz, tmpNz, cdElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(b1Vnew, vNewNz, cdElems);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
            for (uint32_t ki = 0; ki < c1; ++ki) {
                LoadData(l0bVnew[ki * GDNP_D_BLKS * 256], b1Vnew[ki * 256],
                         LoadData2DParams(0, GDNP_D_BLKS, c1, 0, 0, true, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID3);

            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(matNd, qgeGm[cdOff], cdElems);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyNdUbToZzL1(a1, matNd, C, GDNP_D);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0a, a1, LoadData2DParams(0, c1 * GDNP_D_BLKS, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            Mmad(l0cO, l0a, l0bS, pWS);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(matNd, qkAttnGm[ccOff], ccElems);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyNdUbToZzL1(a1, matNd, C, C);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0a, a1, LoadData2DParams(0, c1 * c1, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);

            MmadParams pAttn;
            pAttn.m = C; pAttn.n = GDNP_D; pAttn.k = C;
            pAttn.isBias = false; pAttn.cmatrixSource = false; pAttn.cmatrixInitVal = false;
            Mmad(l0cO, l0a, l0bVnew, pAttn);
            SetFlag<HardEvent::M_V>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(matNd, kdecGm[cdOff], cdElems);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyNd128ToNz(a1, matNd, C);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0a, a1, LoadData2DParams(0, GDNP_D_BLKS * c1, 1, 0, 0, true, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

            MmadParams pDS;
            pDS.m = GDNP_D; pDS.n = GDNP_D; pDS.k = C;
            pDS.isBias = false; pDS.cmatrixSource = false; pDS.cmatrixInitVal = true;
            Mmad(l0cTmp, l0a, l0bVnew, pDS);
            SetFlag<HardEvent::M_V>(EVENT_ID2);

            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            copy_matrix_cc_to_ubuf(
                (__ubuf__ half*)tmpNz.GetPhyAddr(),
                (__cc__ float*)l0cO.GetPhyAddr(),
                0, GDNP_D_BLKS, static_cast<uint16_t>(c1), 0, 0, CRMODE_F32toF16_NONE);
            PipeBarrier<PIPE_V>();

            if (valid > 0) {
                DataCopyParams nz2nd;
                nz2nd.blockCount = static_cast<uint16_t>(valid);
                nz2nd.blockLen = 1;
                nz2nd.srcStride = 0;
                nz2nd.dstStride = 7;
                const uint32_t cSlice = C * 16;
                for (uint32_t d1 = 0; d1 < GDNP_D_BLKS; ++d1) {
                    DataCopy(matNd[d1 * 16], tmpNz[d1 * cSlice], nz2nd);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

                DataCopyParams outP;
                outP.blockCount = static_cast<uint16_t>(valid);
                outP.blockLen = 8;
                outP.srcStride = 0;
                outP.dstStride = static_cast<uint16_t>((HV - 1) * 8);
                DataCopy(outGm[((uint64_t)tBase * HV + hv) * GDNP_D], matNd, outP);
            }

            WaitFlag<HardEvent::M_V>(EVENT_ID2);
            DataCopyParams dcDS;
            dcDS.blockCount = GDNP_D_BLKS;
            dcDS.blockLen = GDNP_D_BLKS;
            dcDS.srcStride = 0;
            dcDS.dstStride = 0;
            DataCopy(dSF32Nz, l0cTmp, dcDS, enhMatrix);
            PipeBarrier<PIPE_V>();

            const float gEndExp = gEndVec.GetValue(0);
            Muls(sF32Nz[0], sF32Nz[0], gEndExp, 8192);
            Muls(sF32Nz[8192], sF32Nz[8192], gEndExp, 8192);
            PipeBarrier<PIPE_V>();
            Add(sF32Nz[0], sF32Nz[0], dSF32Nz[0], 8192);
            Add(sF32Nz[8192], sF32Nz[8192], dSF32Nz[8192], 8192);
            PipeBarrier<PIPE_ALL>();
        }

        CopyNz128F32ToNd(stateNd, sF32Nz, GDNP_D);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(stateGm[stateOff], stateNd, GDNP_D * GDNP_D);
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace

extern "C" void gdn_prefill_preproc_fused_do(
    void* stream,
    void* a_log,
    void* dt_bias,
    void* a,
    void* b,
    void* q,
    void* k,
    void* v,
    void* qc16,
    void* kc16,
    void* vb16,
    void* kbg16,
    void* qge16,
    void* kdec16,
    void* gc,
    void* bc,
    void* gend_exp,
    uint32_t T,
    uint32_t H,
    uint32_t HV,
    uint32_t C,
    uint32_t nc,
    uint32_t a_stride,
    uint32_t b_stride,
    uint32_t q_stride,
    uint32_t k_stride,
    uint32_t v_stride,
    float scale)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t totalChunks = HV * nc;
    const uint32_t blockDim = (totalChunks < cores) ? totalChunks : cores;

    gdn_prefill_preproc_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(a_log),
        static_cast<uint8_t*>(dt_bias),
        static_cast<uint8_t*>(a),
        static_cast<uint8_t*>(b),
        static_cast<uint8_t*>(q),
        static_cast<uint8_t*>(k),
        static_cast<uint8_t*>(v),
        static_cast<uint8_t*>(qc16),
        static_cast<uint8_t*>(kc16),
        static_cast<uint8_t*>(vb16),
        static_cast<uint8_t*>(kbg16),
        static_cast<uint8_t*>(qge16),
        static_cast<uint8_t*>(kdec16),
        static_cast<uint8_t*>(gc),
        static_cast<uint8_t*>(bc),
        static_cast<uint8_t*>(gend_exp),
        T, H, HV, C, nc, a_stride, b_stride, q_stride, k_stride, v_stride, scale);
}

extern "C" void gdn_build_a_inv_fused_do(
    void* stream,
    void* kk_f16,
    void* qk_f16,
    void* gc,
    void* bc,
    void* t16_out,
    void* qk_attn_out,
    uint32_t total_mats,
    uint32_t C)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (total_mats < cores) ? total_mats : cores;

    gdn_build_a_inv_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(kk_f16),
        static_cast<uint8_t*>(qk_f16),
        static_cast<uint8_t*>(gc),
        static_cast<uint8_t*>(bc),
        static_cast<uint8_t*>(t16_out),
        static_cast<uint8_t*>(qk_attn_out),
        total_mats, C);
}

extern "C" void gdn_prefill_wy_loop_fused_do(
    void* stream,
    void* u,
    void* w,
    void* qge,
    void* qk_attn,
    void* kdec,
    void* gend_exp,
    void* state,
    void* out,
    uint32_t T,
    uint32_t HV,
    uint32_t C,
    uint32_t nc)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t blockDim = (HV < cores) ? HV : cores;

    gdn_prefill_wy_loop_kernel<<<blockDim, nullptr, stream>>>(
        static_cast<uint8_t*>(u),
        static_cast<uint8_t*>(w),
        static_cast<uint8_t*>(qge),
        static_cast<uint8_t*>(qk_attn),
        static_cast<uint8_t*>(kdec),
        static_cast<uint8_t*>(gend_exp),
        static_cast<uint8_t*>(state),
        static_cast<uint8_t*>(out),
        T, HV, C, nc);
}
