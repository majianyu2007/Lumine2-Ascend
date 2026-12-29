#include "kernel_operator.h"

extern "C" int rtGetAiCoreCount(uint32_t* aiCoreCnt);

using namespace AscendC;

static uint32_t GetPhysicalCoreCount() {
    static uint32_t cached = 0;
    if (cached == 0) {
        uint32_t cnt = 0;
        if (rtGetAiCoreCount(&cnt) == 0 && cnt > 0) {
            cached = cnt;
        } else {
            cached = 30;
        }
    }
    return cached;
}

__aicore__ inline void ReduceAbsMaxHalfChunk(
    LocalTensor<half>& absBuf,
    LocalTensor<half>& tmpBuf,
    const LocalTensor<half>& srcBuf,
    uint32_t len)
{
    Abs(absBuf, srcBuf, len);
    PipeBarrier<PIPE_V>();
    uint32_t cur = len;
    while (cur > 128) {
        uint32_t halfLen = cur >> 1;
        if ((halfLen & 127) == 0) {
            Max(absBuf[0], absBuf[0], absBuf[halfLen], halfLen);
            PipeBarrier<PIPE_V>();
            cur = halfLen;
        } else {
            for (uint32_t off = 128; off < cur; off += 128) {
                Max(absBuf[0], absBuf[0], absBuf[off], 128);
                PipeBarrier<PIPE_V>();
            }
            cur = 128;
        }
    }
    WholeReduceMax(tmpBuf, absBuf, 128, 1, 1, 1, 8);
}

__aicore__ inline void DequantAndStoreTile128(
    GlobalTensor<half>& outGm,
    uint64_t outGmOffset,
    uint32_t N,
    uint32_t M_tile,
    uint32_t M_valid,
    const LocalTensor<int32_t>& l0c,
    event_t cEv,
    LocalTensor<int32_t>& cI32Sub,
    LocalTensor<float>& cF32Sub,
    LocalTensor<half>& cF16Sub,
    LocalTensor<half>& cF16Nd,
    const LocalTensor<float>& xsBcast,
    const LocalTensor<float>& wScaleUb,
    LocalTensor<float>& wsRep,
    event_t mte3Ev)
{
    DataCopyEnhancedParams enhParams;
    enhParams.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    uint32_t mBlocks = M_tile / 16;
    uint32_t sliceElems = M_tile * 16;
    uint32_t twoSliceElems = sliceElems * 2;
    uint8_t mulRepeats = static_cast<uint8_t>(M_tile / 4);

    WaitFlag<HardEvent::M_V>(cEv);
    WaitFlag<HardEvent::MTE3_V>(mte3Ev);

    for (uint32_t nPair = 0; nPair < 4; ++nPair) {
        uint32_t n1Base = nPair * 2;
        DataCopyParams dcL0C;
        dcL0C.blockCount = 2;
        dcL0C.blockLen = static_cast<uint16_t>(mBlocks);
        dcL0C.srcStride = 0;
        dcL0C.dstStride = 0;
        DataCopy(cI32Sub, l0c[n1Base * sliceElems], dcL0C, enhParams);
        PipeBarrier<PIPE_V>();

        if (nPair == 3) {
            SetFlag<HardEvent::V_M>(cEv);
        }

        Cast(cF32Sub, cI32Sub, RoundMode::CAST_NONE, twoSliceElems);
        PipeBarrier<PIPE_V>();

        for (uint32_t b = 0; b < 2; ++b) {
            uint32_t n1 = n1Base + b;
            for (uint32_t r = 0; r < 4; ++r) {
                DataCopy(wsRep[r * 16], wScaleUb[n1 * 16], 16);
            }
            PipeBarrier<PIPE_V>();

            BinaryRepeatParams mulParams;
            mulParams.dstBlkStride = 1;
            mulParams.src0BlkStride = 1;
            mulParams.src1BlkStride = 1;
            mulParams.dstRepStride = 8;
            mulParams.src0RepStride = 8;
            mulParams.src1RepStride = 0;
            Mul(cF32Sub[b * sliceElems], cF32Sub[b * sliceElems], wsRep, 64, mulRepeats, mulParams);
            PipeBarrier<PIPE_V>();

            Mul(cF32Sub[b * sliceElems], cF32Sub[b * sliceElems], xsBcast, sliceElems);
            PipeBarrier<PIPE_V>();
        }

        Cast(cF16Sub, cF32Sub, RoundMode::CAST_NONE, twoSliceElems);
        PipeBarrier<PIPE_V>();

        DataCopyParams ub2ubParams;
        ub2ubParams.blockCount = static_cast<uint16_t>(M_valid);
        ub2ubParams.blockLen = 1;
        ub2ubParams.srcStride = 0;
        ub2ubParams.dstStride = 7;
        for (uint32_t b = 0; b < 2; ++b) {
            uint32_t n1 = n1Base + b;
            DataCopy(cF16Nd[n1 * 16], cF16Sub[b * sliceElems], ub2ubParams);
        }
        PipeBarrier<PIPE_V>();
    }

    SetFlag<HardEvent::V_MTE3>(mte3Ev);
    WaitFlag<HardEvent::V_MTE3>(mte3Ev);

    DataCopyParams outParams;
    outParams.blockCount = static_cast<uint16_t>(M_valid);
    outParams.blockLen = 8;
    outParams.srcStride = 0;
    outParams.dstStride = static_cast<uint16_t>((N - 128) / 16);
    DataCopy(outGm[outGmOffset], cF16Nd, outParams);

    SetFlag<HardEvent::MTE3_V>(mte3Ev);
}

// ============================================================================
// KERNEL 1: Fused Decode W8A8 Linear (M <= 16, K % 256 == 0, N % 128 == 0)
// mode = 0: Direct GM -> L0B double-buffered (K_tile = 256, 2 x 32KB L0B)
// mode = 1: Continuous cross-stripe prefetched GM -> B1 (L1, 2 x 256KB) -> L0B (2 x 32KB)
// ============================================================================
extern "C" __global__ __aicore__ void w8a8_decode_fused_kernel(
    GM_ADDR x_gm_addr,
    GM_ADDR w_packed_addr,
    GM_ADDR w_scale_addr,
    GM_ADDR out_gm_addr,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t mode)
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = GetBlockNum();
    uint32_t totalStripes = N / 128;

    uint32_t baseStripes = totalStripes / coreNum;
    uint32_t remStripes = totalStripes % coreNum;
    uint32_t stripeStart = coreIdx * baseStripes + (coreIdx < remStripes ? coreIdx : remStripes);
    uint32_t stripeCount = baseStripes + (coreIdx < remStripes ? 1 : 0);
    if (stripeCount == 0) return;

    TPipe pipe;

    constexpr uint32_t K_TILE = 256;
    constexpr uint32_t K_CHUNK_MAX = 4096;
    uint32_t kChunk = (K <= K_CHUNK_MAX) ? K : K_CHUNK_MAX;

    uint32_t a1Bytes = 16 * K;
    uint32_t kL1 = 2048;
    if (K < 2048 || (K % 2048) != 0) {
        if ((K % 1024) == 0) kL1 = 1024;
        else if ((K % 512) == 0) kL1 = 512;
        else kL1 = 256;
    }
    uint32_t b1SingleBytes = kL1 * 128;

    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    pipe.InitBuffer(a1Buf, a1Bytes);
    if (mode == 1) {
        pipe.InitBuffer(b1Buf, 2 * b1SingleBytes);
    }
    pipe.InitBuffer(l0aBuf, 2 * 16 * K_TILE);
    pipe.InitBuffer(l0bBuf, 2 * K_TILE * 128);
    pipe.InitBuffer(l0cBuf, 2 * 16 * 128 * 4);
    pipe.InitBuffer(ubBuf, 96 * 1024);

    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<float> wScaleGm;
    GlobalTensor<half> outGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_gm_addr, M * K);
    wGm.SetGlobalBuffer((__gm__ int8_t*)w_packed_addr, (uint64_t)K * N);
    wScaleGm.SetGlobalBuffer((__gm__ float*)w_scale_addr, N);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, M * N);

    LocalTensor<int8_t> a1 = a1Buf.Get<int8_t>();
    LocalTensor<int8_t> l0aAll = l0aBuf.Get<int8_t>();
    LocalTensor<int8_t> l0bAll = l0bBuf.Get<int8_t>();
    LocalTensor<int32_t> l0cAll = l0cBuf.Get<int32_t>();
    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();

    LocalTensor<half> rowFp16 = ubRaw[0].ReinterpretCast<half>();
    LocalTensor<half> rowAbs = ubRaw[8192].ReinterpretCast<half>();
    LocalTensor<float> rowFp32 = ubRaw[16384].ReinterpretCast<float>();
    LocalTensor<int8_t> rowI8 = ubRaw[32768].ReinterpretCast<int8_t>();
    LocalTensor<half> tmpMax = ubRaw[36864].ReinterpretCast<half>();
    LocalTensor<float> xsBcast = ubRaw[40960].ReinterpretCast<float>();

    Duplicate(xsBcast, 0.0f, 16 * 16);
    PipeBarrier<PIPE_V>();

    for (uint32_t r = 0; r < M; ++r) {
        float absmax = 0.0f;
        if (K <= K_CHUNK_MAX) {
            DataCopy(rowFp16, xGm[r * K], K);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            ReduceAbsMaxHalfChunk(rowAbs, tmpMax, rowFp16, K);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            absmax = static_cast<float>(tmpMax.GetValue(0));

            float scale = absmax / 127.0f;
            if (scale < 1e-7f) scale = 1e-7f;
            float invScale = 1.0f / scale;

            Duplicate(xsBcast[r * 16], scale, 16);
            Cast(rowFp32, rowFp16, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_V>();
            Muls(rowFp32, rowFp32, invScale, K);
            PipeBarrier<PIPE_V>();
            Cast(rowFp16, rowFp32, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_V>();
            Cast(rowI8, rowFp16, RoundMode::CAST_NONE, K);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyParams ub2l1;
            ub2l1.blockCount = static_cast<uint16_t>(K / 32);
            ub2l1.blockLen = 1;
            ub2l1.srcStride = 0;
            ub2l1.dstStride = 15;
            DataCopy(a1[r * 32], rowI8, ub2l1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        } else {
            for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
                DataCopy(rowFp16, xGm[r * K + kOff], kChunk);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                ReduceAbsMaxHalfChunk(rowAbs, tmpMax, rowFp16, kChunk);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float cmax = static_cast<float>(tmpMax.GetValue(0));
                if (cmax > absmax) absmax = cmax;
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            float scale = absmax / 127.0f;
            if (scale < 1e-7f) scale = 1e-7f;
            float invScale = 1.0f / scale;
            Duplicate(xsBcast[r * 16], scale, 16);

            for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
                DataCopy(rowFp16, xGm[r * K + kOff], kChunk);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(rowFp32, rowFp16, RoundMode::CAST_NONE, kChunk);
                PipeBarrier<PIPE_V>();
                Muls(rowFp32, rowFp32, invScale, kChunk);
                PipeBarrier<PIPE_V>();
                Cast(rowFp16, rowFp32, RoundMode::CAST_NONE, kChunk);
                PipeBarrier<PIPE_V>();
                Cast(rowI8, rowFp16, RoundMode::CAST_NONE, kChunk);

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyParams ub2l1;
                ub2l1.blockCount = static_cast<uint16_t>(kChunk / 32);
                ub2l1.blockLen = 1;
                ub2l1.srcStride = 0;
                ub2l1.dstStride = 15;
                DataCopy(a1[(kOff / 32) * 512 + r * 32], rowI8, ub2l1);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
    }

    // Load all w_scale for assigned stripes upfront
    LocalTensor<float> wScaleAllStripes = ubRaw[45056].ReinterpretCast<float>();
    DataCopy(wScaleAllStripes, wScaleGm[stripeStart * 128], stripeCount * 128);
    PipeBarrier<PIPE_ALL>();

    LocalTensor<int32_t> cI32Sub = ubRaw[0].ReinterpretCast<int32_t>();
    LocalTensor<float> cF32Sub = ubRaw[4096].ReinterpretCast<float>();
    LocalTensor<half> cF16Sub = ubRaw[8192].ReinterpretCast<half>();
    LocalTensor<half> cF16NdAll = ubRaw[16384].ReinterpretCast<half>();
    LocalTensor<float> wsRep = ubRaw[28672].ReinterpretCast<float>();

    uint32_t kTiles = K / K_TILE;

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_M>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    if (mode == 0) {
        uint32_t globalKt = 0;
        for (uint32_t sIdx = 0; sIdx < stripeCount; ++sIdx) {
            uint32_t s = stripeStart + sIdx;
            uint32_t cPing = sIdx & 1;
            event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;

            uint64_t wStripeOff = (uint64_t)s * K * 128;
            LocalTensor<int32_t> l0c = l0cAll[cPing * 16 * 128];

            for (uint32_t kt = 0; kt < kTiles; ++kt) {
                uint32_t kp = globalKt & 1;
                event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                globalKt++;

                LocalTensor<int8_t> l0a = l0aAll[kp * 16 * K_TILE];
                LocalTensor<int8_t> l0b = l0bAll[kp * K_TILE * 128];

                WaitFlag<HardEvent::M_MTE1>(kEv);
                LoadData(l0a, a1[kt * 16 * K_TILE], LoadData2DParams(0, K_TILE / 32, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(kEv);

                WaitFlag<HardEvent::M_MTE2>(kEv);
                LoadData(l0b, wGm[wStripeOff + (uint64_t)kt * K_TILE * 128], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE2_M>(kEv);

                WaitFlag<HardEvent::MTE1_M>(kEv);
                WaitFlag<HardEvent::MTE2_M>(kEv);
                if (kt == 0) {
                    WaitFlag<HardEvent::V_M>(cEv);
                }
                MmadParams mmadParams;
                mmadParams.m = 16; mmadParams.n = 128; mmadParams.k = K_TILE;
                mmadParams.isBias = false; mmadParams.cmatrixSource = false;
                mmadParams.cmatrixInitVal = (kt == 0);
                Mmad(l0c, l0a, l0b, mmadParams);

                SetFlag<HardEvent::M_MTE1>(kEv);
                SetFlag<HardEvent::M_MTE2>(kEv);
            }
            SetFlag<HardEvent::M_V>(cEv);

            LocalTensor<half> cF16Nd = cF16NdAll[cPing * 16 * 128];
            LocalTensor<float> wScaleUb = wScaleAllStripes[sIdx * 128];
            DequantAndStoreTile128(
                outGm, (uint64_t)s * 128, N, 16, M,
                l0c, cEv, cI32Sub, cF32Sub, cF16Sub, cF16Nd,
                xsBcast, wScaleUb, wsRep, cEv);
        }
    } else {
        LocalTensor<int8_t> b1All = b1Buf.Get<int8_t>();
        uint32_t kL1Chunks = K / kL1;
        uint32_t subTilesPerL1 = kL1 / K_TILE;
        uint32_t totalL1Chunks = stripeCount * kL1Chunks;

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);

        {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            DataCopy(b1All[0], wGm[(uint64_t)stripeStart * K * 128], b1SingleBytes);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        uint32_t globalKt = 0;
        for (uint32_t cIdx = 0; cIdx < totalL1Chunks; ++cIdx) {
            uint32_t sIdx = cIdx / kL1Chunks;
            uint32_t lc = cIdx % kL1Chunks;
            uint32_t s = stripeStart + sIdx;

            uint32_t bPing = cIdx & 1;
            event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;

            if (cIdx + 1 < totalL1Chunks) {
                uint32_t nextSIdx = (cIdx + 1) / kL1Chunks;
                uint32_t nextLc = (cIdx + 1) % kL1Chunks;
                uint32_t nextS = stripeStart + nextSIdx;
                uint32_t bPong = bPing ^ 1;
                event_t bNextEv = bPong ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE1_MTE2>(bNextEv);
                DataCopy(b1All[bPong * b1SingleBytes],
                    wGm[(uint64_t)nextS * K * 128 + (uint64_t)nextLc * b1SingleBytes],
                    b1SingleBytes);
                SetFlag<HardEvent::MTE2_MTE1>(bNextEv);
            }

            uint32_t cPing = sIdx & 1;
            event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<int32_t> l0c = l0cAll[cPing * 16 * 128];
            LocalTensor<int8_t> b1 = b1All[bPing * b1SingleBytes];

            WaitFlag<HardEvent::MTE2_MTE1>(bEv);

            for (uint32_t st = 0; st < subTilesPerL1; ++st) {
                uint32_t kt = lc * subTilesPerL1 + st;
                uint32_t kp = globalKt & 1;
                event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                globalKt++;

                LocalTensor<int8_t> l0a = l0aAll[kp * 16 * K_TILE];
                LocalTensor<int8_t> l0b = l0bAll[kp * K_TILE * 128];

                WaitFlag<HardEvent::M_MTE1>(kEv);
                LoadData(l0a, a1[kt * 16 * K_TILE], LoadData2DParams(0, K_TILE / 32, 1, 0, 0, false, 0));
                LoadData(l0b, b1[st * K_TILE * 128], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(kEv);

                if (st == subTilesPerL1 - 1) {
                    SetFlag<HardEvent::MTE1_MTE2>(bEv);
                }

                WaitFlag<HardEvent::MTE1_M>(kEv);
                if (kt == 0) {
                    WaitFlag<HardEvent::V_M>(cEv);
                }
                MmadParams mmadParams;
                mmadParams.m = 16; mmadParams.n = 128; mmadParams.k = K_TILE;
                mmadParams.isBias = false; mmadParams.cmatrixSource = false;
                mmadParams.cmatrixInitVal = (kt == 0);
                Mmad(l0c, l0a, l0b, mmadParams);
                SetFlag<HardEvent::M_MTE1>(kEv);
            }

            if (lc == kL1Chunks - 1) {
                SetFlag<HardEvent::M_V>(cEv);
                LocalTensor<half> cF16Nd = cF16NdAll[cPing * 16 * 128];
                LocalTensor<float> wScaleUb = wScaleAllStripes[sIdx * 128];
                DequantAndStoreTile128(
                    outGm, (uint64_t)s * 128, N, 16, M,
                    l0c, cEv, cI32Sub, cF32Sub, cF16Sub, cF16Nd,
                    xsBcast, wScaleUb, wsRep, cEv);
            }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_M>(EVENT_ID0);
    WaitFlag<HardEvent::V_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// KERNEL 2A: Prefill Activation Quantize & Pack A (double-buffered loads + stores)
// ============================================================================
extern "C" __global__ __aicore__ void quant_pack_a_prefill_kernel(
    GM_ADDR x_gm_addr,
    GM_ADDR a_packed_addr,
    GM_ADDR x_scale_bcast_addr,
    uint32_t M,
    uint32_t K)
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = GetBlockNum();
    uint32_t mPad16 = ((M + 15) / 16) * 16;
    uint32_t totalM1 = mPad16 / 16;

    uint32_t baseM1 = totalM1 / coreNum;
    uint32_t remM1 = totalM1 % coreNum;
    uint32_t m1Start = coreIdx * baseM1 + (coreIdx < remM1 ? coreIdx : remM1);
    uint32_t m1Count = baseM1 + (coreIdx < remM1 ? 1 : 0);
    if (m1Count == 0) return;

    constexpr uint32_t K_TILE = 256;
    constexpr uint32_t K_CHUNK_MAX = 4096;
    uint32_t kChunk = (K <= K_CHUNK_MAX) ? K : K_CHUNK_MAX;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 192 * 1024);

    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> aPackedGm;
    GlobalTensor<float> xScaleBcastGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_gm_addr, (uint64_t)M * K);
    aPackedGm.SetGlobalBuffer((__gm__ int8_t*)a_packed_addr, (uint64_t)mPad16 * K);
    xScaleBcastGm.SetGlobalBuffer((__gm__ float*)x_scale_bcast_addr, (uint64_t)mPad16 * 16);

    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();
    LocalTensor<half> rowFp16All = ubRaw[0].ReinterpretCast<half>();
    LocalTensor<half> rowAbs = ubRaw[16384].ReinterpretCast<half>();
    LocalTensor<float> rowFp32 = ubRaw[24576].ReinterpretCast<float>();
    LocalTensor<int8_t> rowI8 = ubRaw[40960].ReinterpretCast<int8_t>();
    LocalTensor<half> tmpMax = ubRaw[45056].ReinterpretCast<half>();
    LocalTensor<float> scaleBlockAll = ubRaw[49152].ReinterpretCast<float>();
    LocalTensor<int8_t> packZZAll = ubRaw[57344].ReinterpretCast<int8_t>();

    if (K <= K_CHUNK_MAX) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        for (uint32_t idx = 0; idx < m1Count; ++idx) {
            uint32_t m1 = m1Start + idx;
            uint32_t rowBase = m1 * 16;
            uint32_t mt = m1 / 8;
            uint32_t m1InTile = m1 % 8;
            uint32_t mTileM1Count = (mPad16 - mt * 128 >= 128) ? 8 : ((mPad16 - mt * 128) / 16);
            uint32_t validRows = (M > rowBase) ? ((M - rowBase < 16) ? (M - rowBase) : 16) : 0;

            uint32_t pPing = idx & 1;
            event_t pEv = pPing ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<float> scaleBlock = scaleBlockAll[pPing * 256];
            LocalTensor<int8_t> packZZ = packZZAll[pPing * 65536];

            WaitFlag<HardEvent::MTE3_V>(pEv);
            Duplicate(scaleBlock, 0.0f, 16 * 16);
            PipeBarrier<PIPE_V>();

            if (validRows > 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(rowFp16All[0], xGm[(uint64_t)rowBase * K], K);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            for (uint32_t r = 0; r < validRows; ++r) {
                uint32_t rPing = r & 1;
                event_t rEv = rPing ? EVENT_ID1 : EVENT_ID0;
                if (r + 1 < validRows) {
                    uint32_t rPong = rPing ^ 1;
                    event_t rNextEv = rPong ? EVENT_ID1 : EVENT_ID0;
                    WaitFlag<HardEvent::V_MTE2>(rNextEv);
                    DataCopy(rowFp16All[rPong * 4096], xGm[(uint64_t)(rowBase + r + 1) * K], K);
                    SetFlag<HardEvent::MTE2_V>(rNextEv);
                }

                LocalTensor<half> rowFp16 = rowFp16All[rPing * 4096];
                WaitFlag<HardEvent::MTE2_V>(rEv);

                ReduceAbsMaxHalfChunk(rowAbs, tmpMax, rowFp16, K);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float absmax = static_cast<float>(tmpMax.GetValue(0));

                float scale = absmax / 127.0f;
                if (scale < 1e-7f) scale = 1e-7f;
                float invScale = 1.0f / scale;

                Duplicate(scaleBlock[r * 16], scale, 16);
                Cast(rowFp32, rowFp16, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
                Muls(rowFp32, rowFp32, invScale, K);
                PipeBarrier<PIPE_V>();
                Cast(rowFp16, rowFp32, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
                Cast(rowI8, rowFp16, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE2>(rEv);

                DataCopyParams ub2ub;
                ub2ub.blockCount = static_cast<uint16_t>(K / 32);
                ub2ub.blockLen = 1;
                ub2ub.srcStride = 0;
                ub2ub.dstStride = 15;
                DataCopy(packZZ[r * 32], rowI8, ub2ub);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(pEv);
            WaitFlag<HardEvent::V_MTE3>(pEv);

            DataCopy(xScaleBcastGm[(uint64_t)rowBase * 16], scaleBlock, 16 * 16);

            uint64_t dstBase = (uint64_t)(mt * 128) * K + (uint64_t)m1InTile * 4096;
            DataCopyParams outParams;
            outParams.blockCount = static_cast<uint16_t>(K / K_TILE);
            outParams.blockLen = 128;
            outParams.srcStride = 0;
            outParams.dstStride = static_cast<uint16_t>((mTileM1Count - 1) * 128);
            DataCopy(aPackedGm[dstBase], packZZ, outParams);

            SetFlag<HardEvent::MTE3_V>(pEv);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    } else {
        LocalTensor<half> rowFp16 = rowFp16All[0];
        LocalTensor<float> scaleBlock = scaleBlockAll[0];
        LocalTensor<int8_t> packZZ = packZZAll[0];
        for (uint32_t idx = 0; idx < m1Count; ++idx) {
            uint32_t m1 = m1Start + idx;
            uint32_t rowBase = m1 * 16;
            uint32_t mt = m1 / 8;
            uint32_t m1InTile = m1 % 8;
            uint32_t mTileM1Count = (mPad16 - mt * 128 >= 128) ? 8 : ((mPad16 - mt * 128) / 16);
            uint32_t validRows = (M > rowBase) ? ((M - rowBase < 16) ? (M - rowBase) : 16) : 0;

            Duplicate(scaleBlock, 0.0f, 16 * 16);
            PipeBarrier<PIPE_V>();
            float rowScales[16];
            for (uint32_t r = 0; r < validRows; ++r) {
                uint32_t rowIdx = rowBase + r;
                float absmax = 0.0f;
                for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
                    DataCopy(rowFp16, xGm[(uint64_t)rowIdx * K + kOff], kChunk);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    ReduceAbsMaxHalfChunk(rowAbs, tmpMax, rowFp16, kChunk);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    float cmax = static_cast<float>(tmpMax.GetValue(0));
                    if (cmax > absmax) absmax = cmax;
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
                float scale = absmax / 127.0f;
                if (scale < 1e-7f) scale = 1e-7f;
                rowScales[r] = scale;
                Duplicate(scaleBlock[r * 16], scale, 16);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(xScaleBcastGm[(uint64_t)rowBase * 16], scaleBlock, 16 * 16);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
                for (uint32_t r = 0; r < validRows; ++r) {
                    uint32_t rowIdx = rowBase + r;
                    float invScale = 1.0f / rowScales[r];
                    DataCopy(rowFp16, xGm[(uint64_t)rowIdx * K + kOff], kChunk);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(rowFp32, rowFp16, RoundMode::CAST_NONE, kChunk);
                    PipeBarrier<PIPE_V>();
                    Muls(rowFp32, rowFp32, invScale, kChunk);
                    PipeBarrier<PIPE_V>();
                    Cast(rowFp16, rowFp32, RoundMode::CAST_NONE, kChunk);
                    PipeBarrier<PIPE_V>();
                    Cast(rowI8, rowFp16, RoundMode::CAST_NONE, kChunk);
                    PipeBarrier<PIPE_V>();
                    DataCopyParams ub2ub;
                    ub2ub.blockCount = static_cast<uint16_t>(kChunk / 32);
                    ub2ub.blockLen = 1; ub2ub.srcStride = 0; ub2ub.dstStride = 15;
                    DataCopy(packZZ[r * 32], rowI8, ub2ub);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                uint32_t ktBase = kOff / K_TILE;
                uint64_t dstBase = (uint64_t)(mt * 128) * K +
                    (uint64_t)ktBase * (mTileM1Count * 4096) + (uint64_t)m1InTile * 4096;
                DataCopyParams outParams;
                outParams.blockCount = static_cast<uint16_t>(kChunk / K_TILE);
                outParams.blockLen = 128; outParams.srcStride = 0;
                outParams.dstStride = static_cast<uint16_t>((mTileM1Count - 1) * 128);
                DataCopy(aPackedGm[dstBase], packZZ, outParams);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// KERNEL 2B: Prefill W8A8 Cube GEMM V2 (30 cores, 2D s-major scheduling)
// prefill_mode = 0: B1 double-buffered (2 x 512KB), A direct GM (L2) -> L0A
// prefill_mode = 1: B1 single (512KB) + A1 double-buffered (2 x 128KB, K_A1=1024) -> MTE1 -> L0A/L0B
// ============================================================================
extern "C" __global__ __aicore__ void w8a8_prefill_gemm_kernel(
    GM_ADDR a_packed_addr,
    GM_ADDR x_scale_bcast_addr,
    GM_ADDR w_packed_addr,
    GM_ADDR w_scale_addr,
    GM_ADDR out_gm_addr,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t prefill_mode)
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = GetBlockNum();
    uint32_t totalStripes = N / 128;
    uint32_t mPad16 = ((M + 15) / 16) * 16;
    uint32_t mTiles = (mPad16 + 127) / 128;
    uint32_t totalTiles = totalStripes * mTiles;

    uint32_t baseTiles = totalTiles / coreNum;
    uint32_t remTiles = totalTiles % coreNum;
    uint32_t tileStart = coreIdx * baseTiles + (coreIdx < remTiles ? coreIdx : remTiles);
    uint32_t tileCount = baseTiles + (coreIdx < remTiles ? 1 : 0);
    if (tileCount == 0) return;

    constexpr uint32_t M_TILE_MAX = 128;
    constexpr uint32_t N_TILE = 128;
    constexpr uint32_t K_TILE = 256;
    uint32_t kTiles = K / K_TILE;

    bool fullB1InL1 = (K <= 4096);
    uint32_t b1SingleBytes = fullB1InL1 ? (K * N_TILE) : (2048 * N_TILE);

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    bool useA1 = (prefill_mode == 1 && fullB1InL1 && K >= 1024);
    constexpr uint32_t K_A1 = 1024;
    if (useA1) {
        pipe.InitBuffer(b1Buf, b1SingleBytes);
        pipe.InitBuffer(a1Buf, 2 * M_TILE_MAX * K_A1);
    } else {
        pipe.InitBuffer(b1Buf, 2 * b1SingleBytes);
    }
    pipe.InitBuffer(l0aBuf, 2 * M_TILE_MAX * K_TILE);
    pipe.InitBuffer(l0bBuf, 2 * K_TILE * N_TILE);
    pipe.InitBuffer(l0cBuf, 2 * M_TILE_MAX * N_TILE * 4);
    pipe.InitBuffer(ubBuf, 128 * 1024);

    GlobalTensor<int8_t> aPackedGm;
    GlobalTensor<float> xScaleBcastGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<float> wScaleGm;
    GlobalTensor<half> outGm;

    aPackedGm.SetGlobalBuffer((__gm__ int8_t*)a_packed_addr, (uint64_t)mPad16 * K);
    xScaleBcastGm.SetGlobalBuffer((__gm__ float*)x_scale_bcast_addr, (uint64_t)mPad16 * 16);
    wGm.SetGlobalBuffer((__gm__ int8_t*)w_packed_addr, (uint64_t)K * N);
    wScaleGm.SetGlobalBuffer((__gm__ float*)w_scale_addr, N);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)M * N);

    LocalTensor<int8_t> b1All = b1Buf.Get<int8_t>();
    LocalTensor<int8_t> l0aAll = l0aBuf.Get<int8_t>();
    LocalTensor<int8_t> l0bAll = l0bBuf.Get<int8_t>();
    LocalTensor<int32_t> l0cAll = l0cBuf.Get<int32_t>();
    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();

    LocalTensor<int32_t> cI32Sub = ubRaw[0].ReinterpretCast<int32_t>();
    LocalTensor<float> cF32Sub = ubRaw[16384].ReinterpretCast<float>();
    LocalTensor<half> cF16Sub = ubRaw[32768].ReinterpretCast<half>();
    LocalTensor<half> cF16NdAll = ubRaw[40960].ReinterpretCast<half>();
    LocalTensor<float> xsBcastAll = ubRaw[106496].ReinterpretCast<float>();
    LocalTensor<float> wScaleAll = ubRaw[122880].ReinterpretCast<float>();
    LocalTensor<float> wsRep = ubRaw[124928].ReinterpretCast<float>();

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::V_M>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

    uint32_t globalKt = 0;

    if (useA1) {
        LocalTensor<int8_t> a1All = a1Buf.Get<int8_t>();
        uint32_t a1Chunks = K / K_A1;
        uint32_t subKtPerA1 = K_A1 / K_TILE;
        uint32_t curS = 0xFFFFFFFFu;
        uint32_t wsPing = 0;
        uint32_t globalA1 = 0;

        for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
            uint32_t tileId = tileStart + tIdx;
            uint32_t s = tileId / mTiles;
            uint32_t mt = tileId % mTiles;

            bool isNewS = (s != curS);
            bool isLastOfS = (tIdx + 1 == tileCount) || ((tileId + 1) / mTiles != s);

            if (isNewS) {
                curS = s;
                wsPing ^= 1;
                event_t wsEv = wsPing ? EVENT_ID3 : EVENT_ID2;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                DataCopy(b1All[0], wGm[(uint64_t)s * K * N_TILE], b1SingleBytes);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                WaitFlag<HardEvent::V_MTE2>(wsEv);
                DataCopy(wScaleAll[wsPing * N_TILE], wScaleGm[s * N_TILE], N_TILE);
                SetFlag<HardEvent::MTE2_V>(wsEv);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(wsEv);
            }

            uint32_t rowBase = mt * M_TILE_MAX;
            uint32_t mTileRows = (mPad16 - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (mPad16 - rowBase);
            uint32_t mValid = (M - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (M - rowBase);
            uint32_t mTileM1 = mTileRows / 16;

            uint32_t cPing = tIdx & 1;
            event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
            event_t xsEv = cPing ? EVENT_ID1 : EVENT_ID0;

            WaitFlag<HardEvent::V_MTE2>(xsEv);
            DataCopy(xsBcastAll[cPing * M_TILE_MAX * 16], xScaleBcastGm[(uint64_t)rowBase * 16], mTileRows * 16);
            SetFlag<HardEvent::MTE2_V>(xsEv);

            LocalTensor<int32_t> l0c = l0cAll[cPing * M_TILE_MAX * N_TILE];
            uint64_t aTileBase = (uint64_t)rowBase * K;
            uint32_t aSubBytes = mTileRows * K_TILE;
            uint32_t a1LoadBytes = mTileRows * K_A1;
            uint8_t aRepeats = static_cast<uint8_t>(mTileM1 * (K_TILE / 32));

            {
                uint32_t aPing = globalA1 & 1;
                event_t aEv = aPing ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE1_MTE2>(aEv);
                DataCopy(a1All[aPing * M_TILE_MAX * K_A1], aPackedGm[aTileBase], a1LoadBytes);
                SetFlag<HardEvent::MTE2_MTE1>(aEv);
            }

            for (uint32_t ac = 0; ac < a1Chunks; ++ac) {
                uint32_t aPing = globalA1 & 1;
                event_t aEv = aPing ? EVENT_ID1 : EVENT_ID0;
                globalA1++;

                if (ac + 1 < a1Chunks) {
                    uint32_t aPong = aPing ^ 1;
                    event_t aNextEv = aPong ? EVENT_ID1 : EVENT_ID0;
                    WaitFlag<HardEvent::MTE1_MTE2>(aNextEv);
                    DataCopy(a1All[aPong * M_TILE_MAX * K_A1],
                        aPackedGm[aTileBase + (uint64_t)(ac + 1) * a1LoadBytes], a1LoadBytes);
                    SetFlag<HardEvent::MTE2_MTE1>(aNextEv);
                }

                LocalTensor<int8_t> a1 = a1All[aPing * M_TILE_MAX * K_A1];
                WaitFlag<HardEvent::MTE2_MTE1>(aEv);

                for (uint32_t st = 0; st < subKtPerA1; ++st) {
                    uint32_t kt = ac * subKtPerA1 + st;
                    uint32_t kp = globalKt & 1;
                    event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                    globalKt++;

                    LocalTensor<int8_t> l0a = l0aAll[kp * M_TILE_MAX * K_TILE];
                    LocalTensor<int8_t> l0b = l0bAll[kp * K_TILE * N_TILE];

                    WaitFlag<HardEvent::M_MTE1>(kEv);
                    LoadData(l0a, a1[st * aSubBytes], LoadData2DParams(0, aRepeats, 1, 0, 0, false, 0));
                    LoadData(l0b, b1All[kt * K_TILE * N_TILE], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE1_M>(kEv);

                    if (st == subKtPerA1 - 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(aEv);
                    }
                    if (isLastOfS && ac == a1Chunks - 1 && st == subKtPerA1 - 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    }

                    WaitFlag<HardEvent::MTE1_M>(kEv);
                    if (kt == 0) {
                        WaitFlag<HardEvent::V_M>(cEv);
                    }
                    MmadParams mmadParams;
                    mmadParams.m = mTileRows; mmadParams.n = N_TILE; mmadParams.k = K_TILE;
                    mmadParams.isBias = false; mmadParams.cmatrixSource = false;
                    mmadParams.cmatrixInitVal = (kt == 0);
                    Mmad(l0c, l0a, l0b, mmadParams);
                    SetFlag<HardEvent::M_MTE1>(kEv);
                }
            }
            SetFlag<HardEvent::M_V>(cEv);

            WaitFlag<HardEvent::MTE2_V>(xsEv);
            LocalTensor<half> cF16Nd = cF16NdAll[cPing * M_TILE_MAX * N_TILE];
            LocalTensor<float> xsBcast = xsBcastAll[cPing * M_TILE_MAX * 16];
            LocalTensor<float> wScaleUb = wScaleAll[wsPing * N_TILE];
            DequantAndStoreTile128(
                outGm, (uint64_t)rowBase * N + (uint64_t)s * N_TILE, N, mTileRows, mValid,
                l0c, cEv, cI32Sub, cF32Sub, cF16Sub, cF16Nd,
                xsBcast, wScaleUb, wsRep, cEv);
            SetFlag<HardEvent::V_MTE2>(xsEv);

            if (isLastOfS) {
                event_t wsEv = wsPing ? EVENT_ID3 : EVENT_ID2;
                SetFlag<HardEvent::V_MTE2>(wsEv);
            }
        }
    } else if (fullB1InL1) {
        uint32_t sFirst = tileStart / mTiles;
        uint32_t sLast = (tileStart + tileCount - 1) / mTiles;
        uint32_t stripeNum = sLast - sFirst + 1;

        {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            DataCopy(b1All[0], wGm[(uint64_t)sFirst * K * N_TILE], b1SingleBytes);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(wScaleAll[0], wScaleGm[sFirst * N_TILE], N_TILE);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        uint32_t globalTile = 0;
        for (uint32_t sIdx = 0; sIdx < stripeNum; ++sIdx) {
            uint32_t s = sFirst + sIdx;
            uint32_t bPing = sIdx & 1;
            event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;
            event_t wsEv = bPing ? EVENT_ID3 : EVENT_ID2;

            uint32_t mtBegin = (s == sFirst) ? (tileStart % mTiles) : 0;
            uint32_t mtEnd = (s == sLast) ? ((tileStart + tileCount - 1) % mTiles + 1) : mTiles;

            LocalTensor<int8_t> b1 = b1All[bPing * b1SingleBytes];
            LocalTensor<float> wScaleUb = wScaleAll[bPing * N_TILE];

            WaitFlag<HardEvent::MTE2_MTE1>(bEv);
            WaitFlag<HardEvent::MTE2_V>(wsEv);

            for (uint32_t mt = mtBegin; mt < mtEnd; ++mt) {
                if (mt == mtEnd - 1 && sIdx + 1 < stripeNum) {
                    uint32_t sNext = sFirst + sIdx + 1;
                    uint32_t bPong = bPing ^ 1;
                    event_t bNextEv = bPong ? EVENT_ID1 : EVENT_ID0;
                    event_t wsNextEv = bPong ? EVENT_ID3 : EVENT_ID2;
                    WaitFlag<HardEvent::MTE1_MTE2>(bNextEv);
                    DataCopy(b1All[bPong * b1SingleBytes], wGm[(uint64_t)sNext * K * N_TILE], b1SingleBytes);
                    SetFlag<HardEvent::MTE2_MTE1>(bNextEv);

                    WaitFlag<HardEvent::V_MTE2>(wsNextEv);
                    DataCopy(wScaleAll[bPong * N_TILE], wScaleGm[sNext * N_TILE], N_TILE);
                    SetFlag<HardEvent::MTE2_V>(wsNextEv);
                }

                uint32_t rowBase = mt * M_TILE_MAX;
                uint32_t mTileRows = (mPad16 - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (mPad16 - rowBase);
                uint32_t mValid = (M - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (M - rowBase);
                uint32_t mTileM1 = mTileRows / 16;

                uint32_t cPing = globalTile & 1;
                event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
                event_t xsEv = cPing ? EVENT_ID1 : EVENT_ID0;
                globalTile++;

                WaitFlag<HardEvent::V_MTE2>(xsEv);
                DataCopy(xsBcastAll[cPing * M_TILE_MAX * 16], xScaleBcastGm[(uint64_t)rowBase * 16], mTileRows * 16);
                SetFlag<HardEvent::MTE2_V>(xsEv);

                LocalTensor<int32_t> l0c = l0cAll[cPing * M_TILE_MAX * N_TILE];
                uint64_t aTileBase = (uint64_t)rowBase * K;
                uint32_t aSubBytes = mTileRows * K_TILE;
                uint8_t aRepeats = static_cast<uint8_t>(mTileM1 * (K_TILE / 32));

                for (uint32_t kt = 0; kt < kTiles; ++kt) {
                    uint32_t kp = globalKt & 1;
                    event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                    globalKt++;

                    LocalTensor<int8_t> l0a = l0aAll[kp * M_TILE_MAX * K_TILE];
                    LocalTensor<int8_t> l0b = l0bAll[kp * K_TILE * N_TILE];

                    WaitFlag<HardEvent::M_MTE2>(kEv);
                    LoadData(l0a, aPackedGm[aTileBase + (uint64_t)kt * aSubBytes], LoadData2DParams(0, aRepeats, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE2_M>(kEv);

                    WaitFlag<HardEvent::M_MTE1>(kEv);
                    LoadData(l0b, b1[kt * K_TILE * N_TILE], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE1_M>(kEv);

                    if (mt == mtEnd - 1 && kt == kTiles - 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(bEv);
                    }

                    WaitFlag<HardEvent::MTE2_M>(kEv);
                    WaitFlag<HardEvent::MTE1_M>(kEv);
                    if (kt == 0) {
                        WaitFlag<HardEvent::V_M>(cEv);
                    }
                    MmadParams mmadParams;
                    mmadParams.m = mTileRows; mmadParams.n = N_TILE; mmadParams.k = K_TILE;
                    mmadParams.isBias = false; mmadParams.cmatrixSource = false;
                    mmadParams.cmatrixInitVal = (kt == 0);
                    Mmad(l0c, l0a, l0b, mmadParams);

                    SetFlag<HardEvent::M_MTE2>(kEv);
                    SetFlag<HardEvent::M_MTE1>(kEv);
                }
                SetFlag<HardEvent::M_V>(cEv);

                WaitFlag<HardEvent::MTE2_V>(xsEv);
                LocalTensor<half> cF16Nd = cF16NdAll[cPing * M_TILE_MAX * N_TILE];
                LocalTensor<float> xsBcast = xsBcastAll[cPing * M_TILE_MAX * 16];
                DequantAndStoreTile128(
                    outGm, (uint64_t)rowBase * N + (uint64_t)s * N_TILE, N, mTileRows, mValid,
                    l0c, cEv, cI32Sub, cF32Sub, cF16Sub, cF16Nd,
                    xsBcast, wScaleUb, wsRep, cEv);
                SetFlag<HardEvent::V_MTE2>(xsEv);
            }
            SetFlag<HardEvent::V_MTE2>(wsEv);
        }
    } else {
        uint32_t kL1 = 2048;
        uint32_t kL1Chunks = K / kL1;
        uint32_t subTilesPerL1 = kL1 / K_TILE;
        uint32_t globalL1 = 0;

        for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
            uint32_t tileId = tileStart + tIdx;
            uint32_t s = tileId / mTiles;
            uint32_t mt = tileId % mTiles;

            uint32_t cPing = tIdx & 1;
            event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
            event_t xsEv = cPing ? EVENT_ID1 : EVENT_ID0;
            event_t wsEv = cPing ? EVENT_ID3 : EVENT_ID2;

            uint32_t rowBase = mt * M_TILE_MAX;
            uint32_t mTileRows = (mPad16 - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (mPad16 - rowBase);
            uint32_t mValid = (M - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (M - rowBase);
            uint32_t mTileM1 = mTileRows / 16;

            WaitFlag<HardEvent::V_MTE2>(wsEv);
            DataCopy(wScaleAll[cPing * N_TILE], wScaleGm[s * N_TILE], N_TILE);
            SetFlag<HardEvent::MTE2_V>(wsEv);

            WaitFlag<HardEvent::V_MTE2>(xsEv);
            DataCopy(xsBcastAll[cPing * M_TILE_MAX * 16], xScaleBcastGm[(uint64_t)rowBase * 16], mTileRows * 16);
            SetFlag<HardEvent::MTE2_V>(xsEv);

            LocalTensor<int32_t> l0c = l0cAll[cPing * M_TILE_MAX * N_TILE];
            uint64_t wStripeOff = (uint64_t)s * K * N_TILE;
            uint64_t aTileBase = (uint64_t)rowBase * K;
            uint32_t aSubBytes = mTileRows * K_TILE;
            uint8_t aRepeats = static_cast<uint8_t>(mTileM1 * (K_TILE / 32));

            for (uint32_t lc = 0; lc < kL1Chunks; ++lc) {
                uint32_t bPing = globalL1 & 1;
                event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;
                globalL1++;

                LocalTensor<int8_t> b1 = b1All[bPing * b1SingleBytes];
                WaitFlag<HardEvent::MTE1_MTE2>(bEv);
                DataCopy(b1, wGm[wStripeOff + (uint64_t)lc * b1SingleBytes], b1SingleBytes);
                SetFlag<HardEvent::MTE2_MTE1>(bEv);
                WaitFlag<HardEvent::MTE2_MTE1>(bEv);

                for (uint32_t st = 0; st < subTilesPerL1; ++st) {
                    uint32_t kt = lc * subTilesPerL1 + st;
                    uint32_t kp = globalKt & 1;
                    event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                    globalKt++;

                    LocalTensor<int8_t> l0a = l0aAll[kp * M_TILE_MAX * K_TILE];
                    LocalTensor<int8_t> l0b = l0bAll[kp * K_TILE * N_TILE];

                    WaitFlag<HardEvent::M_MTE2>(kEv);
                    LoadData(l0a, aPackedGm[aTileBase + (uint64_t)kt * aSubBytes], LoadData2DParams(0, aRepeats, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE2_M>(kEv);

                    WaitFlag<HardEvent::M_MTE1>(kEv);
                    LoadData(l0b, b1[st * K_TILE * N_TILE], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE1_M>(kEv);

                    if (st == subTilesPerL1 - 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(bEv);
                    }

                    WaitFlag<HardEvent::MTE2_M>(kEv);
                    WaitFlag<HardEvent::MTE1_M>(kEv);
                    if (kt == 0) {
                        WaitFlag<HardEvent::V_M>(cEv);
                    }
                    MmadParams mmadParams;
                    mmadParams.m = mTileRows; mmadParams.n = N_TILE; mmadParams.k = K_TILE;
                    mmadParams.isBias = false; mmadParams.cmatrixSource = false;
                    mmadParams.cmatrixInitVal = (kt == 0);
                    Mmad(l0c, l0a, l0b, mmadParams);

                    SetFlag<HardEvent::M_MTE2>(kEv);
                    SetFlag<HardEvent::M_MTE1>(kEv);
                }
            }
            SetFlag<HardEvent::M_V>(cEv);

            WaitFlag<HardEvent::MTE2_V>(wsEv);
            WaitFlag<HardEvent::MTE2_V>(xsEv);
            LocalTensor<half> cF16Nd = cF16NdAll[cPing * M_TILE_MAX * N_TILE];
            LocalTensor<float> xsBcast = xsBcastAll[cPing * M_TILE_MAX * 16];
            LocalTensor<float> wScaleUb = wScaleAll[cPing * N_TILE];
            DequantAndStoreTile128(
                outGm, (uint64_t)rowBase * N + (uint64_t)s * N_TILE, N, mTileRows, mValid,
                l0c, cEv, cI32Sub, cF32Sub, cF16Sub, cF16Nd,
                xsBcast, wScaleUb, wsRep, cEv);
            SetFlag<HardEvent::V_MTE2>(xsEv);
            SetFlag<HardEvent::V_MTE2>(wsEv);
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_M>(EVENT_ID0);
    WaitFlag<HardEvent::V_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

extern "C" uint32_t w8a8_get_core_count() {
    return GetPhysicalCoreCount();
}

extern "C" void w8a8_linear_do(
    void* stream,
    void* x_fp16,
    void* w_packed,
    void* w_scale,
    void* out_fp16,
    void* ws_a_packed,
    void* ws_x_scale_bcast,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t mode)
{
    uint32_t physCores = GetPhysicalCoreCount();
    if (M <= 16) {
        uint32_t stripes = N / 128;
        uint32_t blockDim = (stripes < physCores) ? stripes : physCores;
        w8a8_decode_fused_kernel<<<blockDim, nullptr, stream>>>(
            (GM_ADDR)x_fp16, (GM_ADDR)w_packed, (GM_ADDR)w_scale, (GM_ADDR)out_fp16,
            M, K, N, mode);
    } else {
        uint32_t mPad16 = ((M + 15) / 16) * 16;
        uint32_t quantBlocks = mPad16 / 16;
        if (quantBlocks > physCores) quantBlocks = physCores;
        quant_pack_a_prefill_kernel<<<quantBlocks, nullptr, stream>>>(
            (GM_ADDR)x_fp16, (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast, M, K);

        uint32_t totalTiles = (N / 128) * ((mPad16 + 127) / 128);
        uint32_t blockDim = (totalTiles < physCores) ? totalTiles : physCores;
        w8a8_prefill_gemm_kernel<<<blockDim, nullptr, stream>>>(
            (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast,
            (GM_ADDR)w_packed, (GM_ADDR)w_scale, (GM_ADDR)out_fp16, M, K, N, mode);
    }
}

extern "C" void w8a8_quant_only_do(
    void* stream, void* x_fp16, void* ws_a_packed, void* ws_x_scale_bcast,
    uint32_t M, uint32_t K)
{
    uint32_t physCores = GetPhysicalCoreCount();
    uint32_t mPad16 = ((M + 15) / 16) * 16;
    uint32_t quantBlocks = mPad16 / 16;
    if (quantBlocks > physCores) quantBlocks = physCores;
    quant_pack_a_prefill_kernel<<<quantBlocks, nullptr, stream>>>(
        (GM_ADDR)x_fp16, (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast, M, K);
}

extern "C" void w8a8_prefill_gemm_only_do(
    void* stream, void* ws_a_packed, void* ws_x_scale_bcast,
    void* w_packed, void* w_scale, void* out_fp16,
    uint32_t M, uint32_t K, uint32_t N, uint32_t mode)
{
    uint32_t physCores = GetPhysicalCoreCount();
    uint32_t mPad16 = ((M + 15) / 16) * 16;
    uint32_t totalTiles = (N / 128) * ((mPad16 + 127) / 128);
    uint32_t blockDim = (totalTiles < physCores) ? totalTiles : physCores;
    w8a8_prefill_gemm_kernel<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast,
        (GM_ADDR)w_packed, (GM_ADDR)w_scale, (GM_ADDR)out_fp16, M, K, N, mode);
}

// ============================================================================
// KERNEL 2C: Prefill W8A8 Cube GEMM V3 (2x L0A Reuse: M_tile=128 x N_tile=256!)
// Holds 2 adjacent N-stripes (2 x 512KB = 1MB) in L1, 2x double-buffered 128x256 in L0C (256KB).
// Each 32KB L0A tile feeds 2x Mmad(128x128x256) = 1,024 Cube cycles -> cuts L2/MTE2 A traffic in HALF!
// ============================================================================
extern "C" __global__ __aicore__ void w8a8_prefill_gemm_2x_kernel(
    GM_ADDR a_packed_addr,
    GM_ADDR x_scale_bcast_addr,
    GM_ADDR w_packed_addr,
    GM_ADDR w_scale_addr,
    GM_ADDR out_gm_addr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = GetBlockNum();
    uint32_t totalPairs = N / 256;
    uint32_t mPad16 = ((M + 15) / 16) * 16;
    uint32_t mTiles = (mPad16 + 127) / 128;
    uint32_t totalTiles = totalPairs * mTiles;

    uint32_t baseTiles = totalTiles / coreNum;
    uint32_t remTiles = totalTiles % coreNum;
    uint32_t tileStart = coreIdx * baseTiles + (coreIdx < remTiles ? coreIdx : remTiles);
    uint32_t tileCount = baseTiles + (coreIdx < remTiles ? 1 : 0);
    if (tileCount == 0) return;

    constexpr uint32_t M_TILE_MAX = 128;
    constexpr uint32_t N_STRIPE = 128;
    constexpr uint32_t K_TILE = 256;
    uint32_t kTiles = K / K_TILE;
    uint32_t stripeBytes = K * N_STRIPE; // 512KB for K=4096

    TPipe pipe;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    pipe.InitBuffer(b1Buf, 2 * stripeBytes);                 // 1024 KB (2 adjacent N-stripes)
    pipe.InitBuffer(l0aBuf, 2 * M_TILE_MAX * K_TILE);        // 64 KB
    pipe.InitBuffer(l0bBuf, 2 * K_TILE * N_STRIPE);          // 64 KB (slot 0 = left stripe, slot 1 = right stripe)
    pipe.InitBuffer(l0cBuf, 4 * M_TILE_MAX * N_STRIPE * 4);  // 256 KB (2 ping-pong x 2 stripes)
    pipe.InitBuffer(ubBuf, 128 * 1024);                      // 128 KB

    GlobalTensor<int8_t> aPackedGm;
    GlobalTensor<float> xScaleBcastGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<float> wScaleGm;
    GlobalTensor<half> outGm;

    aPackedGm.SetGlobalBuffer((__gm__ int8_t*)a_packed_addr, (uint64_t)mPad16 * K);
    xScaleBcastGm.SetGlobalBuffer((__gm__ float*)x_scale_bcast_addr, (uint64_t)mPad16 * 16);
    wGm.SetGlobalBuffer((__gm__ int8_t*)w_packed_addr, (uint64_t)K * N);
    wScaleGm.SetGlobalBuffer((__gm__ float*)w_scale_addr, N);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)M * N);

    LocalTensor<int8_t> b1All = b1Buf.Get<int8_t>();
    LocalTensor<int8_t> l0aAll = l0aBuf.Get<int8_t>();
    LocalTensor<int8_t> l0bAll = l0bBuf.Get<int8_t>();
    LocalTensor<int32_t> l0cAll = l0cBuf.Get<int32_t>();
    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();

    LocalTensor<int32_t> cI32Sub = ubRaw[0].ReinterpretCast<int32_t>();
    LocalTensor<float> cF32Sub = ubRaw[16384].ReinterpretCast<float>();
    LocalTensor<half> cF16Sub = ubRaw[32768].ReinterpretCast<half>();
    LocalTensor<half> cF16NdAll = ubRaw[40960].ReinterpretCast<half>();
    LocalTensor<float> xsBcastAll = ubRaw[106496].ReinterpretCast<float>();
    LocalTensor<float> wScaleAll = ubRaw[122880].ReinterpretCast<float>(); // 2 x 256 floats = 2KB
    LocalTensor<float> wsRep = ubRaw[124928].ReinterpretCast<float>();

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID1);
    SetFlag<HardEvent::V_M>(EVENT_ID2);
    SetFlag<HardEvent::V_M>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

    uint32_t curPair = 0xFFFFFFFFu;
    uint32_t wsPing = 0;
    uint32_t globalKt = 0;

    for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
        uint32_t tileId = tileStart + tIdx;
        uint32_t pairIdx = tileId / mTiles;
        uint32_t mt = tileId % mTiles;
        uint32_t s0 = pairIdx * 2;

        bool isNewPair = (pairIdx != curPair);
        bool isLastOfPair = (tIdx + 1 == tileCount) || ((tileId + 1) / mTiles != pairIdx);

        if (isNewPair) {
            curPair = pairIdx;
            wsPing ^= 1;
            event_t wsEv = wsPing ? EVENT_ID3 : EVENT_ID2;

            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            DataCopy(b1All[0], wGm[(uint64_t)s0 * K * N_STRIPE], 2 * stripeBytes);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::V_MTE2>(wsEv);
            DataCopy(wScaleAll[wsPing * 256], wScaleGm[s0 * N_STRIPE], 256);
            SetFlag<HardEvent::MTE2_V>(wsEv);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(wsEv);
        }

        uint32_t rowBase = mt * M_TILE_MAX;
        uint32_t mTileRows = (mPad16 - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (mPad16 - rowBase);
        uint32_t mValid = (M - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (M - rowBase);
        uint32_t mTileM1 = mTileRows / 16;

        uint32_t cPing = tIdx & 1;
        event_t cEv0 = cPing ? EVENT_ID2 : EVENT_ID0;
        event_t cEv1 = cPing ? EVENT_ID3 : EVENT_ID1;
        event_t xsEv = cPing ? EVENT_ID1 : EVENT_ID0;

        WaitFlag<HardEvent::V_MTE2>(xsEv);
        DataCopy(xsBcastAll[cPing * M_TILE_MAX * 16], xScaleBcastGm[(uint64_t)rowBase * 16], mTileRows * 16);
        SetFlag<HardEvent::MTE2_V>(xsEv);

        LocalTensor<int32_t> l0c0 = l0cAll[(cPing * 2 + 0) * M_TILE_MAX * N_STRIPE];
        LocalTensor<int32_t> l0c1 = l0cAll[(cPing * 2 + 1) * M_TILE_MAX * N_STRIPE];
        LocalTensor<int8_t> b1_0 = b1All[0];
        LocalTensor<int8_t> b1_1 = b1All[stripeBytes];

        uint64_t aTileBase = (uint64_t)rowBase * K;
        uint32_t aSubBytes = mTileRows * K_TILE;
        uint8_t aRepeats = static_cast<uint8_t>(mTileM1 * (K_TILE / 32));

        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            uint32_t kp = globalKt & 1;
            event_t aEv = kp ? EVENT_ID1 : EVENT_ID0;
            globalKt++;

            LocalTensor<int8_t> l0a = l0aAll[kp * M_TILE_MAX * K_TILE];
            LocalTensor<int8_t> l0b0 = l0bAll[0];
            LocalTensor<int8_t> l0b1 = l0bAll[K_TILE * N_STRIPE];

            // Load A once (GM/L2 -> L0A)
            WaitFlag<HardEvent::M_MTE2>(aEv);
            LoadData(l0a, aPackedGm[aTileBase + (uint64_t)kt * aSubBytes], LoadData2DParams(0, aRepeats, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE2_M>(aEv);

            // Load B0 (L1 -> L0B[0])
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0b0, b1_0[kt * K_TILE * N_STRIPE], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

            // Mmad 0: C0 += A @ B0 (512 Cube cycles)
            WaitFlag<HardEvent::MTE2_M>(aEv);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (kt == 0) {
                WaitFlag<HardEvent::V_M>(cEv0);
            }
            MmadParams mp;
            mp.m = mTileRows; mp.n = N_STRIPE; mp.k = K_TILE;
            mp.isBias = false; mp.cmatrixSource = false;
            mp.cmatrixInitVal = (kt == 0);
            Mmad(l0c0, l0a, l0b0, mp);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            // Load B1 (L1 -> L0B[1]) in parallel with Mmad 0!
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            LoadData(l0b1, b1_1[kt * K_TILE * N_STRIPE], LoadData2DParams(0, (K_TILE / 32) * 8, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

            if (isLastOfPair && kt == kTiles - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            }

            // Mmad 1: C1 += A @ B1 (reusing l0a! another 512 Cube cycles!)
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            if (kt == 0) {
                WaitFlag<HardEvent::V_M>(cEv1);
            }
            Mmad(l0c1, l0a, l0b1, mp);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE2>(aEv);
        }
        SetFlag<HardEvent::M_V>(cEv0);
        SetFlag<HardEvent::M_V>(cEv1);

        WaitFlag<HardEvent::MTE2_V>(xsEv);
        LocalTensor<float> xsBcast = xsBcastAll[cPing * M_TILE_MAX * 16];
        LocalTensor<float> wScale0 = wScaleAll[wsPing * 256];
        LocalTensor<float> wScale1 = wScaleAll[wsPing * 256 + 128];

        LocalTensor<half> cF16Nd0 = cF16NdAll[0];
        LocalTensor<half> cF16Nd1 = cF16NdAll[M_TILE_MAX * N_STRIPE];
        DequantAndStoreTile128(
            outGm, (uint64_t)rowBase * N + (uint64_t)s0 * N_STRIPE, N, mTileRows, mValid,
            l0c0, cEv0, cI32Sub, cF32Sub, cF16Sub, cF16Nd0,
            xsBcast, wScale0, wsRep, EVENT_ID0);

        DequantAndStoreTile128(
            outGm, (uint64_t)rowBase * N + (uint64_t)(s0 + 1) * N_STRIPE, N, mTileRows, mValid,
            l0c1, cEv1, cI32Sub, cF32Sub, cF16Sub, cF16Nd1,
            xsBcast, wScale1, wsRep, EVENT_ID1);

        SetFlag<HardEvent::V_MTE2>(xsEv);
        if (isLastOfPair) {
            event_t wsEv = wsPing ? EVENT_ID3 : EVENT_ID2;
            SetFlag<HardEvent::V_MTE2>(wsEv);
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_M>(EVENT_ID0);
    WaitFlag<HardEvent::V_M>(EVENT_ID1);
    WaitFlag<HardEvent::V_M>(EVENT_ID2);
    WaitFlag<HardEvent::V_M>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}


extern "C" void w8a8_linear_optimal_do(
    void* stream,
    void* x_fp16,
    void* w_packed,
    void* w_scale,
    void* out_fp16,
    void* ws_a_packed,
    void* ws_x_scale_bcast,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    uint32_t physCores = GetPhysicalCoreCount();
    if (M <= 16) {
        uint32_t stripes = N / 128;
        uint32_t blockDim = (stripes < physCores) ? stripes : physCores;
        uint32_t dMode = (N >= 24576 && K <= 4096) ? 0 : 1;
        w8a8_decode_fused_kernel<<<blockDim, nullptr, stream>>>(
            (GM_ADDR)x_fp16, (GM_ADDR)w_packed, (GM_ADDR)w_scale, (GM_ADDR)out_fp16,
            M, K, N, dMode);
    } else {
        uint32_t mPad16 = ((M + 15) / 16) * 16;
        uint32_t quantBlocks = mPad16 / 16;
        if (quantBlocks > physCores) quantBlocks = physCores;
        quant_pack_a_prefill_kernel<<<quantBlocks, nullptr, stream>>>(
            (GM_ADDR)x_fp16, (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast, M, K);

        uint32_t totalTiles = (N / 128) * ((mPad16 + 127) / 128);
        uint32_t blockDim = (totalTiles < physCores) ? totalTiles : physCores;
        w8a8_prefill_gemm_kernel<<<blockDim, nullptr, stream>>>(
            (GM_ADDR)ws_a_packed, (GM_ADDR)ws_x_scale_bcast,
            (GM_ADDR)w_packed, (GM_ADDR)w_scale, (GM_ADDR)out_fp16, M, K, N, 0);
    }
}
