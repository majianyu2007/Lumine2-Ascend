#include "kernel_operator.h"

extern "C" int rtGetAiCoreCount(uint32_t* aiCoreCnt);

using namespace AscendC;

namespace {

__aicore__ inline void StoreFp16Tile128(
    GlobalTensor<half>& outGm,
    uint64_t outGmOffset,
    uint32_t N,
    uint32_t M_tile,
    uint32_t M_valid,
    const LocalTensor<float>& l0c,
    event_t cEv,
    LocalTensor<half>& cF16Nz,
    LocalTensor<half>& cF16Nd,
    event_t mte3Ev)
{
    const uint32_t mBlocks = M_tile / 16;
    const uint32_t sliceElems = M_tile * 16;

    WaitFlag<HardEvent::M_V>(cEv);
    WaitFlag<HardEvent::MTE3_V>(mte3Ev);

    // Hardware L0C (FP32) -> UB (FP16) conversion in a single matrix transfer.
    // Layout in cF16Nz: [8_n1, M_tile, 16_n] FP16.
    copy_matrix_cc_to_ubuf(
        (__ubuf__ half*)cF16Nz.GetPhyAddr(),
        (__cc__ float*)l0c.GetPhyAddr(),
        0, 8, static_cast<uint16_t>(mBlocks), 0, 0, CRMODE_F32toF16_NONE);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_M>(cEv);

    // Untile [8_n1, M_tile, 16_n] -> [M_valid, 128] row-major in UB
    DataCopyParams ub2ubParams;
    ub2ubParams.blockCount = static_cast<uint16_t>(M_valid);
    ub2ubParams.blockLen = 1; // 16 halfs = 32B
    ub2ubParams.srcStride = 0;
    ub2ubParams.dstStride = 7; // stride 128 halfs = 8 * 32B -> gap 7
    for (uint32_t n1 = 0; n1 < 8; ++n1) {
        DataCopy(cF16Nd[n1 * 16], cF16Nz[n1 * sliceElems], ub2ubParams);
    }
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(mte3Ev);
    WaitFlag<HardEvent::V_MTE3>(mte3Ev);

    DataCopyParams outParams;
    outParams.blockCount = static_cast<uint16_t>(M_valid);
    outParams.blockLen = 8; // 128 halfs = 8 * 32B
    outParams.srcStride = 0;
    outParams.dstStride = static_cast<uint16_t>((N - 128) / 16);
    DataCopy(outGm[outGmOffset], cF16Nd, outParams);

    SetFlag<HardEvent::MTE3_V>(mte3Ev);
}

// ============================================================================
// KERNEL 1: Native FP16 Cube Decode GEMM (M <= 16, K % 128 == 0, N % 128 == 0)
// Weight w_packed layout: [N/128, K/16, 8, 16_n, 16_k] FP16
// ============================================================================
extern "C" __global__ __aicore__ void fp16_decode_gemm_kernel(
    GM_ADDR x_gm_addr,
    GM_ADDR w_packed_addr,
    GM_ADDR out_gm_addr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalStripes = N / 128;

    const uint32_t baseStripes = totalStripes / coreNum;
    const uint32_t remStripes = totalStripes % coreNum;
    const uint32_t stripeStart = coreIdx * baseStripes + (coreIdx < remStripes ? coreIdx : remStripes);
    const uint32_t stripeCount = baseStripes + (coreIdx < remStripes ? 1 : 0);
    if (stripeCount == 0) return;

    constexpr uint32_t K_TILE = 128;
    constexpr uint32_t K_CHUNK_MAX = 2048; // blockCount = kChunk / 16 <= 128 (well within dav-c100 limit)
    const uint32_t kChunk = (K <= K_CHUNK_MAX) ? K : K_CHUNK_MAX;

    // Choose L1 double-buffer chunk kL1 <= 1024 dividing K (so 2 * kL1 * 128 * 2 <= 512 KB,
    // leaving >= 512 KB L1 for a1 even at K=12288 where a1 = 384 KB).
    uint32_t kL1 = 1024;
    if (K < 1024 || (K % 1024) != 0) {
        if ((K % 512) == 0) kL1 = 512;
        else if ((K % 256) == 0) kL1 = 256;
        else kL1 = 128;
    }

    const uint32_t a1Bytes = 16 * K * 2;
    const uint32_t b1SingleBytes = kL1 * 128 * 2;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    pipe.InitBuffer(a1Buf, a1Bytes);
    pipe.InitBuffer(b1Buf, 2 * b1SingleBytes);
    pipe.InitBuffer(l0aBuf, 2 * 16 * K_TILE * 2);
    pipe.InitBuffer(l0bBuf, 2 * K_TILE * 128 * 2);
    pipe.InitBuffer(l0cBuf, 2 * 16 * 128 * 4);
    pipe.InitBuffer(ubBuf, 32 * 1024);

    GlobalTensor<half> xGm, wGm, outGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_gm_addr, (uint64_t)M * K);
    wGm.SetGlobalBuffer((__gm__ half*)w_packed_addr, (uint64_t)K * N);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)M * N);

    LocalTensor<half> a1 = a1Buf.Get<half>();
    LocalTensor<half> b1All = b1Buf.Get<half>();
    LocalTensor<half> l0aAll = l0aBuf.Get<half>();
    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();

    LocalTensor<half> rowFp16 = ubRaw[0].ReinterpretCast<half>(); // 8192 B (4096 halfs)

    // Load & pack X [M, K] -> a1 [K/16, 16_m, 16_k] FP16 once per core
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
            const uint32_t curK = (K - kOff >= kChunk) ? kChunk : (K - kOff);
            DataCopy(rowFp16, xGm[(uint64_t)r * K + kOff], curK);
            PipeBarrier<PIPE_ALL>();

            DataCopyParams ub2l1;
            ub2l1.blockCount = static_cast<uint16_t>(curK / 16);
            ub2l1.blockLen = 1; // 16 halfs = 32B
            ub2l1.srcStride = 0;
            ub2l1.dstStride = 15; // next [16, 16] fractal
            DataCopy(a1[(kOff / 16) * 256 + r * 16], rowFp16, ub2l1);
            PipeBarrier<PIPE_ALL>();
        }
    }
    // Zero-fill padded rows M..15 in a1 to prevent NaN propagation from uninitialized L1
    if (M < 16) {
        Duplicate(rowFp16, static_cast<half>(0.0f), kChunk);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t r = M; r < 16; ++r) {
            for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
                const uint32_t curK = (K - kOff >= kChunk) ? kChunk : (K - kOff);
                DataCopyParams ub2l1;
                ub2l1.blockCount = static_cast<uint16_t>(curK / 16);
                ub2l1.blockLen = 1;
                ub2l1.srcStride = 0;
                ub2l1.dstStride = 15;
                DataCopy(a1[(kOff / 16) * 256 + r * 16], rowFp16, ub2l1);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();

    LocalTensor<half> cF16Nz = ubRaw[0].ReinterpretCast<half>();     // 4096 B
    LocalTensor<half> cF16NdAll = ubRaw[8192].ReinterpretCast<half>(); // 8192 B (2 x 4096 B)

    const uint32_t kL1Chunks = K / kL1;
    const uint32_t subTilesPerL1 = kL1 / K_TILE;
    const uint32_t totalL1Chunks = stripeCount * kL1Chunks;
    const uint32_t b1SingleElems = kL1 * 128;

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_M>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    // Prologue: prefetch chunk 0 into b1[0]
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        DataCopy(b1All[0], wGm[(uint64_t)stripeStart * K * 128], b1SingleElems);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    uint32_t globalKt = 0;
    for (uint32_t cIdx = 0; cIdx < totalL1Chunks; ++cIdx) {
        const uint32_t sIdx = cIdx / kL1Chunks;
        const uint32_t lc = cIdx % kL1Chunks;
        const uint32_t s = stripeStart + sIdx;

        const uint32_t bPing = cIdx & 1;
        const event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;

        // Cross-stripe double-buffered prefetch into b1[pong]
        if (cIdx + 1 < totalL1Chunks) {
            const uint32_t nextSIdx = (cIdx + 1) / kL1Chunks;
            const uint32_t nextLc = (cIdx + 1) % kL1Chunks;
            const uint32_t nextS = stripeStart + nextSIdx;
            const uint32_t bPong = bPing ^ 1;
            const event_t bNextEv = bPong ? EVENT_ID1 : EVENT_ID0;
            WaitFlag<HardEvent::MTE1_MTE2>(bNextEv);
            DataCopy(b1All[bPong * b1SingleElems],
                     wGm[(uint64_t)nextS * K * 128 + (uint64_t)nextLc * b1SingleElems],
                     b1SingleElems);
            SetFlag<HardEvent::MTE2_MTE1>(bNextEv);
        }

        const uint32_t cPing = sIdx & 1;
        const event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<float> l0c = l0cAll[cPing * 16 * 128];
        LocalTensor<half> b1 = b1All[bPing * b1SingleElems];

        WaitFlag<HardEvent::MTE2_MTE1>(bEv);

        for (uint32_t st = 0; st < subTilesPerL1; ++st) {
            const uint32_t kt = lc * subTilesPerL1 + st;
            const uint32_t kp = globalKt & 1;
            const event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
            globalKt++;

            LocalTensor<half> l0a = l0aAll[kp * 16 * K_TILE];
            LocalTensor<half> l0b = l0bAll[kp * K_TILE * 128];

            WaitFlag<HardEvent::M_MTE1>(kEv);
            LoadData(l0a, a1[kt * 16 * K_TILE], LoadData2DParams(0, K_TILE / 16, 1, 0, 0, false, 0));
            LoadData(l0b, b1[st * K_TILE * 128], LoadData2DParams(0, (K_TILE / 16) * 8, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(kEv);

            if (st == subTilesPerL1 - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(bEv);
            }

            WaitFlag<HardEvent::MTE1_M>(kEv);
            if (kt == 0) {
                WaitFlag<HardEvent::V_M>(cEv);
            }
            MmadParams mmadParams;
            mmadParams.m = 16;
            mmadParams.n = 128;
            mmadParams.k = K_TILE;
            mmadParams.isBias = false;
            mmadParams.cmatrixSource = false;
            mmadParams.cmatrixInitVal = (kt == 0);
            Mmad(l0c, l0a, l0b, mmadParams);
            SetFlag<HardEvent::M_MTE1>(kEv);
        }

        if (lc == kL1Chunks - 1) {
            SetFlag<HardEvent::M_V>(cEv);
            LocalTensor<half> cF16Nd = cF16NdAll[cPing * 16 * 128];
            StoreFp16Tile128(outGm, (uint64_t)s * 128, N, 16, M, l0c, cEv, cF16Nz, cF16Nd, cEv);
        }
    }

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::V_M>(EVENT_ID0);
    WaitFlag<HardEvent::V_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// KERNEL 2A: Pack A for FP16 Prefill Cube GEMM (M > 16, K % 128 == 0)
// Output layout: per mt (128 rows), per kt (128 cols), [m1InTile, 8_k1, 16_m, 16_k] FP16
// ============================================================================
extern "C" __global__ __aicore__ void fp16_pack_a_prefill_kernel(
    GM_ADDR x_gm_addr,
    GM_ADDR a_packed_addr,
    uint32_t M,
    uint32_t K)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t mPad16 = ((M + 15) / 16) * 16;
    const uint32_t totalM1 = mPad16 / 16;

    const uint32_t baseM1 = totalM1 / coreNum;
    const uint32_t remM1 = totalM1 % coreNum;
    const uint32_t m1Start = coreIdx * baseM1 + (coreIdx < remM1 ? coreIdx : remM1);
    const uint32_t m1Count = baseM1 + (coreIdx < remM1 ? 1 : 0);
    if (m1Count == 0) return;

    constexpr uint32_t K_TILE = 128;
    constexpr uint32_t K_CHUNK_MAX = 2048; // 16 rows * 2048 halfs = 64 KB
    const uint32_t kChunk = (K <= K_CHUNK_MAX) ? K : K_CHUNK_MAX;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 144 * 1024);

    GlobalTensor<half> xGm, aPackedGm;
    xGm.SetGlobalBuffer((__gm__ half*)x_gm_addr, (uint64_t)M * K);
    aPackedGm.SetGlobalBuffer((__gm__ half*)a_packed_addr, (uint64_t)mPad16 * K);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    // rowIn: 16 * kChunk halfs (<= 64 KB) + packZZ: 16 * kChunk halfs (<= 64 KB)
    LocalTensor<half> rowIn  = ub[0].ReinterpretCast<half>();     // 65536 B
    LocalTensor<half> packZZ = ub[65536].ReinterpretCast<half>(); // 65536 B

    for (uint32_t idx = 0; idx < m1Count; ++idx) {
        const uint32_t m1 = m1Start + idx;
        const uint32_t rowBase = m1 * 16;
        const uint32_t mt = m1 / 8;
        const uint32_t m1InTile = m1 % 8;
        const uint32_t mTileM1Count = (mPad16 - mt * 128 >= 128) ? 8 : ((mPad16 - mt * 128) / 16);
        const uint32_t validRows = (M > rowBase) ? ((M - rowBase < 16) ? (M - rowBase) : 16) : 0;

        for (uint32_t kOff = 0; kOff < K; kOff += kChunk) {
            const uint32_t curK = (K - kOff >= kChunk) ? kChunk : (K - kOff);
            // Load validRows rows of width curK
            if (curK == K) {
                DataCopy(rowIn, xGm[(uint64_t)rowBase * K], validRows * K);
            } else {
                for (uint32_t r = 0; r < validRows; ++r) {
                    DataCopy(rowIn[r * curK], xGm[(uint64_t)(rowBase + r) * K + kOff], curK);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (validRows < 16) {
                Duplicate(rowIn[validRows * curK], static_cast<half>(0.0f), (16 - validRows) * curK);
                PipeBarrier<PIPE_V>();
            }

            // Transpose [16_m, curK/16, 16_k] -> [curK/16, 16_m, 16_k] in UB
            DataCopyParams ub2ub;
            ub2ub.blockCount = static_cast<uint16_t>(curK / 16);
            ub2ub.blockLen = 1; // 16 halfs = 32B
            ub2ub.srcStride = 0;
            ub2ub.dstStride = 15;
            for (uint32_t r = 0; r < 16; ++r) {
                DataCopy(packZZ[r * 16], rowIn[r * curK], ub2ub);
            }
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint32_t ktBase = kOff / K_TILE;
            // Each (mt, kt, m1InTile) slice has 16 * 128 = 2048 halfs = 4096 B = 128 * 32B
            const uint64_t dstBase = (uint64_t)(mt * 128) * K
                + (uint64_t)ktBase * (mTileM1Count * 2048)
                + (uint64_t)m1InTile * 2048;
            DataCopyParams outParams;
            outParams.blockCount = static_cast<uint16_t>(curK / K_TILE);
            outParams.blockLen = 128; // 2048 halfs = 128 * 32B
            outParams.srcStride = 0;
            outParams.dstStride = static_cast<uint16_t>((mTileM1Count - 1) * 128);
            DataCopy(aPackedGm[dstBase], packZZ, outParams);

            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// KERNEL 2B: Native FP16 Cube Prefill GEMM (M > 16, K % 128 == 0, N % 128 == 0)
// 128 x 128 output tile, K_TILE = 128, double-buffered B1 / L0A / L0B / L0C
// ============================================================================
extern "C" __global__ __aicore__ void fp16_prefill_gemm_kernel(
    GM_ADDR a_packed_addr,
    GM_ADDR w_packed_addr,
    GM_ADDR out_gm_addr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalStripes = N / 128;
    const uint32_t mPad16 = ((M + 15) / 16) * 16;
    const uint32_t mTiles = (mPad16 + 127) / 128;
    const uint32_t totalTiles = totalStripes * mTiles;

    const uint32_t baseTiles = totalTiles / coreNum;
    const uint32_t remTiles = totalTiles % coreNum;
    const uint32_t tileStart = coreIdx * baseTiles + (coreIdx < remTiles ? coreIdx : remTiles);
    const uint32_t tileCount = baseTiles + (coreIdx < remTiles ? 1 : 0);
    if (tileCount == 0) return;

    constexpr uint32_t M_TILE_MAX = 128;
    constexpr uint32_t N_TILE = 128;
    constexpr uint32_t K_TILE = 128;

    uint32_t kL1 = 1024;
    if (K < 1024 || (K % 1024) != 0) {
        if ((K % 512) == 0) kL1 = 512;
        else if ((K % 256) == 0) kL1 = 256;
        else kL1 = 128;
    }
    const uint32_t kL1Chunks = K / kL1;
    const uint32_t subTilesPerL1 = kL1 / K_TILE;
    const uint32_t b1SingleElems = kL1 * N_TILE;
    const uint32_t b1SingleBytes = b1SingleElems * 2; // <= 256 KB -> 2 x 256 KB = 512 KB L1

    TPipe pipe;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    pipe.InitBuffer(b1Buf, 2 * b1SingleBytes);
    pipe.InitBuffer(l0aBuf, 2 * M_TILE_MAX * K_TILE * 2);
    pipe.InitBuffer(l0bBuf, 2 * K_TILE * N_TILE * 2);
    pipe.InitBuffer(l0cBuf, 2 * M_TILE_MAX * N_TILE * 4);
    pipe.InitBuffer(ubBuf, 96 * 1024);

    GlobalTensor<half> aPackedGm, wGm, outGm;
    aPackedGm.SetGlobalBuffer((__gm__ half*)a_packed_addr, (uint64_t)mPad16 * K);
    wGm.SetGlobalBuffer((__gm__ half*)w_packed_addr, (uint64_t)K * N);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)M * N);

    LocalTensor<half> b1All = b1Buf.Get<half>();
    LocalTensor<half> l0aAll = l0aBuf.Get<half>();
    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();

    LocalTensor<half> cF16Nz = ubRaw[0].ReinterpretCast<half>();        // 32768 B (128*128 halfs)
    LocalTensor<half> cF16NdAll = ubRaw[32768].ReinterpretCast<half>(); // 65536 B (2 x 32768 B)

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_M>(EVENT_ID0);
    SetFlag<HardEvent::V_M>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t globalKt = 0;
    uint32_t globalB1 = 0;

    for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
        const uint32_t tileId = tileStart + tIdx;
        const uint32_t s = tileId / mTiles;
        const uint32_t mt = tileId % mTiles;

        const uint32_t rowBase = mt * M_TILE_MAX;
        const uint32_t mTileRows = (mPad16 - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (mPad16 - rowBase);
        const uint32_t mValid = (M - rowBase >= M_TILE_MAX) ? M_TILE_MAX : (M - rowBase);
        const uint32_t mTileM1 = mTileRows / 16;

        const uint32_t cPing = tIdx & 1;
        const event_t cEv = cPing ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<float> l0c = l0cAll[cPing * M_TILE_MAX * N_TILE];

        const uint64_t aTileBase = (uint64_t)rowBase * K;
        const uint32_t aSubElems = mTileRows * K_TILE;
        const uint8_t aRepeats = static_cast<uint8_t>(mTileM1 * (K_TILE / 16));

        // Prefetch lc=0 of stripe s
        {
            const uint32_t bPing = globalB1 & 1;
            const event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;
            WaitFlag<HardEvent::MTE1_MTE2>(bEv);
            DataCopy(b1All[bPing * b1SingleElems], wGm[(uint64_t)s * K * N_TILE], b1SingleElems);
            SetFlag<HardEvent::MTE2_MTE1>(bEv);
        }

        for (uint32_t lc = 0; lc < kL1Chunks; ++lc) {
            const uint32_t bPing = globalB1 & 1;
            const event_t bEv = bPing ? EVENT_ID1 : EVENT_ID0;
            globalB1++;

            if (lc + 1 < kL1Chunks) {
                const uint32_t bPong = bPing ^ 1;
                const event_t bNextEv = bPong ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE1_MTE2>(bNextEv);
                DataCopy(b1All[bPong * b1SingleElems],
                         wGm[(uint64_t)s * K * N_TILE + (uint64_t)(lc + 1) * b1SingleElems],
                         b1SingleElems);
                SetFlag<HardEvent::MTE2_MTE1>(bNextEv);
            }

            LocalTensor<half> b1 = b1All[bPing * b1SingleElems];
            WaitFlag<HardEvent::MTE2_MTE1>(bEv);

            for (uint32_t st = 0; st < subTilesPerL1; ++st) {
                const uint32_t kt = lc * subTilesPerL1 + st;
                const uint32_t kp = globalKt & 1;
                const event_t kEv = kp ? EVENT_ID1 : EVENT_ID0;
                globalKt++;

                LocalTensor<half> l0a = l0aAll[kp * M_TILE_MAX * K_TILE];
                LocalTensor<half> l0b = l0bAll[kp * K_TILE * N_TILE];

                // Direct GM (L2-cached) -> L0A load for A, L1 -> L0B load for B
                WaitFlag<HardEvent::M_MTE2>(kEv);
                LoadData(l0a, aPackedGm[aTileBase + (uint64_t)kt * aSubElems],
                         LoadData2DParams(0, aRepeats, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE2_M>(kEv);

                WaitFlag<HardEvent::M_MTE1>(kEv);
                LoadData(l0b, b1[st * K_TILE * N_TILE],
                         LoadData2DParams(0, (K_TILE / 16) * 8, 1, 0, 0, false, 0));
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
                mmadParams.m = mTileRows;
                mmadParams.n = N_TILE;
                mmadParams.k = K_TILE;
                mmadParams.isBias = false;
                mmadParams.cmatrixSource = false;
                mmadParams.cmatrixInitVal = (kt == 0);
                Mmad(l0c, l0a, l0b, mmadParams);
                SetFlag<HardEvent::M_MTE2>(kEv);
                SetFlag<HardEvent::M_MTE1>(kEv);
            }
        }
        SetFlag<HardEvent::M_V>(cEv);

        LocalTensor<half> cF16Nd = cF16NdAll[cPing * M_TILE_MAX * N_TILE];
        StoreFp16Tile128(
            outGm, (uint64_t)rowBase * N + (uint64_t)s * N_TILE, N,
            mTileRows, mValid, l0c, cEv, cF16Nz, cF16Nd, cEv);
    }

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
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

} // namespace

extern "C" void fp16_linear_optimal_do(
    void* stream,
    void* x_fp16,
    void* w_packed,
    void* out_fp16,
    void* ws_a_packed,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    const uint32_t cores = GetPhysicalCoreCount();
    if (M <= 16) {
        const uint32_t stripes = N / 128;
        const uint32_t blockDim = (stripes < cores) ? stripes : cores;
        fp16_decode_gemm_kernel<<<blockDim, nullptr, stream>>>(
            static_cast<uint8_t*>(x_fp16),
            static_cast<uint8_t*>(w_packed),
            static_cast<uint8_t*>(out_fp16),
            M, K, N);
        return;
    }

    const uint32_t mPad16 = ((M + 15) / 16) * 16;
    const uint32_t totalM1 = mPad16 / 16;
    const uint32_t packBlocks = (totalM1 < cores) ? totalM1 : cores;
    fp16_pack_a_prefill_kernel<<<packBlocks, nullptr, stream>>>(
        static_cast<uint8_t*>(x_fp16),
        static_cast<uint8_t*>(ws_a_packed),
        M, K);

    const uint32_t totalTiles = (N / 128) * ((mPad16 + 127) / 128);
    const uint32_t gemmBlocks = (totalTiles < cores) ? totalTiles : cores;
    fp16_prefill_gemm_kernel<<<gemmBlocks, nullptr, stream>>>(
        static_cast<uint8_t*>(ws_a_packed),
        static_cast<uint8_t*>(w_packed),
        static_cast<uint8_t*>(out_fp16),
        M, K, N);
}
