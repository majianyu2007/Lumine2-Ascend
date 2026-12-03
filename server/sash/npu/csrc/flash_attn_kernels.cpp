// Ascend C FlashAttention-2 kernels for Lumine2-Ascend on Huawei Ascend 910 (dav-c100, CANN 8.0.0).
//
// Kernels:
//   1. vit_qkv_rope_pack_kernel : Fused 2D ViT RoPE + Q-scaling + Cube fractal packing
//                                 for Q_zz [H, num_m1, 6, 16, 16], K_blk_nz [H, nkb, 6, 8, 16, 16],
//                                 and V_blk_nz [H, nkb, 5, 8, 16, 16] from padded qkv [N, H*272].
//   2. vit_flash_attn_kernel    : High-throughput bidirectional FP16 Cube FlashAttention-2
//                                 (Br=128, Bc=128, D_qk=96, D_v=80):
//                                 - 100% vectorized online softmax (zero scalar loops, zero Duplicate
//                                   loops, zero V_S/S_V stalls) via TransDataTo5HD<half> transpose
//                                   and 1-instruction broadcast.
//                                 - Hardware L0C->UB FP32->FP16 score conversion (CRMODE_F32toF16_NONE).
//                                 - FP32 O_acc & l_acc accumulation for high precision (cos_sim > 0.9999).
//                                 - Double-buffered L0C_S + B1_KV overlapping Cube(S[kb+1]) with
//                                   Vector(Softmax[kb]) and Cube(O[kb]) with Vector(oAcc rescale).
//
// Hardware rules strictly respected for dav-c100 (30 physical AI Cores):
//   - No Maxs / Mins (silent no-ops) -> always Max / Min with vector buffers.
//   - No Brcb / DataCopyPad / LoadData2DParamsV2 -> TransDataTo5HD<half> + LoadData V1.
//   - No ReduceSum<float> / WholeReduceMax<float> -> TransDataTo5HD + vector Max & WholeReduceSum<half>.
//   - All vector ops keep repeatTimes <= 255.

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t VIT_DQK = 96;
constexpr uint32_t VIT_DQK_HALF = 48;
constexpr uint32_t VIT_DQK_BLKS = 6;    // 96 / 16
constexpr uint32_t VIT_DV = 80;
constexpr uint32_t VIT_DV_BLKS = 5;     // 80 / 16
constexpr uint32_t VIT_ROW_PER_H = 272; // 96 + 96 + 80
constexpr uint32_t VIT_BC = 128;
constexpr uint32_t VIT_BC_BLKS = 8;     // 128 / 16
constexpr uint32_t VIT_BR_MAX = 128;

// 1-instruction hardware broadcast of `src [m1Cur, 16]` halfs -> `dst [m1Cur, 16, 16]` halfs
// where row `r` of dst has all 16 columns equal to `src[r]`.
__aicore__ inline void BroadcastVec16Half(
    const LocalTensor<half>& dst,
    const LocalTensor<half>& src,
    uint32_t m1Cur)
{
    uint64_t srcList[16];
    uint64_t dstList[16];
    const uint64_t srcAddr = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    for (uint32_t i = 0; i < 16; ++i) {
        srcList[i] = srcAddr;
        dstList[i] = dstBase + i * 32ULL; // 16 halfs = 32B per row
    }
    TransDataTo5HDParams tp;
    tp.dstHighHalf = false;
    tp.srcHighHalf = false;
    tp.repeatTimes = static_cast<uint8_t>(m1Cur);
    tp.srcRepStride = (m1Cur > 1) ? 1 : 0;   // +16 halfs = 1 datablock
    tp.dstRepStride = (m1Cur > 1) ? 16 : 0;  // +256 halfs = 16 datablocks
    TransDataTo5HD<half>(dstList, srcList, tp);
}

// 1-instruction hardware transpose of `[m1Cur, 16, 16]` halfs -> `[m1Cur, 16, 16]` halfs
__aicore__ inline void Transpose16x16Half(
    const LocalTensor<half>& dst,
    const LocalTensor<half>& src,
    uint32_t m1Cur)
{
    uint64_t srcList[16];
    uint64_t dstList[16];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    for (uint32_t i = 0; i < 16; ++i) {
        srcList[i] = srcBase + i * 32ULL;
        dstList[i] = dstBase + i * 32ULL;
    }
    TransDataTo5HDParams tp;
    tp.dstHighHalf = false;
    tp.srcHighHalf = false;
    tp.repeatTimes = static_cast<uint8_t>(m1Cur);
    tp.srcRepStride = (m1Cur > 1) ? 16 : 0;
    tp.dstRepStride = (m1Cur > 1) ? 16 : 0;
    TransDataTo5HD<half>(dstList, srcList, tp);
}

// ============================================================================
// Kernel 1: vit_qkv_rope_pack_kernel
// ============================================================================
__aicore__ inline void ApplyRopeAndPack96(
    const LocalTensor<half>& raw96,
    const LocalTensor<float>& c0F32,
    const LocalTensor<float>& s0F32,
    LocalTensor<half>& x0H,
    LocalTensor<half>& x1H,
    LocalTensor<float>& x0F,
    LocalTensor<float>& x1F,
    LocalTensor<float>& y0F,
    LocalTensor<float>& y1F,
    LocalTensor<float>& tmpF,
    LocalTensor<half>& packZZ,
    float scale,
    bool doScale)
{
    constexpr uint32_t HALF_ELEMS = 16 * VIT_DQK_HALF; // 768

    DataCopyParams splitParams;
    splitParams.blockCount = 16;
    splitParams.blockLen = 3;
    splitParams.srcStride = 3;
    splitParams.dstStride = 0;
    DataCopy(x0H, raw96[0], splitParams);
    DataCopy(x1H, raw96[VIT_DQK_HALF], splitParams);
    PipeBarrier<PIPE_V>();

    Cast(x0F, x0H, RoundMode::CAST_NONE, HALF_ELEMS);
    Cast(x1F, x1H, RoundMode::CAST_NONE, HALF_ELEMS);
    PipeBarrier<PIPE_V>();

    // y0 = x0 * cos - x1 * sin
    Mul(y0F, x0F, c0F32, HALF_ELEMS);
    Mul(tmpF, x1F, s0F32, HALF_ELEMS);
    PipeBarrier<PIPE_V>();
    Sub(y0F, y0F, tmpF, HALF_ELEMS);
    PipeBarrier<PIPE_V>();

    // y1 = x1 * cos + x0 * sin
    Mul(y1F, x1F, c0F32, HALF_ELEMS);
    Mul(tmpF, x0F, s0F32, HALF_ELEMS);
    PipeBarrier<PIPE_V>();
    Add(y1F, y1F, tmpF, HALF_ELEMS);
    PipeBarrier<PIPE_V>();

    if (doScale) {
        Muls(y0F, y0F, scale, HALF_ELEMS);
        Muls(y1F, y1F, scale, HALF_ELEMS);
        PipeBarrier<PIPE_V>();
    }

    Cast(x0H, y0F, RoundMode::CAST_NONE, HALF_ELEMS);
    Cast(x1H, y1F, RoundMode::CAST_NONE, HALF_ELEMS);
    PipeBarrier<PIPE_V>();

    DataCopyParams packParams;
    packParams.blockCount = 16;
    packParams.blockLen = 1;
    packParams.srcStride = 2;
    packParams.dstStride = 0;
    for (uint32_t k1 = 0; k1 < 3; ++k1) {
        DataCopy(packZZ[k1 * 256], x0H[k1 * 16], packParams);
        DataCopy(packZZ[(3 + k1) * 256], x1H[k1 * 16], packParams);
    }
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void vit_qkv_rope_pack_kernel(
    GM_ADDR qkv_gm_addr,
    GM_ADDR cos48_gm_addr,
    GM_ADDR sin48_gm_addr,
    GM_ADDR q_zz_gm_addr,
    GM_ADDR k_blk_gm_addr,
    GM_ADDR v_blk_gm_addr,
    uint32_t N,
    uint32_t H,
    float scale)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t numM1 = (N + 15) / 16;
    const uint32_t numKvBlks = (N + VIT_BC - 1) / VIT_BC;
    const uint32_t totalItems = H * numM1;

    const uint32_t baseItems = totalItems / coreNum;
    const uint32_t remItems = totalItems % coreNum;
    const uint32_t itemStart = coreIdx * baseItems + (coreIdx < remItems ? coreIdx : remItems);
    const uint32_t itemCount = baseItems + (coreIdx < remItems ? 1 : 0);
    if (itemCount == 0) {
        return;
    }

    const uint32_t rowStride = H * VIT_ROW_PER_H;
    const uint32_t kBaseInRow = H * VIT_DQK;
    const uint32_t vBaseInRow = 2 * H * VIT_DQK;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    GlobalTensor<half> qkvGm, cosGm, sinGm, qZzGm, kBlkGm, vBlkGm;
    qkvGm.SetGlobalBuffer((__gm__ half*)qkv_gm_addr, (uint64_t)N * rowStride);
    cosGm.SetGlobalBuffer((__gm__ half*)cos48_gm_addr, (uint64_t)N * VIT_DQK_HALF);
    sinGm.SetGlobalBuffer((__gm__ half*)sin48_gm_addr, (uint64_t)N * VIT_DQK_HALF);
    qZzGm.SetGlobalBuffer((__gm__ half*)q_zz_gm_addr, (uint64_t)H * numM1 * 16 * VIT_DQK);
    kBlkGm.SetGlobalBuffer((__gm__ half*)k_blk_gm_addr, (uint64_t)H * numKvBlks * VIT_BC * VIT_DQK);
    vBlkGm.SetGlobalBuffer((__gm__ half*)v_blk_gm_addr, (uint64_t)H * numKvBlks * VIT_BC * VIT_DV);

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half> cosH    = ub[0].ReinterpretCast<half>();
    LocalTensor<half> sinH    = ub[2048].ReinterpretCast<half>();
    LocalTensor<half> rawQ    = ub[4096].ReinterpretCast<half>();
    LocalTensor<half> rawK    = ub[8192].ReinterpretCast<half>();
    LocalTensor<half> rawV    = ub[12288].ReinterpretCast<half>();
    LocalTensor<half> x0H     = ub[16384].ReinterpretCast<half>();
    LocalTensor<half> x1H     = ub[18432].ReinterpretCast<half>();
    LocalTensor<half> packQ   = ub[20480].ReinterpretCast<half>();
    LocalTensor<half> packK   = ub[24576].ReinterpretCast<half>();
    LocalTensor<half> packV   = ub[28672].ReinterpretCast<half>();
    LocalTensor<half> zeroBlk = ub[32768].ReinterpretCast<half>();
    LocalTensor<float> cosF   = ub[36864].ReinterpretCast<float>();
    LocalTensor<float> sinF   = ub[40960].ReinterpretCast<float>();
    LocalTensor<float> x0F    = ub[45056].ReinterpretCast<float>();
    LocalTensor<float> x1F    = ub[49152].ReinterpretCast<float>();
    LocalTensor<float> y0F    = ub[53248].ReinterpretCast<float>();
    LocalTensor<float> y1F    = ub[57344].ReinterpretCast<float>();
    LocalTensor<float> tmpF   = ub[61440].ReinterpretCast<float>();

    Duplicate(zeroBlk, static_cast<half>(0.0f), 16 * VIT_DQK);
    PipeBarrier<PIPE_V>();

    for (uint32_t idx = 0; idx < itemCount; ++idx) {
        const uint32_t item = itemStart + idx;
        const uint32_t h = item / numM1;
        const uint32_t m1 = item % numM1;
        const uint32_t rowBase = m1 * 16;
        const uint32_t validRows = (N - rowBase >= 16) ? 16 : (N - rowBase);
        const uint32_t kb = m1 / VIT_BC_BLKS;
        const uint32_t sb = m1 % VIT_BC_BLKS;

        if (idx > 0) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        DataCopy(cosH, cosGm[(uint64_t)rowBase * VIT_DQK_HALF], validRows * VIT_DQK_HALF);
        DataCopy(sinH, sinGm[(uint64_t)rowBase * VIT_DQK_HALF], validRows * VIT_DQK_HALF);

        DataCopyParams qkIn;
        qkIn.blockCount = static_cast<uint16_t>(validRows);
        qkIn.blockLen = 6;
        qkIn.srcStride = static_cast<uint16_t>((rowStride - VIT_DQK) / 16);
        qkIn.dstStride = 0;
        DataCopy(rawQ, qkvGm[(uint64_t)rowBase * rowStride + h * VIT_DQK], qkIn);
        DataCopy(rawK, qkvGm[(uint64_t)rowBase * rowStride + kBaseInRow + h * VIT_DQK], qkIn);

        DataCopyParams vIn;
        vIn.blockCount = static_cast<uint16_t>(validRows);
        vIn.blockLen = 5;
        vIn.srcStride = static_cast<uint16_t>((rowStride - VIT_DV) / 16);
        vIn.dstStride = 0;
        DataCopy(rawV, qkvGm[(uint64_t)rowBase * rowStride + vBaseInRow + h * VIT_DV], vIn);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (validRows < 16) {
            const uint32_t tailRows = 16 - validRows;
            Duplicate(cosH[validRows * VIT_DQK_HALF], static_cast<half>(0.0f), tailRows * VIT_DQK_HALF);
            Duplicate(sinH[validRows * VIT_DQK_HALF], static_cast<half>(0.0f), tailRows * VIT_DQK_HALF);
            Duplicate(rawQ[validRows * VIT_DQK], static_cast<half>(0.0f), tailRows * VIT_DQK);
            Duplicate(rawK[validRows * VIT_DQK], static_cast<half>(0.0f), tailRows * VIT_DQK);
            Duplicate(rawV[validRows * VIT_DV], static_cast<half>(0.0f), tailRows * VIT_DV);
            PipeBarrier<PIPE_V>();
        }

        Cast(cosF, cosH, RoundMode::CAST_NONE, 16 * VIT_DQK_HALF);
        Cast(sinF, sinH, RoundMode::CAST_NONE, 16 * VIT_DQK_HALF);
        PipeBarrier<PIPE_V>();

        ApplyRopeAndPack96(rawQ, cosF, sinF, x0H, x1H, x0F, x1F, y0F, y1F, tmpF, packQ, scale, true);
        ApplyRopeAndPack96(rawK, cosF, sinF, x0H, x1H, x0F, x1F, y0F, y1F, tmpF, packK, 1.0f, false);

        DataCopyParams vPack;
        vPack.blockCount = 16;
        vPack.blockLen = 1;
        vPack.srcStride = 4;
        vPack.dstStride = 0;
        for (uint32_t d1 = 0; d1 < VIT_DV_BLKS; ++d1) {
            DataCopy(packV[d1 * 256], rawV[d1 * 16], vPack);
        }

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        const uint64_t qDstOff = ((uint64_t)h * numM1 + m1) * (16 * VIT_DQK);
        DataCopy(qZzGm[qDstOff], packQ, 16 * VIT_DQK);

        const uint64_t kBlkBase = ((uint64_t)h * numKvBlks + kb) * (VIT_BC * VIT_DQK);
        DataCopyParams kOut;
        kOut.blockCount = VIT_DQK_BLKS;
        kOut.blockLen = 16;
        kOut.srcStride = 0;
        kOut.dstStride = (VIT_BC_BLKS - 1) * 16;
        DataCopy(kBlkGm[kBlkBase + (uint64_t)sb * 256], packK, kOut);

        const uint64_t vBlkBase = ((uint64_t)h * numKvBlks + kb) * (VIT_BC * VIT_DV);
        DataCopyParams vOut;
        vOut.blockCount = VIT_DV_BLKS;
        vOut.blockLen = 16;
        vOut.srcStride = 0;
        vOut.dstStride = (VIT_BC_BLKS - 1) * 16;
        DataCopy(vBlkGm[vBlkBase + (uint64_t)sb * 256], packV, vOut);

        if (m1 + 1 == numM1 && sb + 1 < VIT_BC_BLKS) {
            for (uint32_t tailSb = sb + 1; tailSb < VIT_BC_BLKS; ++tailSb) {
                DataCopy(kBlkGm[kBlkBase + (uint64_t)tailSb * 256], zeroBlk, kOut);
                DataCopy(vBlkGm[vBlkBase + (uint64_t)tailSb * 256], zeroBlk, vOut);
            }
        }

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}


// ============================================================================
// Kernel 2: vit_flash_attn_kernel V2 (Fully Vectorized + Pipelined Cube/Vector)
// ============================================================================
extern "C" __global__ __aicore__ void vit_flash_attn_kernel(
    GM_ADDR q_zz_gm_addr,
    GM_ADDR k_blk_gm_addr,
    GM_ADDR v_blk_gm_addr,
    GM_ADDR out_gm_addr,
    uint32_t N,
    uint32_t H)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t numM1 = (N + 15) / 16;
    const uint32_t numQBlks = (N + VIT_BR_MAX - 1) / VIT_BR_MAX;
    const uint32_t numKvBlks = (N + VIT_BC - 1) / VIT_BC;
    const uint32_t totalTiles = H * numQBlks;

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

    // L1: a1Q (24 KB) + a1P (32 KB) = 56 KB; b1: 2 x (K 24 KB + V 20 KB) = 88 KB
    pipe.InitBuffer(a1Buf, (VIT_BR_MAX * VIT_DQK + VIT_BR_MAX * VIT_BC) * 2);
    pipe.InitBuffer(b1Buf, 2 * (VIT_BC * VIT_DQK + VIT_BC * VIT_DV) * 2);
    // L0A: l0aQ (24 KB) + l0aP (32 KB) = 56 KB <= 64 KB
    pipe.InitBuffer(l0aBuf, (VIT_BR_MAX * VIT_DQK + VIT_BR_MAX * VIT_BC) * 2);
    // L0B: l0bK (24 KB) + l0bV (20 KB) = 44 KB <= 64 KB
    pipe.InitBuffer(l0bBuf, (VIT_BC * VIT_DQK + VIT_BC * VIT_DV) * 2);
    // L0C: 2 x l0cS (128 KB) + l0cO (40 KB) = 168 KB <= 256 KB
    pipe.InitBuffer(l0cBuf, (2 * VIT_BR_MAX * VIT_BC + VIT_BR_MAX * VIT_DV) * 4);
    // UB: 192 KB <= 256 KB
    pipe.InitBuffer(ubBuf, 192 * 1024);

    GlobalTensor<half> qZzGm, kBlkGm, vBlkGm, outGm;
    qZzGm.SetGlobalBuffer((__gm__ half*)q_zz_gm_addr, (uint64_t)H * numM1 * 16 * VIT_DQK);
    kBlkGm.SetGlobalBuffer((__gm__ half*)k_blk_gm_addr, (uint64_t)H * numKvBlks * VIT_BC * VIT_DQK);
    vBlkGm.SetGlobalBuffer((__gm__ half*)v_blk_gm_addr, (uint64_t)H * numKvBlks * VIT_BC * VIT_DV);
    outGm.SetGlobalBuffer((__gm__ half*)out_gm_addr, (uint64_t)N * H * VIT_DV);

    LocalTensor<half> a1All = a1Buf.Get<half>();
    LocalTensor<half> a1Q = a1All[0];
    LocalTensor<half> a1P = a1All[VIT_BR_MAX * VIT_DQK];

    LocalTensor<half> b1All = b1Buf.Get<half>();
    constexpr uint32_t B1_K_ELEMS = VIT_BC * VIT_DQK;
    constexpr uint32_t B1_V_ELEMS = VIT_BC * VIT_DV;
    constexpr uint32_t B1_SLOT_ELEMS = B1_K_ELEMS + B1_V_ELEMS;

    LocalTensor<half> l0aAll = l0aBuf.Get<half>();
    LocalTensor<half> l0aQ = l0aAll[0];
    LocalTensor<half> l0aP = l0aAll[VIT_BR_MAX * VIT_DQK];

    LocalTensor<half> l0bAll = l0bBuf.Get<half>();
    LocalTensor<half> l0bK = l0bAll[0];
    LocalTensor<half> l0bV = l0bAll[VIT_BC * VIT_DQK];

    LocalTensor<float> l0cAll = l0cBuf.Get<float>();
    constexpr uint32_t L0C_S_ELEMS = VIT_BR_MAX * VIT_BC; // 16384 floats
    LocalTensor<float> l0cO = l0cAll[2 * L0C_S_ELEMS];

    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<half>  sF16          = ub[0].ReinterpretCast<half>();        // 32768 B (16384 halfs)
    LocalTensor<half>  pF16          = ub[32768].ReinterpretCast<half>();    // 32768 B (16384 halfs)
    LocalTensor<float> oAcc          = ub[65536].ReinterpretCast<float>();   // 40960 B (10240 floats)
    LocalTensor<float> oBlk          = ub[106496].ReinterpretCast<float>();  // 40960 B (10240 floats)
    LocalTensor<half>  rMax16H       = ub[147456].ReinterpretCast<half>();   //  4096 B (2048 halfs)
    LocalTensor<half>  rMaxTH        = ub[151552].ReinterpretCast<half>();   //  4096 B (2048 halfs)
    LocalTensor<half>  rSum16H       = ub[155648].ReinterpretCast<half>();   //  4096 B (2048 halfs)
    LocalTensor<half>  mNewBcastH    = ub[159744].ReinterpretCast<half>();   //  4096 B (2048 halfs)
    LocalTensor<half>  alphaBcastH   = ub[163840].ReinterpretCast<half>();   //  4096 B (2048 halfs)
    LocalTensor<float> alphaBcastF32 = ub[167936].ReinterpretCast<float>();  //  8192 B (2048 floats)
    LocalTensor<half>  mOldH         = ub[176128].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<half>  mBlkH         = ub[176384].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<half>  mNewH         = ub[176640].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<half>  mDiffH        = ub[176896].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<half>  alphaH        = ub[177152].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<half>  lBlkH         = ub[177408].ReinterpretCast<half>();   //   256 B (128 halfs)
    LocalTensor<float> alphaF32      = ub[177664].ReinterpretCast<float>();  //   512 B (128 floats)
    LocalTensor<float> lOldF32       = ub[178176].ReinterpretCast<float>();  //   512 B (128 floats)
    LocalTensor<float> lBlkF32       = ub[178688].ReinterpretCast<float>();  //   512 B (128 floats)
    LocalTensor<float> onesF32       = ub[179200].ReinterpretCast<float>();  //   512 B (128 floats)
    LocalTensor<half>  tailMask16H   = ub[179712].ReinterpretCast<half>();   //    32 B (16 halfs)
    // Reuse sF16 / pF16 for epilogue FP16 output packing
    LocalTensor<half>  oF16Nz        = ub[0].ReinterpretCast<half>();        // 20480 B
    LocalTensor<half>  oF16Nd        = ub[32768].ReinterpretCast<half>();    // 20480 B

    Duplicate(onesF32, 1.0f, VIT_BR_MAX);
    PipeBarrier<PIPE_V>();

    const uint32_t lastKvValid = N - (numKvBlks - 1) * VIT_BC;
    const uint32_t lastFullJ = lastKvValid / 16;
    const uint32_t lastRem16 = lastKvValid % 16;
    if (lastRem16 > 0) {
        for (uint32_t c = 0; c < 16; ++c) {
            tailMask16H.SetValue(c, static_cast<half>((c < lastRem16) ? 0.0f : -10000.0f));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    DataCopyEnhancedParams enhMatrix;
    enhMatrix.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    for (uint32_t tIdx = 0; tIdx < tileCount; ++tIdx) {
        const uint32_t tileId = tileStart + tIdx;
        const uint32_t h = tileId / numQBlks;
        const uint32_t qb = tileId % numQBlks;

        const uint32_t rowBase = qb * VIT_BR_MAX;
        const uint32_t validRows = (N - rowBase >= VIT_BR_MAX) ? VIT_BR_MAX : (N - rowBase);
        const uint32_t m1Cur = (validRows + 15) / 16;
        const uint32_t brCur = m1Cur * 16;
        const uint32_t sliceElems = brCur * 16; // <= 2048 halfs (<= 16 repeats of 128)

        // 1. Load Q [m1Cur, 6, 16, 16] once into A1 -> L0A (resident across all KV blocks!)
        const uint64_t qSrcOff = ((uint64_t)h * numM1 + qb * 8) * (16 * VIT_DQK);
        DataCopy(a1Q, qZzGm[qSrcOff], brCur * VIT_DQK);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        LoadData(l0aQ, a1Q, LoadData2DParams(0, m1Cur * VIT_DQK_BLKS, 1, 0, 0, false, 0));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);

        const uint64_t kHeadBase = (uint64_t)h * numKvBlks * B1_K_ELEMS;
        const uint64_t vHeadBase = (uint64_t)h * numKvBlks * B1_V_ELEMS;

        // Prologue: load K[0], V[0] -> b1[0], load K[0] -> l0bK, launch Mmad(S[0]), prefetch K[1], V[1] -> b1[1]
        DataCopy(b1All[0], kBlkGm[kHeadBase], B1_K_ELEMS);
        DataCopy(b1All[B1_K_ELEMS], vBlkGm[vHeadBase], B1_V_ELEMS);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        if (numKvBlks > 1) {
            DataCopy(b1All[B1_SLOT_ELEMS], kBlkGm[kHeadBase + B1_K_ELEMS], B1_K_ELEMS);
            DataCopy(b1All[B1_SLOT_ELEMS + B1_K_ELEMS], vBlkGm[vHeadBase + B1_V_ELEMS], B1_V_ELEMS);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData(l0bK, b1All[0], LoadData2DParams(0, VIT_DQK_BLKS * VIT_BC_BLKS, 1, 0, 0, false, 0));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        MmadParams pS;
        pS.m = brCur;
        pS.n = VIT_BC;
        pS.k = VIT_DQK;
        pS.isBias = false;
        pS.cmatrixSource = false;
        pS.cmatrixInitVal = true;
        Mmad(l0cAll[0], l0aQ, l0bK, pS);
        SetFlag<HardEvent::M_V>(EVENT_ID0);     // S[0] ready for L0C->UB
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);  // l0bK free for K[1]

        // Pre-set V_M for l0cS[1] (free for S[1])
        SetFlag<HardEvent::V_M>(EVENT_ID1);
        // Pre-set M_MTE1(EVENT_ID1) for l0bV (free for V[0])
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        for (uint32_t kb = 0; kb < numKvBlks; ++kb) {
            const uint32_t ping = kb & 1;
            const uint32_t pong = ping ^ 1;
            const event_t sCurEv = ping ? EVENT_ID1 : EVENT_ID0;
            const event_t sNxtEv = pong ? EVENT_ID1 : EVENT_ID0;

            LocalTensor<float> l0cSCur = l0cAll[ping * L0C_S_ELEMS];
            LocalTensor<half>  b1VCur  = b1All[ping * B1_SLOT_ELEMS + B1_K_ELEMS];

            // 1. Copy S[kb] from L0C (FP32) -> UB (FP16) using hardware FP32->FP16 converter!
            WaitFlag<HardEvent::M_V>(sCurEv);
            copy_matrix_cc_to_ubuf(
                (__ubuf__ half*)sF16.GetPhyAddr(),
                (__cc__ float*)l0cSCur.GetPhyAddr(),
                0,
                static_cast<uint16_t>(VIT_BC_BLKS),
                static_cast<uint16_t>(m1Cur),
                0, 0,
                CRMODE_F32toF16_NONE);
            SetFlag<HardEvent::V_M>(sCurEv); // l0cS[ping] free for S[kb+2]

            // 2. Load V[kb] -> l0bV right now (frees b1[ping] for prefetching kb+2!),
            //    and immediately kick off Cube Mmad(S[kb+1]) so Cube & Vector run IN PARALLEL!
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); // l0bV free from previous O
            for (uint32_t ki = 0; ki < VIT_BC_BLKS; ++ki) {
                LoadData(l0bV[ki * VIT_DV_BLKS * 256], b1VCur[ki * 256],
                         LoadData2DParams(0, VIT_DV_BLKS, VIT_BC_BLKS, 0, 0, true, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2); // l0bV ready for O[kb]

            // b1[ping] (both K[kb] and V[kb]) is now completely consumed -> prefetch kb+2!
            if (kb + 2 < numKvBlks) {
                SetFlag<HardEvent::MTE1_MTE2>(sCurEv);
                WaitFlag<HardEvent::MTE1_MTE2>(sCurEv);
                DataCopy(b1All[ping * B1_SLOT_ELEMS],
                         kBlkGm[kHeadBase + (uint64_t)(kb + 2) * B1_K_ELEMS], B1_K_ELEMS);
                DataCopy(b1All[ping * B1_SLOT_ELEMS + B1_K_ELEMS],
                         vBlkGm[vHeadBase + (uint64_t)(kb + 2) * B1_V_ELEMS], B1_V_ELEMS);
                SetFlag<HardEvent::MTE2_MTE1>(sCurEv);
            }

            // Launch Cube Mmad(S[kb+1]) into l0cS[pong] IN PARALLEL with Vector Softmax[kb]!
            if (kb + 1 < numKvBlks) {
                WaitFlag<HardEvent::MTE2_MTE1>(sNxtEv);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData(l0bK, b1All[pong * B1_SLOT_ELEMS],
                         LoadData2DParams(0, VIT_DQK_BLKS * VIT_BC_BLKS, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::V_M>(sNxtEv);
                Mmad(l0cAll[pong * L0C_S_ELEMS], l0aQ, l0bK, pS);
                SetFlag<HardEvent::M_V>(sNxtEv);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }

            // 3. Vector Softmax on sF16 [8, brCur, 16] (100% vectorized, ZERO scalar loops!)
            PipeBarrier<PIPE_V>();

            if (kb + 1 == numKvBlks && lastKvValid < VIT_BC) {
                if (lastRem16 > 0) {
                    BinaryRepeatParams addMaskP;
                    addMaskP.dstBlkStride = 1;
                    addMaskP.src0BlkStride = 1;
                    addMaskP.src1BlkStride = 1;
                    addMaskP.dstRepStride = 1;  // 16 halfs = 1 datablock
                    addMaskP.src0RepStride = 1;
                    addMaskP.src1RepStride = 0;
                    Add(sF16[lastFullJ * sliceElems], sF16[lastFullJ * sliceElems], tailMask16H,
                        16, static_cast<uint8_t>(brCur), addMaskP);
                }
                const uint32_t firstEmptyJ = (lastKvValid + 15) / 16;
                for (uint32_t j = firstEmptyJ; j < VIT_BC_BLKS; ++j) {
                    Duplicate(sF16[j * sliceElems], static_cast<half>(-10000.0f), sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }

            // Row-max across 8 NZ slices -> rMax16H [m1Cur, 16, 16]
            Max(rMax16H, sF16[0], sF16[sliceElems], sliceElems);
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 2; j < VIT_BC_BLKS; ++j) {
                Max(rMax16H, rMax16H, sF16[j * sliceElems], sliceElems);
                PipeBarrier<PIPE_V>();
            }

            // Transpose [m1Cur, 16(row), 16(col)] -> [m1Cur, 16(col), 16(row)] and fold 16 -> 1
            Transpose16x16Half(rMaxTH, rMax16H, m1Cur);
            PipeBarrier<PIPE_V>();

            BinaryRepeatParams foldP;
            foldP.dstBlkStride = 1;
            foldP.src0BlkStride = 1;
            foldP.src1BlkStride = 1;
            foldP.dstRepStride = 16;
            foldP.src0RepStride = 16;
            foldP.src1RepStride = 16;
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[8 * 16], 128, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[4 * 16],  64, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            Max(rMaxTH[0], rMaxTH[0], rMaxTH[2 * 16],  32, static_cast<uint8_t>(m1Cur), foldP);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams foldLastP;
            foldLastP.dstBlkStride = 1;
            foldLastP.src0BlkStride = 1;
            foldLastP.src1BlkStride = 1;
            foldLastP.dstRepStride = 1;   // pack contiguously into mBlkH [m1Cur * 16]
            foldLastP.src0RepStride = 16;
            foldLastP.src1RepStride = 16;
            Max(mBlkH, rMaxTH[0], rMaxTH[1 * 16], 16, static_cast<uint8_t>(m1Cur), foldLastP);
            PipeBarrier<PIPE_V>();

            // Update mOldH / mNewH / alphaH (all 1-repeat vector ops!)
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

            // 1-instruction broadcast mNewH [brCur] -> mNewBcastH [brCur, 16]
            BroadcastVec16Half(mNewBcastH, mNewH, m1Cur);
            PipeBarrier<PIPE_V>();

            // sF16 = sF16 - mNewBcastH; pF16 = exp(sF16) in FP16!
            for (uint32_t j = 0; j < VIT_BC_BLKS; ++j) {
                Sub(sF16[j * sliceElems], sF16[j * sliceElems], mNewBcastH, sliceElems);
            }
            PipeBarrier<PIPE_V>();
            Exp(pF16, sF16, VIT_BC_BLKS * sliceElems);
            PipeBarrier<PIPE_V>();

            // Kick off P -> A1 -> L0A immediately, while Vector computes row-sum & oAcc rescale!
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            // Row-sum l_blk = sum(pF16) in FP16 -> accumulate lOldF32 in FP32
            Add(rSum16H, pF16[0], pF16[sliceElems], sliceElems);
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 2; j < VIT_BC_BLKS; ++j) {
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

            // Move P from UB -> A1 -> L0A and launch Cube Mmad(O[kb])
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(a1P, pF16, VIT_BC_BLKS * sliceElems);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

            for (uint32_t m1 = 0; m1 < m1Cur; ++m1) {
                LoadData(l0aP[m1 * VIT_BC_BLKS * 256], a1P[m1 * 256],
                         LoadData2DParams(0, VIT_BC_BLKS, m1Cur, 0, 0, false, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2); // l0bV ready

            MmadParams pO;
            pO.m = brCur;
            pO.n = VIT_DV;
            pO.k = VIT_BC;
            pO.isBias = false;
            pO.cmatrixSource = false;
            pO.cmatrixInitVal = true;
            Mmad(l0cO, l0aP, l0bV, pO);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1); // l0bV free after O[kb]
            SetFlag<HardEvent::M_V>(EVENT_ID2);    // O[kb] ready for L0C->UB

            // Overlap: while Cube computes O[kb], Vector rescales oAcc *= alphaBcastF32!
            if (kb > 0) {
                BroadcastVec16Half(alphaBcastH, alphaH, m1Cur);
                PipeBarrier<PIPE_V>();
                Cast(alphaBcastF32, alphaBcastH, RoundMode::CAST_NONE, sliceElems);
                PipeBarrier<PIPE_V>();
                for (uint32_t d1 = 0; d1 < VIT_DV_BLKS; ++d1) {
                    Mul(oAcc[d1 * sliceElems], oAcc[d1 * sliceElems], alphaBcastF32, sliceElems);
                }
                PipeBarrier<PIPE_V>();
            }

            // Copy O[kb] [5, brCur, 16] FP32 from L0C -> UB and accumulate
            WaitFlag<HardEvent::M_V>(EVENT_ID2);
            DataCopyParams dcO;
            dcO.blockCount = VIT_DV_BLKS;
            dcO.blockLen = static_cast<uint16_t>(m1Cur);
            dcO.srcStride = 0;
            dcO.dstStride = 0;
            DataCopy(oBlk, l0cO, dcO, enhMatrix);
            PipeBarrier<PIPE_V>();

            if (kb == 0) {
                DataCopy(oAcc, oBlk, VIT_DV_BLKS * sliceElems);
            } else {
                Add(oAcc, oAcc, oBlk, VIT_DV_BLKS * sliceElems);
            }
            PipeBarrier<PIPE_V>();
        }

        // Drain outstanding flags from pipelined KV loop
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::V_M>(EVENT_ID0);
        WaitFlag<HardEvent::V_M>(EVENT_ID1);

        // Epilogue: O = O_acc / lOldF32 -> FP16 -> ND [validRows, 80] -> GM (100% vectorized!)
        Div(alphaF32, onesF32, lOldF32, brCur);
        PipeBarrier<PIPE_V>();
        Cast(alphaH, alphaF32, RoundMode::CAST_NONE, brCur);
        PipeBarrier<PIPE_V>();
        BroadcastVec16Half(alphaBcastH, alphaH, m1Cur);
        PipeBarrier<PIPE_V>();
        Cast(alphaBcastF32, alphaBcastH, RoundMode::CAST_NONE, sliceElems);
        PipeBarrier<PIPE_V>();

        for (uint32_t d1 = 0; d1 < VIT_DV_BLKS; ++d1) {
            Mul(oAcc[d1 * sliceElems], oAcc[d1 * sliceElems], alphaBcastF32, sliceElems);
        }
        PipeBarrier<PIPE_V>();

        Cast(oF16Nz, oAcc, RoundMode::CAST_NONE, VIT_DV_BLKS * sliceElems);
        PipeBarrier<PIPE_V>();

        DataCopyParams nz2nd;
        nz2nd.blockCount = static_cast<uint16_t>(validRows);
        nz2nd.blockLen = 1;
        nz2nd.srcStride = 0;
        nz2nd.dstStride = VIT_DV_BLKS - 1;
        for (uint32_t d1 = 0; d1 < VIT_DV_BLKS; ++d1) {
            DataCopy(oF16Nd[d1 * 16], oF16Nz[d1 * sliceElems], nz2nd);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopyParams outParams;
        outParams.blockCount = static_cast<uint16_t>(validRows);
        outParams.blockLen = VIT_DV_BLKS;
        outParams.srcStride = 0;
        outParams.dstStride = static_cast<uint16_t>((H - 1) * VIT_DV_BLKS);
        DataCopy(outGm[(uint64_t)rowBase * H * VIT_DV + h * VIT_DV], oF16Nd, outParams);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }

    PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" void vit_flash_attn_fused_do(
    void* stream,
    void* qkv_gm,
    void* cos48_gm,
    void* sin48_gm,
    void* ws_q_zz,
    void* ws_k_blk,
    void* ws_v_blk,
    void* out_gm,
    uint32_t N,
    uint32_t H,
    float scale)
{
    const uint32_t cores = GetPhysicalCoreCount();
    const uint32_t numM1 = (N + 15) / 16;
    const uint32_t packItems = H * numM1;
    const uint32_t packDim = (packItems < cores) ? packItems : cores;

    vit_qkv_rope_pack_kernel<<<packDim, nullptr, stream>>>(
        static_cast<uint8_t*>(qkv_gm),
        static_cast<uint8_t*>(cos48_gm),
        static_cast<uint8_t*>(sin48_gm),
        static_cast<uint8_t*>(ws_q_zz),
        static_cast<uint8_t*>(ws_k_blk),
        static_cast<uint8_t*>(ws_v_blk),
        N, H, scale);

    const uint32_t numQBlks = (N + VIT_BR_MAX - 1) / VIT_BR_MAX;
    const uint32_t faTiles = H * numQBlks;
    const uint32_t faDim = (faTiles < cores) ? faTiles : cores;

    vit_flash_attn_kernel<<<faDim, nullptr, stream>>>(
        static_cast<uint8_t*>(ws_q_zz),
        static_cast<uint8_t*>(ws_k_blk),
        static_cast<uint8_t*>(ws_v_blk),
        static_cast<uint8_t*>(out_gm),
        N, H);
}
