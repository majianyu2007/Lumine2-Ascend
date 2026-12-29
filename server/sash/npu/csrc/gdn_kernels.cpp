// Ascend C fused kernels for Lumine2-Ascend on Huawei Ascend 910 (dav-c100, CANN 8.0.0).
//
// Kernels:
//   1. gdn_step_t4_fused           : 4-token Gated DeltaNet decode recurrence in FP32
//                                    with 3 rollback state snapshots, resident 64 KB state S in UB.
//   2. causal_conv1d_step_t4_fused : 4-token depthwise causal conv1d (width=4) + SiLU
//                                    with in-place conv_state & 7-row conv_buf update.
//   3. plain_rms_norm_gated_fused  : Per-head plain RMSNorm (weight w, D=128) * SiLU(z).
//
// Build (dav-c100, CANN 8.0.0):
//   bisheng -O2 -std=c++17 -fPIC -x cce --cce-aicore-arch=dav-c100 \
//     -I"$ASCEND_TOOLKIT_HOME/tools/tikcpp/tikcfw" \
//     -I"$ASCEND_TOOLKIT_HOME/tools/tikcpp/tikcfw/impl" \
//     -I"$ASCEND_TOOLKIT_HOME/tools/tikcpp/tikcfw/interface" \
//     -c gdn_kernels.cpp -o gdn_kernels.o
//   bisheng --cce-fatobj-link -shared gdn_kernels.o \
//     -L"$ASCEND_TOOLKIT_HOME/lib64" -L"$ASCEND_TOOLKIT_HOME/runtime/lib64" \
//     -lascendcl -lruntime -lstdc++ -o liblumine_ascendc.so

#include "kernel_operator.h"

using namespace AscendC;

namespace {

// ============================================================================
// Kernel 1: gdn_step_t4_fused
// ============================================================================
// Geometry:
//   T = 4, K = V = 128, HV in {16, 32, 64} (multiple of 16), ratio = HV / H (e.g. 2).
//   Launch with blockDim = HV (1 value-head per AI Core; 32 AI Cores on dav-c100).
//
// UB footprint per AI Core (256 KB available on dav-c100):
//   sBuf   : 128 * 128 * 4B = 65,536 B (64.0 KB)
//   f32Buf :   2,368   * 4B =  9,472 B ( 9.25 KB)
//   f16Buf :     768   * 2B =  1,536 B ( 1.5 KB)
//   Total  :                  76,544 B (~74.75 KB)

constexpr int32_t GDN_T = 4;
constexpr int32_t GDN_D = 128;
constexpr int32_t GDN_S_ELEMS = GDN_D * GDN_D;  // 16384
constexpr int32_t GDN_S_HALF = GDN_S_ELEMS / 2; // 8192 (128 vector repeats, <= 255)
constexpr int32_t GDN_MAX_HV = 64;

// FP16 scratch offsets (multiples of 64 halfs = 128B >= 32B aligned)
constexpr int32_t G16_ALOG   = 0;
constexpr int32_t G16_DTBIAS = 64;
constexpr int32_t G16_A      = 128;
constexpr int32_t G16_B      = 192;
constexpr int32_t G16_Q      = 256;
constexpr int32_t G16_K      = 384;
constexpr int32_t G16_V      = 512;
constexpr int32_t G16_O      = 640;
constexpr int32_t G16_TOTAL  = 768;

// FP32 scratch offsets (multiples of 64 floats = 256B >= 32B aligned)
constexpr int32_t G32_ALOG      = 0;
constexpr int32_t G32_DTBIAS    = 64;
constexpr int32_t G32_NEG_EXP_A = 128;
constexpr int32_t G32_A         = 192;
constexpr int32_t G32_B         = 256;
constexpr int32_t G32_X         = 320;
constexpr int32_t G32_SP        = 384;
constexpr int32_t G32_TMP_HV    = 448;
constexpr int32_t G32_TMP_HV2   = 512;
constexpr int32_t G32_DECAY     = 576;
constexpr int32_t G32_BETA      = 640;
constexpr int32_t G32_ONES_HV   = 704;
constexpr int32_t G32_SUM       = 768;
constexpr int32_t G32_Q         = 832;
constexpr int32_t G32_K         = 960;
constexpr int32_t G32_V         = 1088;
constexpr int32_t G32_VPRED     = 1216;
constexpr int32_t G32_DELTA     = 1344;
constexpr int32_t G32_O         = 1472;
constexpr int32_t G32_TMP128    = 1600;
constexpr int32_t G32_WORK128   = 1728;
constexpr int32_t G32_ACC0      = 1856;
constexpr int32_t G32_ACC1      = 1984;
constexpr int32_t G32_ACC2      = 2112;
constexpr int32_t G32_ACC3      = 2240;
constexpr int32_t G32_ZEROS_HV  = 2368;
constexpr int32_t G32_CAP80_HV  = 2432;
constexpr int32_t G32_TOTAL     = 2496;

class KernelGdnStepT4 {
public:
    __aicore__ inline KernelGdnStepT4() {}

    __aicore__ inline void Init(
        GM_ADDR A_log,
        GM_ADDR dt_bias,
        GM_ADDR a,
        GM_ADDR b,
        GM_ADDR q,
        GM_ADDR k,
        GM_ADDR v,
        GM_ADDR state,
        GM_ADDR rec0,
        GM_ADDR rec1,
        GM_ADDR rec2,
        GM_ADDR out,
        int32_t hv,
        int32_t ratio,
        int32_t a_t_stride,
        int32_t b_t_stride,
        int32_t q_t_stride,
        int32_t k_t_stride,
        int32_t v_t_stride,
        float scale)
    {
        this->iHv = static_cast<int32_t>(GetBlockIdx());
        this->hv = hv;
        this->ratio = ratio;
        this->iH = this->iHv / ratio;
        this->aTStride = a_t_stride;
        this->bTStride = b_t_stride;
        this->qTStride = q_t_stride;
        this->kTStride = k_t_stride;
        this->vTStride = v_t_stride;
        this->scale = scale;

        if (this->iHv >= this->hv) {
            return;
        }

        const uint64_t stateHeadOff = static_cast<uint64_t>(this->iHv) * GDN_S_ELEMS;

        aLogGm.SetGlobalBuffer((__gm__ half*)A_log, static_cast<uint64_t>(hv));
        dtBiasGm.SetGlobalBuffer((__gm__ half*)dt_bias, static_cast<uint64_t>(hv));
        aGm.SetGlobalBuffer((__gm__ half*)a, static_cast<uint64_t>(GDN_T) * a_t_stride);
        bGm.SetGlobalBuffer((__gm__ half*)b, static_cast<uint64_t>(GDN_T) * b_t_stride);
        qGm.SetGlobalBuffer((__gm__ half*)q, static_cast<uint64_t>(GDN_T) * q_t_stride);
        kGm.SetGlobalBuffer((__gm__ half*)k, static_cast<uint64_t>(GDN_T) * k_t_stride);
        vGm.SetGlobalBuffer((__gm__ half*)v, static_cast<uint64_t>(GDN_T) * v_t_stride);

        stateGm.SetGlobalBuffer((__gm__ float*)state + stateHeadOff, GDN_S_ELEMS);
        rec0Gm.SetGlobalBuffer((__gm__ float*)rec0 + stateHeadOff, GDN_S_ELEMS);
        rec1Gm.SetGlobalBuffer((__gm__ float*)rec1 + stateHeadOff, GDN_S_ELEMS);
        rec2Gm.SetGlobalBuffer((__gm__ float*)rec2 + stateHeadOff, GDN_S_ELEMS);
        outGm.SetGlobalBuffer((__gm__ half*)out, static_cast<uint64_t>(GDN_T) * hv * GDN_D);

        pipe.InitBuffer(sBuf, GDN_S_ELEMS * sizeof(float));
        pipe.InitBuffer(f32Buf, G32_TOTAL * sizeof(float));
        pipe.InitBuffer(f16Buf, G16_TOTAL * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (iHv >= hv) {
            return;
        }

        LocalTensor<float> sLocal = sBuf.Get<float>();
        LocalTensor<float> f32 = f32Buf.Get<float>();
        LocalTensor<half> f16 = f16Buf.Get<half>();

        // FP16 slices
        LocalTensor<half> aLogHalf   = f16[G16_ALOG];
        LocalTensor<half> dtBiasHalf = f16[G16_DTBIAS];
        LocalTensor<half> aHalf      = f16[G16_A];
        LocalTensor<half> bHalf      = f16[G16_B];
        LocalTensor<half> qHalf      = f16[G16_Q];
        LocalTensor<half> kHalf      = f16[G16_K];
        LocalTensor<half> vHalf      = f16[G16_V];
        LocalTensor<half> oHalf      = f16[G16_O];

        // FP32 slices
        LocalTensor<float> aLogF      = f32[G32_ALOG];
        LocalTensor<float> dtBiasF    = f32[G32_DTBIAS];
        LocalTensor<float> negExpAF   = f32[G32_NEG_EXP_A];
        LocalTensor<float> aF         = f32[G32_A];
        LocalTensor<float> bF         = f32[G32_B];
        LocalTensor<float> xF         = f32[G32_X];
        LocalTensor<float> spF        = f32[G32_SP];
        LocalTensor<float> tmpHv      = f32[G32_TMP_HV];
        LocalTensor<float> tmpHv2     = f32[G32_TMP_HV2];
        LocalTensor<float> decayF     = f32[G32_DECAY];
        LocalTensor<float> betaF      = f32[G32_BETA];
        LocalTensor<float> onesHv     = f32[G32_ONES_HV];
        LocalTensor<float> sumBuf     = f32[G32_SUM];
        LocalTensor<float> qF         = f32[G32_Q];
        LocalTensor<float> kF         = f32[G32_K];
        LocalTensor<float> vF         = f32[G32_V];
        LocalTensor<float> vPredF     = f32[G32_VPRED];
        LocalTensor<float> deltaF     = f32[G32_DELTA];
        LocalTensor<float> oF         = f32[G32_O];
        LocalTensor<float> tmp128     = f32[G32_TMP128];
        LocalTensor<float> work128    = f32[G32_WORK128];
        LocalTensor<float> acc0       = f32[G32_ACC0];
        LocalTensor<float> acc1       = f32[G32_ACC1];
        LocalTensor<float> acc2       = f32[G32_ACC2];
        LocalTensor<float> acc3       = f32[G32_ACC3];
        LocalTensor<float> zerosHv    = f32[G32_ZEROS_HV];
        LocalTensor<float> cap80Hv    = f32[G32_CAP80_HV];

        // 1. Load persistent state S [128, 128] FP32 and per-head constants A_log, dt_bias
        const int32_t hvPad16 = (hv + 15) & ~15;
        DataCopy(sLocal, stateGm, GDN_S_ELEMS);
        DataCopy(aLogHalf, aLogGm, hvPad16);
        DataCopy(dtBiasHalf, dtBiasGm, hvPad16);

        Duplicate(onesHv, 1.0f, GDN_MAX_HV);
        Duplicate(zerosHv, 0.0f, GDN_MAX_HV);
        Duplicate(cap80Hv, 80.0f, GDN_MAX_HV);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Precompute -exp(A_log) and FP32 dt_bias once across all 4 steps
        Cast(aLogF, aLogHalf, RoundMode::CAST_NONE, hvPad16);
        Cast(dtBiasF, dtBiasHalf, RoundMode::CAST_NONE, hvPad16);
        PipeBarrier<PIPE_V>();
        Exp(tmpHv, aLogF, hvPad16);
        PipeBarrier<PIPE_V>();
        Muls(negExpAF, tmpHv, -1.0f, hvPad16);
        PipeBarrier<PIPE_V>();

        // 2. Run 4-token recurrence keeping S [128, 128] FP32 resident in UB
        for (int32_t t = 0; t < GDN_T; ++t) {
            if (t > 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            // Stage A: CopyIn step-t inputs (a, b, q, k, v)
            const uint64_t aOff = static_cast<uint64_t>(t) * aTStride;
            const uint64_t bOff = static_cast<uint64_t>(t) * bTStride;
            const uint64_t qOff = static_cast<uint64_t>(t) * qTStride + static_cast<uint64_t>(iH) * GDN_D;
            const uint64_t kOff = static_cast<uint64_t>(t) * kTStride + static_cast<uint64_t>(iH) * GDN_D;
            const uint64_t vOff = static_cast<uint64_t>(t) * vTStride + static_cast<uint64_t>(iHv) * GDN_D;

            DataCopy(aHalf, aGm[aOff], hvPad16);
            DataCopy(bHalf, bGm[bOff], hvPad16);
            DataCopy(qHalf, qGm[qOff], GDN_D);
            DataCopy(kHalf, kGm[kOff], GDN_D);
            DataCopy(vHalf, vGm[vOff], GDN_D);

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // Stage B: FP16 -> FP32 cast and gate/norm preprocessing
            Cast(aF, aHalf, RoundMode::CAST_NONE, hvPad16);
            Cast(bF, bHalf, RoundMode::CAST_NONE, hvPad16);
            Cast(qF, qHalf, RoundMode::CAST_NONE, GDN_D);
            Cast(kF, kHalf, RoundMode::CAST_NONE, GDN_D);
            Cast(vF, vHalf, RoundMode::CAST_NONE, GDN_D);
            if (t + 1 < GDN_T) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            // Exact overflow-free softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
            Add(xF, aF, dtBiasF, hv);
            PipeBarrier<PIPE_V>();
            Abs(tmpHv, xF, hv);
            PipeBarrier<PIPE_V>();
            Muls(tmpHv, tmpHv, -1.0f, hv);
            PipeBarrier<PIPE_V>();
            Exp(tmpHv, tmpHv, hv);
            PipeBarrier<PIPE_V>();
            Adds(tmpHv, tmpHv, 1.0f, hv);
            PipeBarrier<PIPE_V>();
            Ln(tmpHv, tmpHv, hv);
            Max(tmpHv2, xF, zerosHv, hv);
            PipeBarrier<PIPE_V>();
            Add(spF, tmpHv2, tmpHv, hv);
            PipeBarrier<PIPE_V>();

            // g = -exp(A_log) * softplus(a + dt_bias), decay = exp(g)
            Mul(tmpHv, negExpAF, spF, hv);
            PipeBarrier<PIPE_V>();
            Exp(decayF, tmpHv, hv);
            PipeBarrier<PIPE_V>();

            // beta = sigmoid(b) = 1 / (1 + exp(min(-b, 80.0f)))
            Muls(tmpHv, bF, -1.0f, hv);
            PipeBarrier<PIPE_V>();
            Min(tmpHv, tmpHv, cap80Hv, hv);
            PipeBarrier<PIPE_V>();
            Exp(tmpHv, tmpHv, hv);
            PipeBarrier<PIPE_V>();
            Adds(tmpHv, tmpHv, 1.0f, hv);
            PipeBarrier<PIPE_V>();
            Div(betaF, onesHv, tmpHv, hv);

            // L2-norm + scale on q: q = q * (rsqrt(sum(q^2) + 1e-6) * scale)
            Duplicate(sumBuf, 0.0f, 8);
            Mul(tmp128, qF, qF, GDN_D);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(work128, tmp128, 64, 2, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(sumBuf, work128, 2, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(sumBuf, sumBuf, 1e-6f, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(sumBuf, sumBuf, 8);
            PipeBarrier<PIPE_V>();
            Div(sumBuf, onesHv, sumBuf, 8);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float decay = decayF.GetValue(iHv);
            const float beta  = betaF.GetValue(iHv);
            const float qFactor = sumBuf.GetValue(0) * scale;

            Muls(qF, qF, qFactor, GDN_D);

            // L2-norm on k: k = k * rsqrt(sum(k^2) + 1e-6)
            Duplicate(sumBuf, 0.0f, 8);
            Mul(tmp128, kF, kF, GDN_D);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(work128, tmp128, 64, 2, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(sumBuf, work128, 2, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(sumBuf, sumBuf, 1e-6f, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(sumBuf, sumBuf, 8);
            PipeBarrier<PIPE_V>();
            Div(sumBuf, onesHv, sumBuf, 8);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float kFactor = sumBuf.GetValue(0);

            Muls(kF, kF, kFactor, GDN_D);

            // Ensure normalized qF & kF are visible to Scalar GetValue()
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // Wait for previous step's MTE3 copyout of sLocal & oHalf before mutating them
            if (t > 0) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }

            // Stage C: State recurrence on resident S [128, 128] FP32
            // 1) S *= decay (split into 2 x 8192 = 128 repeats each for dav-c100 safety)
            Muls(sLocal, sLocal, decay, GDN_S_HALF);
            Muls(sLocal[GDN_S_HALF], sLocal[GDN_S_HALF], decay, GDN_S_HALF);
            PipeBarrier<PIPE_V>();

            // 2) v_pred = k^T @ S  (4-way unrolled Axpy accumulation)
            Duplicate(acc0, 0.0f, GDN_D);
            Duplicate(acc1, 0.0f, GDN_D);
            Duplicate(acc2, 0.0f, GDN_D);
            Duplicate(acc3, 0.0f, GDN_D);
            PipeBarrier<PIPE_V>();
            for (int32_t r = 0; r < GDN_D; r += 4) {
                const float k0 = kF.GetValue(r);
                const float k1 = kF.GetValue(r + 1);
                const float k2 = kF.GetValue(r + 2);
                const float k3 = kF.GetValue(r + 3);
                Axpy(acc0, sLocal[r * GDN_D], k0, GDN_D);
                Axpy(acc1, sLocal[(r + 1) * GDN_D], k1, GDN_D);
                Axpy(acc2, sLocal[(r + 2) * GDN_D], k2, GDN_D);
                Axpy(acc3, sLocal[(r + 3) * GDN_D], k3, GDN_D);
                PipeBarrier<PIPE_V>();
            }
            Add(acc0, acc0, acc1, GDN_D);
            Add(acc2, acc2, acc3, GDN_D);
            PipeBarrier<PIPE_V>();
            Add(vPredF, acc0, acc2, GDN_D);
            PipeBarrier<PIPE_V>();

            // 3) delta = (v - v_pred) * beta
            Sub(deltaF, vF, vPredF, GDN_D);
            PipeBarrier<PIPE_V>();
            Muls(deltaF, deltaF, beta, GDN_D);
            PipeBarrier<PIPE_V>();

            // 4) S += outer(k, delta)  (disjoint row writes -> full vector throughput)
            for (int32_t r = 0; r < GDN_D; ++r) {
                const float kr = kF.GetValue(r);
                Axpy(sLocal[r * GDN_D], deltaF, kr, GDN_D);
            }
            PipeBarrier<PIPE_V>();

            // 5) o = q^T @ S  (4-way unrolled Axpy accumulation)
            Duplicate(acc0, 0.0f, GDN_D);
            Duplicate(acc1, 0.0f, GDN_D);
            Duplicate(acc2, 0.0f, GDN_D);
            Duplicate(acc3, 0.0f, GDN_D);
            PipeBarrier<PIPE_V>();
            for (int32_t r = 0; r < GDN_D; r += 4) {
                const float q0 = qF.GetValue(r);
                const float q1 = qF.GetValue(r + 1);
                const float q2 = qF.GetValue(r + 2);
                const float q3 = qF.GetValue(r + 3);
                Axpy(acc0, sLocal[r * GDN_D], q0, GDN_D);
                Axpy(acc1, sLocal[(r + 1) * GDN_D], q1, GDN_D);
                Axpy(acc2, sLocal[(r + 2) * GDN_D], q2, GDN_D);
                Axpy(acc3, sLocal[(r + 3) * GDN_D], q3, GDN_D);
                PipeBarrier<PIPE_V>();
            }
            Add(acc0, acc0, acc1, GDN_D);
            Add(acc2, acc2, acc3, GDN_D);
            PipeBarrier<PIPE_V>();
            Add(oF, acc0, acc2, GDN_D);
            PipeBarrier<PIPE_V>();
            Cast(oHalf, oF, RoundMode::CAST_NONE, GDN_D);

            // Stage D: CopyOut o[t, i_hv, :] and state snapshot rec{0,1,2} / state
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint64_t outOff = (static_cast<uint64_t>(t) * hv + iHv) * GDN_D;
            DataCopy(outGm[outOff], oHalf, GDN_D);

            if (t == 0) {
                DataCopy(rec0Gm, sLocal, GDN_S_ELEMS);
            } else if (t == 1) {
                DataCopy(rec1Gm, sLocal, GDN_S_ELEMS);
            } else if (t == 2) {
                DataCopy(rec2Gm, sLocal, GDN_S_ELEMS);
            } else {
                DataCopy(stateGm, sLocal, GDN_S_ELEMS);
            }

            if (t + 1 < GDN_T) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> sBuf;
    TBuf<TPosition::VECCALC> f32Buf;
    TBuf<TPosition::VECCALC> f16Buf;

    GlobalTensor<half> aLogGm, dtBiasGm, aGm, bGm, qGm, kGm, vGm, outGm;
    GlobalTensor<float> stateGm, rec0Gm, rec1Gm, rec2Gm;

    int32_t iHv = 0;
    int32_t iH = 0;
    int32_t hv = 32;
    int32_t ratio = 2;
    int32_t aTStride = 32;
    int32_t bTStride = 32;
    int32_t qTStride = 2048;
    int32_t kTStride = 2048;
    int32_t vTStride = 4096;
    float scale = 0.08838834764831845f;
};

// ============================================================================
// Kernel 2: causal_conv1d_step_t4_fused
// ============================================================================
// Geometry:
//   T = 4, width = 4, dim divisible by 16 (e.g. 8192 -> 256 channels/core on 32 cores).
//   Supports strided qkv along T (e.g. direct slice from in_out [1, 4, 12352]).
//
// UB footprint per AI Core:
//   f16Buf : 3,840 * 2B =  7,680 B
//   f32Buf : 3,328 * 4B = 13,312 B
//   Total  :              20,992 B (~20.5 KB)

constexpr int32_t CONV_TILE_C = 256;
constexpr int32_t CONV_BUF_ROWS = 7;
constexpr int32_t CONV_STATE_ROWS = 3;
constexpr int32_t CONV_T = 4;

constexpr int32_t C16_BUF_BASE = 0;                                   // 7 * 256 = 1792
constexpr int32_t C16_W_BASE   = CONV_BUF_ROWS * CONV_TILE_C;         // 1792, 4 * 256 = 1024
constexpr int32_t C16_OUT_BASE = C16_W_BASE + CONV_T * CONV_TILE_C;   // 2816, 4 * 256 = 1024
constexpr int32_t C16_TOTAL    = C16_OUT_BASE + CONV_T * CONV_TILE_C; // 3840

constexpr int32_t C32_BUF_BASE = 0;                                   // 7 * 256 = 1792
constexpr int32_t C32_W_BASE   = CONV_BUF_ROWS * CONV_TILE_C;         // 1792, 4 * 256 = 1024
constexpr int32_t C32_Y        = C32_W_BASE + CONV_T * CONV_TILE_C;   // 2816, 256
constexpr int32_t C32_TMP      = C32_Y + CONV_TILE_C;                 // 3072, 256
constexpr int32_t C32_CAP80    = C32_TMP + CONV_TILE_C;               // 3328, 256
constexpr int32_t C32_TOTAL    = C32_CAP80 + CONV_TILE_C;             // 3584

class KernelCausalConv1dT4 {
public:
    __aicore__ inline KernelCausalConv1dT4() {}

    __aicore__ inline void Init(
        GM_ADDR qkv,
        GM_ADDR conv_state,
        GM_ADDR conv_buf,
        GM_ADDR w0,
        GM_ADDR w1,
        GM_ADDR w2,
        GM_ADDR w3,
        GM_ADDR out,
        int32_t dim,
        int32_t qkv_t_stride)
    {
        this->dim = dim;
        this->qkvTStride = qkv_t_stride;

        const int32_t blk = static_cast<int32_t>(GetBlockIdx());
        const int32_t numBlks = static_cast<int32_t>(GetBlockNum());
        const int32_t totalVecs = dim / 16;  // 16 FP16 = 32B block
        const int32_t vecsPerCore = (totalVecs + numBlks - 1) / numBlks;
        this->cStart = blk * vecsPerCore * 16;
        int32_t cEndTmp = (blk + 1) * vecsPerCore * 16;
        this->cEnd = (cEndTmp < dim) ? cEndTmp : dim;

        if (this->cStart >= this->cEnd) {
            return;
        }

        qkvGm.SetGlobalBuffer((__gm__ half*)qkv, static_cast<uint64_t>(CONV_T) * qkv_t_stride);
        convStateGm.SetGlobalBuffer((__gm__ half*)conv_state, static_cast<uint64_t>(CONV_STATE_ROWS) * dim);
        convBufGm.SetGlobalBuffer((__gm__ half*)conv_buf, static_cast<uint64_t>(CONV_BUF_ROWS) * dim);
        w0Gm.SetGlobalBuffer((__gm__ half*)w0, static_cast<uint64_t>(dim));
        w1Gm.SetGlobalBuffer((__gm__ half*)w1, static_cast<uint64_t>(dim));
        w2Gm.SetGlobalBuffer((__gm__ half*)w2, static_cast<uint64_t>(dim));
        w3Gm.SetGlobalBuffer((__gm__ half*)w3, static_cast<uint64_t>(dim));
        outGm.SetGlobalBuffer((__gm__ half*)out, static_cast<uint64_t>(CONV_T) * dim);

        pipe.InitBuffer(f16Buf, C16_TOTAL * sizeof(half));
        pipe.InitBuffer(f32Buf, C32_TOTAL * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (cStart >= cEnd) {
            return;
        }

        LocalTensor<half> f16 = f16Buf.Get<half>();
        LocalTensor<float> f32 = f32Buf.Get<float>();

        LocalTensor<float> yF = f32[C32_Y];
        LocalTensor<float> tmpF = f32[C32_TMP];
        LocalTensor<float> cap80F = f32[C32_CAP80];
        Duplicate(cap80F, 80.0f, CONV_TILE_C);

        for (int32_t c = cStart; c < cEnd; c += CONV_TILE_C) {
            const int32_t rem = cEnd - c;
            const int32_t tileC = (rem < CONV_TILE_C) ? rem : CONV_TILE_C;

            // 1. CopyIn conv_state[0..2], qkv[0..3], w[0..3]
            for (int32_t r = 0; r < CONV_STATE_ROWS; ++r) {
                const uint64_t off = static_cast<uint64_t>(r) * dim + c;
                DataCopy(f16[C16_BUF_BASE + r * CONV_TILE_C], convStateGm[off], tileC);
            }
            for (int32_t t = 0; t < CONV_T; ++t) {
                const uint64_t off = static_cast<uint64_t>(t) * qkvTStride + c;
                DataCopy(f16[C16_BUF_BASE + (CONV_STATE_ROWS + t) * CONV_TILE_C], qkvGm[off], tileC);
            }
            DataCopy(f16[C16_W_BASE + 0 * CONV_TILE_C], w0Gm[c], tileC);
            DataCopy(f16[C16_W_BASE + 1 * CONV_TILE_C], w1Gm[c], tileC);
            DataCopy(f16[C16_W_BASE + 2 * CONV_TILE_C], w2Gm[c], tileC);
            DataCopy(f16[C16_W_BASE + 3 * CONV_TILE_C], w3Gm[c], tileC);

            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 2. Write conv_buf[0..6] and updated conv_state[0..2] = buf[4..6] in parallel with Vector
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (int32_t r = 0; r < CONV_BUF_ROWS; ++r) {
                const uint64_t off = static_cast<uint64_t>(r) * dim + c;
                DataCopy(convBufGm[off], f16[C16_BUF_BASE + r * CONV_TILE_C], tileC);
            }
            for (int32_t r = 0; r < CONV_STATE_ROWS; ++r) {
                const uint64_t off = static_cast<uint64_t>(r) * dim + c;
                DataCopy(convStateGm[off], f16[C16_BUF_BASE + (4 + r) * CONV_TILE_C], tileC);
            }

            // 3. Cast buf[0..6] & w[0..3] to FP32 and compute 4-tap conv + SiLU
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (int32_t r = 0; r < CONV_BUF_ROWS; ++r) {
                Cast(f32[C32_BUF_BASE + r * CONV_TILE_C],
                     f16[C16_BUF_BASE + r * CONV_TILE_C],
                     RoundMode::CAST_NONE, tileC);
            }
            for (int32_t k = 0; k < CONV_T; ++k) {
                Cast(f32[C32_W_BASE + k * CONV_TILE_C],
                     f16[C16_W_BASE + k * CONV_TILE_C],
                     RoundMode::CAST_NONE, tileC);
            }
            PipeBarrier<PIPE_V>();

            LocalTensor<float> w0F = f32[C32_W_BASE + 0 * CONV_TILE_C];
            LocalTensor<float> w1F = f32[C32_W_BASE + 1 * CONV_TILE_C];
            LocalTensor<float> w2F = f32[C32_W_BASE + 2 * CONV_TILE_C];
            LocalTensor<float> w3F = f32[C32_W_BASE + 3 * CONV_TILE_C];

            for (int32_t t = 0; t < CONV_T; ++t) {
                Mul(yF, f32[C32_BUF_BASE + (t + 0) * CONV_TILE_C], w0F, tileC);
                Mul(tmpF, f32[C32_BUF_BASE + (t + 1) * CONV_TILE_C], w1F, tileC);
                PipeBarrier<PIPE_V>();
                Add(yF, yF, tmpF, tileC);
                PipeBarrier<PIPE_V>();

                Mul(tmpF, f32[C32_BUF_BASE + (t + 2) * CONV_TILE_C], w2F, tileC);
                PipeBarrier<PIPE_V>();
                Add(yF, yF, tmpF, tileC);
                PipeBarrier<PIPE_V>();

                Mul(tmpF, f32[C32_BUF_BASE + (t + 3) * CONV_TILE_C], w3F, tileC);
                PipeBarrier<PIPE_V>();
                Add(yF, yF, tmpF, tileC);
                PipeBarrier<PIPE_V>();

                // SiLU(y) = y / (1 + exp(min(-y, 80.0f)))
                Muls(tmpF, yF, -1.0f, tileC);
                PipeBarrier<PIPE_V>();
                Min(tmpF, tmpF, cap80F, tileC);
                PipeBarrier<PIPE_V>();
                Exp(tmpF, tmpF, tileC);
                PipeBarrier<PIPE_V>();
                Adds(tmpF, tmpF, 1.0f, tileC);
                PipeBarrier<PIPE_V>();
                Div(yF, yF, tmpF, tileC);
                PipeBarrier<PIPE_V>();

                Cast(f16[C16_OUT_BASE + t * CONV_TILE_C], yF, RoundMode::CAST_NONE, tileC);
                PipeBarrier<PIPE_V>();
            }

            // 4. CopyOut out[0..3]
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (int32_t t = 0; t < CONV_T; ++t) {
                const uint64_t off = static_cast<uint64_t>(t) * dim + c;
                DataCopy(outGm[off], f16[C16_OUT_BASE + t * CONV_TILE_C], tileC);
            }

            if (c + CONV_TILE_C < cEnd) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> f16Buf;
    TBuf<TPosition::VECCALC> f32Buf;

    GlobalTensor<half> qkvGm, convStateGm, convBufGm, w0Gm, w1Gm, w2Gm, w3Gm, outGm;

    int32_t dim = 8192;
    int32_t qkvTStride = 8192;
    int32_t cStart = 0;
    int32_t cEnd = 0;
};

// ============================================================================
// Kernel 3: plain_rms_norm_gated_fused
// ============================================================================
// Geometry:
//   Rows M (e.g. 128 for T=4 decode, 28576 for T=893 prefill), head_dim D = 128.
//   Supports both contiguous z [M, 128] and per-token strided z [B, T, HV, 128]
//   (sliced directly from in_out [1, T, 12352] with z_tok_stride = 12352).
//
// UB footprint per AI Core:
//   f16Buf :   512 * 2B = 1,024 B
//   f32Buf : 1,024 * 4B = 4,096 B
//   Total  :              5,120 B (5.0 KB)

constexpr int32_t RMS_D = 128;
constexpr float RMS_INV_D = 1.0f / 128.0f;

constexpr int32_t R16_W     = 0;
constexpr int32_t R16_O     = 128;
constexpr int32_t R16_Z     = 256;
constexpr int32_t R16_OUT   = 384;
constexpr int32_t R16_TOTAL = 512;

constexpr int32_t R32_W     = 0;
constexpr int32_t R32_O     = 128;
constexpr int32_t R32_Z     = 256;
constexpr int32_t R32_SQ    = 384;
constexpr int32_t R32_TMP   = 512;
constexpr int32_t R32_SILU  = 640;
constexpr int32_t R32_WORK  = 768;
constexpr int32_t R32_SUM   = 896;
constexpr int32_t R32_ONES  = 960;
constexpr int32_t R32_CAP80 = 1024;
constexpr int32_t R32_TOTAL = 1152;

class KernelPlainRmsNormGated {
public:
    __aicore__ inline KernelPlainRmsNormGated() {}

    __aicore__ inline void Init(
        GM_ADDR o,
        GM_ADDR z,
        GM_ADDR w,
        GM_ADDR out,
        int32_t M,
        int32_t hv,
        int32_t z_tok_stride,
        float eps)
    {
        this->M = M;
        this->hv = hv;
        this->zTokStride = z_tok_stride;
        this->zContiguous = (z_tok_stride == hv * RMS_D);
        this->eps = eps;

        const int64_t blk = static_cast<int64_t>(GetBlockIdx());
        const int64_t numBlks = static_cast<int64_t>(GetBlockNum());
        this->rowStart = static_cast<int32_t>((static_cast<int64_t>(M) * blk) / numBlks);
        this->rowEnd = static_cast<int32_t>((static_cast<int64_t>(M) * (blk + 1)) / numBlks);

        if (this->rowStart >= this->rowEnd) {
            return;
        }

        const uint64_t totalElems = static_cast<uint64_t>(M) * RMS_D;
        const uint64_t numToks = static_cast<uint64_t>((M + hv - 1) / hv);
        const uint64_t zTotalElems = zContiguous ? totalElems : (numToks * static_cast<uint64_t>(z_tok_stride));

        oGm.SetGlobalBuffer((__gm__ half*)o, totalElems);
        zGm.SetGlobalBuffer((__gm__ half*)z, zTotalElems);
        wGm.SetGlobalBuffer((__gm__ half*)w, RMS_D);
        outGm.SetGlobalBuffer((__gm__ half*)out, totalElems);

        pipe.InitBuffer(f16Buf, R16_TOTAL * sizeof(half));
        pipe.InitBuffer(f32Buf, R32_TOTAL * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (rowStart >= rowEnd) {
            return;
        }

        LocalTensor<half> f16 = f16Buf.Get<half>();
        LocalTensor<float> f32 = f32Buf.Get<float>();

        LocalTensor<half> wHalf   = f16[R16_W];
        LocalTensor<half> oHalf   = f16[R16_O];
        LocalTensor<half> zHalf   = f16[R16_Z];
        LocalTensor<half> outHalf = f16[R16_OUT];

        LocalTensor<float> wF      = f32[R32_W];
        LocalTensor<float> oF      = f32[R32_O];
        LocalTensor<float> zF      = f32[R32_Z];
        LocalTensor<float> sqF     = f32[R32_SQ];
        LocalTensor<float> tmpF    = f32[R32_TMP];
        LocalTensor<float> siluF   = f32[R32_SILU];
        LocalTensor<float> workBuf = f32[R32_WORK];
        LocalTensor<float> sumBuf  = f32[R32_SUM];
        LocalTensor<float> ones8   = f32[R32_ONES];
        LocalTensor<float> cap80F  = f32[R32_CAP80];

        // Load shared norm weight w [128] FP16 once per core
        DataCopy(wHalf, wGm, RMS_D);
        Duplicate(ones8, 1.0f, 8);
        Duplicate(cap80F, 80.0f, RMS_D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(wF, wHalf, RoundMode::CAST_NONE, RMS_D);
        PipeBarrier<PIPE_V>();

        for (int32_t m = rowStart; m < rowEnd; ++m) {
            if (m > rowStart) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            const uint64_t oOff = static_cast<uint64_t>(m) * RMS_D;
            uint64_t zOff = oOff;
            if (!zContiguous) {
                const int32_t tok = m / hv;
                const int32_t head = m - tok * hv;
                zOff = static_cast<uint64_t>(tok) * zTokStride + static_cast<uint64_t>(head) * RMS_D;
            }

            DataCopy(oHalf, oGm[oOff], RMS_D);
            DataCopy(zHalf, zGm[zOff], RMS_D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Cast(oF, oHalf, RoundMode::CAST_NONE, RMS_D);
            Cast(zF, zHalf, RoundMode::CAST_NONE, RMS_D);
            if (m + 1 < rowEnd) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            // inv_rms = 1 / sqrt(mean(o^2) + eps)
            Duplicate(sumBuf, 0.0f, 8);
            Mul(sqF, oF, oF, RMS_D);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(workBuf, sqF, 64, 2, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(sumBuf, workBuf, 2, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Muls(sumBuf, sumBuf, RMS_INV_D, 8);
            PipeBarrier<PIPE_V>();
            Adds(sumBuf, sumBuf, eps, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(sumBuf, sumBuf, 8);
            PipeBarrier<PIPE_V>();
            Div(sumBuf, ones8, sumBuf, 8);

            // SiLU(z) = z / (1 + exp(min(-z, 80.0f)))
            Muls(tmpF, zF, -1.0f, RMS_D);
            PipeBarrier<PIPE_V>();
            Min(tmpF, tmpF, cap80F, RMS_D);
            PipeBarrier<PIPE_V>();
            Exp(tmpF, tmpF, RMS_D);
            PipeBarrier<PIPE_V>();
            Adds(tmpF, tmpF, 1.0f, RMS_D);
            PipeBarrier<PIPE_V>();
            Div(siluF, zF, tmpF, RMS_D);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float invRms = sumBuf.GetValue(0);

            Muls(oF, oF, invRms, RMS_D);
            PipeBarrier<PIPE_V>();
            Mul(oF, oF, wF, RMS_D);
            PipeBarrier<PIPE_V>();
            Mul(oF, oF, siluF, RMS_D);
            PipeBarrier<PIPE_V>();

            if (m > rowStart) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
            Cast(outHalf, oF, RoundMode::CAST_NONE, RMS_D);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(outGm[oOff], outHalf, RMS_D);
            if (m + 1 < rowEnd) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> f16Buf;
    TBuf<TPosition::VECCALC> f32Buf;

    GlobalTensor<half> oGm, zGm, wGm, outGm;

    int32_t M = 0;
    int32_t hv = 32;
    int32_t zTokStride = 4096;
    bool zContiguous = true;
    float eps = 1e-6f;
    int32_t rowStart = 0;
    int32_t rowEnd = 0;
};

// ============================================================================
// Kernel 4: swiglu_fused
// ============================================================================
// Geometry:
//   gu  : [M, 2 * H] FP16 contiguous, where H is divisible by 16 (e.g. H=12288).
//   out : [M, H]     FP16 contiguous: out[m, h] = SiLU(gu[m, h]) * gu[m, H + h].
//   Tile width = 512 (for H=12288, 24 tiles/row -> M=4 gives 96 tiles = 3/core exact!).
//
// UB footprint per AI Core:
//   f16Buf : 3 * 512 * 2B =  3,072 B
//   f32Buf : 4 * 512 * 4B =  8,192 B
//   Total  :                11,264 B (11.0 KB)

constexpr int32_t SWIGLU_TILE = 512;

class KernelSwiGlu {
public:
    __aicore__ inline KernelSwiGlu() {}

    __aicore__ inline void Init(GM_ADDR gu, GM_ADDR out, int32_t M, int32_t H)
    {
        this->M = M;
        this->H = H;
        this->tilesPerRow = (H + SWIGLU_TILE - 1) / SWIGLU_TILE;
        const int64_t totalTiles = static_cast<int64_t>(M) * this->tilesPerRow;

        const int64_t blk = static_cast<int64_t>(GetBlockIdx());
        const int64_t numBlks = static_cast<int64_t>(GetBlockNum());
        this->tileStart = static_cast<int32_t>((totalTiles * blk) / numBlks);
        this->tileEnd = static_cast<int32_t>((totalTiles * (blk + 1)) / numBlks);

        if (this->tileStart >= this->tileEnd) {
            return;
        }

        const uint64_t outElems = static_cast<uint64_t>(M) * static_cast<uint64_t>(H);
        guGm.SetGlobalBuffer((__gm__ half*)gu, outElems * 2);
        outGm.SetGlobalBuffer((__gm__ half*)out, outElems);

        pipe.InitBuffer(f16Buf, 3 * SWIGLU_TILE * sizeof(half));
        pipe.InitBuffer(f32Buf, 4 * SWIGLU_TILE * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (tileStart >= tileEnd) {
            return;
        }

        LocalTensor<half> f16 = f16Buf.Get<half>();
        LocalTensor<float> f32 = f32Buf.Get<float>();

        LocalTensor<half> gHalf = f16[0];
        LocalTensor<half> uHalf = f16[SWIGLU_TILE];
        LocalTensor<half> oHalf = f16[2 * SWIGLU_TILE];

        LocalTensor<float> gF     = f32[0];
        LocalTensor<float> uF     = f32[SWIGLU_TILE];
        LocalTensor<float> tmpF   = f32[2 * SWIGLU_TILE];
        LocalTensor<float> cap80F = f32[3 * SWIGLU_TILE];

        Duplicate(cap80F, 80.0f, SWIGLU_TILE);
        PipeBarrier<PIPE_V>();

        for (int32_t ti = tileStart; ti < tileEnd; ++ti) {
            if (ti > tileStart) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            const int32_t row = ti / tilesPerRow;
            const int32_t col = (ti - row * tilesPerRow) * SWIGLU_TILE;
            const int32_t rem = H - col;
            const int32_t cnt = (rem < SWIGLU_TILE) ? rem : SWIGLU_TILE;

            const uint64_t rowBase = static_cast<uint64_t>(row) * static_cast<uint64_t>(H);
            const uint64_t gOff = rowBase * 2 + static_cast<uint64_t>(col);
            const uint64_t uOff = gOff + static_cast<uint64_t>(H);
            const uint64_t oOff = rowBase + static_cast<uint64_t>(col);

            DataCopy(gHalf, guGm[gOff], cnt);
            DataCopy(uHalf, guGm[uOff], cnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Cast(gF, gHalf, RoundMode::CAST_NONE, cnt);
            Cast(uF, uHalf, RoundMode::CAST_NONE, cnt);
            if (ti + 1 < tileEnd) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            // SiLU(g) * u = (g / (1 + exp(min(-g, 80.0f)))) * u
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
            Cast(oHalf, gF, RoundMode::CAST_NONE, cnt);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(outGm[oOff], oHalf, cnt);
            if (ti + 1 < tileEnd) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> f16Buf;
    TBuf<TPosition::VECCALC> f32Buf;

    GlobalTensor<half> guGm, outGm;

    int32_t M = 0;
    int32_t H = 12288;
    int32_t tilesPerRow = 24;
    int32_t tileStart = 0;
    int32_t tileEnd = 0;
};

} // namespace

// ============================================================================
// Device Entry Points (__global__ __aicore__)
// ============================================================================

extern "C" __global__ __aicore__ void gdn_step_t4_fused(
    GM_ADDR A_log,
    GM_ADDR dt_bias,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR q,
    GM_ADDR k,
    GM_ADDR v,
    GM_ADDR state,
    GM_ADDR rec0,
    GM_ADDR rec1,
    GM_ADDR rec2,
    GM_ADDR out,
    int32_t hv,
    int32_t ratio,
    int32_t a_t_stride,
    int32_t b_t_stride,
    int32_t q_t_stride,
    int32_t k_t_stride,
    int32_t v_t_stride,
    float scale)
{
    KernelGdnStepT4 op;
    op.Init(A_log, dt_bias, a, b, q, k, v, state, rec0, rec1, rec2, out,
            hv, ratio, a_t_stride, b_t_stride, q_t_stride, k_t_stride, v_t_stride, scale);
    op.Process();
}

extern "C" __global__ __aicore__ void causal_conv1d_step_t4_fused(
    GM_ADDR qkv,
    GM_ADDR conv_state,
    GM_ADDR conv_buf,
    GM_ADDR w0,
    GM_ADDR w1,
    GM_ADDR w2,
    GM_ADDR w3,
    GM_ADDR out,
    int32_t dim,
    int32_t qkv_t_stride)
{
    KernelCausalConv1dT4 op;
    op.Init(qkv, conv_state, conv_buf, w0, w1, w2, w3, out, dim, qkv_t_stride);
    op.Process();
}

extern "C" __global__ __aicore__ void plain_rms_norm_gated_fused(
    GM_ADDR o,
    GM_ADDR z,
    GM_ADDR w,
    GM_ADDR out,
    int32_t M,
    int32_t hv,
    int32_t z_tok_stride,
    float eps)
{
    KernelPlainRmsNormGated op;
    op.Init(o, z, w, out, M, hv, z_tok_stride, eps);
    op.Process();
}

extern "C" __global__ __aicore__ void swiglu_fused(
    GM_ADDR gu,
    GM_ADDR out,
    int32_t M,
    int32_t H)
{
    KernelSwiGlu op;
    op.Init(gu, out, M, H);
    op.Process();
}

// ============================================================================
// Host Launch Wrappers (extern "C" for Python ctypes)
// ============================================================================

extern "C" void gdn_step_t4_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* A_log,
    uint8_t* dt_bias,
    uint8_t* a,
    uint8_t* b,
    uint8_t* q,
    uint8_t* k,
    uint8_t* v,
    uint8_t* state,
    uint8_t* rec0,
    uint8_t* rec1,
    uint8_t* rec2,
    uint8_t* out,
    int32_t hv,
    int32_t ratio,
    int32_t a_t_stride,
    int32_t b_t_stride,
    int32_t q_t_stride,
    int32_t k_t_stride,
    int32_t v_t_stride,
    float scale)
{
    gdn_step_t4_fused<<<blockDim, nullptr, stream>>>(
        A_log, dt_bias, a, b, q, k, v, state, rec0, rec1, rec2, out,
        hv, ratio, a_t_stride, b_t_stride, q_t_stride, k_t_stride, v_t_stride, scale);
}

extern "C" void causal_conv1d_step_t4_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* qkv,
    uint8_t* conv_state,
    uint8_t* conv_buf,
    uint8_t* w0,
    uint8_t* w1,
    uint8_t* w2,
    uint8_t* w3,
    uint8_t* out,
    int32_t dim,
    int32_t qkv_t_stride)
{
    causal_conv1d_step_t4_fused<<<blockDim, nullptr, stream>>>(
        qkv, conv_state, conv_buf, w0, w1, w2, w3, out, dim, qkv_t_stride);
}

extern "C" void plain_rms_norm_gated_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* o,
    uint8_t* z,
    uint8_t* w,
    uint8_t* out,
    int32_t M,
    int32_t hv,
    int32_t z_tok_stride,
    float eps)
{
    plain_rms_norm_gated_fused<<<blockDim, nullptr, stream>>>(
        o, z, w, out, M, hv, z_tok_stride, eps);
}

extern "C" void swiglu_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* gu,
    uint8_t* out,
    int32_t M,
    int32_t H)
{
    swiglu_fused<<<blockDim, nullptr, stream>>>(gu, out, M, H);
}
