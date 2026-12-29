// Unified C++ Multi-Thread Multi-NPU (TP=1 / TP=2 / TP=4) Ascend C Executor
// for Lumine2-Ascend on Huawei Ascend 910 (d801 / dav-c100, CANN 8.0.0).
//
// Key architectural advantages over multi-process HCCL / Python dispatch:
//   1. Runs W (1, 2, or 4) persistent C++ worker threads pinned to npu:0..npu:W-1,
//      completely releasing the Python GIL (zero GIL contention, zero torch_npu
//      single-thread TaskQueue serialization across 300+ per-step ops).
//   2. Uses hardware Direct PCIe P2P (`aclrtDeviceEnablePeerAccess` + `aclrtMemcpyAsync`
//      D2D at 17.65 GB/s full-duplex) with ping-pong partial buffers (1 barrier per AR):
//        - TP=2 Decode (32 KB):  ~87 us/call (5.4x faster than HCCL 473 us)
//        - TP=4 Decode (32 KB):  ~105 us/call via 1-shot All-to-All + fused 4-way add+RMSNorm
//        - TP=2 Prefill (7.3MB): ~415 us/call (2.2x faster than HCCL 920 us)
//        - TP=4 Prefill (7.3MB): ~896 us/call via 2-hop Butterfly
//   3. Supports BOTH W8A8 INT8 Cube GEMM (`w8a8_linear_optimal_do`) AND full-precision
//      FP16 FRACTAL_NZ GEMM (`aclnnMm`, >1 TB/s, 4.3x multi-thread scaling across 4 NPUs).

#include <acl/acl.h>
#include <aclnnop/aclnn_batch_matmul.h>
#include <aclnnop/aclnn_mm.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {

uint32_t w8a8_get_core_count();

void w8a8_linear_optimal_do(
    void* stream,
    void* x_fp16, void* w_packed, void* w_scale, void* out_fp16,
    void* ws_a_packed, void* ws_x_scale_bcast,
    uint32_t M, uint32_t K, uint32_t N);

void fp16_linear_optimal_do(
    void* stream,
    void* x_fp16, void* w_packed, void* out_fp16,
    void* ws_a_packed,
    uint32_t M, uint32_t K, uint32_t N);

void gqa_qk_norm_rope_kvwrite_fused_do(
    void* stream,
    void* qkv, void* qn_p1, void* kn_p1, void* cos, void* sin,
    void* q_out, void* gate_out, void* k_cache, void* v_cache,
    uint32_t T, uint32_t kv_start, uint32_t max_len,
    uint32_t q_h, uint32_t kv_h, float eps);

void gqa_flash_decode_fused_do(
    void* stream,
    void* q_gm, void* k_cache, void* v_cache,
    void* ws_part_o, void* ws_part_m, void* ws_part_l,
    void* gate_gm, void* out_gm,
    uint32_t T, uint32_t kv_seq, uint32_t max_len, uint32_t kv_h, float scale);

void gqa_flash_prefill_fused_do(
    void* stream,
    void* q_gm, void* k_cache, void* v_cache,
    void* gate_gm, void* out_gm,
    uint32_t T, uint32_t kv_start, uint32_t max_len, uint32_t kv_h, float scale);

void causal_conv1d_step_t4_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* conv_state, uint8_t* conv_buf,
    uint8_t* w0, uint8_t* w1, uint8_t* w2, uint8_t* w3, uint8_t* out,
    int32_t dim, int32_t qkv_t_stride);

void causal_conv1d_prefill_silu_do(
    void* stream,
    void* qkv, void* conv_state,
    void* w0, void* w1, void* w2, void* w3, void* out,
    uint32_t T, uint32_t dim, uint32_t qkv_stride);

void gdn_step_t4_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* A_log, uint8_t* dt_bias, uint8_t* a, uint8_t* b,
    uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* state, uint8_t* rec0, uint8_t* rec1, uint8_t* rec2, uint8_t* out,
    int32_t hv, int32_t ratio,
    int32_t a_t_stride, int32_t b_t_stride, int32_t q_t_stride, int32_t k_t_stride, int32_t v_t_stride,
    float scale);

void gdn_prefill_preproc_fused_do(
    void* stream,
    void* a_log, void* dt_bias, void* a, void* b, void* q, void* k, void* v,
    void* qc16, void* kc16, void* vb16, void* kbg16, void* qge16, void* kdec16,
    void* gc, void* bc, void* gend_exp,
    uint32_t T, uint32_t H, uint32_t HV, uint32_t C, uint32_t nc,
    uint32_t a_stride, uint32_t b_stride, uint32_t q_stride, uint32_t k_stride, uint32_t v_stride,
    float scale);

void gdn_build_a_inv_fused_do(
    void* stream,
    void* kk_f16, void* qk_f16, void* gc, void* bc, void* t16_out, void* qk_attn_out,
    uint32_t total_mats, uint32_t C);

void gdn_prefill_wy_loop_fused_do(
    void* stream,
    void* u, void* w, void* qge, void* qk_attn, void* kdec, void* gend_exp,
    void* state, void* out,
    uint32_t T, uint32_t HV, uint32_t C, uint32_t nc);

void plain_rms_norm_gated_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* o, uint8_t* z, uint8_t* w, uint8_t* out,
    int32_t M, int32_t hv, int32_t z_tok_stride, float eps);

void swiglu_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* gu, uint8_t* out, int32_t M, int32_t H);

void swiglu_wide_fused_do(
    void* stream, void* gu, void* out, uint32_t M, uint32_t H);

void gemma_rms_norm_fused_do(
    void* stream,
    void* x, void* p0, void* p1, void* p2, void* p3,
    void* w_p1, void* h_out,
    uint32_t M, uint32_t D, uint32_t mode, float eps);

void fp16_add2_inplace_do(
    void* stream, void* dst, void* src, uint64_t total_elems);

void vit_flash_attn_fused_do(
    void* stream,
    void* qkv_gm, void* cos48_gm, void* sin48_gm,
    void* ws_q_zz, void* ws_k_blk, void* ws_v_blk, void* out_gm,
    uint32_t N, uint32_t H, float scale);

void vit_fp32_layernorm_fused_do(
    void* stream, void* x, void* w, void* b, void* out,
    uint32_t N, uint32_t D, float eps);

void fp16_add_bias_inplace_do(
    void* stream, void* x, void* bias, uint32_t N, uint32_t D, uint32_t apply_gelu);

void vit_res_bias_layernorm_fused_do(
    void* stream,
    void* x, void* p0, void* p1, void* bias,
    void* w, void* b, void* out,
    uint32_t N, uint32_t D, uint32_t mode, float eps);

void k_cache_spinback_do(
    void* stream,
    void* k_cache, void* cos_f32, void* sin_f32,
    uint32_t kv_h, uint32_t max_len, uint32_t offset, uint32_t new_seq);

} // extern "C"

namespace lumine_tp {

static constexpr int MAX_TP = 4;

static inline void ensure_peer_access_once(int n_devs) {
    static bool enabled[MAX_TP][MAX_TP] = {{false}};
    if (n_devs <= 1) return;
    for (int i = 0; i < n_devs; ++i) {
        aclrtSetDevice(i);
        for (int j = 0; j < n_devs; ++j) {
            if (i != j && !enabled[i][j]) {
                aclrtDeviceEnablePeerAccess(j, 0);
                enabled[i][j] = true;
            }
        }
    }
    aclrtSetDevice(0);
}

struct LinearDesc {
    bool is_w8a8 = false;
    bool is_nz = false;
    void* w_ptr = nullptr;
    void* s_ptr = nullptr;
    uint32_t K = 0;
    uint32_t N = 0;
};

struct LayerDesc {
    bool is_attn = false;
    void* norm1 = nullptr;
    void* norm2 = nullptr;

    // GQA fields
    LinearDesc qkv;
    LinearDesc o;
    void* qn = nullptr;
    void* kn = nullptr;
    void* kc = nullptr;
    void* vc = nullptr;

    // GDN fields
    LinearDesc in_proj;
    LinearDesc out_proj;
    uint32_t iqkv = 0;
    uint32_t iz = 0;
    uint32_t ib_pad = 0;
    uint32_t in_stride = 0;
    void* A_log = nullptr;
    void* dt_bias = nullptr;
    void* normw = nullptr;
    void* w0 = nullptr;
    void* w1 = nullptr;
    void* w2 = nullptr;
    void* w3 = nullptr;
    void* conv_state = nullptr;
    void* rec_state = nullptr;
    void* rec0 = nullptr;
    void* rec1 = nullptr;
    void* rec2 = nullptr;
    void* conv_buf = nullptr;

    // MLP fields
    LinearDesc gateup;
    LinearDesc down;
};

struct SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<int> sense{0};

    inline void wait(int ws, int& local_sense) {
        if (ws <= 1) return;
        local_sense = !local_sense;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == ws - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) {
                __asm__ __volatile__("yield" ::: "memory");
            }
        }
    }
};

struct RankWorkspace {
    int device_id = 0;
    aclrtStream stream = nullptr;

    uint32_t cap_T = 0;
    uint32_t cap_nc = 0;
    uint32_t cap_C = 0;

    // Main activation & ping-pong P2P buffers
    void* x_buf = nullptr;           // [cap_T, H] FP16
    void* h_buf = nullptr;           // [cap_T, H] FP16
    void* cos_buf = nullptr;         // [cap_T, 64] FP16
    void* sin_buf = nullptr;         // [cap_T, 64] FP16
    void* partial[2] = {nullptr, nullptr}; // 2x [cap_T, H] FP16 (ping-pong for 1-barrier AR)
    void* p2p_recv[3] = {nullptr, nullptr, nullptr}; // 3x [cap_T, H] FP16

    // Layer scratch buffers
    void* big_proj = nullptr;        // max(in_stride, qkv_N, 2*local_inter) * cap_T FP16
    void* mid_buf0 = nullptr;        // max(local_inter, iqkv, q_h*256) * cap_T FP16
    void* mid_buf1 = nullptr;        // max(q_h*256, v_inner) * cap_T FP16
    void* mid_buf2 = nullptr;        // max(q_h*256, v_inner) * cap_T FP16

    // W8A8 workspace
    void* w8a8_a = nullptr;
    size_t w8a8_a_cap = 0;
    void* w8a8_xs = nullptr;
    size_t w8a8_xs_cap = 0;

    // GQA Split-KV Decode workspace ([30, 16, 256] FP32 + 2x [30, 16] FP32)
    void* gqa_part_o = nullptr;
    void* gqa_part_m = nullptr;
    void* gqa_part_l = nullptr;

    // GDN Prefill workspaces (grown lazily on (nc, C))
    void* gdn_qc16 = nullptr;
    void* gdn_kc16 = nullptr;
    void* gdn_vb16 = nullptr;
    void* gdn_kbg16 = nullptr;
    void* gdn_qge16 = nullptr;
    void* gdn_kdec16 = nullptr;
    void* gdn_gc = nullptr;
    void* gdn_bc = nullptr;
    void* gdn_gend_exp = nullptr;
    void* gdn_kk = nullptr;
    void* gdn_qk = nullptr;
    void* gdn_t16 = nullptr;
    void* gdn_qk_attn = nullptr;
    void* gdn_u = nullptr;
    void* gdn_w = nullptr;

    // aclnnMm / aclnnBatchMatMul scratch workspace
    void* aclnn_ws = nullptr;
    size_t aclnn_ws_cap = 0;

    // Pure-ACL GDN checkpoint banks (bank 0: reasoning, bank 1: decode_start) & KV eviction scratch
    std::vector<void*> ckpt_conv[2];
    std::vector<void*> ckpt_rec[2];
    void* kv_shift_tmp = nullptr;
    size_t kv_shift_cap = 0;
    void* spin_cos = nullptr;
    void* spin_sin = nullptr;

    void alloc_buf(void** ptr, size_t bytes) {
        if (*ptr) {
            aclrtFree(*ptr);
            *ptr = nullptr;
        }
        if (bytes == 0) return;
        size_t aligned = (bytes + 4095) & ~4095ULL;
        aclError e = aclrtMalloc(ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST);
        if (e != ACL_SUCCESS) {
            throw std::runtime_error("aclrtMalloc failed in TpEngine (err=" + std::to_string((int)e) +
                                     ", bytes=" + std::to_string(aligned) + ")");
        }
    }

    void ensure_aclnn_ws(size_t need) {
        if (need <= aclnn_ws_cap) return;
        size_t alloc_sz = (need < 16ULL * 1024 * 1024) ? (16ULL * 1024 * 1024) : ((need * 3) / 2);
        alloc_buf(&aclnn_ws, alloc_sz);
        aclnn_ws_cap = alloc_sz;
    }

    void ensure_T(
        uint32_t T,
        uint32_t hidden,
        uint32_t local_inter,
        uint32_t local_q_h,
        uint32_t local_dn_v_h,
        uint32_t max_in_stride)
    {
        if (gqa_part_o == nullptr) {
            alloc_buf(&gqa_part_o, 30ULL * 16 * 256 * sizeof(float));
            alloc_buf(&gqa_part_m, 30ULL * 16 * sizeof(float));
            alloc_buf(&gqa_part_l, 30ULL * 16 * sizeof(float));
            ensure_aclnn_ws(16ULL * 1024 * 1024);
        }
        if (T <= cap_T) return;
        uint32_t newT = (T < 64) ? 64 : ((T + 127) & ~127u);
        cap_T = newT;

        size_t hBytes = (size_t)newT * hidden * 2;
        alloc_buf(&x_buf, hBytes);
        alloc_buf(&h_buf, hBytes);
        alloc_buf(&cos_buf, (size_t)newT * 64 * 2);
        alloc_buf(&sin_buf, (size_t)newT * 64 * 2);
        alloc_buf(&partial[0], hBytes);
        alloc_buf(&partial[1], hBytes);
        for (int k = 0; k < 3; ++k) alloc_buf(&p2p_recv[k], hBytes);

        uint32_t maxProj = 2 * local_inter;
        if (max_in_stride > maxProj) maxProj = max_in_stride;
        uint32_t qkvStride = local_q_h * 512 + (local_q_h / 4) * 512;
        if (qkvStride > maxProj) maxProj = qkvStride;
        alloc_buf(&big_proj, (size_t)newT * maxProj * 2);

        uint32_t maxMid = local_inter;
        uint32_t iqkvMax = local_dn_v_h * 256; // 2*K*128 + V*128 = 2*(V/2)*128 + V*128 = 2*V*128
        if (iqkvMax > maxMid) maxMid = iqkvMax;
        if (local_q_h * 256 > maxMid) maxMid = local_q_h * 256;
        alloc_buf(&mid_buf0, (size_t)newT * maxMid * 2);
        alloc_buf(&mid_buf1, (size_t)newT * maxMid * 2);
        alloc_buf(&mid_buf2, (size_t)newT * maxMid * 2);

        // W8A8 / FP16 Cube prefill workspace (max K = max(hidden, local_inter), 2 B/elem for FP16)
        uint32_t maxK = (local_inter > hidden) ? local_inter : hidden;
        uint32_t mPad16 = (newT + 15) & ~15u;
        size_t needA = (size_t)mPad16 * maxK * 2;
        if (needA < 16ULL * 4096 * 2) needA = 16ULL * 4096 * 2;
        alloc_buf(&w8a8_a, needA);
        w8a8_a_cap = needA;
        size_t needXs = (size_t)mPad16 * 16 * sizeof(float);
        alloc_buf(&w8a8_xs, needXs);
        w8a8_xs_cap = needXs;
    }

    void ensure_gdn_prefill(uint32_t HV, uint32_t nc, uint32_t C) {
        size_t need_mat = (size_t)HV * nc * C * 128 * 2;
        size_t cur_mat = (size_t)HV * cap_nc * cap_C * 128 * 2;
        size_t need_cc = (size_t)HV * nc * C * C * 2;
        size_t cur_cc = (size_t)HV * cap_nc * cap_C * cap_C * 2;
        if (gdn_qc16 != nullptr && need_mat <= cur_mat && need_cc <= cur_cc && nc * C <= cap_nc * cap_C) {
            return;
        }
        cap_nc = nc;
        cap_C = C;
        size_t M = (size_t)HV * nc;
        alloc_buf(&gdn_qc16, M * C * 128 * 2);
        alloc_buf(&gdn_kc16, M * C * 128 * 2);
        alloc_buf(&gdn_vb16, M * C * 128 * 2);
        alloc_buf(&gdn_kbg16, M * C * 128 * 2);
        alloc_buf(&gdn_qge16, M * C * 128 * 2);
        alloc_buf(&gdn_kdec16, M * C * 128 * 2);
        alloc_buf(&gdn_gc, M * C * 4);
        alloc_buf(&gdn_bc, M * C * 4);
        alloc_buf(&gdn_gend_exp, M * 8 * 4);
        alloc_buf(&gdn_kk, M * C * C * 2);
        alloc_buf(&gdn_qk, M * C * C * 2);
        alloc_buf(&gdn_t16, M * C * C * 2);
        alloc_buf(&gdn_qk_attn, M * C * C * 2);
        alloc_buf(&gdn_u, M * C * 128 * 2);
        alloc_buf(&gdn_w, M * C * 128 * 2);
    }

    void free_all() {
        aclrtSetDevice(device_id);
        auto freep = [](void*& p) { if (p) { aclrtFree(p); p = nullptr; } };
        freep(x_buf); freep(h_buf); freep(cos_buf); freep(sin_buf);
        freep(partial[0]); freep(partial[1]);
        for (int k = 0; k < 3; ++k) freep(p2p_recv[k]);
        freep(big_proj); freep(mid_buf0); freep(mid_buf1); freep(mid_buf2);
        freep(w8a8_a); freep(w8a8_xs);
        freep(gqa_part_o); freep(gqa_part_m); freep(gqa_part_l);
        freep(gdn_qc16); freep(gdn_kc16); freep(gdn_vb16); freep(gdn_kbg16);
        freep(gdn_qge16); freep(gdn_kdec16); freep(gdn_gc); freep(gdn_bc);
        freep(gdn_gend_exp); freep(gdn_kk); freep(gdn_qk); freep(gdn_t16);
        freep(gdn_qk_attn); freep(gdn_u); freep(gdn_w);
        freep(aclnn_ws);
        freep(kv_shift_tmp);
        freep(spin_cos); freep(spin_sin);
        for (int b = 0; b < 2; ++b) {
            for (void*& p : ckpt_conv[b]) freep(p);
            for (void*& p : ckpt_rec[b]) freep(p);
            ckpt_conv[b].clear();
            ckpt_rec[b].clear();
        }
        if (stream) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
    }
};

static inline void run_linear_fp16_or_w8a8(
    RankWorkspace& rw,
    const LinearDesc& ld,
    void* x_ptr,
    void* out_ptr,
    uint32_t M)
{
    if (ld.is_w8a8) {
        w8a8_linear_optimal_do(
            rw.stream, x_ptr, ld.w_ptr, ld.s_ptr, out_ptr,
            rw.w8a8_a, rw.w8a8_xs, M, ld.K, ld.N);
        return;
    }
    if (ld.is_nz) {
        // Native Ascend C packed FP16 Cube GEMM ([N/128, K/16, 8, 16, 16])
        fp16_linear_optimal_do(
            rw.stream, x_ptr, ld.w_ptr, out_ptr, rw.w8a8_a, M, ld.K, ld.N);
        return;
    }
    int64_t sx[2] = { (int64_t)M, (int64_t)ld.K };
    int64_t stx[2] = { (int64_t)ld.K, 1 };
    int64_t sw[2] = { (int64_t)ld.K, (int64_t)ld.N };
    int64_t stw[2] = { (int64_t)ld.N, 1 };
    int64_t sy[2] = { (int64_t)M, (int64_t)ld.N };
    int64_t sty[2] = { (int64_t)ld.N, 1 };

    aclTensor* tx = aclCreateTensor(sx, 2, ACL_FLOAT16, stx, 0, ACL_FORMAT_ND, sx, 2, x_ptr);
    aclTensor* tw = aclCreateTensor(sw, 2, ACL_FLOAT16, stw, 0, ACL_FORMAT_ND, sw, 2, ld.w_ptr);
    aclTensor* ty = aclCreateTensor(sy, 2, ACL_FLOAT16, sty, 0, ACL_FORMAT_ND, sy, 2, out_ptr);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnMmGetWorkspaceSize(tx, tw, ty, 0, &ws_size, &exec);
    if (ws_size > rw.aclnn_ws_cap) rw.ensure_aclnn_ws(ws_size);
    aclnnMm(ws_size > 0 ? rw.aclnn_ws : nullptr, ws_size, exec, rw.stream);

    aclDestroyTensor(tx);
    aclDestroyTensor(tw);
    aclDestroyTensor(ty);
}

static inline void run_bmm_fp16(
    RankWorkspace& rw,
    void* a_ptr, void* b_ptr, void* c_ptr,
    int64_t B, int64_t M, int64_t K, int64_t N,
    bool transpose_b)
{
    int64_t sa[3] = { B, M, K };
    int64_t sta[3] = { M * K, K, 1 };
    int64_t sb[3] = { B, K, N };
    int64_t stb[3] = { K * N, N, 1 };
    int64_t sb_stor[3] = { B, K, N };
    if (transpose_b) {
        // B stored as [B, N, K] contiguous -> viewed as [B, K, N] with strides [N*K, 1, K]
        stb[0] = N * K;
        stb[1] = 1;
        stb[2] = K;
        sb_stor[1] = N;
        sb_stor[2] = K;
    }
    int64_t sc[3] = { B, M, N };
    int64_t stc[3] = { M * N, N, 1 };

    aclTensor* ta = aclCreateTensor(sa, 3, ACL_FLOAT16, sta, 0, ACL_FORMAT_ND, sa, 3, a_ptr);
    aclTensor* tb = aclCreateTensor(sb, 3, ACL_FLOAT16, stb, 0, ACL_FORMAT_ND, sb_stor, 3, b_ptr);
    aclTensor* tc = aclCreateTensor(sc, 3, ACL_FLOAT16, stc, 0, ACL_FORMAT_ND, sc, 3, c_ptr);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnBatchMatMulGetWorkspaceSize(ta, tb, tc, 0, &ws_size, &exec);
    if (ws_size > rw.aclnn_ws_cap) rw.ensure_aclnn_ws(ws_size);
    aclnnBatchMatMul(ws_size > 0 ? rw.aclnn_ws : nullptr, ws_size, exec, rw.stream);

    aclDestroyTensor(ta);
    aclDestroyTensor(tb);
    aclDestroyTensor(tc);
}

class TpEngine {
public:
    TpEngine(
        int tp_size,
        int n_layers,
        int max_len,
        int hidden,
        int local_inter,
        int local_q_heads,
        int local_kv_heads,
        int local_dn_k_heads,
        int local_dn_v_heads,
        int gdn_chunk_size)
        : tp_size_(tp_size),
          n_layers_(n_layers),
          max_len_(max_len),
          hidden_(hidden),
          local_inter_(local_inter),
          local_q_heads_(local_q_heads),
          local_kv_heads_(local_kv_heads),
          local_dn_k_heads_(local_dn_k_heads),
          local_dn_v_heads_(local_dn_v_heads),
          gdn_chunk_size_(gdn_chunk_size),
          phys_cores_(w8a8_get_core_count())
    {
        if (tp_size_ != 1 && tp_size_ != 2 && tp_size_ != 4) {
            throw std::invalid_argument("TpEngine supports tp_size in {1, 2, 4}");
        }
        layers_.resize(tp_size_);
        final_norm_.assign(tp_size_, nullptr);
        for (int r = 0; r < tp_size_; ++r) {
            layers_[r].resize(n_layers_);
            rw_[r].device_id = r;
            aclrtSetDevice(r);
            aclrtCreateStream(&rw_[r].stream);
        }
        if (tp_size_ > 1) {
            ensure_peer_access_once(tp_size_);
        }
        aclrtSetDevice(0);

        // Launch persistent worker threads for ranks 1..tp_size-1 (rank 0 runs on caller thread!)
        stop_.store(false, std::memory_order_relaxed);
        job_seq_.store(0, std::memory_order_relaxed);
        for (int r = 1; r < tp_size_; ++r) {
            workers_.emplace_back(&TpEngine::worker_loop, this, r);
        }
    }

    ~TpEngine() {
        shutdown();
    }

    void shutdown() {
        if (shutdown_done_) return;
        shutdown_done_ = true;
        stop_.store(true, std::memory_order_release);
        job_seq_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        for (int r = 0; r < tp_size_; ++r) {
            rw_[r].free_all();
        }
        aclrtSetDevice(0);
    }

    void set_final_norm(int rank, void* norm_ptr) {
        final_norm_[rank] = norm_ptr;
    }

    void set_layer_gqa(
        int rank, int l, void* norm1, void* norm2,
        const LinearDesc& qkv, const LinearDesc& o,
        void* qn, void* kn, void* kc, void* vc)
    {
        auto& ld = layers_[rank][l];
        ld.is_attn = true;
        ld.norm1 = norm1;
        ld.norm2 = norm2;
        ld.qkv = qkv;
        ld.o = o;
        ld.qn = qn;
        ld.kn = kn;
        ld.kc = kc;
        ld.vc = vc;
    }

    void set_layer_gdn(
        int rank, int l, void* norm1, void* norm2,
        const LinearDesc& in_proj, uint32_t iqkv, uint32_t iz, uint32_t ib_pad, uint32_t in_stride,
        const LinearDesc& out_proj,
        void* A_log, void* dt_bias, void* normw,
        void* w0, void* w1, void* w2, void* w3,
        void* conv_state, void* rec_state, void* rec0, void* rec1, void* rec2, void* conv_buf)
    {
        auto& ld = layers_[rank][l];
        ld.is_attn = false;
        ld.norm1 = norm1;
        ld.norm2 = norm2;
        ld.in_proj = in_proj;
        ld.iqkv = iqkv;
        ld.iz = iz;
        ld.ib_pad = ib_pad;
        ld.in_stride = in_stride;
        if (in_stride > max_in_stride_) max_in_stride_ = in_stride;
        ld.out_proj = out_proj;
        ld.A_log = A_log;
        ld.dt_bias = dt_bias;
        ld.normw = normw;
        ld.w0 = w0; ld.w1 = w1; ld.w2 = w2; ld.w3 = w3;
        ld.conv_state = conv_state;
        ld.rec_state = rec_state;
        ld.rec0 = rec0; ld.rec1 = rec1; ld.rec2 = rec2;
        ld.conv_buf = conv_buf;
    }

    void set_layer_mlp(int rank, int l, const LinearDesc& gateup, const LinearDesc& down) {
        auto& ld = layers_[rank][l];
        ld.gateup = gateup;
        ld.down = down;
    }

    void forward(
        void* x0_ptr, void* cos0_ptr, void* sin0_ptr, void* out0_ptr,
        uint32_t T, uint32_t kv_pos, bool is_decode, bool return_normed)
    {
        cur_x0_ = x0_ptr;
        cur_cos0_ = cos0_ptr;
        cur_sin0_ = sin0_ptr;
        cur_out0_ = out0_ptr;
        cur_T_ = T;
        cur_kv_pos_ = kv_pos;
        cur_is_decode_ = is_decode;
        cur_return_normed_ = return_normed;

        // Wake workers 1..tp_size-1
        if (tp_size_ > 1) {
            job_seq_.fetch_add(1, std::memory_order_release);
        }
        // Run rank 0 on caller thread using persistent sense-reversing barrier state
        run_rank_forward(0, rank0_ls_);

        // Wait until all workers finish their rank forward
        bar_arrived_.wait(tp_size_, rank0_ls_);
        aclrtSetDevice(0);
    }

    void restore_slot(int slot_idx) {
        if (slot_idx < 0 || slot_idx > 2) return;
        const size_t recBytes = (size_t)local_dn_v_heads_ * 128 * 128 * sizeof(float);
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            auto& rw = rw_[r];
            for (int l = 0; l < n_layers_; ++l) {
                const auto& ld = layers_[r][l];
                if (ld.is_attn) continue;
                void* src_rec = (slot_idx == 0) ? ld.rec0 : (slot_idx == 1 ? ld.rec1 : ld.rec2);
                aclrtMemcpyAsync(ld.rec_state, recBytes, src_rec, recBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                const size_t convBytes = (size_t)3 * ld.iqkv * 2;
                uint8_t* src_conv = static_cast<uint8_t*>(ld.conv_buf) + (size_t)(slot_idx + 1) * ld.iqkv * 2;
                aclrtMemcpyAsync(ld.conv_state, convBytes, src_conv, convBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            aclrtSynchronizeStream(rw_[r].stream);
        }
        aclrtSetDevice(0);
    }

    void reset_gdn() {
        const size_t recBytes = (size_t)local_dn_v_heads_ * 128 * 128 * sizeof(float);
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            auto& rw = rw_[r];
            for (int l = 0; l < n_layers_; ++l) {
                const auto& ld = layers_[r][l];
                if (ld.is_attn) continue;
                const size_t convBytes = (size_t)3 * ld.iqkv * 2;
                aclrtMemsetAsync(ld.conv_state, convBytes, 0, convBytes, rw.stream);
                aclrtMemsetAsync(ld.rec_state, recBytes, 0, recBytes, rw.stream);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            aclrtSynchronizeStream(rw_[r].stream);
        }
        aclrtSetDevice(0);
    }

    void save_gdn_bank(int bank) {
        if (bank < 0 || bank > 1) return;
        const size_t recBytes = (size_t)local_dn_v_heads_ * 128 * 128 * sizeof(float);
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            auto& rw = rw_[r];
            if (rw.ckpt_conv[bank].empty()) {
                rw.ckpt_conv[bank].assign(n_layers_, nullptr);
                rw.ckpt_rec[bank].assign(n_layers_, nullptr);
                for (int l = 0; l < n_layers_; ++l) {
                    const auto& ld = layers_[r][l];
                    if (ld.is_attn) continue;
                    rw.alloc_buf(&rw.ckpt_conv[bank][l], (size_t)3 * ld.iqkv * 2);
                    rw.alloc_buf(&rw.ckpt_rec[bank][l], recBytes);
                }
            }
            for (int l = 0; l < n_layers_; ++l) {
                const auto& ld = layers_[r][l];
                if (ld.is_attn) continue;
                const size_t convBytes = (size_t)3 * ld.iqkv * 2;
                aclrtMemcpyAsync(rw.ckpt_conv[bank][l], convBytes, ld.conv_state, convBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                aclrtMemcpyAsync(rw.ckpt_rec[bank][l], recBytes, ld.rec_state, recBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            aclrtSynchronizeStream(rw_[r].stream);
        }
        aclrtSetDevice(0);
    }

    void load_gdn_bank(int bank) {
        if (bank < 0 || bank > 1) return;
        const size_t recBytes = (size_t)local_dn_v_heads_ * 128 * 128 * sizeof(float);
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            auto& rw = rw_[r];
            if (rw.ckpt_conv[bank].empty()) continue;
            for (int l = 0; l < n_layers_; ++l) {
                const auto& ld = layers_[r][l];
                if (ld.is_attn) continue;
                const size_t convBytes = (size_t)3 * ld.iqkv * 2;
                aclrtMemcpyAsync(ld.conv_state, convBytes, rw.ckpt_conv[bank][l], convBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                aclrtMemcpyAsync(ld.rec_state, recBytes, rw.ckpt_rec[bank][l], recBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            aclrtSynchronizeStream(rw_[r].stream);
        }
        aclrtSetDevice(0);
    }

    void evict_kv(uint32_t offset, uint32_t evict_count, uint32_t seq, void* cos_f32_dev0, void* sin_f32_dev0) {
        if (seq <= offset || evict_count > seq - offset) return;
        const uint32_t new_seq = seq - evict_count;
        if (new_seq <= offset) return;
        const uint32_t move_len = new_seq - offset;
        const size_t head_move_bytes = (size_t)move_len * 256 * 2;
        const size_t head_stride_bytes = (size_t)max_len_ * 256 * 2;
        const size_t dst_off_bytes = (size_t)offset * 256 * 2;
        const size_t src_off_bytes = (size_t)(offset + evict_count) * 256 * 2;

        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            auto& rw = rw_[r];
            if (evict_count > 0 && head_move_bytes > rw.kv_shift_cap) {
                rw.alloc_buf(&rw.kv_shift_tmp, head_move_bytes);
                rw.kv_shift_cap = head_move_bytes;
            }
            if (cos_f32_dev0 != nullptr && sin_f32_dev0 != nullptr) {
                if (rw.spin_cos == nullptr) {
                    rw.alloc_buf(&rw.spin_cos, 64 * sizeof(float));
                    rw.alloc_buf(&rw.spin_sin, 64 * sizeof(float));
                }
                aclrtMemcpyAsync(rw.spin_cos, 64 * sizeof(float), cos_f32_dev0, 64 * sizeof(float),
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                aclrtMemcpyAsync(rw.spin_sin, 64 * sizeof(float), sin_f32_dev0, 64 * sizeof(float),
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            }
            for (int l = 0; l < n_layers_; ++l) {
                const auto& ld = layers_[r][l];
                if (!ld.is_attn) continue;
                if (evict_count > 0) {
                    uint8_t* kc = static_cast<uint8_t*>(ld.kc);
                    uint8_t* vc = static_cast<uint8_t*>(ld.vc);
                    for (uint32_t h = 0; h < local_kv_heads_; ++h) {
                        uint8_t* kh = kc + h * head_stride_bytes;
                        aclrtMemcpyAsync(rw.kv_shift_tmp, head_move_bytes, kh + src_off_bytes, head_move_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                        aclrtMemcpyAsync(kh + dst_off_bytes, head_move_bytes, rw.kv_shift_tmp, head_move_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                        uint8_t* vh = vc + h * head_stride_bytes;
                        aclrtMemcpyAsync(rw.kv_shift_tmp, head_move_bytes, vh + src_off_bytes, head_move_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                        aclrtMemcpyAsync(vh + dst_off_bytes, head_move_bytes, rw.kv_shift_tmp, head_move_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
                    }
                }
                if (cos_f32_dev0 != nullptr && sin_f32_dev0 != nullptr) {
                    k_cache_spinback_do(
                        rw.stream, ld.kc, rw.spin_cos, rw.spin_sin,
                        local_kv_heads_, max_len_, offset, new_seq);
                }
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            aclrtSetDevice(r);
            aclrtSynchronizeStream(rw_[r].stream);
        }
        aclrtSetDevice(0);
    }

private:
    void worker_loop(int rank) {
        aclrtSetDevice(rank);
        uint64_t seen = 0;
        int ls = 0;
        while (true) {
            uint64_t cur = job_seq_.load(std::memory_order_acquire);
            while (cur == seen) {
                __asm__ __volatile__("yield" ::: "memory");
                cur = job_seq_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen = cur;
            run_rank_forward(rank, ls);
            bar_arrived_.wait(tp_size_, ls);
        }
    }

    inline void allreduce_and_residual_norm(
        int rank, int& ls, uint32_t T, int& slot, void* norm_w, void* h_out)
    {
        auto& rw = rw_[rank];
        const size_t bytes = (size_t)T * hidden_ * 2;
        void* my_p = rw.partial[slot];

        if (tp_size_ == 1) {
            gemma_rms_norm_fused_do(
                rw.stream, rw.x_buf, my_p, nullptr, nullptr, nullptr,
                norm_w, h_out, T, hidden_, /*mode=*/1, 1e-6f);
            slot ^= 1;
            return;
        }

        // Commit local partial to HBM before peers read it
        aclrtSynchronizeStream(rw.stream);
        bar_arrived_.wait(tp_size_, ls);

        if (tp_size_ == 2) {
            int peer = rank ^ 1;
            aclrtMemcpyAsync(rw.p2p_recv[0], bytes, rw_[peer].partial[slot], bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            gemma_rms_norm_fused_do(
                rw.stream, rw.x_buf, my_p, rw.p2p_recv[0], nullptr, nullptr,
                norm_w, h_out, T, hidden_, /*mode=*/2, 1e-6f);
            slot ^= 1;
            return;
        }

        // tp_size_ == 4
        if (T <= 16) {
            // 1-Shot All-to-All P2P (105 us for 32 KB!) + fused 4-way Add + Residual + RMSNorm!
            int k = 0;
            for (int p = 0; p < 4; ++p) {
                if (p == rank) continue;
                aclrtMemcpyAsync(rw.p2p_recv[k++], bytes, rw_[p].partial[slot], bytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            }
            gemma_rms_norm_fused_do(
                rw.stream, rw.x_buf, my_p,
                rw.p2p_recv[0], rw.p2p_recv[1], rw.p2p_recv[2],
                norm_w, h_out, T, hidden_, /*mode=*/4, 1e-6f);
            slot ^= 1;
        } else {
            // 2-Hop Butterfly P2P for large Prefill tensors (7.3 MB)
            int p0 = rank ^ 1;
            int p1 = rank ^ 2;
            // Step 0: pull peer(r^1) into p2p_recv[0] and add my_p -> p2p_recv[0] holds (r + r^1)
            aclrtMemcpyAsync(rw.p2p_recv[0], bytes, rw_[p0].partial[slot], bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            fp16_add2_inplace_do(rw.stream, rw.p2p_recv[0], my_p, (uint64_t)T * hidden_);
            aclrtSynchronizeStream(rw.stream);
            bar_arrived_.wait(tp_size_, ls);

            // Step 1: pull peer(r^2)'s partial sum into p2p_recv[1] -> fused Add2 + Residual + RMSNorm
            aclrtMemcpyAsync(rw.p2p_recv[1], bytes, rw_[p1].p2p_recv[0], bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
            gemma_rms_norm_fused_do(
                rw.stream, rw.x_buf, rw.p2p_recv[0], rw.p2p_recv[1], nullptr, nullptr,
                norm_w, h_out, T, hidden_, /*mode=*/2, 1e-6f);
            slot ^= 1;
        }
    }

    void run_rank_forward(int rank, int& ls) {
        aclrtSetDevice(rank);
        auto& rw = rw_[rank];
        const uint32_t T = cur_T_;
        const uint32_t kv_pos = cur_kv_pos_;
        const bool is_decode = cur_is_decode_;
        const bool return_normed = cur_return_normed_;

        rw.ensure_T(T, hidden_, local_inter_, local_q_heads_, local_dn_v_heads_, max_in_stride_);

        // 1. Broadcast (x, cos, sin) from npu:0 to all ranks
        const size_t xBytes = (size_t)T * hidden_ * 2;
        const size_t ropeBytes = (size_t)T * 64 * 2;
        aclrtMemcpyAsync(rw.x_buf, xBytes, cur_x0_, xBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        aclrtMemcpyAsync(rw.cos_buf, ropeBytes, cur_cos0_, ropeBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        aclrtMemcpyAsync(rw.sin_buf, ropeBytes, cur_sin0_, ropeBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);

        // Initial GemmaRMSNorm for Layer 0
        gemma_rms_norm_fused_do(
            rw.stream, rw.x_buf, nullptr, nullptr, nullptr, nullptr,
            layers_[rank][0].norm1, rw.h_buf, T, hidden_, /*mode=*/0, 1e-6f);

        const float gqa_scale = 1.0f / 16.0f; // 256^-0.5
        const float gdn_scale = 0.08838834764831845f; // 128^-0.5
        const uint32_t qk_inner = local_dn_k_heads_ * 128;
        const uint32_t v_inner = local_dn_v_heads_ * 128;
        const uint32_t gdn_ratio = local_dn_v_heads_ / local_dn_k_heads_;
        int slot = 0;

        for (int i = 0; i < n_layers_; ++i) {
            const auto& ld = layers_[rank][i];

            if (ld.is_attn) {
                // QKV projection -> big_proj [T, qkv_N]
                run_linear_fp16_or_w8a8(rw, ld.qkv, rw.h_buf, rw.big_proj, T);

                // Fused QK-Norm + Partial M-RoPE + Direct BNSD KV Cache write
                // mid_buf0 = q [1, T, local_q_h, 256], mid_buf1 = gate [1, T, local_q_h*256]
                gqa_qk_norm_rope_kvwrite_fused_do(
                    rw.stream, rw.big_proj, ld.qn, ld.kn, rw.cos_buf, rw.sin_buf,
                    rw.mid_buf0, rw.mid_buf1, ld.kc, ld.vc,
                    T, kv_pos, max_len_, local_q_heads_, local_kv_heads_, 1e-6f);

                // GQA FlashAttention (with fused * sigmoid(gate) epilogue -> mid_buf2!)
                if (is_decode) {
                    gqa_flash_decode_fused_do(
                        rw.stream, rw.mid_buf0, ld.kc, ld.vc,
                        rw.gqa_part_o, rw.gqa_part_m, rw.gqa_part_l,
                        rw.mid_buf1, rw.mid_buf2,
                        T, kv_pos, max_len_, local_kv_heads_, gqa_scale);
                } else {
                    gqa_flash_prefill_fused_do(
                        rw.stream, rw.mid_buf0, ld.kc, ld.vc,
                        rw.mid_buf1, rw.mid_buf2,
                        T, kv_pos, max_len_, local_kv_heads_, gqa_scale);
                }

                // O projection -> partial[slot] [T, hidden]
                run_linear_fp16_or_w8a8(rw, ld.o, rw.mid_buf2, rw.partial[slot], T);
            } else {
                // GDN in_proj -> big_proj [T, in_stride]
                // Row layout: [qkv(iqkv), z(iz), b(ib_pad), a(ib_pad), (optional pad to 128)]
                run_linear_fp16_or_w8a8(rw, ld.in_proj, rw.h_buf, rw.big_proj, T);
                uint8_t* p_in = static_cast<uint8_t*>(rw.big_proj);
                uint8_t* p_z = p_in + (size_t)ld.iqkv * 2;
                uint8_t* p_b = p_in + (size_t)(ld.iqkv + ld.iz) * 2;
                uint8_t* p_a = p_in + (size_t)(ld.iqkv + ld.iz + ld.ib_pad) * 2;

                if (is_decode && T == 4) {
                    // T=4 fused conv1d + GDN step (with rollback snapshots)
                    uint32_t conv_blks = ld.iqkv / 16;
                    if (conv_blks > phys_cores_) conv_blks = phys_cores_;
                    causal_conv1d_step_t4_fused_do(
                        conv_blks, rw.stream,
                        p_in, static_cast<uint8_t*>(ld.conv_state), static_cast<uint8_t*>(ld.conv_buf),
                        static_cast<uint8_t*>(ld.w0), static_cast<uint8_t*>(ld.w1),
                        static_cast<uint8_t*>(ld.w2), static_cast<uint8_t*>(ld.w3),
                        static_cast<uint8_t*>(rw.mid_buf0),
                        (int32_t)ld.iqkv, (int32_t)ld.in_stride);

                    uint8_t* p_q = static_cast<uint8_t*>(rw.mid_buf0);
                    uint8_t* p_k = p_q + (size_t)qk_inner * 2;
                    uint8_t* p_v = p_k + (size_t)qk_inner * 2;
                    gdn_step_t4_fused_do(
                        local_dn_v_heads_, rw.stream,
                        static_cast<uint8_t*>(ld.A_log), static_cast<uint8_t*>(ld.dt_bias),
                        p_a, p_b, p_q, p_k, p_v,
                        static_cast<uint8_t*>(ld.rec_state),
                        static_cast<uint8_t*>(ld.rec0), static_cast<uint8_t*>(ld.rec1), static_cast<uint8_t*>(ld.rec2),
                        static_cast<uint8_t*>(rw.mid_buf1),
                        (int32_t)local_dn_v_heads_, (int32_t)gdn_ratio,
                        (int32_t)ld.in_stride, (int32_t)ld.in_stride,
                        (int32_t)ld.iqkv, (int32_t)ld.iqkv, (int32_t)ld.iqkv,
                        gdn_scale);
                } else {
                    // Single-pass Ascend C causal_conv1d_prefill_silu -> mid_buf0 [T, iqkv]
                    causal_conv1d_prefill_silu_do(
                        rw.stream, p_in, ld.conv_state,
                        ld.w0, ld.w1, ld.w2, ld.w3, rw.mid_buf0,
                        T, ld.iqkv, ld.in_stride);

                    // Select chunk size C in {16, 32, 64, 128}
                    uint32_t C = (uint32_t)gdn_chunk_size_;
                    if (C > 128) C = 128;
                    while (C > 16 && T <= (C / 2)) C /= 2;
                    uint32_t nc = (T + C - 1) / C;
                    rw.ensure_gdn_prefill(local_dn_v_heads_, nc, C);

                    uint8_t* p_q = static_cast<uint8_t*>(rw.mid_buf0);
                    uint8_t* p_k = p_q + (size_t)qk_inner * 2;
                    uint8_t* p_v = p_k + (size_t)qk_inner * 2;

                    // Stage 1: preproc
                    gdn_prefill_preproc_fused_do(
                        rw.stream, ld.A_log, ld.dt_bias, p_a, p_b, p_q, p_k, p_v,
                        rw.gdn_qc16, rw.gdn_kc16, rw.gdn_vb16, rw.gdn_kbg16, rw.gdn_qge16, rw.gdn_kdec16,
                        rw.gdn_gc, rw.gdn_bc, rw.gdn_gend_exp,
                        T, local_dn_k_heads_, local_dn_v_heads_, C, nc,
                        ld.in_stride, ld.in_stride, ld.iqkv, ld.iqkv, ld.iqkv, gdn_scale);

                    // Stage 2: kk = kc16 @ kc16^T, qk = qc16 @ kc16^T, then build (I+A)^{-1}
                    int64_t total_mats = (int64_t)local_dn_v_heads_ * nc;
                    run_bmm_fp16(rw, rw.gdn_kc16, rw.gdn_kc16, rw.gdn_kk, total_mats, C, 128, C, true);
                    run_bmm_fp16(rw, rw.gdn_qc16, rw.gdn_kc16, rw.gdn_qk, total_mats, C, 128, C, true);
                    gdn_build_a_inv_fused_do(
                        rw.stream, rw.gdn_kk, rw.gdn_qk, rw.gdn_gc, rw.gdn_bc,
                        rw.gdn_t16, rw.gdn_qk_attn, (uint32_t)total_mats, C);

                    // Stage 3: u = t16 @ vb16, w = t16 @ kbg16
                    run_bmm_fp16(rw, rw.gdn_t16, rw.gdn_vb16, rw.gdn_u, total_mats, C, C, 128, false);
                    run_bmm_fp16(rw, rw.gdn_t16, rw.gdn_kbg16, rw.gdn_w, total_mats, C, C, 128, false);

                    // Stage 4: WY state recurrence -> mid_buf1 [T, v_inner]
                    gdn_prefill_wy_loop_fused_do(
                        rw.stream, rw.gdn_u, rw.gdn_w, rw.gdn_qge16, rw.gdn_qk_attn,
                        rw.gdn_kdec16, rw.gdn_gend_exp, ld.rec_state, rw.mid_buf1,
                        T, local_dn_v_heads_, C, nc);
                }

                // Fused PlainRMSNorm + SiLU(z) -> mid_buf2 [T, v_inner]
                const uint32_t norm_rows = T * local_dn_v_heads_;
                uint32_t norm_blks = (norm_rows < phys_cores_) ? norm_rows : phys_cores_;
                plain_rms_norm_gated_fused_do(
                    norm_blks, rw.stream,
                    static_cast<uint8_t*>(rw.mid_buf1), p_z, static_cast<uint8_t*>(ld.normw),
                    static_cast<uint8_t*>(rw.mid_buf2),
                    (int32_t)norm_rows, (int32_t)local_dn_v_heads_, (int32_t)ld.in_stride, 1e-6f);

                // out_proj -> partial[slot] [T, hidden]
                run_linear_fp16_or_w8a8(rw, ld.out_proj, rw.mid_buf2, rw.partial[slot], T);
            }

            // Fused AllReduce + Residual + Post-Attention RMSNorm (norm2) -> rw.h_buf
            allreduce_and_residual_norm(rank, ls, T, slot, ld.norm2, rw.h_buf);

            // MLP: gate_up -> big_proj [T, 2*local_inter] -> swiglu -> mid_buf0 [T, local_inter] -> down -> partial[slot]
            run_linear_fp16_or_w8a8(rw, ld.gateup, rw.h_buf, rw.big_proj, T);
            if (T <= 16) {
                uint32_t sw_tiles = T * ((local_inter_ + 511) / 512);
                uint32_t sw_blks = (sw_tiles < phys_cores_) ? sw_tiles : phys_cores_;
                swiglu_fused_do(
                    sw_blks, rw.stream,
                    static_cast<uint8_t*>(rw.big_proj), static_cast<uint8_t*>(rw.mid_buf0),
                    (int32_t)T, (int32_t)local_inter_);
            } else {
                swiglu_wide_fused_do(rw.stream, rw.big_proj, rw.mid_buf0, T, local_inter_);
            }
            run_linear_fp16_or_w8a8(rw, ld.down, rw.mid_buf0, rw.partial[slot], T);

            // Fused AllReduce + Residual + Next Layer norm1 (or final norm / none on last layer)
            void* next_norm = nullptr;
            void* next_h = nullptr;
            if (i + 1 < n_layers_) {
                next_norm = layers_[rank][i + 1].norm1;
                next_h = rw.h_buf;
            } else if (return_normed) {
                next_norm = final_norm_[rank];
                next_h = rw.h_buf;
            }
            allreduce_and_residual_norm(rank, ls, T, slot, next_norm, next_h);
        }

        // Copy final result from rank 0 into caller's out0_ptr
        if (rank == 0) {
            void* src_final = return_normed ? rw.h_buf : rw.x_buf;
            aclrtMemcpyAsync(cur_out0_, xBytes, src_final, xBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        }
        aclrtSynchronizeStream(rw.stream);
    }

    int tp_size_;
    int n_layers_;
    uint32_t max_len_;
    uint32_t hidden_;
    uint32_t local_inter_;
    uint32_t local_q_heads_;
    uint32_t local_kv_heads_;
    uint32_t local_dn_k_heads_;
    uint32_t local_dn_v_heads_;
    int gdn_chunk_size_;
    uint32_t phys_cores_;
    uint32_t max_in_stride_ = 0;

    RankWorkspace rw_[MAX_TP];
    std::vector<std::vector<LayerDesc>> layers_;
    std::vector<void*> final_norm_;

    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_seq_{0};
    SpinBarrier bar_arrived_;
    int rank0_ls_ = 0;
    bool shutdown_done_ = false;

    // Per-forward call arguments
    void* cur_x0_ = nullptr;
    void* cur_cos0_ = nullptr;
    void* cur_sin0_ = nullptr;
    void* cur_out0_ = nullptr;
    uint32_t cur_T_ = 0;
    uint32_t cur_kv_pos_ = 0;
    bool cur_is_decode_ = false;
    bool cur_return_normed_ = false;
};

// ============================================================================
// Multi-NPU C++ ViT TP Engine (vit_tp in {1, 2}, Direct PCIe P2P + Fused LN/GELU)
// ============================================================================
struct VitBlockDesc {
    void* n1w = nullptr;
    void* n1b = nullptr;
    void* n2w = nullptr;
    void* n2b = nullptr;
    LinearDesc qkv;
    void* qkv_b = nullptr;
    LinearDesc proj;
    void* proj_b = nullptr;
    LinearDesc fc1;
    void* fc1_b = nullptr;
    LinearDesc fc2;
    void* fc2_b = nullptr;
};

struct VitRankWs {
    int device_id = 0;
    aclrtStream stream = nullptr;
    uint32_t cap_N = 0;

    void* x_buf = nullptr;
    void* h_buf = nullptr;
    void* cos48_buf = nullptr;
    void* sin48_buf = nullptr;
    void* partial[2] = {nullptr, nullptr};
    void* p2p_recv = nullptr;
    void* qkv_buf = nullptr;
    void* attn_buf = nullptr;
    void* fc1_buf = nullptr;
    void* ws_q = nullptr;
    void* ws_k = nullptr;
    void* ws_v = nullptr;
    void* fp16_a_ws = nullptr;
    void* aclnn_ws = nullptr;
    size_t aclnn_ws_cap = 0;

    void alloc_buf(void** ptr, size_t bytes) {
        if (*ptr) { aclrtFree(*ptr); *ptr = nullptr; }
        if (bytes == 0) return;
        size_t aligned = (bytes + 4095) & ~4095ULL;
        aclError e = aclrtMalloc(ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST);
        if (e != ACL_SUCCESS) {
            throw std::runtime_error("aclrtMalloc failed in VitTpEngine (err=" + std::to_string((int)e) + ")");
        }
    }

    void ensure_aclnn_ws(size_t need) {
        if (need <= aclnn_ws_cap) return;
        size_t sz = (need < 16ULL * 1024 * 1024) ? (16ULL * 1024 * 1024) : ((need * 3) / 2);
        alloc_buf(&aclnn_ws, sz);
        aclnn_ws_cap = sz;
    }

    void ensure_N(uint32_t N, uint32_t hidden, uint32_t local_H, uint32_t local_fc1_N) {
        if (aclnn_ws == nullptr) ensure_aclnn_ws(16ULL * 1024 * 1024);
        if (N <= cap_N) return;
        uint32_t newN = (N + 127) & ~127u;
        cap_N = newN;

        size_t hBytes = (size_t)newN * hidden * 2;
        alloc_buf(&x_buf, hBytes);
        alloc_buf(&h_buf, hBytes);
        alloc_buf(&cos48_buf, (size_t)newN * 48 * 2);
        alloc_buf(&sin48_buf, (size_t)newN * 48 * 2);
        alloc_buf(&partial[0], hBytes);
        alloc_buf(&partial[1], hBytes);
        alloc_buf(&p2p_recv, hBytes);

        alloc_buf(&qkv_buf, (size_t)newN * local_H * 272 * 2);
        alloc_buf(&attn_buf, (size_t)newN * local_H * 80 * 2);
        alloc_buf(&fc1_buf, (size_t)newN * local_fc1_N * 2);

        uint32_t num_m1 = (newN + 15) / 16;
        uint32_t num_kv = (newN + 127) / 128;
        alloc_buf(&ws_q, (size_t)local_H * num_m1 * 16 * 96 * 2);
        alloc_buf(&ws_k, (size_t)local_H * num_kv * 128 * 96 * 2);
        alloc_buf(&ws_v, (size_t)local_H * num_kv * 128 * 80 * 2);
        uint32_t maxK = (local_fc1_N > hidden) ? local_fc1_N : hidden;
        alloc_buf(&fp16_a_ws, (size_t)num_m1 * 16 * maxK * 2);
    }

    void free_all() {
        aclrtSetDevice(device_id);
        auto freep = [](void*& p) { if (p) { aclrtFree(p); p = nullptr; } };
        freep(x_buf); freep(h_buf); freep(cos48_buf); freep(sin48_buf);
        freep(partial[0]); freep(partial[1]); freep(p2p_recv);
        freep(qkv_buf); freep(attn_buf); freep(fc1_buf);
        freep(ws_q); freep(ws_k); freep(ws_v); freep(fp16_a_ws); freep(aclnn_ws);
        if (stream) { aclrtDestroyStream(stream); stream = nullptr; }
    }
};

static inline void run_vit_mm_nd(VitRankWs& rw, const LinearDesc& ld, void* x_ptr, void* out_ptr, uint32_t M) {
    if (ld.is_nz) {
        fp16_linear_optimal_do(rw.stream, x_ptr, ld.w_ptr, out_ptr, rw.fp16_a_ws, M, ld.K, ld.N);
        return;
    }
    int64_t sx[2] = { (int64_t)M, (int64_t)ld.K };
    int64_t stx[2] = { (int64_t)ld.K, 1 };
    int64_t sw[2] = { (int64_t)ld.K, (int64_t)ld.N };
    int64_t stw[2] = { (int64_t)ld.N, 1 };
    int64_t sy[2] = { (int64_t)M, (int64_t)ld.N };
    int64_t sty[2] = { (int64_t)ld.N, 1 };

    aclTensor* tx = aclCreateTensor(sx, 2, ACL_FLOAT16, stx, 0, ACL_FORMAT_ND, sx, 2, x_ptr);
    aclTensor* tw = aclCreateTensor(sw, 2, ACL_FLOAT16, stw, 0, ACL_FORMAT_ND, sw, 2, ld.w_ptr);
    aclTensor* ty = aclCreateTensor(sy, 2, ACL_FLOAT16, sty, 0, ACL_FORMAT_ND, sy, 2, out_ptr);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnMmGetWorkspaceSize(tx, tw, ty, 0, &ws_size, &exec);
    if (ws_size > rw.aclnn_ws_cap) rw.ensure_aclnn_ws(ws_size);
    aclnnMm(ws_size > 0 ? rw.aclnn_ws : nullptr, ws_size, exec, rw.stream);

    aclDestroyTensor(tx);
    aclDestroyTensor(tw);
    aclDestroyTensor(ty);
}

class VitTpEngine {
public:
    VitTpEngine(int vit_tp, int depth, int hidden, int local_heads, int local_fc1_n, float scale)
        : vit_tp_(vit_tp), depth_(depth), hidden_(hidden),
          local_heads_(local_heads), local_fc1_n_(local_fc1_n), scale_(scale)
    {
        if (vit_tp_ != 1 && vit_tp_ != 2) {
            throw std::invalid_argument("VitTpEngine supports vit_tp in {1, 2}");
        }
        blocks_.resize(vit_tp_);
        mn_w_.assign(vit_tp_, nullptr);
        mn_b_.assign(vit_tp_, nullptr);
        for (int r = 0; r < vit_tp_; ++r) {
            blocks_[r].resize(depth_);
            rw_[r].device_id = r;
            aclrtSetDevice(r);
            aclrtCreateStream(&rw_[r].stream);
        }
        if (vit_tp_ == 2) {
            ensure_peer_access_once(2);
        }
        aclrtSetDevice(0);

        stop_.store(false, std::memory_order_relaxed);
        job_seq_.store(0, std::memory_order_relaxed);
        if (vit_tp_ == 2) {
            worker_ = std::thread(&VitTpEngine::worker_loop, this);
        }
    }

    ~VitTpEngine() { shutdown(); }

    void shutdown() {
        if (shutdown_done_) return;
        shutdown_done_ = true;
        stop_.store(true, std::memory_order_release);
        job_seq_.fetch_add(1, std::memory_order_acq_rel);
        if (worker_.joinable()) worker_.join();
        for (int r = 0; r < vit_tp_; ++r) rw_[r].free_all();
        aclrtSetDevice(0);
    }

    void set_merger_norm(int rank, void* w, void* b) {
        mn_w_[rank] = w;
        mn_b_[rank] = b;
    }

    void set_block(
        int rank, int idx,
        void* n1w, void* n1b, void* n2w, void* n2b,
        const LinearDesc& qkv, void* qkv_b,
        const LinearDesc& proj, void* proj_b,
        const LinearDesc& fc1, void* fc1_b,
        const LinearDesc& fc2, void* fc2_b)
    {
        auto& bd = blocks_[rank][idx];
        bd.n1w = n1w; bd.n1b = n1b; bd.n2w = n2w; bd.n2b = n2b;
        bd.qkv = qkv; bd.qkv_b = qkv_b;
        bd.proj = proj; bd.proj_b = proj_b;
        bd.fc1 = fc1; bd.fc1_b = fc1_b;
        bd.fc2 = fc2; bd.fc2_b = fc2_b;
    }

    void forward(void* x0_ptr, void* cos48_ptr, void* sin48_ptr, void* out0_ptr, uint32_t N) {
        cur_x0_ = x0_ptr;
        cur_cos48_ = cos48_ptr;
        cur_sin48_ = sin48_ptr;
        cur_out0_ = out0_ptr;
        cur_N_ = N;

        if (vit_tp_ == 2) {
            job_seq_.fetch_add(1, std::memory_order_release);
        }
        run_rank(0, rank0_ls_);
        bar_.wait(vit_tp_, rank0_ls_);
        aclrtSetDevice(0);
    }

private:
    void worker_loop() {
        aclrtSetDevice(1);
        uint64_t seen = 0;
        int ls = 0;
        while (true) {
            uint64_t cur = job_seq_.load(std::memory_order_acquire);
            while (cur == seen) {
                __asm__ __volatile__("yield" ::: "memory");
                cur = job_seq_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen = cur;
            run_rank(1, ls);
            bar_.wait(vit_tp_, ls);
        }
    }

    inline void allreduce_res_bias_ln(
        int rank, int& ls, uint32_t N, int& slot, void* bias, void* nw, void* nb, void* h_out)
    {
        auto& rw = rw_[rank];
        const size_t bytes = (size_t)N * hidden_ * 2;
        void* my_p = rw.partial[slot];
        if (vit_tp_ == 1) {
            vit_res_bias_layernorm_fused_do(
                rw.stream, rw.x_buf, my_p, nullptr, bias, nw, nb, h_out, N, hidden_, 1, 1e-6f);
            slot ^= 1;
            return;
        }
        aclrtSynchronizeStream(rw.stream);
        bar_.wait(vit_tp_, ls);
        int peer = rank ^ 1;
        aclrtMemcpyAsync(rw.p2p_recv, bytes, rw_[peer].partial[slot], bytes,
                         ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        vit_res_bias_layernorm_fused_do(
            rw.stream, rw.x_buf, my_p, rw.p2p_recv, bias, nw, nb, h_out, N, hidden_, 2, 1e-6f);
        slot ^= 1;
    }

    void run_rank(int rank, int& ls) {
        aclrtSetDevice(rank);
        auto& rw = rw_[rank];
        const uint32_t N = cur_N_;
        rw.ensure_N(N, hidden_, local_heads_, local_fc1_n_);

        const size_t hBytes = (size_t)N * hidden_ * 2;
        const size_t rBytes = (size_t)N * 48 * 2;
        aclrtMemcpyAsync(rw.x_buf, hBytes, cur_x0_, hBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        aclrtMemcpyAsync(rw.cos48_buf, rBytes, cur_cos48_, rBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        aclrtMemcpyAsync(rw.sin48_buf, rBytes, cur_sin48_, rBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);

        vit_fp32_layernorm_fused_do(
            rw.stream, rw.x_buf, blocks_[rank][0].n1w, blocks_[rank][0].n1b, rw.h_buf, N, hidden_, 1e-6f);

        int slot = 0;
        const uint32_t qkv_N = local_heads_ * 272;
        for (int i = 0; i < depth_; ++i) {
            const auto& bd = blocks_[rank][i];

            run_vit_mm_nd(rw, bd.qkv, rw.h_buf, rw.qkv_buf, N);
            fp16_add_bias_inplace_do(rw.stream, rw.qkv_buf, bd.qkv_b, N, qkv_N, 0);
            vit_flash_attn_fused_do(
                rw.stream, rw.qkv_buf, rw.cos48_buf, rw.sin48_buf,
                rw.ws_q, rw.ws_k, rw.ws_v, rw.attn_buf, N, local_heads_, scale_);
            run_vit_mm_nd(rw, bd.proj, rw.attn_buf, rw.partial[slot], N);
            allreduce_res_bias_ln(rank, ls, N, slot, bd.proj_b, bd.n2w, bd.n2b, rw.h_buf);

            run_vit_mm_nd(rw, bd.fc1, rw.h_buf, rw.fc1_buf, N);
            fp16_add_bias_inplace_do(rw.stream, rw.fc1_buf, bd.fc1_b, N, local_fc1_n_, 1);
            run_vit_mm_nd(rw, bd.fc2, rw.fc1_buf, rw.partial[slot], N);

            void* next_nw = (i + 1 < depth_) ? blocks_[rank][i + 1].n1w : mn_w_[rank];
            void* next_nb = (i + 1 < depth_) ? blocks_[rank][i + 1].n1b : mn_b_[rank];
            allreduce_res_bias_ln(rank, ls, N, slot, bd.fc2_b, next_nw, next_nb, rw.h_buf);
        }

        if (rank == 0) {
            aclrtMemcpyAsync(cur_out0_, hBytes, rw.h_buf, hBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rw.stream);
        }
        aclrtSynchronizeStream(rw.stream);
    }

    int vit_tp_;
    int depth_;
    uint32_t hidden_;
    uint32_t local_heads_;
    uint32_t local_fc1_n_;
    float scale_;

    VitRankWs rw_[2];
    std::vector<std::vector<VitBlockDesc>> blocks_;
    std::vector<void*> mn_w_;
    std::vector<void*> mn_b_;

    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_seq_{0};
    SpinBarrier bar_;
    int rank0_ls_ = 0;
    bool shutdown_done_ = false;

    void* cur_x0_ = nullptr;
    void* cur_cos48_ = nullptr;
    void* cur_sin48_ = nullptr;
    void* cur_out0_ = nullptr;
    uint32_t cur_N_ = 0;
};

} // namespace lumine_tp
