// PyTorch + torch_npu OpCommand bindings for Lumine2-Ascend custom Ascend C kernels (dav-c100).
//
// Enqueues every custom Ascend C kernel launch directly into torch_npu's async TaskQueue
// via at_npu::native::OpCommand::RunOpApi, guaranteeing strict FIFO stream ordering with
// surrounding PyTorch/aclnn ops without disabling TASK_QUEUE_ENABLE or adding host syncs.
//
// IMPORTANT LIFETIME RULE:
//   Never capture `at::Tensor` by value inside `RunOpApi` lambdas! torch_npu's circular
//   TaskQueue retains the std::function slot until overwritten (~4096 ops later), which would
//   pin gigabytes of dead temporary tensors in HBM. Always extract raw `data_ptr()` pointers
//   before enqueueing; single-stream FIFO TaskQueue + NPUCachingAllocator guarantees strict
//   execution ordering before any subsequent op can reuse freed storage on the same stream.

#include <cstdint>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" {

uint32_t w8a8_get_core_count();

void gdn_step_t4_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* A_log, uint8_t* dt_bias, uint8_t* a, uint8_t* b,
    uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* state, uint8_t* rec0, uint8_t* rec1, uint8_t* rec2, uint8_t* out,
    int32_t hv, int32_t ratio,
    int32_t a_t_stride, int32_t b_t_stride, int32_t q_t_stride, int32_t k_t_stride, int32_t v_t_stride,
    float scale);

void causal_conv1d_step_t4_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* conv_state, uint8_t* conv_buf,
    uint8_t* w0, uint8_t* w1, uint8_t* w2, uint8_t* w3, uint8_t* out,
    int32_t dim, int32_t qkv_t_stride);

void plain_rms_norm_gated_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* o, uint8_t* z, uint8_t* w, uint8_t* out,
    int32_t M, int32_t hv, int32_t z_tok_stride, float eps);

void swiglu_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* gu, uint8_t* out, int32_t M, int32_t H);

void w8a8_linear_optimal_do(
    void* stream,
    void* x_fp16, void* w_packed, void* w_scale, void* out_fp16,
    void* ws_a_packed, void* ws_x_scale_bcast,
    uint32_t M, uint32_t K, uint32_t N);

void vit_flash_attn_fused_do(
    void* stream,
    void* qkv_gm, void* cos48_gm, void* sin48_gm,
    void* ws_q_zz, void* ws_k_blk, void* ws_v_blk, void* out_gm,
    uint32_t N, uint32_t H, float scale);

void gqa_flash_decode_fused_do(
    void* stream,
    void* q_gm, void* k_cache, void* v_cache,
    void* ws_part_o, void* ws_part_m, void* ws_part_l, void* out_gm,
    uint32_t T, uint32_t kv_seq, uint32_t max_len, float scale);

void gqa_flash_prefill_fused_do(
    void* stream,
    void* q_gm, void* k_cache, void* v_cache, void* out_gm,
    uint32_t T, uint32_t kv_start, uint32_t max_len, float scale);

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

void gqa_qk_norm_rope_kvwrite_fused_do(
    void* stream,
    void* qkv, void* qn_p1, void* kn_p1, void* cos, void* sin,
    void* q_out, void* gate_out, void* k_cache, void* v_cache,
    uint32_t T, uint32_t kv_start, uint32_t max_len, float eps);

void swiglu_wide_fused_do(
    void* stream, void* gu, void* out, uint32_t M, uint32_t H);

void vit_gelu_tanh_fused_do(
    void* stream, void* x, void* out, uint64_t total_elems);

void vit_fp32_layernorm_fused_do(
    void* stream, void* x, void* w, void* b, void* out,
    uint32_t N, uint32_t D, float eps);

} // extern "C"

namespace {

int64_t get_ai_core_count() {
    return static_cast<int64_t>(w8a8_get_core_count());
}

void gdn_step_t4_op(
    const at::Tensor& A_log, const at::Tensor& dt_bias,
    const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& state, const at::Tensor& rec0, const at::Tensor& rec1, const at::Tensor& rec2,
    const at::Tensor& out,
    int64_t hv, int64_t ratio,
    int64_t a_stride, int64_t b_stride, int64_t q_stride, int64_t k_stride, int64_t v_stride,
    double scale)
{
    const auto dev_idx = v.device().index();
    const uint32_t block_dim = static_cast<uint32_t>(hv);
    auto* p_alog = static_cast<uint8_t*>(A_log.data_ptr());
    auto* p_dt = static_cast<uint8_t*>(dt_bias.data_ptr());
    auto* p_a = static_cast<uint8_t*>(a.data_ptr());
    auto* p_b = static_cast<uint8_t*>(b.data_ptr());
    auto* p_q = static_cast<uint8_t*>(q.data_ptr());
    auto* p_k = static_cast<uint8_t*>(k.data_ptr());
    auto* p_v = static_cast<uint8_t*>(v.data_ptr());
    auto* p_st = static_cast<uint8_t*>(state.data_ptr());
    auto* p_r0 = static_cast<uint8_t*>(rec0.data_ptr());
    auto* p_r1 = static_cast<uint8_t*>(rec1.data_ptr());
    auto* p_r2 = static_cast<uint8_t*>(rec2.data_ptr());
    auto* p_out = static_cast<uint8_t*>(out.data_ptr());
    const int32_t hv32 = static_cast<int32_t>(hv);
    const int32_t ratio32 = static_cast<int32_t>(ratio);
    const int32_t as32 = static_cast<int32_t>(a_stride);
    const int32_t bs32 = static_cast<int32_t>(b_stride);
    const int32_t qs32 = static_cast<int32_t>(q_stride);
    const int32_t ks32 = static_cast<int32_t>(k_stride);
    const int32_t vs32 = static_cast<int32_t>(v_stride);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGdnStepT4",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gdn_step_t4_fused_do(
                block_dim, stream,
                p_alog, p_dt, p_a, p_b, p_q, p_k, p_v, p_st, p_r0, p_r1, p_r2, p_out,
                hv32, ratio32, as32, bs32, qs32, ks32, vs32, scale_f);
            return 0;
        });
}

void causal_conv1d_step_t4_op(
    const at::Tensor& qkv, const at::Tensor& conv_state, const at::Tensor& conv_buf,
    const at::Tensor& w0, const at::Tensor& w1, const at::Tensor& w2, const at::Tensor& w3,
    const at::Tensor& out, int64_t dim, int64_t qkv_stride)
{
    const auto dev_idx = qkv.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t max_blks = static_cast<uint32_t>(dim / 16);
    const uint32_t block_dim = (max_blks < cores) ? max_blks : cores;
    auto* p_qkv = static_cast<uint8_t*>(qkv.data_ptr());
    auto* p_cs = static_cast<uint8_t*>(conv_state.data_ptr());
    auto* p_cb = static_cast<uint8_t*>(conv_buf.data_ptr());
    auto* p_w0 = static_cast<uint8_t*>(w0.data_ptr());
    auto* p_w1 = static_cast<uint8_t*>(w1.data_ptr());
    auto* p_w2 = static_cast<uint8_t*>(w2.data_ptr());
    auto* p_w3 = static_cast<uint8_t*>(w3.data_ptr());
    auto* p_out = static_cast<uint8_t*>(out.data_ptr());
    const int32_t dim32 = static_cast<int32_t>(dim);
    const int32_t stride32 = static_cast<int32_t>(qkv_stride);

    at_npu::native::OpCommand::RunOpApi(
        "LumineCausalConv1dStepT4",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            causal_conv1d_step_t4_fused_do(
                block_dim, stream, p_qkv, p_cs, p_cb, p_w0, p_w1, p_w2, p_w3, p_out, dim32, stride32);
            return 0;
        });
}

void plain_rms_norm_gated_op(
    const at::Tensor& o, const at::Tensor& z, const at::Tensor& w, const at::Tensor& out,
    int64_t M, int64_t hv, int64_t z_tok_stride, double eps)
{
    const auto dev_idx = o.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t block_dim = (static_cast<uint32_t>(M) < cores) ? static_cast<uint32_t>(M) : cores;
    auto* p_o = static_cast<uint8_t*>(o.data_ptr());
    auto* p_z = static_cast<uint8_t*>(z.data_ptr());
    auto* p_w = static_cast<uint8_t*>(w.data_ptr());
    auto* p_out = static_cast<uint8_t*>(out.data_ptr());
    const int32_t m32 = static_cast<int32_t>(M);
    const int32_t hv32 = static_cast<int32_t>(hv);
    const int32_t zs32 = static_cast<int32_t>(z_tok_stride);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LuminePlainRmsNormGated",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            plain_rms_norm_gated_fused_do(block_dim, stream, p_o, p_z, p_w, p_out, m32, hv32, zs32, eps_f);
            return 0;
        });
}

void swiglu_op(const at::Tensor& gu, const at::Tensor& out, int64_t M, int64_t H)
{
    const auto dev_idx = gu.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t tiles = static_cast<uint32_t>(M * ((H + 511) / 512));
    const uint32_t block_dim = (tiles < cores) ? tiles : cores;
    auto* p_gu = static_cast<uint8_t*>(gu.data_ptr());
    auto* p_out = static_cast<uint8_t*>(out.data_ptr());
    const int32_t m32 = static_cast<int32_t>(M);
    const int32_t h32 = static_cast<int32_t>(H);

    at_npu::native::OpCommand::RunOpApi(
        "LumineSwiGlu",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            swiglu_fused_do(block_dim, stream, p_gu, p_out, m32, h32);
            return 0;
        });
}

void w8a8_linear_op(
    const at::Tensor& x_fp16, const at::Tensor& w_packed, const at::Tensor& w_scale,
    const at::Tensor& out_fp16, const at::Tensor& ws_a_packed, const at::Tensor& ws_x_scale_bcast,
    int64_t M, int64_t K, int64_t N)
{
    const auto dev_idx = x_fp16.device().index();
    void* p_x = x_fp16.data_ptr();
    void* p_wp = w_packed.data_ptr();
    void* p_ws = w_scale.data_ptr();
    void* p_out = out_fp16.data_ptr();
    void* p_wsa = ws_a_packed.data_ptr();
    void* p_wsx = ws_x_scale_bcast.data_ptr();
    const uint32_t m32 = static_cast<uint32_t>(M);
    const uint32_t k32 = static_cast<uint32_t>(K);
    const uint32_t n32 = static_cast<uint32_t>(N);

    at_npu::native::OpCommand::RunOpApi(
        "LumineW8A8Linear",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            w8a8_linear_optimal_do(stream, p_x, p_wp, p_ws, p_out, p_wsa, p_wsx, m32, k32, n32);
            return 0;
        });
}

void vit_flash_attn_op(
    const at::Tensor& qkv, const at::Tensor& cos48, const at::Tensor& sin48,
    const at::Tensor& ws_q_zz, const at::Tensor& ws_k_blk, const at::Tensor& ws_v_blk,
    const at::Tensor& out, int64_t N, int64_t H, double scale)
{
    const auto dev_idx = qkv.device().index();
    void* p_qkv = qkv.data_ptr();
    void* p_c = cos48.data_ptr();
    void* p_s = sin48.data_ptr();
    void* p_wq = ws_q_zz.data_ptr();
    void* p_wk = ws_k_blk.data_ptr();
    void* p_wv = ws_v_blk.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t n32 = static_cast<uint32_t>(N);
    const uint32_t h32 = static_cast<uint32_t>(H);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineVitFlashAttn",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            vit_flash_attn_fused_do(stream, p_qkv, p_c, p_s, p_wq, p_wk, p_wv, p_out, n32, h32, scale_f);
            return 0;
        });
}

void gqa_flash_decode_op(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& ws_part_o, const at::Tensor& ws_part_m, const at::Tensor& ws_part_l,
    const at::Tensor& out, int64_t T, int64_t kv_seq, int64_t max_len, double scale)
{
    const auto dev_idx = q.device().index();
    void* p_q = q.data_ptr();
    void* p_kc = k_cache.data_ptr();
    void* p_vc = v_cache.data_ptr();
    void* p_po = ws_part_o.data_ptr();
    void* p_pm = ws_part_m.data_ptr();
    void* p_pl = ws_part_l.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t kvs32 = static_cast<uint32_t>(kv_seq);
    const uint32_t ml32 = static_cast<uint32_t>(max_len);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaFlashDecode",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_flash_decode_fused_do(stream, p_q, p_kc, p_vc, p_po, p_pm, p_pl, p_out, t32, kvs32, ml32, scale_f);
            return 0;
        });
}

void gqa_flash_prefill_op(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& out, int64_t T, int64_t kv_start, int64_t max_len, double scale)
{
    const auto dev_idx = q.device().index();
    void* p_q = q.data_ptr();
    void* p_kc = k_cache.data_ptr();
    void* p_vc = v_cache.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t kvs32 = static_cast<uint32_t>(kv_start);
    const uint32_t ml32 = static_cast<uint32_t>(max_len);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaFlashPrefill",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_flash_prefill_fused_do(stream, p_q, p_kc, p_vc, p_out, t32, kvs32, ml32, scale_f);
            return 0;
        });
}

void gdn_prefill_preproc_op(
    const at::Tensor& a_log, const at::Tensor& dt_bias,
    const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& qc16, const at::Tensor& kc16, const at::Tensor& vb16,
    const at::Tensor& kbg16, const at::Tensor& qge16, const at::Tensor& kdec16,
    const at::Tensor& gc, const at::Tensor& bc, const at::Tensor& gend_exp,
    int64_t T, int64_t H, int64_t HV, int64_t C, int64_t nc,
    int64_t a_stride, int64_t b_stride, int64_t q_stride, int64_t k_stride, int64_t v_stride,
    double scale)
{
    const auto dev_idx = v.device().index();
    void* p_alog = a_log.data_ptr();
    void* p_dt = dt_bias.data_ptr();
    void* p_a = a.data_ptr();
    void* p_b = b.data_ptr();
    void* p_q = q.data_ptr();
    void* p_k = k.data_ptr();
    void* p_v = v.data_ptr();
    void* p_qc = qc16.data_ptr();
    void* p_kc = kc16.data_ptr();
    void* p_vb = vb16.data_ptr();
    void* p_kbg = kbg16.data_ptr();
    void* p_qge = qge16.data_ptr();
    void* p_kdec = kdec16.data_ptr();
    void* p_gc = gc.data_ptr();
    void* p_bc = bc.data_ptr();
    void* p_ge = gend_exp.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t h32 = static_cast<uint32_t>(H);
    const uint32_t hv32 = static_cast<uint32_t>(HV);
    const uint32_t c32 = static_cast<uint32_t>(C);
    const uint32_t nc32 = static_cast<uint32_t>(nc);
    const uint32_t as32 = static_cast<uint32_t>(a_stride);
    const uint32_t bs32 = static_cast<uint32_t>(b_stride);
    const uint32_t qs32 = static_cast<uint32_t>(q_stride);
    const uint32_t ks32 = static_cast<uint32_t>(k_stride);
    const uint32_t vs32 = static_cast<uint32_t>(v_stride);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGdnPrefillPreproc",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gdn_prefill_preproc_fused_do(
                stream, p_alog, p_dt, p_a, p_b, p_q, p_k, p_v,
                p_qc, p_kc, p_vb, p_kbg, p_qge, p_kdec, p_gc, p_bc, p_ge,
                t32, h32, hv32, c32, nc32, as32, bs32, qs32, ks32, vs32, scale_f);
            return 0;
        });
}

void gdn_build_a_inv_op(
    const at::Tensor& kk_f16, const at::Tensor& qk_f16,
    const at::Tensor& gc, const at::Tensor& bc,
    const at::Tensor& t16_out, const at::Tensor& qk_attn_out,
    int64_t total_mats, int64_t C)
{
    const auto dev_idx = kk_f16.device().index();
    void* p_kk = kk_f16.data_ptr();
    void* p_qk = qk_f16.data_ptr();
    void* p_gc = gc.data_ptr();
    void* p_bc = bc.data_ptr();
    void* p_t16 = t16_out.data_ptr();
    void* p_qka = qk_attn_out.data_ptr();
    const uint32_t tm32 = static_cast<uint32_t>(total_mats);
    const uint32_t c32 = static_cast<uint32_t>(C);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGdnBuildAInv",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gdn_build_a_inv_fused_do(stream, p_kk, p_qk, p_gc, p_bc, p_t16, p_qka, tm32, c32);
            return 0;
        });
}

void gdn_prefill_wy_loop_op(
    const at::Tensor& u, const at::Tensor& w, const at::Tensor& qge,
    const at::Tensor& qk_attn, const at::Tensor& kdec, const at::Tensor& gend_exp,
    const at::Tensor& state, const at::Tensor& out,
    int64_t T, int64_t HV, int64_t C, int64_t nc)
{
    const auto dev_idx = state.device().index();
    void* p_u = u.data_ptr();
    void* p_w = w.data_ptr();
    void* p_qge = qge.data_ptr();
    void* p_qka = qk_attn.data_ptr();
    void* p_kdec = kdec.data_ptr();
    void* p_ge = gend_exp.data_ptr();
    void* p_st = state.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t hv32 = static_cast<uint32_t>(HV);
    const uint32_t c32 = static_cast<uint32_t>(C);
    const uint32_t nc32 = static_cast<uint32_t>(nc);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGdnPrefillWyLoop",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gdn_prefill_wy_loop_fused_do(
                stream, p_u, p_w, p_qge, p_qka, p_kdec, p_ge, p_st, p_out, t32, hv32, c32, nc32);
            return 0;
        });
}

void gqa_qk_norm_rope_kvwrite_op(
    const at::Tensor& qkv, const at::Tensor& qn_p1, const at::Tensor& kn_p1,
    const at::Tensor& cos, const at::Tensor& sin,
    const at::Tensor& q_out, const at::Tensor& gate_out,
    const at::Tensor& k_cache, const at::Tensor& v_cache,
    int64_t T, int64_t kv_start, int64_t max_len, double eps)
{
    const auto dev_idx = qkv.device().index();
    void* p_qkv = qkv.data_ptr();
    void* p_qn = qn_p1.data_ptr();
    void* p_kn = kn_p1.data_ptr();
    void* p_c = cos.data_ptr();
    void* p_s = sin.data_ptr();
    void* p_qo = q_out.data_ptr();
    void* p_go = gate_out.data_ptr();
    void* p_kc = k_cache.data_ptr();
    void* p_vc = v_cache.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t kvs32 = static_cast<uint32_t>(kv_start);
    const uint32_t ml32 = static_cast<uint32_t>(max_len);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaQkNormRopeKvWrite",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_qk_norm_rope_kvwrite_fused_do(
                stream, p_qkv, p_qn, p_kn, p_c, p_s, p_qo, p_go, p_kc, p_vc, t32, kvs32, ml32, eps_f);
            return 0;
        });
}

void swiglu_wide_op(const at::Tensor& gu, const at::Tensor& out, int64_t M, int64_t H)
{
    const auto dev_idx = gu.device().index();
    void* p_gu = gu.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t m32 = static_cast<uint32_t>(M);
    const uint32_t h32 = static_cast<uint32_t>(H);

    at_npu::native::OpCommand::RunOpApi(
        "LumineSwiGluWide",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            swiglu_wide_fused_do(stream, p_gu, p_out, m32, h32);
            return 0;
        });
}

void vit_gelu_tanh_op(const at::Tensor& x, const at::Tensor& out, int64_t total_elems)
{
    const auto dev_idx = x.device().index();
    void* p_x = x.data_ptr();
    void* p_out = out.data_ptr();
    const uint64_t n64 = static_cast<uint64_t>(total_elems);

    at_npu::native::OpCommand::RunOpApi(
        "LumineVitGeluTanh",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            vit_gelu_tanh_fused_do(stream, p_x, p_out, n64);
            return 0;
        });
}

void vit_fp32_layernorm_op(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& b, const at::Tensor& out,
    int64_t N, int64_t D, double eps)
{
    const auto dev_idx = x.device().index();
    void* p_x = x.data_ptr();
    void* p_w = w.data_ptr();
    void* p_b = b.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t n32 = static_cast<uint32_t>(N);
    const uint32_t d32 = static_cast<uint32_t>(D);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LumineVitFp32LayerNorm",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            vit_fp32_layernorm_fused_do(stream, p_x, p_w, p_b, p_out, n32, d32, eps_f);
            return 0;
        });
}

} // namespace

PYBIND11_MODULE(_lumine_ascendc, m) {
    m.doc() = "Lumine2-Ascend TaskQueue-safe Ascend C fused kernels (dav-c100)";
    m.def("get_ai_core_count", &get_ai_core_count);
    m.def("gdn_step_t4", &gdn_step_t4_op);
    m.def("causal_conv1d_step_t4", &causal_conv1d_step_t4_op);
    m.def("plain_rms_norm_gated", &plain_rms_norm_gated_op);
    m.def("swiglu", &swiglu_op);
    m.def("w8a8_linear", &w8a8_linear_op);
    m.def("vit_flash_attn", &vit_flash_attn_op);
    m.def("gqa_flash_decode", &gqa_flash_decode_op);
    m.def("gqa_flash_prefill", &gqa_flash_prefill_op);
    m.def("gdn_prefill_preproc", &gdn_prefill_preproc_op);
    m.def("gdn_build_a_inv", &gdn_build_a_inv_op);
    m.def("gdn_prefill_wy_loop", &gdn_prefill_wy_loop_op);
    m.def("gqa_qk_norm_rope_kvwrite", &gqa_qk_norm_rope_kvwrite_op);
    m.def("swiglu_wide", &swiglu_wide_op);
    m.def("vit_gelu_tanh", &vit_gelu_tanh_op);
    m.def("vit_fp32_layernorm", &vit_fp32_layernorm_op);
}
