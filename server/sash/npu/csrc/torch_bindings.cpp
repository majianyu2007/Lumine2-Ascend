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
#include "tp_engine.cpp"

extern "C" {

void vit_flash_attn_fused_do(
    void* stream,
    void* qkv_gm, void* cos48_gm, void* sin48_gm,
    void* ws_q_zz, void* ws_k_blk, void* ws_v_blk, void* out_gm,
    uint32_t N, uint32_t H, float scale);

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

void fp16_linear_op(
    const at::Tensor& x_fp16,
    const at::Tensor& w_packed,
    const at::Tensor& out_fp16,
    const at::Tensor& ws_a_packed,
    int64_t M,
    int64_t K,
    int64_t N)
{
    const auto dev_idx = x_fp16.device().index();
    void* p_x = x_fp16.data_ptr();
    void* p_wp = w_packed.data_ptr();
    void* p_out = out_fp16.data_ptr();
    void* p_wsa = ws_a_packed.data_ptr();
    const uint32_t m32 = static_cast<uint32_t>(M);
    const uint32_t k32 = static_cast<uint32_t>(K);
    const uint32_t n32 = static_cast<uint32_t>(N);

    at_npu::native::OpCommand::RunOpApi(
        "LumineFp16CubeLinear",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            fp16_linear_optimal_do(stream, p_x, p_wp, p_out, p_wsa, m32, k32, n32);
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
    const at::Tensor& out, int64_t T, int64_t kv_seq, int64_t max_len, double scale,
    int64_t kv_h, const c10::optional<at::Tensor>& gate)
{
    const auto dev_idx = q.device().index();
    void* p_q = q.data_ptr();
    void* p_kc = k_cache.data_ptr();
    void* p_vc = v_cache.data_ptr();
    void* p_po = ws_part_o.data_ptr();
    void* p_pm = ws_part_m.data_ptr();
    void* p_pl = ws_part_l.data_ptr();
    void* p_gate = gate.has_value() ? gate->data_ptr() : nullptr;
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t kvs32 = static_cast<uint32_t>(kv_seq);
    const uint32_t ml32 = static_cast<uint32_t>(max_len);
    const uint32_t kvh32 = static_cast<uint32_t>(kv_h);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaFlashDecode",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_flash_decode_fused_do(
                stream, p_q, p_kc, p_vc, p_po, p_pm, p_pl, p_gate, p_out, t32, kvs32, ml32, kvh32, scale_f);
            return 0;
        });
}

void gqa_flash_prefill_op(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& out, int64_t T, int64_t kv_start, int64_t max_len, double scale,
    int64_t kv_h, const c10::optional<at::Tensor>& gate)
{
    const auto dev_idx = q.device().index();
    void* p_q = q.data_ptr();
    void* p_kc = k_cache.data_ptr();
    void* p_vc = v_cache.data_ptr();
    void* p_gate = gate.has_value() ? gate->data_ptr() : nullptr;
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t kvs32 = static_cast<uint32_t>(kv_start);
    const uint32_t ml32 = static_cast<uint32_t>(max_len);
    const uint32_t kvh32 = static_cast<uint32_t>(kv_h);
    const float scale_f = static_cast<float>(scale);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaFlashPrefill",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_flash_prefill_fused_do(stream, p_q, p_kc, p_vc, p_gate, p_out, t32, kvs32, ml32, kvh32, scale_f);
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
    int64_t T, int64_t kv_start, int64_t max_len, double eps,
    int64_t q_h, int64_t kv_h)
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
    const uint32_t qh32 = static_cast<uint32_t>(q_h);
    const uint32_t kvh32 = static_cast<uint32_t>(kv_h);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGqaQkNormRopeKvWrite",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gqa_qk_norm_rope_kvwrite_fused_do(
                stream, p_qkv, p_qn, p_kn, p_c, p_s, p_qo, p_go, p_kc, p_vc,
                t32, kvs32, ml32, qh32, kvh32, eps_f);
            return 0;
        });
}

void causal_conv1d_prefill_silu_op(
    const at::Tensor& qkv, const at::Tensor& conv_state,
    const at::Tensor& w0, const at::Tensor& w1, const at::Tensor& w2, const at::Tensor& w3,
    const at::Tensor& out, int64_t T, int64_t dim, int64_t qkv_stride)
{
    const auto dev_idx = qkv.device().index();
    void* p_qkv = qkv.data_ptr();
    void* p_cs = conv_state.data_ptr();
    void* p_w0 = w0.data_ptr();
    void* p_w1 = w1.data_ptr();
    void* p_w2 = w2.data_ptr();
    void* p_w3 = w3.data_ptr();
    void* p_out = out.data_ptr();
    const uint32_t t32 = static_cast<uint32_t>(T);
    const uint32_t d32 = static_cast<uint32_t>(dim);
    const uint32_t s32 = static_cast<uint32_t>(qkv_stride);

    at_npu::native::OpCommand::RunOpApi(
        "LumineCausalConv1dPrefillSilu",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            causal_conv1d_prefill_silu_do(stream, p_qkv, p_cs, p_w0, p_w1, p_w2, p_w3, p_out, t32, d32, s32);
            return 0;
        });
}

void gemma_rms_norm_op(
    const at::Tensor& x, const at::Tensor& w_p1, const at::Tensor& out,
    int64_t M, int64_t D, double eps)
{
    const auto dev_idx = x.device().index();
    void* p_x = x.data_ptr();
    void* p_w = w_p1.data_ptr();
    void* p_o = out.data_ptr();
    const uint32_t m32 = static_cast<uint32_t>(M);
    const uint32_t d32 = static_cast<uint32_t>(D);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LumineGemmaRmsNorm",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            gemma_rms_norm_fused_do(stream, p_x, nullptr, nullptr, nullptr, nullptr, p_w, p_o, m32, d32, 0, eps_f);
            return 0;
        });
}

// Helper: unpack linear descriptor tuple (is_w8a8, is_nz, w_tensor, s_tensor_or_none, K, N)
static lumine_tp::LinearDesc make_linear_desc(
    bool is_w8a8, bool is_nz, const at::Tensor& w_t,
    const c10::optional<at::Tensor>& s_t, int64_t K, int64_t N)
{
    lumine_tp::LinearDesc d;
    d.is_w8a8 = is_w8a8;
    d.is_nz = is_nz;
    d.w_ptr = w_t.data_ptr();
    d.s_ptr = s_t.has_value() ? s_t->data_ptr() : nullptr;
    d.K = static_cast<uint32_t>(K);
    d.N = static_cast<uint32_t>(N);
    return d;
}

class PyTpEngine {
public:
    PyTpEngine(
        int64_t tp_size, int64_t n_layers, int64_t max_len, int64_t hidden,
        int64_t local_inter, int64_t local_q_heads, int64_t local_kv_heads,
        int64_t local_dn_k_heads, int64_t local_dn_v_heads, int64_t gdn_chunk_size)
        : tp_size_(static_cast<int>(tp_size)),
          eng_(static_cast<int>(tp_size), static_cast<int>(n_layers),
               static_cast<int>(max_len), static_cast<int>(hidden),
               static_cast<int>(local_inter), static_cast<int>(local_q_heads),
               static_cast<int>(local_kv_heads), static_cast<int>(local_dn_k_heads),
               static_cast<int>(local_dn_v_heads), static_cast<int>(gdn_chunk_size)) {}

    void set_final_norm(int64_t rank, const at::Tensor& norm_w) {
        eng_.set_final_norm(static_cast<int>(rank), norm_w.data_ptr());
    }

    void set_layer_gqa(
        int64_t rank, int64_t layer_idx,
        const at::Tensor& norm1, const at::Tensor& norm2,
        bool qkv_w8, bool qkv_nz, const at::Tensor& qkv_w, const c10::optional<at::Tensor>& qkv_s, int64_t qkv_k, int64_t qkv_n,
        bool o_w8, bool o_nz, const at::Tensor& o_w, const c10::optional<at::Tensor>& o_s, int64_t o_k, int64_t o_n,
        const at::Tensor& qn, const at::Tensor& kn,
        const at::Tensor& kc, const at::Tensor& vc)
    {
        eng_.set_layer_gqa(
            static_cast<int>(rank), static_cast<int>(layer_idx),
            norm1.data_ptr(), norm2.data_ptr(),
            make_linear_desc(qkv_w8, qkv_nz, qkv_w, qkv_s, qkv_k, qkv_n),
            make_linear_desc(o_w8, o_nz, o_w, o_s, o_k, o_n),
            qn.data_ptr(), kn.data_ptr(), kc.data_ptr(), vc.data_ptr());
    }

    void set_layer_gdn(
        int64_t rank, int64_t layer_idx,
        const at::Tensor& norm1, const at::Tensor& norm2,
        bool in_w8, bool in_nz, const at::Tensor& in_w, const c10::optional<at::Tensor>& in_s, int64_t in_k, int64_t in_n,
        int64_t iqkv, int64_t iz, int64_t ib_pad, int64_t in_stride,
        bool out_w8, bool out_nz, const at::Tensor& out_w, const c10::optional<at::Tensor>& out_s, int64_t out_k, int64_t out_n,
        const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& normw,
        const at::Tensor& w0, const at::Tensor& w1, const at::Tensor& w2, const at::Tensor& w3,
        const at::Tensor& conv_state, const at::Tensor& rec_state,
        const at::Tensor& rec0, const at::Tensor& rec1, const at::Tensor& rec2, const at::Tensor& conv_buf)
    {
        eng_.set_layer_gdn(
            static_cast<int>(rank), static_cast<int>(layer_idx),
            norm1.data_ptr(), norm2.data_ptr(),
            make_linear_desc(in_w8, in_nz, in_w, in_s, in_k, in_n),
            static_cast<uint32_t>(iqkv), static_cast<uint32_t>(iz),
            static_cast<uint32_t>(ib_pad), static_cast<uint32_t>(in_stride),
            make_linear_desc(out_w8, out_nz, out_w, out_s, out_k, out_n),
            A_log.data_ptr(), dt_bias.data_ptr(), normw.data_ptr(),
            w0.data_ptr(), w1.data_ptr(), w2.data_ptr(), w3.data_ptr(),
            conv_state.data_ptr(), rec_state.data_ptr(),
            rec0.data_ptr(), rec1.data_ptr(), rec2.data_ptr(), conv_buf.data_ptr());
    }

    void set_layer_mlp(
        int64_t rank, int64_t layer_idx,
        bool gu_w8, bool gu_nz, const at::Tensor& gu_w, const c10::optional<at::Tensor>& gu_s, int64_t gu_k, int64_t gu_n,
        bool dn_w8, bool dn_nz, const at::Tensor& dn_w, const c10::optional<at::Tensor>& dn_s, int64_t dn_k, int64_t dn_n)
    {
        eng_.set_layer_mlp(
            static_cast<int>(rank), static_cast<int>(layer_idx),
            make_linear_desc(gu_w8, gu_nz, gu_w, gu_s, gu_k, gu_n),
            make_linear_desc(dn_w8, dn_nz, dn_w, dn_s, dn_k, dn_n));
    }

    void forward(
        const at::Tensor& x0, const at::Tensor& cos0, const at::Tensor& sin0, const at::Tensor& out0,
        int64_t T, int64_t kv_pos, bool is_decode, bool return_normed)
    {
        void* p_x = x0.data_ptr();
        void* p_c = cos0.data_ptr();
        void* p_s = sin0.data_ptr();
        void* p_o = out0.data_ptr();
        // Drain torch_npu TaskQueue on npu:0 so caller inputs are visible to pure-ACL TpEngine
        c10_npu::getCurrentNPUStream(0).synchronize();
        {
            py::gil_scoped_release nogil;
            eng_.forward(
                p_x, p_c, p_s, p_o,
                static_cast<uint32_t>(T), static_cast<uint32_t>(kv_pos),
                is_decode, return_normed);
        }
    }

    void restore_slot(int64_t slot_idx) {
        py::gil_scoped_release nogil;
        eng_.restore_slot(static_cast<int>(slot_idx));
    }

    void reset_gdn() {
        py::gil_scoped_release nogil;
        eng_.reset_gdn();
    }

    void save_gdn_bank(int64_t bank) {
        py::gil_scoped_release nogil;
        eng_.save_gdn_bank(static_cast<int>(bank));
    }

    void load_gdn_bank(int64_t bank) {
        py::gil_scoped_release nogil;
        eng_.load_gdn_bank(static_cast<int>(bank));
    }

    void evict_kv(
        int64_t offset, int64_t evict_count, int64_t seq,
        const c10::optional<at::Tensor>& cos_f32, const c10::optional<at::Tensor>& sin_f32)
    {
        void* p_c = cos_f32.has_value() ? cos_f32->data_ptr() : nullptr;
        void* p_s = sin_f32.has_value() ? sin_f32->data_ptr() : nullptr;
        if (p_c != nullptr) {
            c10_npu::getCurrentNPUStream(0).synchronize();
        }
        {
            py::gil_scoped_release nogil;
            eng_.evict_kv(
                static_cast<uint32_t>(offset), static_cast<uint32_t>(evict_count),
                static_cast<uint32_t>(seq), p_c, p_s);
        }
    }

    void shutdown() {
        eng_.shutdown();
    }

private:
    int tp_size_;
    lumine_tp::TpEngine eng_;
};

class PyVitTpEngine {
public:
    PyVitTpEngine(int64_t vit_tp, int64_t depth, int64_t hidden, int64_t local_heads, int64_t local_fc1_n, double scale)
        : vit_tp_(static_cast<int>(vit_tp)),
          eng_(static_cast<int>(vit_tp), static_cast<int>(depth), static_cast<int>(hidden),
               static_cast<int>(local_heads), static_cast<int>(local_fc1_n), static_cast<float>(scale)) {}

    void set_merger_norm(int64_t rank, const at::Tensor& w, const at::Tensor& b) {
        eng_.set_merger_norm(static_cast<int>(rank), w.data_ptr(), b.data_ptr());
    }

    void set_block(
        int64_t rank, int64_t idx,
        const at::Tensor& n1w, const at::Tensor& n1b, const at::Tensor& n2w, const at::Tensor& n2b,
        bool qkv_cube, const at::Tensor& qkv_w, int64_t qkv_k, int64_t qkv_n, const at::Tensor& qkv_b,
        bool proj_cube, const at::Tensor& proj_w, int64_t proj_k, int64_t proj_n, const at::Tensor& proj_b,
        bool fc1_cube, const at::Tensor& fc1_w, int64_t fc1_k, int64_t fc1_n, const at::Tensor& fc1_b,
        bool fc2_cube, const at::Tensor& fc2_w, int64_t fc2_k, int64_t fc2_n, const at::Tensor& fc2_b)
    {
        eng_.set_block(
            static_cast<int>(rank), static_cast<int>(idx),
            n1w.data_ptr(), n1b.data_ptr(), n2w.data_ptr(), n2b.data_ptr(),
            make_linear_desc(false, qkv_cube, qkv_w, c10::nullopt, qkv_k, qkv_n), qkv_b.data_ptr(),
            make_linear_desc(false, proj_cube, proj_w, c10::nullopt, proj_k, proj_n), proj_b.data_ptr(),
            make_linear_desc(false, fc1_cube, fc1_w, c10::nullopt, fc1_k, fc1_n), fc1_b.data_ptr(),
            make_linear_desc(false, fc2_cube, fc2_w, c10::nullopt, fc2_k, fc2_n), fc2_b.data_ptr());
    }

    void forward(
        const at::Tensor& x0, const at::Tensor& cos48, const at::Tensor& sin48,
        const at::Tensor& out0, int64_t N)
    {
        void* p_x = x0.data_ptr();
        void* p_c = cos48.data_ptr();
        void* p_s = sin48.data_ptr();
        void* p_o = out0.data_ptr();
        c10_npu::getCurrentNPUStream(0).synchronize();
        {
            py::gil_scoped_release nogil;
            eng_.forward(p_x, p_c, p_s, p_o, static_cast<uint32_t>(N));
        }
    }

    void shutdown() { eng_.shutdown(); }

private:
    int vit_tp_;
    lumine_tp::VitTpEngine eng_;
};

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
    m.doc() = "Lumine2-Ascend TaskQueue-safe Ascend C fused kernels + Multi-NPU P2P TP Engine (dav-c100)";
    m.def("get_ai_core_count", &get_ai_core_count);
    m.def("gdn_step_t4", &gdn_step_t4_op);
    m.def("causal_conv1d_step_t4", &causal_conv1d_step_t4_op);
    m.def("causal_conv1d_prefill_silu", &causal_conv1d_prefill_silu_op);
    m.def("gemma_rms_norm", &gemma_rms_norm_op);
    m.def("plain_rms_norm_gated", &plain_rms_norm_gated_op);
    m.def("swiglu", &swiglu_op);
    m.def("w8a8_linear", &w8a8_linear_op);
    m.def("fp16_linear", &fp16_linear_op);
    m.def("vit_flash_attn", &vit_flash_attn_op);
    m.def("gqa_flash_decode", &gqa_flash_decode_op,
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("ws_part_o"), py::arg("ws_part_m"), py::arg("ws_part_l"),
          py::arg("out"), py::arg("T"), py::arg("kv_seq"), py::arg("max_len"), py::arg("scale"),
          py::arg("kv_h") = 4, py::arg("gate") = c10::nullopt);
    m.def("gqa_flash_prefill", &gqa_flash_prefill_op,
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("out"), py::arg("T"), py::arg("kv_start"), py::arg("max_len"), py::arg("scale"),
          py::arg("kv_h") = 4, py::arg("gate") = c10::nullopt);
    m.def("gdn_prefill_preproc", &gdn_prefill_preproc_op);
    m.def("gdn_build_a_inv", &gdn_build_a_inv_op);
    m.def("gdn_prefill_wy_loop", &gdn_prefill_wy_loop_op);
    m.def("gqa_qk_norm_rope_kvwrite", &gqa_qk_norm_rope_kvwrite_op,
          py::arg("qkv"), py::arg("qn_p1"), py::arg("kn_p1"), py::arg("cos"), py::arg("sin"),
          py::arg("q_out"), py::arg("gate_out"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("T"), py::arg("kv_start"), py::arg("max_len"), py::arg("eps"),
          py::arg("q_h") = 16, py::arg("kv_h") = 4);
    m.def("swiglu_wide", &swiglu_wide_op);
    m.def("vit_gelu_tanh", &vit_gelu_tanh_op);
    m.def("vit_fp32_layernorm", &vit_fp32_layernorm_op);

    py::class_<PyTpEngine>(m, "TpEngine")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>())
        .def("set_final_norm", &PyTpEngine::set_final_norm)
        .def("set_layer_gqa", &PyTpEngine::set_layer_gqa)
        .def("set_layer_gdn", &PyTpEngine::set_layer_gdn)
        .def("set_layer_mlp", &PyTpEngine::set_layer_mlp)
        .def("forward", &PyTpEngine::forward)
        .def("restore_slot", &PyTpEngine::restore_slot)
        .def("reset_gdn", &PyTpEngine::reset_gdn)
        .def("save_gdn_bank", &PyTpEngine::save_gdn_bank)
        .def("load_gdn_bank", &PyTpEngine::load_gdn_bank)
        .def("evict_kv", &PyTpEngine::evict_kv)
        .def("shutdown", &PyTpEngine::shutdown);

    py::class_<PyVitTpEngine>(m, "VitTpEngine")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, double>())
        .def("set_merger_norm", &PyVitTpEngine::set_merger_norm)
        .def("set_block", &PyVitTpEngine::set_block)
        .def("forward", &PyVitTpEngine::forward)
        .def("shutdown", &PyVitTpEngine::shutdown);
}
