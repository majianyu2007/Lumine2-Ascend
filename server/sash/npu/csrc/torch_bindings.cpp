// PyTorch + torch_npu OpCommand bindings for Lumine2-Ascend custom Ascend C kernels (dav-c100).
//
// Enqueues every custom Ascend C kernel launch directly into torch_npu's async TaskQueue
// via at_npu::native::OpCommand::RunOpApi, guaranteeing strict FIFO stream ordering with
// surrounding PyTorch/aclnn ops without disabling TASK_QUEUE_ENABLE or adding host syncs.

#include <cstdint>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" {

uint32_t w8a8_get_core_count();

void gdn_step_t4_fused_do(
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
    float scale);

void causal_conv1d_step_t4_fused_do(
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
    int32_t qkv_t_stride);

void plain_rms_norm_gated_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* o,
    uint8_t* z,
    uint8_t* w,
    uint8_t* out,
    int32_t M,
    int32_t hv,
    int32_t z_tok_stride,
    float eps);

void swiglu_fused_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* gu,
    uint8_t* out,
    int32_t M,
    int32_t H);

void w8a8_linear_optimal_do(
    void* stream,
    void* x_fp16,
    void* w_packed,
    void* w_scale,
    void* out_fp16,
    void* ws_a_packed,
    void* ws_x_scale_bcast,
    uint32_t M,
    uint32_t K,
    uint32_t N);

} // extern "C"

namespace {

int64_t get_ai_core_count() {
    return static_cast<int64_t>(w8a8_get_core_count());
}

void gdn_step_t4_op(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& state,
    const at::Tensor& rec0,
    const at::Tensor& rec1,
    const at::Tensor& rec2,
    const at::Tensor& out,
    int64_t hv,
    int64_t ratio,
    int64_t a_stride,
    int64_t b_stride,
    int64_t q_stride,
    int64_t k_stride,
    int64_t v_stride,
    double scale)
{
    const auto dev_idx = v.device().index();
    const uint32_t block_dim = static_cast<uint32_t>(hv);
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
                static_cast<uint8_t*>(A_log.data_ptr()),
                static_cast<uint8_t*>(dt_bias.data_ptr()),
                static_cast<uint8_t*>(a.data_ptr()),
                static_cast<uint8_t*>(b.data_ptr()),
                static_cast<uint8_t*>(q.data_ptr()),
                static_cast<uint8_t*>(k.data_ptr()),
                static_cast<uint8_t*>(v.data_ptr()),
                static_cast<uint8_t*>(state.data_ptr()),
                static_cast<uint8_t*>(rec0.data_ptr()),
                static_cast<uint8_t*>(rec1.data_ptr()),
                static_cast<uint8_t*>(rec2.data_ptr()),
                static_cast<uint8_t*>(out.data_ptr()),
                hv32, ratio32, as32, bs32, qs32, ks32, vs32, scale_f);
            return 0;
        });
}

void causal_conv1d_step_t4_op(
    const at::Tensor& qkv,
    const at::Tensor& conv_state,
    const at::Tensor& conv_buf,
    const at::Tensor& w0,
    const at::Tensor& w1,
    const at::Tensor& w2,
    const at::Tensor& w3,
    const at::Tensor& out,
    int64_t dim,
    int64_t qkv_stride)
{
    const auto dev_idx = qkv.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t max_blks = static_cast<uint32_t>(dim / 16);
    const uint32_t block_dim = (max_blks < cores) ? max_blks : cores;
    const int32_t dim32 = static_cast<int32_t>(dim);
    const int32_t stride32 = static_cast<int32_t>(qkv_stride);

    at_npu::native::OpCommand::RunOpApi(
        "LumineCausalConv1dStepT4",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            causal_conv1d_step_t4_fused_do(
                block_dim, stream,
                static_cast<uint8_t*>(qkv.data_ptr()),
                static_cast<uint8_t*>(conv_state.data_ptr()),
                static_cast<uint8_t*>(conv_buf.data_ptr()),
                static_cast<uint8_t*>(w0.data_ptr()),
                static_cast<uint8_t*>(w1.data_ptr()),
                static_cast<uint8_t*>(w2.data_ptr()),
                static_cast<uint8_t*>(w3.data_ptr()),
                static_cast<uint8_t*>(out.data_ptr()),
                dim32, stride32);
            return 0;
        });
}

void plain_rms_norm_gated_op(
    const at::Tensor& o,
    const at::Tensor& z,
    const at::Tensor& w,
    const at::Tensor& out,
    int64_t M,
    int64_t hv,
    int64_t z_tok_stride,
    double eps)
{
    const auto dev_idx = o.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t block_dim = (static_cast<uint32_t>(M) < cores) ? static_cast<uint32_t>(M) : cores;
    const int32_t m32 = static_cast<int32_t>(M);
    const int32_t hv32 = static_cast<int32_t>(hv);
    const int32_t zs32 = static_cast<int32_t>(z_tok_stride);
    const float eps_f = static_cast<float>(eps);

    at_npu::native::OpCommand::RunOpApi(
        "LuminePlainRmsNormGated",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            plain_rms_norm_gated_fused_do(
                block_dim, stream,
                static_cast<uint8_t*>(o.data_ptr()),
                static_cast<uint8_t*>(z.data_ptr()),
                static_cast<uint8_t*>(w.data_ptr()),
                static_cast<uint8_t*>(out.data_ptr()),
                m32, hv32, zs32, eps_f);
            return 0;
        });
}

void swiglu_op(
    const at::Tensor& gu,
    const at::Tensor& out,
    int64_t M,
    int64_t H)
{
    const auto dev_idx = gu.device().index();
    const uint32_t cores = w8a8_get_core_count();
    const uint32_t tiles = static_cast<uint32_t>(M * ((H + 511) / 512));
    const uint32_t block_dim = (tiles < cores) ? tiles : cores;
    const int32_t m32 = static_cast<int32_t>(M);
    const int32_t h32 = static_cast<int32_t>(H);

    at_npu::native::OpCommand::RunOpApi(
        "LumineSwiGlu",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            swiglu_fused_do(
                block_dim, stream,
                static_cast<uint8_t*>(gu.data_ptr()),
                static_cast<uint8_t*>(out.data_ptr()),
                m32, h32);
            return 0;
        });
}

void w8a8_linear_op(
    const at::Tensor& x_fp16,
    const at::Tensor& w_packed,
    const at::Tensor& w_scale,
    const at::Tensor& out_fp16,
    const at::Tensor& ws_a_packed,
    const at::Tensor& ws_x_scale_bcast,
    int64_t M,
    int64_t K,
    int64_t N)
{
    const auto dev_idx = x_fp16.device().index();
    const uint32_t m32 = static_cast<uint32_t>(M);
    const uint32_t k32 = static_cast<uint32_t>(K);
    const uint32_t n32 = static_cast<uint32_t>(N);

    at_npu::native::OpCommand::RunOpApi(
        "LumineW8A8Linear",
        [=]() -> int {
            void* stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
            w8a8_linear_optimal_do(
                stream,
                x_fp16.data_ptr(),
                w_packed.data_ptr(),
                w_scale.data_ptr(),
                out_fp16.data_ptr(),
                ws_a_packed.data_ptr(),
                ws_x_scale_bcast.data_ptr(),
                m32, k32, n32);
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
}
