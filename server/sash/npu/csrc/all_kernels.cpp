// Unity translation unit for all Ascend C device kernels so CANN's kernel_operator.h
// (which defines a non-inline g_tilingKey symbol) is instantiated exactly once per fatobj.
#include "gdn_kernels.cpp"
#include "w8a8_kernels.cpp"
#include "fp16_gemm_kernels.cpp"
#include "flash_attn_kernels.cpp"
#include "gqa_flash_kernels.cpp"
#include "gdn_prefill_kernels.cpp"
#include "fused_small_ops.cpp"
