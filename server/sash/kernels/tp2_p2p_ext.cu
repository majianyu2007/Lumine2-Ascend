/*
 * SM90 NV12 Fused P2P TP2 CUDA Extension
 *
 * Implements zero-overhead NVLink P2P IPC memory management, CUDA-Graph-safe
 * lock-free monotonic sys-scope barriers, and single-pass fused kernels:
 *   1. tp2_splitk_p2p_add_rms_norm_fp8   (Split-K reduce + NVLink P2P AllReduce
 *                                         + residual add + GemmaRMSNorm + row FP8)
 *   2. tp2_splitk_p2p_add_rms_norm_bf16  (final layer Split-K + P2P + GemmaRMSNorm -> BF16)
 *   3. tp2_p2p_allreduce_bf16            (chunked BF16 AllReduce for prefill / MTP / ViT)
 *   4. tp2_p2p_allreduce_scaled_bf16     (scaled raw BF16 AllReduce for ViT _scaled_mm)
 *   5. tp2_p2p_gather_half_bf16          (predicated/unconditional Rank 1 -> Rank 0 vocab gather)
 *   6. tp2_p2p_gather_draft_f32          (predicated Rank 1 -> Rank 0 reasoning draft scatter)
 *   7. tp2_p2p_bcast_i64                 (8-byte Rank 0 -> Rank 1 token broadcast)
 *   8. tp2_p2p_sync_consensus            (52-byte Rank 0 -> Rank 1 verify consensus packet)
 */
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +      \
                               ":" + std::to_string(__LINE__) + ": " +         \
                               cudaGetErrorString(err__));                     \
    }                                                                          \
  } while (0)

namespace {

constexpr int kMaxChunkRows = 2048;
constexpr int kMaxFlagCols = 2048;

// System-scope PTX fence and release/acquire/relaxed helpers for formal
// cross-GPU NVLink coherence under the Hopper PTX Memory Consistency Model.
__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" : : : "memory");
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

// System-scoped relaxed stores for writing peer P2P buffers across NVLink.
__device__ __forceinline__ void st_relaxed_sys_u4(uint4* ptr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_f4(float4* ptr, float4 v) {
  asm volatile("st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_f32(float* ptr, float v) {
  asm volatile("st.relaxed.sys.global.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_i32(int32_t* ptr, int32_t v) {
  asm volatile("st.relaxed.sys.global.s32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

// System-scoped relaxed loads for reading peer-written local HBM/L2 buffers.
__device__ __forceinline__ uint4 ld_relaxed_sys_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ int32_t ld_relaxed_sys_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float ld_relaxed_sys_f32(const float* ptr) {
  float v;
  asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
  float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
}

// -----------------------------------------------------------------------------
// 1. Fused Split-K Reduce + NVLink P2P AllReduce + Residual + GemmaRMSNorm -> FP8
//    Grid: (M,), Block: (512,) for D = 4096 (8 elems / thread, 16-byte uint4 P2P).
//    Runs on the dedicated `decode` channel (M <= 4, flag_stride = 4, D = 4096).
// -----------------------------------------------------------------------------
template <int SPLIT_K, bool OUTPUT_FP8, bool STRICT_FENCE>
__global__ void tp2_splitk_p2p_add_rms_norm_kernel(
    const float* __restrict__ part,
    const float* __restrict__ ws,
    __nv_bfloat16* __restrict__ x_io,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_bfloat16* __restrict__ local_recv_base,   // [2, recv_row_stride, D]
    __nv_bfloat16* __restrict__ peer_recv_base,    // [2, recv_row_stride, D] (IPC)
    uint64_t* __restrict__ local_flags_base,       // [2, flag_stride]
    uint64_t* __restrict__ peer_flags_base,        // [2, flag_stride] (IPC)
    uint64_t* __restrict__ local_row_seq,          // [flag_stride]
    int M,
    int D,
    int recv_row_stride,
    int flag_stride,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..511
  const int col0 = tid * 8;
  const bool valid = (col0 < D);

  // Step 1: Load & sum SPLIT_K partial outputs, scale by ws, pack 8 BF16 values.
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (valid) {
    const int64_t row_off = static_cast<int64_t>(row) * D + col0;
    const int64_t split_stride = static_cast<int64_t>(M) * D;
#pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) {
      float4 a0 = *reinterpret_cast<const float4*>(part + k * split_stride + row_off);
      float4 a1 = *reinterpret_cast<const float4*>(part + k * split_stride + row_off + 4);
      acc[0] += a0.x;
      acc[1] += a0.y;
      acc[2] += a0.z;
      acc[3] += a0.w;
      acc[4] += a1.x;
      acc[5] += a1.y;
      acc[6] += a1.z;
      acc[7] += a1.w;
    }
    float4 w0 = *reinterpret_cast<const float4*>(ws + col0);
    float4 w1 = *reinterpret_cast<const float4*>(ws + col0 + 4);
    acc[0] *= w0.x;
    acc[1] *= w0.y;
    acc[2] *= w0.z;
    acc[3] *= w0.w;
    acc[4] *= w1.x;
    acc[5] *= w1.y;
    acc[6] *= w1.z;
    acc[7] *= w1.w;
  }

  // Step 2: Determine monotonic ping-pong slot on thread 0 and broadcast via smem.
  __shared__ uint64_t s_seq;
  if (tid == 0) {
    uint64_t next_s = local_row_seq[row] + 1ULL;
    local_row_seq[row] = next_s;
    s_seq = next_s;
  }
  __syncthreads();
  const uint64_t seq = s_seq;
  const int slot = static_cast<int>(seq & 1ULL);

  // Convert local partial to BF16 and push over NVLink with .sys scope to peer's recv slot.
  __nv_bfloat16 local_bf[8];
  if (valid) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      local_bf[j] = __float2bfloat16(acc[j]);
    }
    const int64_t dst_off =
        (static_cast<int64_t>(slot) * recv_row_stride + row) * D + col0;
    st_relaxed_sys_u4(
        reinterpret_cast<uint4*>(peer_recv_base + dst_off),
        *reinterpret_cast<const uint4*>(local_bf));
  }

  // Step 3: CTA barrier -> (optional sys fence) + release to peer flag -> acquire-spin on local flag.
  __syncthreads();
  if (tid == 0) {
    const int flag_idx = slot * flag_stride + row;
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
    st_release_sys_u64(peer_flags_base + flag_idx, seq);
    while (ld_acquire_sys_u64(local_flags_base + flag_idx) < seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
  }
  __syncthreads();

  // Step 4: Read peer partial via .sys-scoped relaxed load, add local + residual x, store x.
  float xf[8];
  float sq_sum = 0.f;
  if (valid) {
    const int64_t src_off =
        (static_cast<int64_t>(slot) * recv_row_stride + row) * D + col0;
    uint4 peer_raw = ld_relaxed_sys_u4(reinterpret_cast<const uint4*>(local_recv_base + src_off));
    const __nv_bfloat16* peer_bf = reinterpret_cast<const __nv_bfloat16*>(&peer_raw);

    const int64_t x_off = static_cast<int64_t>(row) * D + col0;
    uint4 x_raw = *reinterpret_cast<const uint4*>(x_io + x_off);
    const __nv_bfloat16* x_bf = reinterpret_cast<const __nv_bfloat16*>(&x_raw);

    __nv_bfloat16 nx_bf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float r_tot = __bfloat162float(local_bf[j]) + __bfloat162float(peer_bf[j]);
      float nx_f = __bfloat162float(x_bf[j]) + r_tot;
      nx_bf[j] = __float2bfloat16(nx_f);
      float x_round = __bfloat162float(nx_bf[j]);
      xf[j] = x_round;
      sq_sum += x_round * x_round;
    }
    *reinterpret_cast<uint4*>(x_io + x_off) = *reinterpret_cast<const uint4*>(nx_bf);
  }

  // Step 5: Block-wide RMS reduction (512 threads = 16 warps).
  __shared__ float s_warp[16];
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  sq_sum = warp_reduce_sum(sq_sum);
  if (lane_id == 0) {
    s_warp[warp_id] = sq_sum;
  }
  __syncthreads();
  float total_sq = 0.f;
  if (warp_id == 0) {
    total_sq = (lane_id < 16) ? s_warp[lane_id] : 0.f;
    total_sq = warp_reduce_sum(total_sq);
    if (lane_id == 0) {
      s_warp[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
  }
  __syncthreads();
  const float rms_inv = s_warp[0];

  // Step 6: Apply GemmaRMSNorm weight (1 + norm_w) and either quantize row FP8 or emit BF16.
  float y[8];
  float local_amax = 0.f;
  if (valid) {
    uint4 nw_raw = *reinterpret_cast<const uint4*>(norm_w + col0);
    const __nv_bfloat16* nw_bf = reinterpret_cast<const __nv_bfloat16*>(&nw_raw);
    if constexpr (OUTPUT_FP8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 xn = __float2bfloat16(xf[j] * rms_inv);
        __nv_bfloat16 gw = __float2bfloat16(1.0f + __bfloat162float(nw_bf[j]));
        float yv = __bfloat162float(__hmul(xn, gw));
        y[j] = yv;
        local_amax = fmaxf(local_amax, fabsf(yv));
      }
    } else {
      __nv_bfloat16 out_v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 xn = __float2bfloat16(xf[j] * rms_inv);
        __nv_bfloat16 gw = __float2bfloat16(1.0f + __bfloat162float(nw_bf[j]));
        out_v[j] = __hmul(xn, gw);
      }
      const int64_t o_off = static_cast<int64_t>(row) * D + col0;
      *reinterpret_cast<uint4*>(out_bf16 + o_off) = *reinterpret_cast<const uint4*>(out_v);
    }
  }

  if constexpr (OUTPUT_FP8) {
    local_amax = warp_reduce_max(local_amax);
    if (lane_id == 0) {
      s_warp[warp_id] = local_amax;
    }
    __syncthreads();
    if (warp_id == 0) {
      float am = (lane_id < 16) ? s_warp[lane_id] : 0.f;
      am = warp_reduce_max(am);
      if (lane_id == 0) {
        float sc = fmaxf(am / 448.0f, 1e-12f);
        s_warp[0] = sc;
        out_scale[row] = sc;
      }
    }
    __syncthreads();
    const float inv_scale = 1.0f / s_warp[0];
    if (valid) {
      uint8_t q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = f32_to_e4m3_sat(y[j] * inv_scale);
      }
      const int64_t o_off = static_cast<int64_t>(row) * D + col0;
      *reinterpret_cast<uint2*>(out_fp8 + o_off) = *reinterpret_cast<const uint2*>(q);
    }
  }
}

// -----------------------------------------------------------------------------
// 2. General Chunked BF16 P2P AllReduce (in-place on x[M, D], D % 8 == 0)
//    Used with isolated channels (`mtp`, `decode`, or `bulk` for Prefill/ViT).
//    Uses fixed `recv_d_stride` (4096) so D=1152 (ViT) and D=4096 (Prefill)
//    never alias across ping-pong slots.
// -----------------------------------------------------------------------------
template <bool STRICT_FENCE>
__global__ void tp2_p2p_allreduce_bf16_chunk_kernel(
    __nv_bfloat16* __restrict__ x_io,
    __nv_bfloat16* __restrict__ local_recv_base,
    __nv_bfloat16* __restrict__ peer_recv_base,
    uint64_t* __restrict__ local_flags_base,
    uint64_t* __restrict__ peer_flags_base,
    uint64_t* __restrict__ local_row_seq,
    int row_offset,
    int chunk_rows,
    int D,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride) {
  const int r = blockIdx.x;  // 0 .. chunk_rows - 1
  if (r >= chunk_rows) return;
  const int tid = threadIdx.x;
  const int global_row = row_offset + r;

  __shared__ uint64_t s_seq;
  if (tid == 0) {
    uint64_t next_s = local_row_seq[r] + 1ULL;
    local_row_seq[r] = next_s;
    s_seq = next_s;
  }
  __syncthreads();
  const uint64_t seq = s_seq;
  const int slot = static_cast<int>(seq & 1ULL);

  const int n_vec = D >> 3;  // D / 8 (each uint4 holds 8 bf16)
  const int64_t x_row_base = static_cast<int64_t>(global_row) * D;
  const int64_t recv_row_base =
      (static_cast<int64_t>(slot) * recv_row_stride + r) * recv_d_stride;

  // Push local row over NVLink with .sys scope to peer recv slot.
  for (int v = tid; v < n_vec; v += blockDim.x) {
    uint4 val = *reinterpret_cast<const uint4*>(x_io + x_row_base + (v << 3));
    st_relaxed_sys_u4(reinterpret_cast<uint4*>(peer_recv_base + recv_row_base + (v << 3)), val);
  }

  __syncthreads();
  if (tid == 0) {
    const int flag_idx = slot * flag_stride + r;
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
    st_release_sys_u64(peer_flags_base + flag_idx, seq);
    while (ld_acquire_sys_u64(local_flags_base + flag_idx) < seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
  }
  __syncthreads();

  // Read peer row via .sys-scoped relaxed load and add to local row in-place.
  for (int v = tid; v < n_vec; v += blockDim.x) {
    const int col = v << 3;
    uint4 loc_raw = *reinterpret_cast<const uint4*>(x_io + x_row_base + col);
    uint4 peer_raw = ld_relaxed_sys_u4(reinterpret_cast<const uint4*>(local_recv_base + recv_row_base + col));
    const __nv_bfloat16* lb = reinterpret_cast<const __nv_bfloat16*>(&loc_raw);
    const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&peer_raw);
    __nv_bfloat16 out_b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out_b[j] = __float2bfloat16(__bfloat162float(lb[j]) + __bfloat162float(pb[j]));
    }
    *reinterpret_cast<uint4*>(x_io + x_row_base + col) = *reinterpret_cast<const uint4*>(out_b);
  }
}

// -----------------------------------------------------------------------------
// 2b. Fused Prefill Scaled-FP32 -> BF16 P2P AllReduce + Residual Add +
//     Gemma RMSNorm + Row-Wise FP8 E4M3 Quantization (1-shot on `bulk` channel)
//     Replaces 3 kernels (fp8_epilogue_scale + p2p_allreduce_bf16 +
//     fused_add_rms_norm_fp8) across 63/64 prefill residual boundaries.
// -----------------------------------------------------------------------------
template <bool STRICT_FENCE>
__global__ void tp2_p2p_scaled_allreduce_add_rms_norm_fp8_chunk_kernel(
    const float* __restrict__ raw_f32,          // [M, D]
    const float* __restrict__ scale_a,          // [M]
    const float* __restrict__ scale_b,          // [D]
    __nv_bfloat16* __restrict__ x_io,           // [M, D] (updated in-place)
    const __nv_bfloat16* __restrict__ norm_w,   // [D]
    uint8_t* __restrict__ out_fp8,              // [M, D]
    float* __restrict__ out_scale,              // [M]
    __nv_bfloat16* __restrict__ local_recv_base,
    __nv_bfloat16* __restrict__ peer_recv_base,
    uint64_t* __restrict__ local_flags_base,
    uint64_t* __restrict__ peer_flags_base,
    uint64_t* __restrict__ local_row_seq,
    int row_offset,
    int chunk_rows,
    int D,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride,
    float eps) {
  const int r = blockIdx.x;
  if (r >= chunk_rows) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int global_row = row_offset + r;

  __shared__ uint64_t s_seq;
  __shared__ float s_warp[16];

  if (tid == 0) {
    uint64_t next_s = local_row_seq[r] + 1ULL;
    local_row_seq[r] = next_s;
    s_seq = next_s;
  }
  __syncthreads();
  const uint64_t seq = s_seq;
  const int slot = static_cast<int>(seq & 1ULL);

  const int col0 = tid << 3;
  const bool valid = (col0 < D);
  const int64_t row_base = static_cast<int64_t>(global_row) * D;
  const int64_t recv_row_base =
      (static_cast<int64_t>(slot) * recv_row_stride + r) * recv_d_stride;

  __nv_bfloat16 loc_bf[8];
  if (valid) {
    const float sa_val = scale_a[global_row];
    const float4 r0 = *reinterpret_cast<const float4*>(raw_f32 + row_base + col0);
    const float4 r1 = *reinterpret_cast<const float4*>(raw_f32 + row_base + col0 + 4);
    const float4 sb0 = *reinterpret_cast<const float4*>(scale_b + col0);
    const float4 sb1 = *reinterpret_cast<const float4*>(scale_b + col0 + 4);
    loc_bf[0] = __float2bfloat16(r0.x * sa_val * sb0.x);
    loc_bf[1] = __float2bfloat16(r0.y * sa_val * sb0.y);
    loc_bf[2] = __float2bfloat16(r0.z * sa_val * sb0.z);
    loc_bf[3] = __float2bfloat16(r0.w * sa_val * sb0.w);
    loc_bf[4] = __float2bfloat16(r1.x * sa_val * sb1.x);
    loc_bf[5] = __float2bfloat16(r1.y * sa_val * sb1.y);
    loc_bf[6] = __float2bfloat16(r1.z * sa_val * sb1.z);
    loc_bf[7] = __float2bfloat16(r1.w * sa_val * sb1.w);
    st_relaxed_sys_u4(
        reinterpret_cast<uint4*>(peer_recv_base + recv_row_base + col0),
        *reinterpret_cast<const uint4*>(loc_bf));
  }

  __syncthreads();
  if (tid == 0) {
    const int flag_idx = slot * flag_stride + r;
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
    st_release_sys_u64(peer_flags_base + flag_idx, seq);
    while (ld_acquire_sys_u64(local_flags_base + flag_idx) < seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
    if constexpr (STRICT_FENCE) {
      fence_acq_rel_sys();
    }
  }
  __syncthreads();

  float xf[8];
  float local_sq = 0.0f;
  if (valid) {
    uint4 peer_raw = ld_relaxed_sys_u4(
        reinterpret_cast<const uint4*>(local_recv_base + recv_row_base + col0));
    const __nv_bfloat16* peer_bf = reinterpret_cast<const __nv_bfloat16*>(&peer_raw);
    uint4 x_raw = *reinterpret_cast<const uint4*>(x_io + row_base + col0);
    const __nv_bfloat16* x_bf = reinterpret_cast<const __nv_bfloat16*>(&x_raw);
    __nv_bfloat16 x_new_bf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      __nv_bfloat16 sum_bf = __float2bfloat16(__bfloat162float(loc_bf[j]) + __bfloat162float(peer_bf[j]));
      float xv = __bfloat162float(x_bf[j]) + __bfloat162float(sum_bf);
      x_new_bf[j] = __float2bfloat16(xv);
      float xq = __bfloat162float(x_new_bf[j]);
      xf[j] = xq;
      local_sq += xq * xq;
    }
    *reinterpret_cast<uint4*>(x_io + row_base + col0) = *reinterpret_cast<const uint4*>(x_new_bf);
  }

  local_sq = warp_reduce_sum(local_sq);
  if (lane_id == 0) s_warp[warp_id] = local_sq;
  __syncthreads();
  if (warp_id == 0) {
    float s = (lane_id < 16) ? s_warp[lane_id] : 0.0f;
    s = warp_reduce_sum(s);
    if (lane_id == 0) {
      s_warp[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
  }
  __syncthreads();
  const float rms_inv = s_warp[0];

  float y[8];
  float local_amax = 0.0f;
  if (valid) {
    uint4 nw_raw = *reinterpret_cast<const uint4*>(norm_w + col0);
    const __nv_bfloat16* nw_bf = reinterpret_cast<const __nv_bfloat16*>(&nw_raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      __nv_bfloat16 xn = __float2bfloat16(xf[j] * rms_inv);
      __nv_bfloat16 gw = __float2bfloat16(1.0f + __bfloat162float(nw_bf[j]));
      float yv = __bfloat162float(__hmul(xn, gw));
      y[j] = yv;
      local_amax = fmaxf(local_amax, fabsf(yv));
    }
  }

  local_amax = warp_reduce_max(local_amax);
  if (lane_id == 0) s_warp[warp_id] = local_amax;
  __syncthreads();
  if (warp_id == 0) {
    float am = (lane_id < 16) ? s_warp[lane_id] : 0.0f;
    am = warp_reduce_max(am);
    if (lane_id == 0) {
      float sc = fmaxf(am / 448.0f, 1e-12f);
      s_warp[0] = sc;
      out_scale[global_row] = sc;
    }
  }
  __syncthreads();
  const float inv_scale = 1.0f / s_warp[0];
  if (valid) {
    uint8_t q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q[j] = f32_to_e4m3_sat(y[j] * inv_scale);
    }
    *reinterpret_cast<uint2*>(out_fp8 + row_base + col0) = *reinterpret_cast<const uint2*>(q);
  }
}

// -----------------------------------------------------------------------------
// 2c. Chunked BF16 P2P Broadcast (Rank 0 -> Rank 1 on `bulk` channel)
//     Both ranks advance `local_row_seq[r]` in lockstep and synchronize via
//     `flags[slot][r]` so slot reuse with AllReduce/ScaledNorm is 100% race-free.
// -----------------------------------------------------------------------------
template <bool STRICT_FENCE>
__global__ void tp2_p2p_bcast_bf16_chunk_kernel(
    int rank,
    __nv_bfloat16* __restrict__ x_io,
    __nv_bfloat16* __restrict__ local_recv_base,
    __nv_bfloat16* __restrict__ peer_recv_base,
    uint64_t* __restrict__ local_flags_base,
    uint64_t* __restrict__ peer_flags_base,
    uint64_t* __restrict__ local_row_seq,
    int row_offset,
    int chunk_rows,
    int D,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride) {
  const int r = blockIdx.x;
  if (r >= chunk_rows) return;
  const int tid = threadIdx.x;
  const int global_row = row_offset + r;

  __shared__ uint64_t s_seq;
  if (tid == 0) {
    uint64_t next_s = local_row_seq[r] + 1ULL;
    local_row_seq[r] = next_s;
    s_seq = next_s;
  }
  __syncthreads();
  const uint64_t seq = s_seq;
  const int slot = static_cast<int>(seq & 1ULL);
  const int flag_idx = slot * flag_stride + r;

  const int n_vec = D >> 3;
  const int64_t x_row_base = static_cast<int64_t>(global_row) * D;
  const int64_t recv_row_base =
      (static_cast<int64_t>(slot) * recv_row_stride + r) * recv_d_stride;

  if (rank == 0) {
    for (int v = tid; v < n_vec; v += blockDim.x) {
      uint4 val = *reinterpret_cast<const uint4*>(x_io + x_row_base + (v << 3));
      st_relaxed_sys_u4(reinterpret_cast<uint4*>(peer_recv_base + recv_row_base + (v << 3)), val);
    }
    __syncthreads();
    if (tid == 0) {
      if constexpr (STRICT_FENCE) {
        fence_acq_rel_sys();
      }
      st_release_sys_u64(peer_flags_base + flag_idx, seq);
      // Wait for Rank 1 consumption ack so ping-pong slot is safe for next call.
      while (ld_acquire_sys_u64(local_flags_base + flag_idx) < seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(20);
#endif
      }
    }
  } else {
    if (tid == 0) {
      while (ld_acquire_sys_u64(local_flags_base + flag_idx) < seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(20);
#endif
      }
      if constexpr (STRICT_FENCE) {
        fence_acq_rel_sys();
      }
    }
    __syncthreads();
    for (int v = tid; v < n_vec; v += blockDim.x) {
      uint4 peer_raw = ld_relaxed_sys_u4(
          reinterpret_cast<const uint4*>(local_recv_base + recv_row_base + (v << 3)));
      *reinterpret_cast<uint4*>(x_io + x_row_base + (v << 3)) = peer_raw;
    }
    __syncthreads();
    if (tid == 0) {
      if constexpr (STRICT_FENCE) {
        fence_acq_rel_sys();
      }
      st_release_sys_u64(peer_flags_base + flag_idx, seq);
    }
  }
}

// -----------------------------------------------------------------------------
// 3. Predicated / Unconditional Vocab Half Gather (Rank 1 -> Rank 0, BF16)
//    Target shape: out[M, 2 * V_HALF], Rank 1 sends its [M, V_HALF] directly
//    into Rank 0's out[:, V_HALF:].
//    Uses dedicated ctrl channel 1 (single CTA or multi-CTA with channel barrier).
// -----------------------------------------------------------------------------
__global__ void tp2_p2p_gather_half_bf16_push_kernel(
    const __nv_bfloat16* __restrict__ src_half,  // [M, V_HALF] (Rank 1)
    __nv_bfloat16* __restrict__ peer_dst_buf,    // [2, 4 * V_HALF] (Rank 0 IPC)
    uint64_t* __restrict__ peer_ctrl_flags,      // [2, 8] (Rank 0 IPC)
    uint64_t* __restrict__ local_ctrl_seq,       // [8]
    const bool* __restrict__ pred_flag,          // nullptr or device bool
    int M,
    int V_HALF,
    int max_elems_per_slot,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  // Read current seq (grid-wide barrier done via 1-CTA signal kernel below,
  // or single-grid copy when launched with a fixed CTA count).
  const uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  const int slot = static_cast<int>(seq & 1ULL);
  const int total_vec = (M * V_HALF) >> 3;
  __nv_bfloat16* dst = peer_dst_buf + static_cast<int64_t>(slot) * max_elems_per_slot;
  for (int i = tid; i < total_vec; i += stride) {
    uint4 val = *reinterpret_cast<const uint4*>(src_half + (i << 3));
    st_relaxed_sys_u4(reinterpret_cast<uint4*>(dst + (i << 3)), val);
  }
}

// Wait for receiver to have finished consuming `slot` from two steps ago (s - 2).
// In normal inference this is an immediate L2 hit; in tight standalone loops it
// guarantees zero ping-pong overwrite races.
__global__ void tp2_p2p_ctrl_wait_ack_kernel(
    const uint64_t* __restrict__ local_ack_flags,
    const uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  uint64_t next_s = local_ctrl_seq[ch_idx] + 1ULL;
  if (next_s >= 3ULL) {
    int slot = static_cast<int>(next_s & 1ULL);
    uint64_t need = next_s - 2ULL;
    while (ld_acquire_sys_u64(local_ack_flags + slot * 8 + ch_idx) < need) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
    fence_acq_rel_sys();
  }
}

__global__ void tp2_p2p_ctrl_signal_kernel(
    uint64_t* __restrict__ peer_ctrl_flags,
    uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  fence_acq_rel_sys();
  st_release_sys_u64(peer_ctrl_flags + slot * 8 + ch_idx, seq);
}

__global__ void tp2_p2p_ctrl_ack_kernel(
    uint64_t* __restrict__ peer_ack_flags,
    const uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  uint64_t seq = local_ctrl_seq[ch_idx];
  int slot = static_cast<int>(seq & 1ULL);
  fence_acq_rel_sys();
  st_release_sys_u64(peer_ack_flags + slot * 8 + ch_idx, seq);
}

__global__ void tp2_p2p_ctrl_wait_kernel(
    const uint64_t* __restrict__ local_ctrl_flags,
    uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  while (ld_acquire_sys_u64(local_ctrl_flags + slot * 8 + ch_idx) < seq) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(20);
#endif
  }
  fence_acq_rel_sys();
}

__global__ void tp2_p2p_gather_half_bf16_unpack_kernel(
    const __nv_bfloat16* __restrict__ local_recv_buf,  // [2, 4 * V_HALF]
    __nv_bfloat16* __restrict__ dst_full,              // [M, 2 * V_HALF]
    const uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int M,
    int V_HALF,
    int max_elems_per_slot,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint64_t seq = local_ctrl_seq[ch_idx];
  const int slot = static_cast<int>(seq & 1ULL);
  const __nv_bfloat16* src = local_recv_buf + static_cast<int64_t>(slot) * max_elems_per_slot;
  const int vec_per_row = V_HALF >> 3;
  const int total_vec = M * vec_per_row;
  const int full_v = V_HALF * 2;
  for (int idx = tid; idx < total_vec; idx += stride) {
    int r = idx / vec_per_row;
    int v = idx - r * vec_per_row;
    uint4 val = ld_relaxed_sys_u4(reinterpret_cast<const uint4*>(src + (idx << 3)));
    *reinterpret_cast<uint4*>(dst_full + static_cast<int64_t>(r) * full_v + V_HALF + (v << 3)) = val;
  }
}

// -----------------------------------------------------------------------------
// 4. Predicated Draft Logits Gather+Scatter (Rank 1 -> Rank 0, FP32)
//    Rank 1 pushes [K_HALF] FP32 (128 KB) to Rank 0; Rank 0 scatters into out[peer_ids].
// -----------------------------------------------------------------------------
__global__ void tp2_p2p_push_draft_f32_kernel(
    const float* __restrict__ src_compact,       // [K_HALF]
    float* __restrict__ peer_draft_buf,          // [2, max_k] (Rank 0 IPC)
    const uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int K_HALF,
    int max_k,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  const int slot = static_cast<int>(seq & 1ULL);
  float* dst = peer_draft_buf + static_cast<int64_t>(slot) * max_k;
  const int n4 = K_HALF >> 2;
  for (int i = tid; i < n4; i += stride) {
    float4 val = *reinterpret_cast<const float4*>(src_compact + (i << 2));
    st_relaxed_sys_f4(reinterpret_cast<float4*>(dst + (i << 2)), val);
  }
  for (int i = (n4 << 2) + tid; i < K_HALF; i += stride) {
    st_relaxed_sys_f32(dst + i, src_compact[i]);
  }
}

__global__ void tp2_p2p_scatter_draft_f32_kernel(
    const float* __restrict__ local_draft_buf,
    const int64_t* __restrict__ peer_ids,
    float* __restrict__ out_vocab,               // [V]
    const uint64_t* __restrict__ local_ctrl_seq,
    const bool* __restrict__ pred_flag,
    int K_HALF,
    int max_k,
    int ch_idx) {
  if (pred_flag != nullptr && !(*pred_flag)) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint64_t seq = local_ctrl_seq[ch_idx];
  const int slot = static_cast<int>(seq & 1ULL);
  const float* src = local_draft_buf + static_cast<int64_t>(slot) * max_k;
  for (int i = tid; i < K_HALF; i += stride) {
    int64_t col = peer_ids[i];
    out_vocab[col] = ld_relaxed_sys_f32(src + i);
  }
}

// -----------------------------------------------------------------------------
// 5. 1-CTA Broadcast i64 scalar (Rank 0 -> Rank 1, e.g. d1 / d2 / d0)
// -----------------------------------------------------------------------------
template <bool STRICT_FENCE>
__global__ void tp2_p2p_bcast_i64_send_kernel(
    const int64_t* __restrict__ src,
    int64_t* __restrict__ peer_ctrl_buf,     // [2, 64] (Rank 1 IPC)
    uint64_t* __restrict__ peer_ctrl_flags,  // [2, 8]
    const uint64_t* __restrict__ local_ack_flags,
    uint64_t* __restrict__ local_ctrl_seq,   // [8]
    int ch_idx) {
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  if (seq >= 3ULL) {
    uint64_t need = seq - 2ULL;
    while (ld_acquire_sys_u64(local_ack_flags + slot * 8 + ch_idx) < need) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
  }
  st_relaxed_sys_u64(
      reinterpret_cast<uint64_t*>(peer_ctrl_buf + slot * 64),
      static_cast<uint64_t>(*src));
  if constexpr (STRICT_FENCE) {
    fence_acq_rel_sys();
  }
  st_release_sys_u64(peer_ctrl_flags + slot * 8 + ch_idx, seq);
}

template <bool STRICT_FENCE>
__global__ void tp2_p2p_bcast_i64_recv_kernel(
    int64_t* __restrict__ dst,
    const int64_t* __restrict__ local_ctrl_buf,
    const uint64_t* __restrict__ local_ctrl_flags,
    uint64_t* __restrict__ peer_ack_flags,
    uint64_t* __restrict__ local_ctrl_seq,
    int ch_idx) {
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  while (ld_acquire_sys_u64(local_ctrl_flags + slot * 8 + ch_idx) < seq) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(20);
#endif
  }
  *dst = static_cast<int64_t>(
      ld_relaxed_sys_u64(reinterpret_cast<const uint64_t*>(local_ctrl_buf + slot * 64)));
  if constexpr (STRICT_FENCE) {
    fence_acq_rel_sys();
  }
  st_release_sys_u64(peer_ack_flags + slot * 8 + ch_idx, seq);
}

// -----------------------------------------------------------------------------
// 6. 1-CTA Verify Consensus Broadcast (Rank 0 -> Rank 1, 13 int32 values = 52 B)
//    Layout: [accepts(3), sampled(4), drafts(3), phase(1), grammar_state(1), invalid_commit(1)]
// -----------------------------------------------------------------------------
template <bool STRICT_FENCE>
__global__ void tp2_p2p_consensus_send_kernel(
    const int32_t* __restrict__ accepts,
    const int32_t* __restrict__ sampled,
    const int64_t* __restrict__ drafts,
    const int8_t* __restrict__ phase,
    const int32_t* __restrict__ gram_state,
    const int8_t* __restrict__ gram_invalid,
    int32_t* __restrict__ peer_ctrl_i32,     // [2, 128] (Rank 1 IPC)
    uint64_t* __restrict__ peer_ctrl_flags,  // [2, 8]
    const uint64_t* __restrict__ local_ack_flags,
    uint64_t* __restrict__ local_ctrl_seq,   // [8]
    bool has_grammar,
    int ch_idx) {
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  if (seq >= 3ULL) {
    uint64_t need = seq - 2ULL;
    while (ld_acquire_sys_u64(local_ack_flags + slot * 8 + ch_idx) < need) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(20);
#endif
    }
  }
  int32_t* out = peer_ctrl_i32 + slot * 128;
  st_relaxed_sys_i32(out + 0, accepts[0]);
  st_relaxed_sys_i32(out + 1, accepts[1]);
  st_relaxed_sys_i32(out + 2, accepts[2]);
  st_relaxed_sys_i32(out + 3, sampled[0]);
  st_relaxed_sys_i32(out + 4, sampled[1]);
  st_relaxed_sys_i32(out + 5, sampled[2]);
  st_relaxed_sys_i32(out + 6, sampled[3]);
  st_relaxed_sys_i32(out + 7, static_cast<int32_t>(drafts[0]));
  st_relaxed_sys_i32(out + 8, static_cast<int32_t>(drafts[1]));
  st_relaxed_sys_i32(out + 9, static_cast<int32_t>(drafts[2]));
  st_relaxed_sys_i32(out + 10, static_cast<int32_t>(phase[0]));
  st_relaxed_sys_i32(out + 11, has_grammar ? gram_state[0] : 0);
  st_relaxed_sys_i32(out + 12, has_grammar ? static_cast<int32_t>(gram_invalid[0]) : 0);
  if constexpr (STRICT_FENCE) {
    fence_acq_rel_sys();
  }
  st_release_sys_u64(peer_ctrl_flags + slot * 8 + ch_idx, seq);
}

template <bool STRICT_FENCE>
__global__ void tp2_p2p_consensus_recv_kernel(
    int32_t* __restrict__ accepts,
    int32_t* __restrict__ sampled,
    int64_t* __restrict__ drafts,
    int8_t* __restrict__ phase,
    int32_t* __restrict__ gram_state,
    int8_t* __restrict__ gram_invalid,
    const int32_t* __restrict__ local_ctrl_i32,
    const uint64_t* __restrict__ local_ctrl_flags,
    uint64_t* __restrict__ peer_ack_flags,
    uint64_t* __restrict__ local_ctrl_seq,
    bool has_grammar,
    int ch_idx) {
  uint64_t seq = local_ctrl_seq[ch_idx] + 1ULL;
  local_ctrl_seq[ch_idx] = seq;
  int slot = static_cast<int>(seq & 1ULL);
  while (ld_acquire_sys_u64(local_ctrl_flags + slot * 8 + ch_idx) < seq) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(20);
#endif
  }
  const int32_t* in = local_ctrl_i32 + slot * 128;
  accepts[0] = ld_relaxed_sys_i32(in + 0);
  accepts[1] = ld_relaxed_sys_i32(in + 1);
  accepts[2] = ld_relaxed_sys_i32(in + 2);
  sampled[0] = ld_relaxed_sys_i32(in + 3);
  sampled[1] = ld_relaxed_sys_i32(in + 4);
  sampled[2] = ld_relaxed_sys_i32(in + 5);
  sampled[3] = ld_relaxed_sys_i32(in + 6);
  drafts[0] = static_cast<int64_t>(ld_relaxed_sys_i32(in + 7));
  drafts[1] = static_cast<int64_t>(ld_relaxed_sys_i32(in + 8));
  drafts[2] = static_cast<int64_t>(ld_relaxed_sys_i32(in + 9));
  phase[0] = static_cast<int8_t>(ld_relaxed_sys_i32(in + 10));
  if (has_grammar) {
    gram_state[0] = ld_relaxed_sys_i32(in + 11);
    gram_invalid[0] = static_cast<int8_t>(ld_relaxed_sys_i32(in + 12));
  }
  if constexpr (STRICT_FENCE) {
    fence_acq_rel_sys();
  }
  st_release_sys_u64(peer_ack_flags + slot * 8 + ch_idx, seq);
}

}  // namespace

// -----------------------------------------------------------------------------
// IPC Slab Management (raw cudaMalloc -> offset 0 guaranteed for cudaIpcGetMemHandle)
// -----------------------------------------------------------------------------
int64_t alloc_raw_device(int64_t nbytes) {
  void* ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(nbytes)));
  CUDA_CHECK(cudaMemset(ptr, 0, static_cast<size_t>(nbytes)));
  CUDA_CHECK(cudaDeviceSynchronize());
  return reinterpret_cast<int64_t>(ptr);
}

void free_raw_device(int64_t ptr_int) {
  if (ptr_int != 0) {
    cudaFree(reinterpret_cast<void*>(ptr_int));
  }
}

py::bytes get_ipc_handle(int64_t ptr_int) {
  cudaIpcMemHandle_t handle;
  CUDA_CHECK(cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(ptr_int)));
  return py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

int64_t open_ipc_handle(const std::string& handle_bytes) {
  if (handle_bytes.size() != sizeof(cudaIpcMemHandle_t)) {
    throw std::runtime_error("Invalid cudaIpcMemHandle size");
  }
  cudaIpcMemHandle_t handle;
  std::memcpy(&handle, handle_bytes.data(), sizeof(handle));
  void* ptr = nullptr;
  CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr_int) {
  if (ptr_int != 0) {
    cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr_int));
  }
}

bool enable_peer_access(int peer_device) {
  int current_dev = 0;
  CUDA_CHECK(cudaGetDevice(&current_dev));
  int can_access = 0;
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, current_dev, peer_device));
  if (!can_access) return false;
  cudaError_t err = cudaDeviceEnablePeerAccess(peer_device, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();  // clear sticky error
    return true;
  }
  CUDA_CHECK(err);
  return true;
}

int64_t host_register_mapped(int64_t host_ptr, int64_t nbytes) {
  void* hptr = reinterpret_cast<void*>(host_ptr);
  CUDA_CHECK(cudaHostRegister(
      hptr, static_cast<size_t>(nbytes),
      cudaHostRegisterMapped | cudaHostRegisterPortable));
  void* dptr = nullptr;
  CUDA_CHECK(cudaHostGetDevicePointer(&dptr, hptr, 0));
  return reinterpret_cast<int64_t>(dptr);
}

void host_unregister(int64_t host_ptr) {
  if (host_ptr != 0) {
    cudaError_t err = cudaHostUnregister(reinterpret_cast<void*>(host_ptr));
    if (err != cudaSuccess) {
      cudaGetLastError();  // clear sticky error during teardown
    }
  }
}

// -----------------------------------------------------------------------------
// Python-callable Kernel Launchers
// -----------------------------------------------------------------------------
void launch_splitk_p2p_add_rms_norm_fp8(
    torch::Tensor part,
    torch::Tensor ws,
    torch::Tensor x_io,
    torch::Tensor norm_w,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    int64_t local_recv_ptr,
    int64_t peer_recv_ptr,
    int64_t local_flags_ptr,
    int64_t peer_flags_ptr,
    int64_t local_row_seq_ptr,
    int split_k,
    int recv_row_stride,
    int flag_stride,
    double eps,
    bool strict_fence) {
  const int M = static_cast<int>(x_io.numel() / x_io.size(-1));
  const int D = static_cast<int>(x_io.size(-1));
  TORCH_CHECK(D == 4096, "tp2_splitk_p2p_add_rms_norm_fp8 requires D=4096");
  TORCH_CHECK(M <= flag_stride && M <= recv_row_stride, "M exceeds channel capacity");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define DISPATCH_SK(SK)                                                          \
  case SK:                                                                       \
    if (strict_fence) {                                                          \
      tp2_splitk_p2p_add_rms_norm_kernel<SK, true, true><<<M, 512, 0, stream>>>( \
          part.data_ptr<float>(), ws.data_ptr<float>(),                          \
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),                     \
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),             \
          reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),                        \
          out_scale.data_ptr<float>(), nullptr,                                  \
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),                      \
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),                       \
          reinterpret_cast<uint64_t*>(local_flags_ptr),                          \
          reinterpret_cast<uint64_t*>(peer_flags_ptr),                           \
          reinterpret_cast<uint64_t*>(local_row_seq_ptr), M, D,                  \
          recv_row_stride, flag_stride, static_cast<float>(eps));                \
    } else {                                                                     \
      tp2_splitk_p2p_add_rms_norm_kernel<SK, true, false><<<M, 512, 0, stream>>>(\
          part.data_ptr<float>(), ws.data_ptr<float>(),                          \
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),                     \
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),             \
          reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),                        \
          out_scale.data_ptr<float>(), nullptr,                                  \
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),                      \
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),                       \
          reinterpret_cast<uint64_t*>(local_flags_ptr),                          \
          reinterpret_cast<uint64_t*>(peer_flags_ptr),                           \
          reinterpret_cast<uint64_t*>(local_row_seq_ptr), M, D,                  \
          recv_row_stride, flag_stride, static_cast<float>(eps));                \
    }                                                                            \
    break;

  switch (split_k) {
    DISPATCH_SK(1);
    DISPATCH_SK(2);
    DISPATCH_SK(4);
    DISPATCH_SK(8);
    default:
      TORCH_CHECK(false, "Unsupported SPLIT_K: ", split_k);
  }
#undef DISPATCH_SK
}

void launch_splitk_p2p_add_rms_norm_bf16(
    torch::Tensor part,
    torch::Tensor ws,
    torch::Tensor x_io,
    torch::Tensor norm_w,
    torch::Tensor out_bf16,
    int64_t local_recv_ptr,
    int64_t peer_recv_ptr,
    int64_t local_flags_ptr,
    int64_t peer_flags_ptr,
    int64_t local_row_seq_ptr,
    int split_k,
    int recv_row_stride,
    int flag_stride,
    double eps,
    bool strict_fence) {
  const int M = static_cast<int>(x_io.numel() / x_io.size(-1));
  const int D = static_cast<int>(x_io.size(-1));
  TORCH_CHECK(D == 4096, "tp2_splitk_p2p_add_rms_norm_bf16 requires D=4096");
  TORCH_CHECK(M <= flag_stride && M <= recv_row_stride, "M exceeds channel capacity");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define DISPATCH_SK(SK)                                                           \
  case SK:                                                                        \
    if (strict_fence) {                                                           \
      tp2_splitk_p2p_add_rms_norm_kernel<SK, false, true><<<M, 512, 0, stream>>>( \
          part.data_ptr<float>(), ws.data_ptr<float>(),                           \
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),                      \
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),              \
          nullptr, nullptr,                                                       \
          reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),                  \
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),                       \
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),                        \
          reinterpret_cast<uint64_t*>(local_flags_ptr),                           \
          reinterpret_cast<uint64_t*>(peer_flags_ptr),                            \
          reinterpret_cast<uint64_t*>(local_row_seq_ptr), M, D,                   \
          recv_row_stride, flag_stride, static_cast<float>(eps));                 \
    } else {                                                                      \
      tp2_splitk_p2p_add_rms_norm_kernel<SK, false, false><<<M, 512, 0, stream>>>(\
          part.data_ptr<float>(), ws.data_ptr<float>(),                           \
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),                      \
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),              \
          nullptr, nullptr,                                                       \
          reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),                  \
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),                       \
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),                        \
          reinterpret_cast<uint64_t*>(local_flags_ptr),                           \
          reinterpret_cast<uint64_t*>(peer_flags_ptr),                            \
          reinterpret_cast<uint64_t*>(local_row_seq_ptr), M, D,                   \
          recv_row_stride, flag_stride, static_cast<float>(eps));                 \
    }                                                                             \
    break;

  switch (split_k) {
    DISPATCH_SK(1);
    DISPATCH_SK(2);
    DISPATCH_SK(4);
    DISPATCH_SK(8);
    default:
      TORCH_CHECK(false, "Unsupported SPLIT_K: ", split_k);
  }
#undef DISPATCH_SK
}

void launch_p2p_allreduce_bf16(
    torch::Tensor x_io,
    int64_t local_recv_ptr,
    int64_t peer_recv_ptr,
    int64_t local_flags_ptr,
    int64_t peer_flags_ptr,
    int64_t local_row_seq_ptr,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride,
    bool strict_fence) {
  TORCH_CHECK(x_io.is_contiguous() && x_io.dtype() == torch::kBFloat16);
  const int D = static_cast<int>(x_io.size(-1));
  const int M = static_cast<int>(x_io.numel() / D);
  TORCH_CHECK((D & 7) == 0 && D <= recv_d_stride, "D must be a multiple of 8 and <= recv_d_stride");
  const int threads = std::min(512, std::max(32, ((D >> 3) + 31) & ~31));
  const int max_chunk = std::min(std::min(kMaxChunkRows, recv_row_stride), flag_stride);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  for (int r0 = 0; r0 < M; r0 += max_chunk) {
    int cm = std::min(max_chunk, M - r0);
    if (strict_fence) {
      tp2_p2p_allreduce_bf16_chunk_kernel<true><<<cm, threads, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride);
    } else {
      tp2_p2p_allreduce_bf16_chunk_kernel<false><<<cm, threads, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride);
    }
  }
}

void launch_p2p_scaled_allreduce_add_rms_norm_fp8(
    torch::Tensor raw_f32,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor x_io,
    torch::Tensor norm_w,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    int64_t local_recv_ptr,
    int64_t peer_recv_ptr,
    int64_t local_flags_ptr,
    int64_t peer_flags_ptr,
    int64_t local_row_seq_ptr,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride,
    double eps,
    bool strict_fence) {
  TORCH_CHECK(raw_f32.is_contiguous() && raw_f32.dtype() == torch::kFloat32);
  TORCH_CHECK(x_io.is_contiguous() && x_io.dtype() == torch::kBFloat16);
  const int D = static_cast<int>(x_io.size(-1));
  const int M = static_cast<int>(x_io.numel() / D);
  TORCH_CHECK((D & 7) == 0 && D <= 4096 && D <= recv_d_stride, "D must be multiple of 8 and <= 4096");
  const int max_chunk = std::min(std::min(kMaxChunkRows, recv_row_stride), flag_stride);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  for (int r0 = 0; r0 < M; r0 += max_chunk) {
    int cm = std::min(max_chunk, M - r0);
    if (strict_fence) {
      tp2_p2p_scaled_allreduce_add_rms_norm_fp8_chunk_kernel<true><<<cm, 512, 0, stream>>>(
          raw_f32.data_ptr<float>(),
          scale_a.data_ptr<float>(),
          scale_b.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
          reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
          out_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride, static_cast<float>(eps));
    } else {
      tp2_p2p_scaled_allreduce_add_rms_norm_fp8_chunk_kernel<false><<<cm, 512, 0, stream>>>(
          raw_f32.data_ptr<float>(),
          scale_a.data_ptr<float>(),
          scale_b.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
          reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
          out_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride, static_cast<float>(eps));
    }
  }
}

void launch_p2p_bcast_bf16(
    int rank,
    torch::Tensor x_io,
    int64_t local_recv_ptr,
    int64_t peer_recv_ptr,
    int64_t local_flags_ptr,
    int64_t peer_flags_ptr,
    int64_t local_row_seq_ptr,
    int recv_row_stride,
    int recv_d_stride,
    int flag_stride,
    bool strict_fence) {
  TORCH_CHECK(x_io.is_contiguous() && x_io.dtype() == torch::kBFloat16);
  const int D = static_cast<int>(x_io.size(-1));
  const int M = static_cast<int>(x_io.numel() / D);
  TORCH_CHECK((D & 7) == 0 && D <= recv_d_stride, "D must be a multiple of 8 and <= recv_d_stride");
  const int threads = std::min(512, std::max(32, ((D >> 3) + 31) & ~31));
  const int max_chunk = std::min(std::min(kMaxChunkRows, recv_row_stride), flag_stride);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  for (int r0 = 0; r0 < M; r0 += max_chunk) {
    int cm = std::min(max_chunk, M - r0);
    if (strict_fence) {
      tp2_p2p_bcast_bf16_chunk_kernel<true><<<cm, threads, 0, stream>>>(
          rank,
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride);
    } else {
      tp2_p2p_bcast_bf16_chunk_kernel<false><<<cm, threads, 0, stream>>>(
          rank,
          reinterpret_cast<__nv_bfloat16*>(x_io.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(local_recv_ptr),
          reinterpret_cast<__nv_bfloat16*>(peer_recv_ptr),
          reinterpret_cast<uint64_t*>(local_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_flags_ptr),
          reinterpret_cast<uint64_t*>(local_row_seq_ptr),
          r0, cm, D, recv_row_stride, recv_d_stride, flag_stride);
    }
  }
}

void launch_p2p_gather_half_bf16(
    int rank,
    torch::Tensor local_half_or_full,
    c10::optional<torch::Tensor> pred_flag,
    int64_t local_logits_ptr,
    int64_t peer_logits_ptr,
    int64_t local_ctrl_flags_ptr,
    int64_t peer_ctrl_flags_ptr,
    int64_t local_ack_flags_ptr,
    int64_t peer_ack_flags_ptr,
    int64_t local_ctrl_seq_ptr,
    int M,
    int V_HALF,
    int max_elems_per_slot,
    int ch_idx) {
  TORCH_CHECK((V_HALF & 7) == 0, "V_HALF must be a multiple of 8");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool* pred_ptr = pred_flag.has_value() ? pred_flag->data_ptr<bool>() : nullptr;
  if (rank == 1) {
    tp2_p2p_ctrl_wait_ack_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
    const int blocks = 64;
    tp2_p2p_gather_half_bf16_push_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_half_or_full.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(peer_logits_ptr),
        reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
        reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, M, V_HALF, max_elems_per_slot, ch_idx);
    tp2_p2p_ctrl_signal_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
        reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
  } else {
    tp2_p2p_ctrl_wait_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
        reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
    const int blocks = 64;
    tp2_p2p_gather_half_bf16_unpack_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_logits_ptr),
        reinterpret_cast<__nv_bfloat16*>(local_half_or_full.data_ptr()),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, M, V_HALF, max_elems_per_slot, ch_idx);
    tp2_p2p_ctrl_ack_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
  }
}

void launch_p2p_gather_draft_f32(
    int rank,
    torch::Tensor tensor_arg,                 // Rank 1: [K_HALF] f32; Rank 0: [V] f32
    c10::optional<torch::Tensor> peer_ids,    // Rank 0 only: [K_HALF] i64
    c10::optional<torch::Tensor> pred_flag,
    int64_t local_draft_ptr,
    int64_t peer_draft_ptr,
    int64_t local_ctrl_flags_ptr,
    int64_t peer_ctrl_flags_ptr,
    int64_t local_ack_flags_ptr,
    int64_t peer_ack_flags_ptr,
    int64_t local_ctrl_seq_ptr,
    int K_HALF,
    int max_k,
    int ch_idx) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool* pred_ptr = pred_flag.has_value() ? pred_flag->data_ptr<bool>() : nullptr;
  if (rank == 1) {
    tp2_p2p_ctrl_wait_ack_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
    tp2_p2p_push_draft_f32_kernel<<<32, 256, 0, stream>>>(
        tensor_arg.data_ptr<float>(),
        reinterpret_cast<float*>(peer_draft_ptr),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, K_HALF, max_k, ch_idx);
    tp2_p2p_ctrl_signal_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
        reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
  } else {
    tp2_p2p_ctrl_wait_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
        reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
    tp2_p2p_scatter_draft_f32_kernel<<<32, 256, 0, stream>>>(
        reinterpret_cast<const float*>(local_draft_ptr),
        peer_ids->data_ptr<int64_t>(),
        tensor_arg.data_ptr<float>(),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, K_HALF, max_k, ch_idx);
    tp2_p2p_ctrl_ack_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
        reinterpret_cast<const uint64_t*>(local_ctrl_seq_ptr),
        pred_ptr, ch_idx);
  }
}

void launch_p2p_bcast_i64(
    int rank,
    torch::Tensor scalar_i64,
    int64_t local_ctrl_buf_ptr,
    int64_t peer_ctrl_buf_ptr,
    int64_t local_ctrl_flags_ptr,
    int64_t peer_ctrl_flags_ptr,
    int64_t local_ack_flags_ptr,
    int64_t peer_ack_flags_ptr,
    int64_t local_ctrl_seq_ptr,
    int ch_idx,
    bool strict_fence) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (rank == 0) {
    if (strict_fence) {
      tp2_p2p_bcast_i64_send_kernel<true><<<1, 1, 0, stream>>>(
          scalar_i64.data_ptr<int64_t>(),
          reinterpret_cast<int64_t*>(peer_ctrl_buf_ptr),
          reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
          reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          ch_idx);
    } else {
      tp2_p2p_bcast_i64_send_kernel<false><<<1, 1, 0, stream>>>(
          scalar_i64.data_ptr<int64_t>(),
          reinterpret_cast<int64_t*>(peer_ctrl_buf_ptr),
          reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
          reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          ch_idx);
    }
  } else {
    if (strict_fence) {
      tp2_p2p_bcast_i64_recv_kernel<true><<<1, 1, 0, stream>>>(
          scalar_i64.data_ptr<int64_t>(),
          reinterpret_cast<const int64_t*>(local_ctrl_buf_ptr),
          reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          ch_idx);
    } else {
      tp2_p2p_bcast_i64_recv_kernel<false><<<1, 1, 0, stream>>>(
          scalar_i64.data_ptr<int64_t>(),
          reinterpret_cast<const int64_t*>(local_ctrl_buf_ptr),
          reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          ch_idx);
    }
  }
}

void launch_p2p_sync_consensus(
    int rank,
    torch::Tensor accepts,
    torch::Tensor sampled,
    torch::Tensor drafts,
    torch::Tensor phase_i8,
    torch::Tensor gram_state,
    torch::Tensor gram_invalid_i8,
    bool has_grammar,
    int64_t local_ctrl_buf_ptr,
    int64_t peer_ctrl_buf_ptr,
    int64_t local_ctrl_flags_ptr,
    int64_t peer_ctrl_flags_ptr,
    int64_t local_ack_flags_ptr,
    int64_t peer_ack_flags_ptr,
    int64_t local_ctrl_seq_ptr,
    int ch_idx,
    bool strict_fence) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (rank == 0) {
    if (strict_fence) {
      tp2_p2p_consensus_send_kernel<true><<<1, 1, 0, stream>>>(
          accepts.data_ptr<int32_t>(),
          sampled.data_ptr<int32_t>(),
          drafts.data_ptr<int64_t>(),
          phase_i8.data_ptr<int8_t>(),
          gram_state.data_ptr<int32_t>(),
          gram_invalid_i8.data_ptr<int8_t>(),
          reinterpret_cast<int32_t*>(peer_ctrl_buf_ptr),
          reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
          reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          has_grammar, ch_idx);
    } else {
      tp2_p2p_consensus_send_kernel<false><<<1, 1, 0, stream>>>(
          accepts.data_ptr<int32_t>(),
          sampled.data_ptr<int32_t>(),
          drafts.data_ptr<int64_t>(),
          phase_i8.data_ptr<int8_t>(),
          gram_state.data_ptr<int32_t>(),
          gram_invalid_i8.data_ptr<int8_t>(),
          reinterpret_cast<int32_t*>(peer_ctrl_buf_ptr),
          reinterpret_cast<uint64_t*>(peer_ctrl_flags_ptr),
          reinterpret_cast<const uint64_t*>(local_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          has_grammar, ch_idx);
    }
  } else {
    if (strict_fence) {
      tp2_p2p_consensus_recv_kernel<true><<<1, 1, 0, stream>>>(
          accepts.data_ptr<int32_t>(),
          sampled.data_ptr<int32_t>(),
          drafts.data_ptr<int64_t>(),
          phase_i8.data_ptr<int8_t>(),
          gram_state.data_ptr<int32_t>(),
          gram_invalid_i8.data_ptr<int8_t>(),
          reinterpret_cast<const int32_t*>(local_ctrl_buf_ptr),
          reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          has_grammar, ch_idx);
    } else {
      tp2_p2p_consensus_recv_kernel<false><<<1, 1, 0, stream>>>(
          accepts.data_ptr<int32_t>(),
          sampled.data_ptr<int32_t>(),
          drafts.data_ptr<int64_t>(),
          phase_i8.data_ptr<int8_t>(),
          gram_state.data_ptr<int32_t>(),
          gram_invalid_i8.data_ptr<int8_t>(),
          reinterpret_cast<const int32_t*>(local_ctrl_buf_ptr),
          reinterpret_cast<const uint64_t*>(local_ctrl_flags_ptr),
          reinterpret_cast<uint64_t*>(peer_ack_flags_ptr),
          reinterpret_cast<uint64_t*>(local_ctrl_seq_ptr),
          has_grammar, ch_idx);
    }
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_raw_device", &alloc_raw_device, "Allocate zeroed raw cudaMalloc slab");
  m.def("free_raw_device", &free_raw_device, "Free raw cudaMalloc slab");
  m.def("get_ipc_handle", &get_ipc_handle, "Get 64-byte cudaIpcMemHandle for raw slab");
  m.def("open_ipc_handle", &open_ipc_handle, "Open peer cudaIpcMemHandle");
  m.def("close_ipc_handle", &close_ipc_handle, "Close peer cudaIpcMemHandle");
  m.def("enable_peer_access", &enable_peer_access, "Enable NVLink P2P access to peer GPU");
  m.def("host_register_mapped", &host_register_mapped, "Pin and map host SHM buffer for GPU access");
  m.def("host_unregister", &host_unregister, "Unregister mapped host SHM buffer");
  m.def("splitk_p2p_add_rms_norm_fp8", &launch_splitk_p2p_add_rms_norm_fp8);
  m.def("splitk_p2p_add_rms_norm_bf16", &launch_splitk_p2p_add_rms_norm_bf16);
  m.def("p2p_allreduce_bf16", &launch_p2p_allreduce_bf16);
  m.def("p2p_scaled_allreduce_add_rms_norm_fp8", &launch_p2p_scaled_allreduce_add_rms_norm_fp8);
  m.def("p2p_bcast_bf16", &launch_p2p_bcast_bf16);
  m.def("p2p_gather_half_bf16", &launch_p2p_gather_half_bf16);
  m.def("p2p_gather_draft_f32", &launch_p2p_gather_draft_f32);
  m.def("p2p_bcast_i64", &launch_p2p_bcast_i64);
  m.def("p2p_sync_consensus", &launch_p2p_sync_consensus);
}
