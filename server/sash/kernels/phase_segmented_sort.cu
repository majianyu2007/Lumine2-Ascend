#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/cub.cuh>

void reasoning_sort_pairs_cuda(torch::Tensor values, torch::Tensor ids,
                               torch::Tensor ordered, torch::Tensor indices,
                               torch::Tensor starts, torch::Tensor ends) {
  TORCH_CHECK(values.is_cuda() && ids.is_cuda() && ordered.is_cuda() &&
              indices.is_cuda() && starts.is_cuda() && ends.is_cuda(),
              "All segmented-sort tensors must be CUDA tensors");
  TORCH_CHECK(values.scalar_type() == at::kFloat && ordered.scalar_type() == at::kFloat &&
              ids.scalar_type() == at::kLong && indices.scalar_type() == at::kLong &&
              starts.scalar_type() == at::kInt && ends.scalar_type() == at::kInt,
              "Unexpected segmented-sort dtype");
  TORCH_CHECK(values.is_contiguous() && ids.is_contiguous() && ordered.is_contiguous() &&
              indices.is_contiguous() && starts.is_contiguous() && ends.is_contiguous(),
              "Segmented-sort tensors must be contiguous");
  TORCH_CHECK(values.sizes() == ids.sizes() && values.sizes() == ordered.sizes() &&
              values.sizes() == indices.sizes() && starts.numel() == ends.numel(),
              "Segmented-sort shape mismatch");
  TORCH_CHECK(values.numel() < INT_MAX && starts.numel() < INT_MAX,
              "Segmented-sort index range overflow");
  for (const auto& t : {ids, ordered, indices, starts, ends}) {
    TORCH_CHECK(t.device() == values.device(), "Segmented-sort device mismatch");
  }
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = at::cuda::getCurrentCUDAStream(values.get_device());
  size_t bytes = 0;
  C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(
      nullptr, bytes, values.data_ptr<float>(), ordered.data_ptr<float>(),
      ids.data_ptr<int64_t>(), indices.data_ptr<int64_t>(),
      static_cast<int>(values.numel()), static_cast<int>(starts.numel()),
      starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), 0, 32, stream));
  auto temporary = torch::empty({static_cast<int64_t>(bytes)}, values.options().dtype(at::kByte));
  C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(
      temporary.data_ptr(), bytes, values.data_ptr<float>(), ordered.data_ptr<float>(),
      ids.data_ptr<int64_t>(), indices.data_ptr<int64_t>(),
      static_cast<int>(values.numel()), static_cast<int>(starts.numel()),
      starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), 0, 32, stream));
}
