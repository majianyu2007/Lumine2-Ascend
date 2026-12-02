#include <torch/extension.h>

void reasoning_sort_pairs_cuda(torch::Tensor values, torch::Tensor ids,
                               torch::Tensor ordered, torch::Tensor indices,
                               torch::Tensor starts, torch::Tensor ends);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sort_pairs", &reasoning_sort_pairs_cuda,
        "Sort only GPU-selected nonempty reasoning segments");
}
