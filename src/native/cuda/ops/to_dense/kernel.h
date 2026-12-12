#ifndef INFINI_OPS_CUDA_TO_DENSE_KERNEL_H_
#define INFINI_OPS_CUDA_TO_DENSE_KERNEL_H_

#include <infini/rt/device_guard.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "base/to_dense.h"
#include "native/cuda/ops/to_dense/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaToDense : public ToDense {
 public:
  using ToDense::ToDense;

 private:
  void Run(const SparseTensor& input, Tensor out) const override {
    if (!out.numel()) return;

    infini::rt::DeviceGuard guard{Backend::kDeviceType, out.device().index(),
                                  true};
    const auto stream = static_cast<typename Backend::Stream>(stream_);
    auto* result = static_cast<float*>(out.data());
    if (Backend::MemsetAsync(result, 0, out.numel() * sizeof(float), stream) !=
        Backend::kSuccess) {
      throw std::runtime_error("ToDense failed to clear output");
    }
    if (!input.nnz()) return;

    constexpr unsigned kThreads = 256;
    const auto count = input.coo() ? input.nnz() : out.size(0);
    const auto blocks = static_cast<unsigned>(
        std::min<std::size_t>((count - 1) / kThreads + 1, 65535));
    const auto* values = static_cast<const float*>(input.values().data());
    if (const auto* coo = input.coo()) {
      const auto& indices = coo->indices;
      to_dense_detail::ExpandCoo<<<blocks, kThreads, 0, stream>>>(
          static_cast<const std::int64_t*>(indices.data()), values, result,
          out.size(0), out.size(1), input.nnz(), indices.stride(0),
          indices.stride(1), input.values().stride(0));
    } else {
      const auto& csr = *input.csr();
      const auto launch = [&](auto tag) {
        using Index = decltype(tag);
        to_dense_detail::ExpandCsr<Index><<<blocks, kThreads, 0, stream>>>(
            static_cast<const Index*>(csr.crow_indices.data()),
            static_cast<const Index*>(csr.col_indices.data()), values, result,
            out.size(0), out.size(1), input.nnz(), csr.crow_indices.stride(0),
            csr.col_indices.stride(0), input.values().stride(0));
      };
      if (csr.crow_indices.dtype() == DataType::kInt32) {
        launch(std::int32_t{});
      } else {
        launch(std::int64_t{});
      }
    }
    if (Backend::GetLastError() != Backend::kSuccess) {
      throw std::runtime_error("ToDense kernel launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_TO_DENSE_KERNEL_H_
