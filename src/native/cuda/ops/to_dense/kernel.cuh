#ifndef INFINI_OPS_CUDA_TO_DENSE_KERNEL_CUH_
#define INFINI_OPS_CUDA_TO_DENSE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

namespace infini::ops::to_dense_detail {

__global__ inline void ExpandCoo(const std::int64_t* indices,
                                 const float* values, float* out,
                                 std::size_t rows, std::size_t cols,
                                 std::size_t nnz, std::size_t axis_stride,
                                 std::size_t entry_stride,
                                 std::size_t value_stride) {
  for (std::size_t k =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       k < nnz; k += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const auto row = indices[k * entry_stride];
    const auto col = indices[axis_stride + k * entry_stride];
    if (row < 0 || col < 0 || static_cast<std::size_t>(row) >= rows ||
        static_cast<std::size_t>(col) >= cols) {
      continue;
    }
    atomicAdd(out + row * cols + col, values[k * value_stride]);
  }
}

template <typename Index>
__global__ void ExpandCsr(const Index* offsets, const Index* columns,
                          const float* values, float* out, std::size_t rows,
                          std::size_t cols, std::size_t nnz,
                          std::size_t row_stride, std::size_t col_stride,
                          std::size_t value_stride) {
  for (std::size_t row =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < rows; row += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const auto begin = offsets[row * row_stride];
    const auto end = offsets[(row + 1) * row_stride];
    // Guard both ends before reading either component of the row.
    if (begin < 0 || end < begin || static_cast<std::size_t>(end) > nnz) {
      continue;
    }
    for (auto k = begin; k < end; ++k) {
      const auto col = columns[k * col_stride];
      if (col >= 0 && static_cast<std::size_t>(col) < cols) {
        out[row * cols + col] = values[k * value_stride];
      }
    }
  }
}

}  // namespace infini::ops::to_dense_detail

#endif  // INFINI_OPS_CUDA_TO_DENSE_KERNEL_CUH_
