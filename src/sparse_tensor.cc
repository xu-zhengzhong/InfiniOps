#include <infini/rt/device_guard.h>

#include <cstdint>
#include <vector>

#include "tensor.h"

namespace infini::ops {
namespace {

namespace runtime = infini::rt::runtime;
using Indices = std::vector<std::int32_t>;

// The view factory has checked the byte range. Only the explicit checker
// copies coordinates to the host. It never reads the values buffer.
bool ReadIndices(const Tensor& tensor, std::size_t count, Indices& out) {
  if (count > out.max_size()) return false;
  out.resize(count);
  return count == 0 ||
         runtime::Memcpy(out.data(), tensor.data(), count * sizeof(out[0]),
                         runtime::kMemcpyDeviceToHost) == runtime::kSuccess;
}

bool ValidRange(const Indices& indices, std::size_t begin, std::size_t end,
                std::size_t limit) {
  std::int32_t previous = -1;
  for (auto i = begin; i < end; ++i) {
    const auto index = indices[i];
    if (index <= previous || static_cast<std::size_t>(index) >= limit) {
      return false;
    }
    previous = index;
  }
  return true;
}

}  // namespace

bool CheckSparseTensorInvariants(const SparseTensor& tensor, void* stream) {
  const auto device = tensor.device();
  infini::rt::DeviceGuard guard(device.type(), device.index());
  if (!guard.active()) return false;

  // CNRT does not provide pinned host allocation via InfiniRT. Wait for the
  // writer on the specified queue before issuing synchronous host copies.
  if (runtime::StreamSynchronize(reinterpret_cast<runtime::Stream>(stream)) !=
      runtime::kSuccess) {
    return false;
  }

  Indices indices;
  const auto nnz = tensor.nnz();
  const auto shape = tensor.shape();
  if (tensor.layout() == SparseLayout::kCoo) {
    return ReadIndices(*tensor.indices(), nnz, indices) &&
           ValidRange(indices, 0, nnz, shape[0]);
  }

  Indices rows;
  if (!ReadIndices(*tensor.crow_indices(), shape[0] + 1, rows) ||
      rows.front() != 0 || rows.back() != static_cast<std::int32_t>(nnz) ||
      !ReadIndices(*tensor.col_indices(), nnz, indices)) {
    return false;
  }
  std::size_t begin = 0;
  for (std::size_t row = 0; row < shape[0]; ++row) {
    const auto end = static_cast<std::size_t>(rows[row + 1]);
    if (end < begin || end > nnz ||
        !ValidRange(indices, begin, end, shape[1])) {
      return false;
    }
    begin = end;
  }
  return true;
}

}  // namespace infini::ops
