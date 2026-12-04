#include <thrust/iterator/counting_iterator.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

#include "native/cuda/nvidia/ops/coalesce/kernel.h"
#include "native/cuda/nvidia/ops/to_sparse_csr/kernel.h"
#include "native/cuda/nvidia/sparse.cuh"

namespace infini::ops {
namespace {
using namespace native::nvidia::sparse;
using Key = std::uint64_t;
using Index = std::int64_t;

bool NeedsSort(const SparseTensor& input) {
  bool coalesced = false;
  (void)input.is_coalesced(coalesced);
  return !coalesced && input.nnz() > 1;
}

__global__ void MakeKeys(const Index* coords, std::size_t n, std::size_t width,
                         Key* keys, int* positions, const Diagnostic* status) {
  // CUB only touches bounded temporary arrays. Supply defined keys even on
  // validation failure; all kernels that write caller output are predicated.
  for (auto p = Thread(); p < n; p += Step()) {
    keys[p] = status->code ? 0 : Key(coords[p]) * width + coords[n + p];
    positions[p] = static_cast<int>(p);
  }
}

struct IsGroupStart {
  const Key* keys;
  __device__ bool operator()(int i) const {
    return !i || keys[i] != keys[i - 1];
  }
};

template <typename V>
__global__ void WriteGroups(const Key* keys, const V* values, const int* order,
                            const int* starts, int n, const Diagnostic* status,
                            std::size_t width, Index* rows, Index* cols,
                            V* out) {
  const int groups = status->groups;
  if (status->code || groups < 1 || groups > n) return;
  if (rows) cols = rows + groups;  // Pack the second COO axis at actual_nnz.
  for (auto g = Thread(); g < static_cast<std::size_t>(groups); g += Step()) {
    const int begin = starts[g];
    const int end = g + 1 == groups ? n : starts[g + 1];
    V sum = values[order[begin]];
    for (int p = begin + 1; p < end; ++p) sum += values[order[p]];
    const Key key = keys[begin];
    if (rows) rows[g] = key / width;
    cols[g] = key % width;
    out[g] = sum;
  }
}

__global__ void RowPointers(const Index* coo_rows, const Key* keys,
                            const int* starts, std::size_t count,
                            std::size_t rows, std::size_t width, Index* crow,
                            const Diagnostic* status) {
  if (status && status->code) return;
  if (starts) {
    if (status->groups < 1 || std::size_t(status->groups) > count) return;
    count = status->groups;
  }
  for (auto r = Thread(); r <= rows; r += Step()) {
    std::size_t lo = 0, hi = count;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      const auto row = starts ? keys[starts[mid]] / width : Key(coo_rows[mid]);
      if (row < r)
        lo = mid + 1;
      else
        hi = mid;
    }
    crow[r] = lo;
  }
}

void WriteCrow(const SparseOutputBuffer& out, const Index* coords,
               const Key* keys, const int* starts, std::size_t upper,
               const Diagnostic* status, cudaStream_t stream) {
  RowPointers<<<Blocks(out.shape[0] + 1), kThreads, 0, stream>>>(
      coords, keys, starts, upper, out.shape[0], out.shape[1],
      static_cast<Index*>(out.indices.data), status);
  Check(cudaGetLastError());
}

// Sort positions so validation failure never reads input values. After sort,
// select reuses the input permutation for group starts. Both share CUB scratch.
constexpr std::size_t kCubAlignment = 256;
std::size_t CubOffset(int n) {
  const auto prefix =
      std::size_t(n) * (2 * sizeof(Key) + 2 * sizeof(int)) + sizeof(Diagnostic);
  return (prefix + kCubAlignment - 1) / kCubAlignment * kCubAlignment;
}

std::size_t SortWorkspace(int n, cudaStream_t stream) {
  std::size_t sort = 0, select = 0;
  Key* keys = nullptr;
  int* positions = nullptr;
  Check(cub::DeviceRadixSort::SortPairs(nullptr, sort, keys, keys, positions,
                                        positions, n, 0, 64, stream));
  Check(cub::DeviceSelect::If(nullptr, select,
                              thrust::counting_iterator<int>(0), positions,
                              positions, n, IsGroupStart{nullptr}, stream));
  return CubOffset(n) + std::max(sort, select);
}

ValidationResult Inspect(void* stream, const SparseTensor& input,
                         SparseBufferRequirement& req) {
  // DeviceSelect::If in CUB 2.7 takes an int item count. The sparse index
  // width is independent of this bound on sorting work.
  if (NeedsSort(input) && input.nnz() > std::numeric_limits<int>::max())
    return {ValidationCode::kUnsupportedCapability,
            ValidationComponent::kIndices,
            {},
            0};
  return WithInput(stream, input, nullptr, [&](cudaStream_t cuda_stream) {
    if (NeedsSort(input)) {
      const int n = static_cast<int>(input.nnz());
      req = {SortWorkspace(n, cuda_stream), kCubAlignment};
    } else if (input.nnz()) {
      req = {sizeof(Diagnostic), alignof(Diagnostic)};
    }
    return ValidationResult{};
  });
}

template <typename V>
void SortAndWrite(const SparseTensor& input, const SparseOutputBuffer& out,
                  SparseBufferSpan workspace, Diagnostic* status,
                  cudaStream_t stream) {
  const detail::SparseComponents src(input);
  const int n = static_cast<int>(input.nnz());
  static_assert(sizeof(Diagnostic) % alignof(Key) == 0);
  auto* keys = reinterpret_cast<Key*>(status + 1);
  auto* sorted = keys + n;
  auto* starts = reinterpret_cast<int*>(sorted + n);
  auto* order = starts + n;
  const auto offset = CubOffset(n);
  auto* temp = static_cast<char*>(workspace.data) + offset;
  auto sort_bytes = workspace.bytes - offset;
  auto select_bytes = sort_bytes;
  MakeKeys<<<Blocks(n), kThreads, 0, stream>>>(
      Read<Index>(*src.indices), n, out.shape[1], keys, starts, status);
  Check(cudaGetLastError());
  Check(cub::DeviceRadixSort::SortPairs(temp, sort_bytes, keys, sorted, starts,
                                        order, n, 0, 64, stream));
  Check(cub::DeviceSelect::If(
      temp, select_bytes, thrust::counting_iterator<int>(0), starts,
      &status->groups, n, IsGroupStart{sorted}, stream));
  const bool csr = out.layout == TensorLayout::kCsr;
  auto* rows = csr ? nullptr : static_cast<Index*>(out.indices.data);
  auto* cols = static_cast<Index*>(out.col_indices.data);
  WriteGroups<<<Blocks(n), kThreads, 0, stream>>>(
      sorted, Read<V>(*src.values), order, starts, n, status, out.shape[1],
      rows, cols, static_cast<V*>(out.values.data));
  Check(cudaGetLastError());
  if (csr) WriteCrow(out, nullptr, sorted, starts, n, status, stream);
}

template <typename V>
__global__ void CopyEntries(const Index* coords, const V* values, std::size_t n,
                            Index* rows, Index* cols, V* out,
                            const Diagnostic* status) {
  if (status->code) return;
  for (auto p = Thread(); p < n; p += Step()) {
    if (rows) rows[p] = coords[p];
    cols[p] = coords[n + p];
    out[p] = values[p];
  }
}

ValidationResult ExecuteAsync(void* raw_stream, const SparseTensor& input,
                              const SparseOutputBuffer& out,
                              SparseBufferSpan workspace, SparseEvent& done) {
  try {
    DeviceScope guard(input.device().index());
    auto stream = static_cast<cudaStream_t>(raw_stream);
    const auto n = input.nnz();
    const bool sort = NeedsSort(input);
    return Submit(
        input.device().index(), stream, done, n != 0, n, sort,
        [&](Diagnostic* host) {
          auto* status = n ? static_cast<Diagnostic*>(workspace.data) : nullptr;
          EnqueueValidation(input, stream, status);
          const auto launch = [&](auto value) {
            using V = decltype(value);
            if (sort) {
              SortAndWrite<V>(input, out, workspace, status, stream);
              return;
            }
            const detail::SparseComponents src(input);
            const auto* coords = Read<Index>(*src.indices);
            const bool csr = out.layout == TensorLayout::kCsr;
            if (csr)
              WriteCrow(out, coords, nullptr, nullptr, n, status, stream);
            if (n) {
              auto* rows =
                  csr ? nullptr : static_cast<Index*>(out.indices.data);
              auto* cols =
                  csr ? static_cast<Index*>(out.col_indices.data) : rows + n;
              CopyEntries<<<Blocks(n), kThreads, 0, stream>>>(
                  coords, Read<V>(*src.values), n, rows, cols,
                  static_cast<V*>(out.values.data), status);
              Check(cudaGetLastError());
            }
          };
          if (input.dtype() == DataType::kFloat32)
            launch(float{});
          else
            launch(double{});
          if (host)
            Check(cudaMemcpyAsync(host, status, sizeof(*host),
                                  cudaMemcpyDeviceToHost, stream));
        });
  } catch (CudaFailure failure) {
    return Failure(failure.error);
  }
}
}  // namespace

ValidationResult Operator<Coalesce, Device::Type::kNvidia, 0>::checked_call(
    const Handle& handle, const Config&, const SparseTensor& input,
    SparseOutputPlan* plan) {
  return detail::SparseOutputProvider::Bind(input, TensorLayout::kCoo, plan,
                                            nullptr, handle.stream(), {}, false,
                                            Inspect, ExecuteAsync);
}

ValidationResult Operator<ToSparseCsr, Device::Type::kNvidia, 0>::checked_call(
    const Handle& handle, const Config&, const SparseTensor& input,
    SparseOutputPlan* plan) {
  return detail::SparseOutputProvider::Bind(input, TensorLayout::kCsr, plan,
                                            nullptr, handle.stream(), {}, false,
                                            Inspect, ExecuteAsync);
}

}  // namespace infini::ops
