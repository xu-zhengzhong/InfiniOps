// Standalone MACA 3.2.1 probe. See stage-0-handoff.md for build and case IDs.
#include <mc_runtime.h>
#include <mcsparse.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

static_assert(sizeof(int) == 4 && sizeof(float) == 4);

struct Csr {
  int rows, cols;
  std::vector<int> offsets, indices;
  std::vector<float> values;
};

struct Case {
  std::string op, scenario = "base";
  bool ta = false, tb = false, col1 = false, col2 = false;
  bool preprocess = true, audit = false;
  float alpha = 0.5f, beta = 2;
};

template <class T>
void Print(const char* key, const std::vector<T>& v) {
  std::cout << " " << key << "=[";
  for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
  std::cout << "]";
}

bool Equal(const std::vector<float>& actual,
           const std::vector<float>& expected) {
  return actual.size() == expected.size() &&
         std::equal(actual.begin(), actual.end(), expected.begin(),
                    [](float a, float b) {
                      return std::abs(a - b) <= 1e-5f + 1e-4f * std::abs(b);
                    });
}

void Check(mcError_t status, const char* call) {
  if (status == mcSuccess) return;
  std::cerr << " MACA failure at `" << call << "`: " << mcGetErrorString(status)
            << " (" << status << ").\n";
  std::exit(2);
}

void Check(mcsparseStatus_t status, const char* call) {
  if (status == MCSPARSE_STATUS_SUCCESS) return;
  std::cerr << " mcSPARSE failure at `" << call << "`: " << status << ".\n";
  std::exit(2);
}

#define CHECK_CALL(call) Check((call), #call)
#define STEP(label, call)                                  \
  do {                                                     \
    if (!p.Step(label, [&] { return (call); })) return {}; \
  } while (false)

using Clock = std::chrono::steady_clock;

// Each invocation owns all allocations until work on its stream completes.
class Probe {
 public:
  mcsparseHandle_t handle;
  mcStream_t stream;
  mcStream_t gate;
  bool allow_null;

  Probe(mcsparseHandle_t h, mcStream_t s, mcStream_t g, bool use_null)
      : handle(h), stream(s), gate(g), allow_null(use_null) {}

  Probe(const Probe&) = delete;
  Probe& operator=(const Probe&) = delete;

  ~Probe() {
    Sync();
    for (auto iter = destroy_.rbegin(); iter != destroy_.rend(); ++iter)
      (*iter)();
    for (auto ptr : allocations_) CHECK_CALL(mcFree(ptr));
  }

  void Own(mcsparseSpMatDescr_t d) {
    destroy_.push_back([d] { CHECK_CALL(mcsparseDestroySpMat(d)); });
  }

  void Own(mcsparseDnMatDescr_t d) {
    destroy_.push_back([d] { CHECK_CALL(mcsparseDestroyDnMat(d)); });
  }

  void Own(mcsparseSpVecDescr_t d) {
    destroy_.push_back([d] { CHECK_CALL(mcsparseDestroySpVec(d)); });
  }

  void Own(mcsparseDnVecDescr_t d) {
    destroy_.push_back([d] { CHECK_CALL(mcsparseDestroyDnVec(d)); });
  }

  void Own(mcsparseSpGEMMDescr_t d) {
    destroy_.push_back([d] { CHECK_CALL(mcsparseSpGEMM_destroyDescr(d)); });
  }

  void Sync() { CHECK_CALL(mcStreamSynchronize(stream)); }

  // A bounded host function never calls MACA. Only trace cases insert gates.
  template <class F>
  bool Step(const std::string& name, F call) {
    mcEvent_t marker = nullptr;
    if (gate && name.find("create") != 0) {
      Sync();
      CHECK_CALL(mcEventCreateWithFlags(&marker, mcEventDisableTiming));
      CHECK_CALL(mcLaunchHostFunc(
          gate,
          [](void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
          },
          nullptr));
      CHECK_CALL(mcEventRecord(marker, gate));
      if (mcEventQuery(marker) != mcErrorNotReady) {
        std::cerr << " Invalid event baseline.\n";
        std::exit(2);
      }
    }
    std::cout << " " << name << "=" << std::flush;
    auto start = Clock::now();
    auto status = call();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        Clock::now() - start);
    std::cout << status << "/" << us.count();
    if (marker) {
      const auto result = mcEventQuery(marker);
      if (result != mcErrorNotReady) CHECK_CALL(result);
      std::cout << (result == mcErrorNotReady ? "/pending" : "/complete");
      CHECK_CALL(mcEventSynchronize(marker));
      CHECK_CALL(mcEventDestroy(marker));
    }
    return status == MCSPARSE_STATUS_SUCCESS;
  }

  void* Workspace(size_t& bytes) {
    std::cout << " workspace=" << bytes;
    if (bytes == 0 && !allow_null) bytes = 8;
    std::cout << "/" << bytes;
    if (!bytes) return nullptr;
    void* device = nullptr;
    CHECK_CALL(mcMalloc(&device, bytes));
    allocations_.push_back(device);
    return device;
  }

  // Preserve alignment and detect writes on both sides of every tensor,
  // including writes through a non-null pointer to a zero-length component.
  void* Allocate(size_t bytes) {
    constexpr size_t guard = 4096;
    unsigned char* raw = nullptr;
    CHECK_CALL(mcMalloc(reinterpret_cast<void**>(&raw), bytes + 2 * guard));
    allocations_.push_back(raw);
    CHECK_CALL(mcMemsetAsync(raw, 0xa5, bytes + 2 * guard, stream));
    const size_t index = allocations_.size();
    checks_.push_back([=] {
      auto before = Read<unsigned char>(raw, guard);
      auto after = Read<unsigned char>(raw + guard + bytes, guard);
      auto intact = [&](const auto& data, const char* side) {
        auto first = std::find_if(data.begin(), data.end(),
                                  [](unsigned char x) { return x != 0xa5; });
        if (first == data.end()) return true;
        std::cout << " allocation=" << index << " bytes=" << bytes
                  << " side=" << side
                  << " guard_offset=" << first - data.begin();
        return false;
      };
      return intact(before, "before") && intact(after, "after");
    });
    return raw + guard;
  }

  template <class T>
  std::vector<T> Read(const void* device, size_t count) {
    std::vector<T> out(count);
    if (count)
      CHECK_CALL(mcMemcpy(out.data(), device, count * sizeof(T),
                          mcMemcpyDeviceToHost));
    return out;
  }

  template <class T>
  void* Upload(const std::vector<T>& v, bool writable = false) {
    const size_t bytes = v.size() * sizeof(T);
    void* device = Allocate(bytes);
    if (bytes) {
      CHECK_CALL(
          mcMemcpyAsync(device, v.data(), bytes, mcMemcpyHostToDevice, stream));
      Sync();
    }
    if (!writable) {
      const size_t index = allocations_.size();
      checks_.push_back([=] {
        auto current = Read<T>(device, v.size());
        if (current == v) return true;
        std::cout << " modified_input=" << index;
        Print("before", v);
        Print("after", current);
        return false;
      });
    }
    return device;
  }

  mcsparseSpMatDescr_t Sparse(const Csr& x, void** output = nullptr) {
    void* offsets = Upload(x.offsets);
    void* indices = Upload(x.indices);
    void* values = Upload(x.values, output != nullptr);
    if (output) *output = values;
    mcsparseSpMatDescr_t d = nullptr;
    if (!Step("create_csr", [&] {
          return mcsparseCreateCsr(&d, x.rows, x.cols, x.indices.size(),
                                   offsets, indices, values, MCSPARSE_INDEX_32I,
                                   MCSPARSE_INDEX_32I, MCSPARSE_INDEX_BASE_ZERO,
                                   MACA_R_32F);
        }))
      return nullptr;
    Own(d);
    return d;
  }

  bool Verify() {
    Sync();
    bool ok = true;
    for (const auto& check : checks_) ok &= check();
    return ok;
  }

 private:
  std::vector<void*> allocations_;
  std::vector<std::function<void()>> destroy_;
  std::vector<std::function<bool()>> checks_;
};

bool Vector(Probe& p, const Case& c) {
  std::vector<float> y = {2, -3, 4, 5, -6, 7};
  std::vector<int> indices = {0, 2, 5};
  std::vector<float> values = {3, 0, -2};
  if (c.scenario == "cancel") values = {7, 0, -2};
  if (c.scenario == "empty" || c.scenario == "zero_size") {
    indices.clear();
    values.clear();
    if (c.scenario == "zero_size") y.clear();
  }

  const bool gather = c.op == "spblas_gather";
  const bool scatter = c.op == "spblas_scatter";
  void* coords = p.Upload(indices);
  void* sparse = p.Upload(values, gather);
  void* dense = p.Upload(y, scatter);
  mcsparseSpVecDescr_t x;
  mcsparseDnVecDescr_t v;
  STEP("createX", mcsparseCreateSpVec(&x, y.size(), indices.size(), coords,
                                      sparse, MCSPARSE_INDEX_32I,
                                      MCSPARSE_INDEX_BASE_ZERO, MACA_R_32F));
  p.Own(x);
  STEP("createY", mcsparseCreateDnVec(&v, y.size(), dense, MACA_R_32F));
  p.Own(v);

  std::vector<float> expected = gather ? values : y;
  void* output = gather ? sparse : dense;
  if (gather) {
    for (size_t i = 0; i < indices.size(); ++i) expected[i] = y[indices[i]];
    STEP("execute", mcsparseGather(p.handle, v, x));
  } else if (scatter) {
    for (size_t i = 0; i < indices.size(); ++i)
      expected[indices[i]] = values[i];
    STEP("execute", mcsparseScatter(p.handle, x, v));
  } else {
    expected = {0};
    for (size_t i = 0; i < indices.size(); ++i)
      expected[0] += values[i] * y[indices[i]];
    output = p.Upload(std::vector<float>{-99}, true);
    constexpr auto op = MCSPARSE_OPERATION_NON_TRANSPOSE;
    size_t bytes = 0;
    STEP("query", mcsparseSpVV_bufferSize(p.handle, op, x, v, output,
                                          MACA_R_32F, &bytes));
    void* buffer = p.Workspace(bytes);
    STEP("execute",
         mcsparseSpVV(p.handle, op, x, v, output, MACA_R_32F, buffer));
  }

  p.Sync();
  auto actual = p.Read<float>(output, expected.size());
  Print("values", actual);
  if ((gather || scatter) ? actual == expected : Equal(actual, expected))
    return true;
  Print("expected", expected);
  return false;
}

// The reference always uses row-major logical operands. Encode the physical
// shape and order only when constructing the descriptors.
std::vector<float> Pack(const std::vector<float>& x, int rows, int cols,
                        bool transpose) {
  if (!transpose) return x;
  std::vector<float> y(x.size());
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) y[j * rows + i] = x[i * cols + j];
  }
  return y;
}

bool Matrix(Probe& p, const Case& c) {
  const bool mv = c.op == "spblas_spmv";
  const bool sampled = c.op == "spblas_sddmm";
  const int m = c.scenario == "zero_m" ? 0 : 3;
  const int k = c.scenario == "zero_k" ? 0 : 4;
  const int n = mv ? 1 : (c.scenario == "zero_n" ? 0 : 2);
  const bool empty = c.scenario == "empty";
  std::vector<float> a = {1, 2, 0, 0, 0, 0, 0, 0, 0, -1, 0, 3};
  std::vector<float> b = mv ? std::vector<float>{1, 2, 3, -2}
                            : std::vector<float>{2, 1, -1, 3, 0, 0, 2, 0};
  std::vector<float> initial = {1, -2, 3, -4, 5, -6};
  a.resize(m * k);
  b.resize(k * n);
  initial.resize(m * n);
  if (!sampled && empty) a.assign(m * k, 0);
  auto reference = [&](int i, int j, float old) {
    float dot = 0;
    for (int t = 0; t < k; ++t) dot += a[i * k + t] * b[t * n + j];
    return c.alpha * dot + c.beta * old;
  };

  void* output = nullptr;
  auto dense = [&](const char* label, const std::vector<float>& x, int rows,
                   int cols, bool trans, bool col,
                   bool writable = false) -> mcsparseDnMatDescr_t {
    void* data = p.Upload(Pack(x, rows, cols, trans != col), writable);
    if (writable) output = data;
    if (trans) std::swap(rows, cols);
    const int ld = std::max(1, col ? rows : cols);
    mcsparseDnMatDescr_t desc;
    STEP(label,
         mcsparseCreateDnMat(&desc, rows, cols, ld, data, MACA_R_32F,
                             col ? MCSPARSE_ORDER_COL : MCSPARSE_ORDER_ROW));
    p.Own(desc);
    return desc;
  };

  constexpr auto normal = MCSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto transpose = MCSPARSE_OPERATION_TRANSPOSE;
  const auto op_a = c.ta ? transpose : normal;
  const auto op_b = c.tb ? transpose : normal;
  std::vector<float> expected;
  size_t bytes = 0;
  if (sampled) {
    auto left = dense("createA", a, m, k, c.ta, c.col1);
    auto right = dense("createB", b, k, n, c.tb, c.col2);
    Csr mask{m, n, std::vector<int>(m + 1), {}, {}};
    // At (0, 1) the stored zero must receive a nonzero dot product.
    if (m && n && !empty) mask = {m, n, {0, 2, 2, 3}, {0, 1, 0}, {3, 0, -2}};
    for (int i = 0; i < m; ++i) {
      for (int q = mask.offsets[i]; q < mask.offsets[i + 1]; ++q) {
        expected.push_back(reference(i, mask.indices[q], mask.values[q]));
      }
    }
    auto result = p.Sparse(mask, &output);
    if (!left || !right || !result) return false;
    constexpr auto alg = MCSPARSE_SDDMM_ALG_DEFAULT;
    STEP("query",
         mcsparseSDDMM_bufferSize(p.handle, op_a, op_b, &c.alpha, left, right,
                                  &c.beta, result, MACA_R_32F, alg, &bytes));
    void* buffer = p.Workspace(bytes);
    if (c.preprocess) {
      STEP("preprocess",
           mcsparseSDDMM_preprocess(p.handle, op_a, op_b, &c.alpha, left, right,
                                    &c.beta, result, MACA_R_32F, alg, buffer));
    }
    STEP("execute", mcsparseSDDMM(p.handle, op_a, op_b, &c.alpha, left, right,
                                  &c.beta, result, MACA_R_32F, alg, buffer));
  } else {
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        expected.push_back(reference(i, j, initial[i * n + j]));
      }
    }
    Csr csr{c.ta ? k : m, c.ta ? m : k, {0}, {}, {}};
    for (int i = 0; i < csr.rows; ++i) {
      for (int j = 0; j < csr.cols; ++j) {
        float x = a[c.ta ? j * k + i : i * k + j];
        const bool stored_zero = c.scenario == "stored_zero" &&
                                 (c.ta ? i == 2 && j == 0 : i == 0 && j == 2);
        if (x == 0 && !stored_zero) continue;
        csr.indices.push_back(j);
        csr.values.push_back(x);
      }
      csr.offsets.push_back(static_cast<int>(csr.values.size()));
    }
    auto left = p.Sparse(csr);
    if (!left) return false;
    if (mv) {
      mcsparseDnVecDescr_t x, y;
      void* input = p.Upload(b);
      output = p.Upload(initial, true);
      STEP("createX", mcsparseCreateDnVec(&x, k, input, MACA_R_32F));
      p.Own(x);
      STEP("createY", mcsparseCreateDnVec(&y, m, output, MACA_R_32F));
      p.Own(y);
      constexpr auto alg = MCSPARSE_SPMV_ALG_DEFAULT;
      STEP("query",
           mcsparseSpMV_bufferSize(p.handle, op_a, &c.alpha, left, x, &c.beta,
                                   y, MACA_R_32F, alg, &bytes));
      void* buffer = p.Workspace(bytes);
      STEP("execute", mcsparseSpMV(p.handle, op_a, &c.alpha, left, x, &c.beta,
                                   y, MACA_R_32F, alg, buffer));
    } else {
      auto right = dense("createB", b, k, n, c.tb, c.col1);
      auto result = dense("createC", initial, m, n, false, c.col2, true);
      if (!right || !result) return false;
      constexpr auto alg = MCSPARSE_SPMM_ALG_DEFAULT;
      STEP("query",
           mcsparseSpMM_bufferSize(p.handle, op_a, op_b, &c.alpha, left, right,
                                   &c.beta, result, MACA_R_32F, alg, &bytes));
      void* buffer = p.Workspace(bytes);
      if (c.preprocess) {
        STEP("preprocess", mcsparseSpMM_preprocess(
                               p.handle, op_a, op_b, &c.alpha, left, right,
                               &c.beta, result, MACA_R_32F, alg, buffer));
      }
      // Keep this synchronizing control out of the normal call sequence.
      if (c.audit) {
        if (!p.Verify() || p.Read<float>(output, initial.size()) !=
                               Pack(initial, m, n, c.col2))
          return false;
        std::cout << " pre_execute=intact";
      }
      STEP("execute", mcsparseSpMM(p.handle, op_a, op_b, &c.alpha, left, right,
                                   &c.beta, result, MACA_R_32F, alg, buffer));
    }
  }

  p.Sync();
  auto actual = p.Read<float>(output, expected.size());
  if (!sampled && !mv && c.col2) actual = Pack(actual, n, m, true);
  Print("values", actual);
  if (Equal(actual, expected)) return true;
  Print("expected", expected);
  return false;
}

// Track reachability separately from the sum to distinguish cancellation from
// a missing coordinate, even if the only contributing factor is an explicit 0.
Csr ReferenceProduct(const Csr& a, const Csr& b) {
  Csr c{a.rows, b.cols, {0}, {}, {}};
  for (int row = 0; row < a.rows; ++row) {
    std::vector<float> sums(b.cols);
    std::vector<bool> present(b.cols);
    for (int i = a.offsets[row]; i < a.offsets[row + 1]; ++i) {
      int k = a.indices[i];
      for (int j = b.offsets[k]; j < b.offsets[k + 1]; ++j) {
        int col = b.indices[j];
        present[col] = true;
        sums[col] += a.values[i] * b.values[j];
      }
    }
    for (int col = 0; col < b.cols; ++col) {
      if (present[col]) {
        c.indices.push_back(col);
        c.values.push_back(sums[col]);
      }
    }
    c.offsets.push_back(static_cast<int>(c.indices.size()));
  }
  return c;
}

bool Spgemm(Probe& p, const Case& c) {
  const auto& scenario = c.scenario;
  Csr a{3, 4, {0, 2, 2, 4}, {0, 1, 1, 3}, {1, 2, -1, 3}};
  Csr b{4, 2, {0, 2, 4, 4, 5}, {0, 1, 0, 1, 0}, {2, 1, -1, 3, 2}};
  if (scenario == "normal") {
    b.values[2] = 1;
  } else if (scenario == "cancel") {
    a = {1, 2, {0, 2}, {0, 1}, {1, 1}};
    b = {2, 1, {0, 1, 2}, {0, 0}, {2, -2}};
  } else if (scenario == "stored_zero") {
    a = {1, 1, {0, 1}, {0}, {0}};
    b = {1, 1, {0, 1}, {0}, {3}};
  } else if (scenario == "empty_a") {
    a = {3, 4, {0, 0, 0, 0}, {}, {}};
  } else if (scenario == "empty_b") {
    b = {4, 2, {0, 0, 0, 0, 0}, {}, {}};
  } else if (scenario == "zero_m") {
    a = {0, 4, {0}, {}, {}};
  } else if (scenario == "zero_n") {
    b = {4, 0, {0, 0, 0, 0, 0}, {}, {}};
  } else if (scenario == "zero_k") {
    a = {3, 0, {0, 0, 0, 0}, {}, {}};
    b = {0, 2, {0}, {}, {}};
  } else if (scenario != "base") {
    return false;
  }

  auto left = p.Sparse(a);
  auto right = p.Sparse(b);
  if (!left || !right) return false;
  mcsparseSpMatDescr_t out = nullptr;
  STEP("create_output",
       mcsparseCreateCsr(&out, a.rows, b.cols, 0, nullptr, nullptr, nullptr,
                         MCSPARSE_INDEX_32I, MCSPARSE_INDEX_32I,
                         MCSPARSE_INDEX_BASE_ZERO, MACA_R_32F));
  p.Own(out);
  mcsparseSpGEMMDescr_t state = nullptr;
  STEP("create_state", mcsparseSpGEMM_createDescr(&state));
  p.Own(state);
  const float alpha = 1, beta = 0;
  constexpr auto op = MCSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto alg = MCSPARSE_SPGEMM_DEFAULT;
  size_t first = 0, second = 0;
  auto estimate = [&](void* buffer) {
    return mcsparseSpGEMM_workEstimation(p.handle, op, op, &alpha, left, right,
                                         &beta, out, MACA_R_32F, alg, state,
                                         &first, buffer);
  };
  auto compute = [&](void* buffer) {
    return mcsparseSpGEMM_compute(p.handle, op, op, &alpha, left, right, &beta,
                                  out, MACA_R_32F, alg, state, &second, buffer);
  };
  STEP("estimate_query", estimate(nullptr));
  void* work1 = p.Workspace(first);
  STEP("estimate", estimate(work1));
  STEP("compute_query", compute(nullptr));
  if (c.audit) {
    int64_t m = -1, n = -1, count = -1;
    STEP("inspect_query", mcsparseSpMatGetSize(out, &m, &n, &count));
    std::cout << " query_nnz=" << count;
  }
  void* work2 = p.Workspace(second);
  STEP("compute", compute(work2));

  int64_t rows = -1, cols = -1, nnz = -1;
  STEP("get_size", mcsparseSpMatGetSize(out, &rows, &cols, &nnz));
  std::cout << " shape=" << rows << "x" << cols << " nnz=" << nnz;
  if (rows != a.rows || cols != b.cols || nnz < 0 || nnz > rows * cols) {
    return false;
  }

  void* offsets = p.Allocate((rows + 1) * sizeof(int));
  void* indices = p.Allocate(nnz * sizeof(int));
  void* values = p.Allocate(nnz * sizeof(float));
  STEP("set_pointers", mcsparseCsrSetPointers(out, offsets, indices, values));
  STEP("copy", mcsparseSpGEMM_copy(p.handle, op, op, &alpha, left, right, &beta,
                                   out, MACA_R_32F, alg, state));
  p.Sync();
  int64_t final_rows = -1, final_cols = -1, final_nnz = -1;
  STEP("final_size",
       mcsparseSpMatGetSize(out, &final_rows, &final_cols, &final_nnz));
  auto actual_offsets = p.Read<int>(offsets, rows + 1);
  auto actual_indices = p.Read<int>(indices, nnz);
  auto actual_values = p.Read<float>(values, nnz);
  Print("offsets", actual_offsets);
  Print("indices", actual_indices);
  Print("values", actual_values);
  if (rows != final_rows || cols != final_cols || nnz != final_nnz) {
    return false;
  }

  const auto ref = ReferenceProduct(a, b);
  return actual_offsets == ref.offsets && actual_indices == ref.indices &&
         Equal(actual_values, ref.values);
}

bool IsVector(const Case& c) {
  return c.op == "spblas_gather" || c.op == "spblas_scatter" ||
         c.op == "spblas_spvv";
}

std::string Id(const Case& c) {
  std::ostringstream name;
  name << c.op << "/" << c.scenario;
  if (!IsVector(c) && c.op != "spblas_spgemm") {
    name << "/" << (c.ta ? 'T' : 'N');
    if (c.op != "spblas_spmv") {
      name << (c.tb ? 'T' : 'N') << "/" << (c.col1 ? 'C' : 'R')
           << (c.col2 ? 'C' : 'R');
    }
    name << "/" << c.alpha << "," << c.beta;
  }
  return name.str();
}

std::vector<Case> Cases() {
  std::vector<Case> cases;
  for (auto op : {"spblas_gather", "spblas_scatter", "spblas_spvv"}) {
    for (auto scenario : {"base", "empty", "zero_size"})
      cases.push_back({op, scenario});
  }
  cases.push_back({"spblas_spvv", "cancel"});
  for (auto scenario : {"base", "normal", "cancel", "stored_zero", "empty_a",
                        "empty_b", "zero_m", "zero_n", "zero_k"}) {
    cases.push_back({"spblas_spgemm", scenario});
  }
  for (std::string op : {"spblas_spmv", "spblas_spmm", "spblas_sddmm"}) {
    const bool mv = op == "spblas_spmv";
    for (std::string scenario :
         {"base", "stored_zero", "empty", "zero_m", "zero_n", "zero_k"}) {
      if (mv && scenario == "zero_n") continue;
      if (op == "spblas_sddmm" && scenario == "stored_zero") continue;
      for (int bits = 0; bits < (mv ? 2 : 16); ++bits) {
        for (auto [alpha, beta] : std::vector<std::pair<float, float>>{
                 {0.5f, 2}, {1, 0}, {0, 1}, {0, 0}, {-2, -1}, {0, 2}}) {
          Case c{op, scenario};
          c.ta = bits & 1;
          c.tb = bits & 2;
          c.col1 = bits & 4;
          c.col2 = bits & 8;
          c.alpha = alpha;
          c.beta = beta;
          cases.push_back(c);
        }
      }
    }
  }
  return cases;
}

bool Run(mcsparseHandle_t handle, mcStream_t stream, mcStream_t gate,
         const std::string& suite, Case c) {
  CHECK_CALL(mcsparseSetStream(handle, stream));
  mcStream_t actual_stream;
  CHECK_CALL(mcsparseGetStream(handle, &actual_stream));
  const auto mode = c.op == "spblas_spvv" && suite != "host"
                        ? MCSPARSE_POINTER_MODE_DEVICE
                        : MCSPARSE_POINTER_MODE_HOST;
  CHECK_CALL(mcsparseSetPointerMode(handle, mode));
  mcsparsePointerMode_t actual_mode;
  CHECK_CALL(mcsparseGetPointerMode(handle, &actual_mode));
  if (actual_mode != mode || stream != actual_stream) {
    std::cerr << " Handle state mismatch.\n";
    std::exit(2);
  }
  std::cout << " mode=" << actual_mode << std::flush;
  Probe p(handle, stream, gate, suite == "null");
  c.preprocess = suite != "skip";
  c.audit = suite == "audit";
  bool ok = IsVector(c)               ? Vector(p, c)
            : c.op == "spblas_spgemm" ? Spgemm(p, c)
                                      : Matrix(p, c);
  if (!p.Verify()) {
    std::cout << " integrity=failed";
    return false;
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string suite = argc > 1 ? argv[1] : "core";
  const std::string prefix = argc > 2 ? argv[2] : "";
  if (argc > 3 || (suite != "core" && suite != "skip" && suite != "host" &&
                   suite != "null" && suite != "streams" && suite != "trace" &&
                   suite != "audit" && suite != "list")) {
    std::cerr
        << "Usage: spblas_stage0 "
           "[core|skip|host|null|streams|trace|audit|list] [case-prefix]\n";
    return 2;
  }
  if (suite == "list") {
    for (const auto& c : Cases()) {
      if (Id(c).find(prefix) == 0) std::cout << Id(c) << "\n";
    }
    return 0;
  }
  CHECK_CALL(mcSetDevice(0));
  mcDeviceProp_t prop{};
  CHECK_CALL(mcGetDeviceProperties(&prop, 0));
  mcsparseHandle_t handle;
  CHECK_CALL(mcsparseCreate(&handle));
  int version, runtime, driver;
  CHECK_CALL(mcsparseGetVersion(handle, &version));
  CHECK_CALL(mcRuntimeGetVersion(&runtime));
  CHECK_CALL(mcDriverGetVersion(&driver));
  mcsparsePointerMode_t initial;
  CHECK_CALL(mcsparseGetPointerMode(handle, &initial));
  std::cout << "device=" << prop.name << " runtime=" << runtime
            << " driver=" << driver << " mcsparse=" << version
            << " initial_mode=" << initial << "\n";
  mcStream_t streams[3] = {};
  for (int i : {1, 2})
    CHECK_CALL(mcStreamCreateWithFlags(&streams[i], mcStreamNonBlocking));

  int passed = 0, failed = 0;
  for (auto c : Cases()) {
    const auto id = Id(c);
    if (id.find(prefix) != 0) continue;
    const bool matrix = c.op == "spblas_spmm" || c.op == "spblas_sddmm";
    const bool primary = c.scenario == "base" && !c.ta && !c.tb && !c.col1 &&
                         !c.col2 && c.alpha == 0.5f;
    if ((suite == "trace" || suite == "streams") && !primary) continue;
    if (suite == "audit" && c.op != "spblas_spgemm" &&
        (c.op != "spblas_spmm" || c.tb || c.col1 || c.col2))
      continue;
    if (suite == "skip" && (!matrix || c.scenario != "base" || c.alpha != 0.5f))
      continue;
    // A host-mode handle with device output can terminate the process on
    // empty vectors. Require an explicit, isolated case for this control.
    if (suite == "host" && (c.op != "spblas_spvv" || prefix != id)) continue;
    if (suite == "null" &&
        (c.op != "spblas_spgemm" ||
         (c.scenario.find("zero_") != 0 && c.scenario.find("empty_") != 0)))
      continue;
    const int count = suite == "streams" || suite == "trace" ? 3 : 1;
    for (int i = 0; i < count; ++i) {
      int sid = suite == "streams" ? i : 1;
      int gate = suite == "trace" ? i : 0;
      std::cout << "case=" << id << " suite=" << suite << " stream=" << sid
                << " gate=" << gate;
      bool ok = Run(handle, streams[sid], streams[gate], suite, c);
      std::cout << (ok ? " PASS" : " FAIL") << std::endl;
      if (ok)
        ++passed;
      else
        ++failed;
    }
  }
  CHECK_CALL(mcsparseDestroy(handle));
  for (int i : {1, 2}) CHECK_CALL(mcStreamDestroy(streams[i]));
  std::cout << "passed=" << passed << " failed=" << failed << "\n";
  return passed + failed == 0 ? 2 : failed ? 1 : 0;
}
