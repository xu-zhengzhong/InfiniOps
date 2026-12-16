#ifndef INFINI_OPS_CUDA_SPARSE_VECTOR_H_
#define INFINI_OPS_CUDA_SPARSE_VECTOR_H_

#include <infini/rt/device_guard.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <mutex>

#include "common/op_utils/spblas_vector.h"

namespace infini::ops {

// Each asynchronous submission owns its handle and descriptors until the
// recorded event completes, even if the next invocation changes streams.
template <typename Backend>
class CudaSparseVectorQueue {
 public:
  template <typename Execute>
  void Submit(const SparseTensor& x, const Tensor& y, void* stream,
              Execute execute) {
    if (x.nnz() == 0) return;
    infini::rt::DeviceGuard guard(Backend::kDeviceType, x.device().index(),
                                  true);
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.remove_if([](const Call& call) { return call.Complete(); });
    pending_.emplace_back(x, y, static_cast<typename Backend::Stream>(stream),
                          execute);
  }

 private:
  static void Check(int status, const char* phase) {
    if (status != 0) {
      std::fprintf(stderr, "Sparse vector %s failed (%d).\n", phase, status);
      std::abort();
    }
  }

  class Call {
   public:
    template <typename Execute>
    Call(const SparseTensor& x, const Tensor& y,
         typename Backend::Stream stream, Execute execute)
        : device_index_{x.device().index()} {
      const auto size = static_cast<std::int64_t>(y.size(0));
      const auto nnz = static_cast<std::int64_t>(x.nnz());
      Check(Backend::SparseCreate(&handle_), "handle creation");
      Check(Backend::SparseSetStream(handle_, stream), "stream selection");
      Check(Backend::SparseSetPointerMode(handle_, Backend::kHostPointerMode),
            "pointer mode selection");
      Check(Backend::CreateSparseVector(
                &sparse_, size, nnz, const_cast<void*>(x.indices()->data()),
                const_cast<void*>(x.values().data()), Backend::kInt32Index,
                Backend::kZeroBase, Backend::kFloat32),
            "COO descriptor creation");
      Check(Backend::CreateDenseVector(
                &dense_, size, const_cast<void*>(y.data()), Backend::kFloat32),
            "dense descriptor creation");
      Check(Backend::EventCreate(&done_), "event creation");
      Check(execute(handle_, sparse_, dense_), "execution");
      Check(Backend::EventRecord(done_, stream), "event recording");
    }

    Call(const Call&) = delete;

    Call& operator=(const Call&) = delete;

    bool Complete() const {
      const auto status = Backend::EventQuery(done_);
      if (status == Backend::kEventNotReady) return false;
      Check(status, "event query");
      return true;
    }

    ~Call() {
      infini::rt::DeviceGuard guard(Backend::kDeviceType, device_index_);
      if (!guard.active()) Check(-1, "cleanup device selection");
      Check(Backend::EventSynchronize(done_), "event synchronization");
      Check(Backend::EventDestroy(done_), "event destruction");
      Check(Backend::DestroyDenseVector(dense_),
            "dense descriptor destruction");
      Check(Backend::DestroySparseVector(sparse_),
            "COO descriptor destruction");
      Check(Backend::SparseDestroy(handle_), "handle destruction");
    }

   private:
    int device_index_;

    typename Backend::SparseHandle handle_{};

    typename Backend::SparseVector sparse_{};

    typename Backend::DenseVector dense_{};

    typename Backend::Event done_{};
  };

  std::mutex mutex_;

  std::list<Call> pending_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_SPARSE_VECTOR_H_
