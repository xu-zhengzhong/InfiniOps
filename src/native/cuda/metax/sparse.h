#ifndef INFINI_OPS_METAX_SPARSE_H_
#define INFINI_OPS_METAX_SPARSE_H_

#include <mcsparse/mcsparse.h>

#include "native/cuda/metax/runtime_.h"

namespace infini::ops {

struct MetaxSparse : Runtime<Device::Type::kMetax> {
  using SparseHandle = mcsparseHandle_t;

  using SparseVector = mcsparseSpVecDescr_t;

  using DenseVector = mcsparseDnVecDescr_t;

  static constexpr auto SparseCreate = mcsparseCreate;

  static constexpr auto SparseDestroy = mcsparseDestroy;

  static constexpr auto SparseSetStream = mcsparseSetStream;

  static constexpr auto SparseSetPointerMode = mcsparseSetPointerMode;

  static constexpr auto kHostPointerMode = MCSPARSE_POINTER_MODE_HOST;

  static constexpr auto kFloat32 = MACA_R_32F;

  static constexpr auto kInt32Index = MCSPARSE_INDEX_32I;

  static constexpr auto kZeroBase = MCSPARSE_INDEX_BASE_ZERO;

  static constexpr auto CreateSparseVector = mcsparseCreateSpVec;

  static constexpr auto DestroySparseVector = mcsparseDestroySpVec;

  static constexpr auto CreateDenseVector = mcsparseCreateDnVec;

  static constexpr auto DestroyDenseVector = mcsparseDestroyDnVec;

  static constexpr auto Gather = mcsparseGather;

  static constexpr auto Scatter = mcsparseScatter;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_SPARSE_H_
