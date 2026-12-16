#ifndef INFINI_OPS_METAX_SPBLAS_GATHER_MCSPARSE_H_
#define INFINI_OPS_METAX_SPBLAS_GATHER_MCSPARSE_H_

#ifdef INFINI_OPS_HAS_SPARSE

#include "native/cuda/metax/sparse.h"
#include "native/cuda/ops/spblas_gather/sparse.h"

namespace infini::ops {

template <>
class Operator<SpblasGather, Device::Type::kMetax, 0>
    : public CudaSpblasGather<MetaxSparse> {
 public:
  using CudaSpblasGather<MetaxSparse>::CudaSpblasGather;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_METAX_SPBLAS_GATHER_MCSPARSE_H_
