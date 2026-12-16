#ifndef INFINI_OPS_METAX_SPBLAS_SCATTER_MCSPARSE_H_
#define INFINI_OPS_METAX_SPBLAS_SCATTER_MCSPARSE_H_

#ifdef INFINI_OPS_HAS_SPARSE

#include "native/cuda/metax/sparse.h"
#include "native/cuda/ops/spblas_scatter/sparse.h"

namespace infini::ops {

template <>
class Operator<SpblasScatter, Device::Type::kMetax, 0>
    : public CudaSpblasScatter<MetaxSparse> {
 public:
  using CudaSpblasScatter<MetaxSparse>::CudaSpblasScatter;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_METAX_SPBLAS_SCATTER_MCSPARSE_H_
