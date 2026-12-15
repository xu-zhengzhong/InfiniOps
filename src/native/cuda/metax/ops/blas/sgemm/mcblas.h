#ifndef INFINI_OPS_METAX_BLAS_SGEMM_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_SGEMM_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/matrix.h"

namespace infini::ops {

template <>
class Operator<blas::Sgemm, Device::Type::kMetax>
    : public BlasSgemm<MetaxBlas> {
 public:
  using BlasSgemm<MetaxBlas>::BlasSgemm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_SGEMM_MCBLAS_H_
