#ifndef INFINI_OPS_METAX_BLAS_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_MCBLAS_H_

#include "native/cuda/metax/blas.h"
#include "native/cuda/ops/blas/matrix.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

struct MetaxBlas : Blas<Device::Type::kMetax> {
  static constexpr auto BlasSetPointerMode = mcblasSetPointerMode;
  static constexpr auto BLAS_POINTER_MODE_HOST = MCBLAS_POINTER_MODE_HOST;
  static constexpr auto BLAS_POINTER_MODE_DEVICE = MCBLAS_POINTER_MODE_DEVICE;

  static constexpr auto BlasSaxpy = mcblasSaxpy;
  static constexpr auto BlasSscal = mcblasSscal;
  static constexpr auto BlasScopy = mcblasScopy;
  static constexpr auto BlasSswap = mcblasSswap;
  static constexpr auto BlasSrot = mcblasSrot;
  static constexpr auto BlasSrotm = mcblasSrotm;
  static constexpr auto BlasSasum = mcblasSasum;
  static constexpr auto BlasSgemv = mcblasSgemv;
  static constexpr auto BlasSger = mcblasSger;
  static constexpr auto BlasSgeam = mcblasSgeam;
};

template <>
class Operator<blas::Axpy, Device::Type::kMetax> : public BlasAxpy<MetaxBlas> {
 public:
  using BlasAxpy<MetaxBlas>::BlasAxpy;
};

template <>
class Operator<blas::Scal, Device::Type::kMetax> : public BlasScal<MetaxBlas> {
 public:
  using BlasScal<MetaxBlas>::BlasScal;
};

template <>
class Operator<blas::Copy, Device::Type::kMetax>
    : public BlasTransfer<MetaxBlas, blas::Copy> {
 public:
  using BlasTransfer<MetaxBlas, blas::Copy>::BlasTransfer;
};

template <>
class Operator<blas::Swap, Device::Type::kMetax>
    : public BlasTransfer<MetaxBlas, blas::Swap> {
 public:
  using BlasTransfer<MetaxBlas, blas::Swap>::BlasTransfer;
};

template <>
class Operator<blas::Rot, Device::Type::kMetax> : public BlasRot<MetaxBlas> {
 public:
  using BlasRot<MetaxBlas>::BlasRot;
};

template <>
class Operator<blas::Rotm, Device::Type::kMetax> : public BlasRotm<MetaxBlas> {
 public:
  using BlasRotm<MetaxBlas>::BlasRotm;
};

template <>
class Operator<blas::Asum, Device::Type::kMetax> : public BlasAsum<MetaxBlas> {
 public:
  using BlasAsum<MetaxBlas>::BlasAsum;
};

template <>
class Operator<blas::Gemv, Device::Type::kMetax> : public BlasGemv<MetaxBlas> {
 public:
  using BlasGemv<MetaxBlas>::BlasGemv;
};

template <>
class Operator<blas::Ger, Device::Type::kMetax> : public BlasGer<MetaxBlas> {
 public:
  using BlasGer<MetaxBlas>::BlasGer;
};

template <>
class Operator<blas::Sgemm, Device::Type::kMetax>
    : public BlasSgemm<MetaxBlas> {
 public:
  using BlasSgemm<MetaxBlas>::BlasSgemm;
};

}  // namespace infini::ops

#endif
