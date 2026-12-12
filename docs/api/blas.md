# Cambricon BLAS operators

These operators use BANG C on the current MLU (native slot 0). They write
into caller-provided storage and return `None` in Python or `void` in C++.
Python exposes functions such as `infini.ops.blas_axpy` and classes such as
`infini.ops.BlasAxpy` for implementation queries.

```python
import torch
import torch_mlu
import infini.ops as ops

x = torch.tensor([1.0, 2.0], device="mlu", dtype=torch.float32)
y = torch.tensor([3.0, 4.0], device="mlu", dtype=torch.float32)
ops.blas_axpy(x, 2.0, y, stream=torch.mlu.current_stream().mlu_stream)
# y now contains [5.0, 8.0].
```

In C++, include `<infini/ops.h>` and call the corresponding class in
`infini::ops::blas` with the same arguments.

```cpp
infini::ops::blas::Axpy::Call(x, 2.0f, y);
```

Use FP32 tensors on the same device and host `float` coefficients. Supply the
current device's stream through the Python `stream` keyword or a C++ `Handle`.
Vectors are one-dimensional with positive element strides. Lengths must match
for pairwise vector operations. Distinct arguments may share storage only
when both are read-only. The overlap check includes gaps in a strided view,
so interleaved views of the same buffer can be rejected.

## Vector updates

| Python function | C++ class | Effect |
| --- | --- | --- |
| `blas_axpy(x, alpha, y)` | `blas::Axpy` | Replace y with `alpha*x + y`. Zero alpha leaves y unchanged. |
| `blas_scal(x, alpha)` | `blas::Scal` | Multiply x in place by alpha. |
| `blas_copy(x, y)` | `blas::Copy` | Copy x into y without broadcasting. |
| `blas_swap(x, y)` | `blas::Swap` | Exchange the two vectors. |

Empty vectors need no updates. To build a subset, list the Python names in
[`INFINI_OPS_OPS`](../build.md) with `WITH_CAMBRICON=ON`. The default smoke
build omits BLAS.

## Plane rotations

- `blas_rot(x, y, c, s)` (`blas::Rot`) replaces the pair with
  `(c*x + s*y, c*y - s*x)` using the original values.
- `blas_rotm(x, y, param)` (`blas::Rotm`) applies a modified rotation in place.
  Supply a contiguous five-element FP32 device vector
  `[flag, h11, h21, h12, h22]`. The caller must provide a valid flag.
  Use -2 for the identity, -1 for the full matrix, 0 for unit diagonal
  entries, or 1 for fixed off-diagonal entries `h12=1` and `h21=-1`.
  Coefficients replaced by constants are ignored.

## Scalar reductions

Provide a zero-dimensional FP32 tensor as `out`. Empty inputs write zero.

| Python function | C++ class | Result |
| --- | --- | --- |
| `blas_dot(x, y, out)` | `blas::Dot` | Inner product |
| `blas_asum(x, out)` | `blas::Asum` | Sum of absolute values |
| `blas_nrm2(x, out)` | `blas::Nrm2` | Euclidean norm computed with scaled sums of squares |

The norm propagates NaN even in the presence of infinity. All reductions
write to device memory on the caller's stream and require no workspace.

## Index reductions

`blas_iamax(x, out)` (`blas::Iamax`) and `blas_iamin(x, out)` (`blas::Iamin`)
write the **1-based logical index** of the largest or smallest absolute
value to a zero-dimensional INT32 device tensor. The first tie wins.
If any element is NaN, both return its first position. An empty vector
writes zero. The vector length must fit in INT32.

## Matrix and vector operations

Use a two-dimensional FP32 matrix in row-major or column-major order.
Padding between rows or columns is allowed. The leading dimension is the
distance in elements between their starts and must cover a full row or column.

| Python function | C++ class | Effect |
| --- | --- | --- |
| `blas_gemv(a, x, alpha, beta, trans, y)` | `blas::Gemv` | `y ← alpha*op(A)*x + beta*y` |
| `blas_ger(x, y, alpha, a)` | `blas::Ger` | `A ← A + alpha*x*yᵀ` |

For GEMV, `trans=True` selects the transpose independently of storage order.
The shape of `op(A)` must be `(len(y), len(x))`. Zero beta skips the read of
the previous y. GER requires `A.shape == (len(x), len(y))`. Both operations
skip the product for zero alpha and leave the destination untouched if
either matrix dimension is zero.

## Matrix multiplication

`blas_sgemm(a, b, alpha, beta, trans_a, trans_b, c)` (`blas::Sgemm`) updates
`C ← alpha*op(A)*op(B) + beta*C` in FP32. Set each transpose flag independently.
The shapes of `op(A)`, `op(B)` and `C` must be `(M, K)`, `(K, N)` and `(M, N)`.
Each matrix can have its own row-major or column-major layout and padding.
A and B may share storage. C must be disjoint from both inputs.

Zero M or N leaves C untouched. Zero K or alpha skips the product and scales
C by beta. Zero beta skips the read of the previous C, including when the
product is skipped. This operation has a separate entry point from `gemm`.
