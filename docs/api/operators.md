# Operators

InfiniOps operators are C++ classes with generated Python bindings. They share
a common dispatch model across devices and backend implementations.

## Public Call Shape

Python users call generated functions from `infini.ops`:

```python
import infini.ops

infini.ops.gemm(a, b, out)
```

C++ users call documented operator classes:

```cpp
infini::ops::Gemm::Call(a, b, out);
```

For calls that need a stream, workspace, or implementation selection, pass
`Handle` and `Config` explicitly:

```cpp
infini::ops::Handle handle;
infini::ops::Config config;

config.set_implementation_index(1);
infini::ops::Gemm::Call(handle, config, a, b, out);
```

## Dispatch Model

Each operator has:

- a base class under `src/base/<op>.h`
- zero or more native implementations under `src/native/.../ops/<op>/`
- optional PyTorch C++ implementations under `src/torch/ops/<op>/`
- generated wrappers and Python bindings under `generated/`
- tests under `tests/test_<op>.py`

`Operator<Key, Device, Index>` specializations provide concrete
implementations. `Device` selects the backend and `Index` selects the
implementation slot for that operator on that backend.

## Implementation Indexes

Implementation indexes are local to an operator and device. Use an explicit
index only when the backend exposes multiple implementations for the same
operator.

Generated ATen-backed wrappers reserve implementation index `8`. Hand-written
backend implementations must avoid colliding with existing implementations for
the same operator.

## Operator Cache

`Operator::Call(...)` caches constructed operator instances per thread. The
cache key includes the config implementation index and tensor/scalar geometry.
Tests can call `clear_cache()` on generated Python operator classes for module
isolation.

Code that changes tensor geometry, backend implementation selection, or
workspace assumptions should account for this caching behavior.

## Tracing Calls

Set `INFINI_OPS_TRACE_CALLS=1` to print each call that reaches the InfiniOps
dispatcher. Each line starts with the triggering environment variable and is
followed by a JSON object containing the operator, device, and implementation
index:

```text
[INFINI_OPS_TRACE_CALLS] {"operator_name": "Gemm", "device_type": "iluvatar", "implementation": 0}
```

Tracing is disabled by default.

## Adding an Operator

The standard path for a native operator is:

1. Add the base class in `src/base/<op>.h`.
2. Add one or more backend implementations under `src/native/.../ops/<op>/`.
3. Add or update generated wrapper inputs if needed.
4. Add focused tests under `tests/test_<op>.py`.
5. Validate a smoke build plus the focused test on every affected backend.

Before defining the public base interface, follow
[Operator API Alignment](../operator-api-alignment.md) to select an upstream
target and design the canonical name, parameter list, overloads, and return
contract.

For PyTorch ATen-backed operators, see
[Adding ATen-backed operators](../aten-operators.md). That page explains the
generated backend path and the hand-written ATen backend path.

## Smoke Coverage

Smoke builds use an operator allowlist to keep routine validation short:

```bash
python -m pip install .[dev] --no-build-isolation --no-deps \
  --config-settings=cmake.define.INFINI_RT_ROOT=/path/to/infini-rt-prefix \
  --config-settings=cmake.define.WITH_CPU=ON \
  --config-settings=cmake.define.INFINI_OPS_SMOKE_BUILD=ON
```

Then run:

```bash
python -m pytest tests -m smoke -q
```

Use full builds and broader tests for shared dispatch, wrapper generation,
backend infrastructure, or high-risk operator changes.

## ToDense

`ToDense::Call(input, out)` and `ToDense::Call(handle, config, input, out)`
expand an FP32 [SparseTensor](core-types.md#sparsetensor) into a contiguous,
same-shape FP32 matrix on the same device. The output must be disjoint from
the byte spans of all input components. Empty entries are set to zero on
every call. Components can have nonnegative strides.

This is the two-dimensional, scalar-valued forward subset of
[PyTorch Tensor.to_dense](https://docs.pytorch.org/docs/2.11/generated/torch.Tensor.to_dense.html).
The caller supplies the output and there is no type conversion or autograd.

- COO takes INT64 indices of shape `[2, nnz]` and sums repeated coordinates.
- CSR takes INT32 or INT64 row offsets from zero to `nnz` in nondecreasing
  order. Column indices must be strictly increasing within each row.
- All coordinates must be in bounds. The native CPU implementation checks
  index contents before writing the output.

Python accepts a PyTorch COO or CSR input directly. The sparse object is
unpacked without copying or coalescing the buffers. Lazy negative output
views (`out.is_neg()`) are unsupported. The function returns `None` and
supports the usual `stream` and `implementation_index` keywords.

```python
import infini.ops
import torch

x = torch.sparse_coo_tensor([[0, 1, 1], [1, 2, 2]], [4.0, 2.0, 3.0], (2, 3))
out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
infini.ops.to_dense(x, out)
torch.testing.assert_close(out, x.to_dense())
```

The NVIDIA implementation uses the supplied stream (default 0) for both
clearing the output and writing entries. Pass the current CUDA stream
explicitly when using a non-default stream. Keep the input and output
storage alive through completion and order any cross-stream uses. COO
atomic additions can vary in floating-point summation order. The kernels
guard memory accesses without reading back or synchronizing index data.
Invalid CUDA index contents have no defined numerical result and may not
raise an error.
