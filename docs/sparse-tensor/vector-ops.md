# Sparse vector operators

The public C++ header `<infini/ops.h>` exports `SparseLayout` and
`SparseTensor` as aliases of the InfiniRT types in sparse builds.
See the [build options](../build.md). Python factories retain references to
the component tensors. C++ views borrow their storage. Keep all buffers alive
until the last use on every participating stream completes.

- `sparse_coo_tensor(indices, values, size=(N,))` takes int32 coordinates of
  shape `[1, nnz]` and FP32 values of shape `[nnz]`.
- `sparse_csr_tensor(crow_indices, col_indices, values, size=(M, N))` takes
  int32 row offsets of length M + 1, int32 column indices and FP32 values
  of length nnz. CSR supports construction and validation here.

Use contiguous components on one device. Indices must be zero-based, in
bounds and strictly increasing within the vector or each row. Row offsets
start at zero, never decrease and end at nnz. Stored zeros count toward nnz.
Factories check metadata. After changing coordinates, the caller must
guarantee these invariants before computation. The optional Python
`check_sparse_tensor_invariants(x)` and C++
`CheckSparseTensorInvariants(x, stream)` return a boolean and may wait for
the stream and read indices on the host. Regular calls do no host index scan.

The two operations follow the mcSPARSE Generic API for a contiguous FP32
vector and a COO vector of the same length. They use native implementation
index 0 on MetaX and Cambricon. Do not overlap a written component with
any input. No external workspace is required. Calls with zero stored
entries leave the buffers unchanged. Python uses the tensor device's current
stream unless an explicit raw `stream=` handle is supplied. Use a C++
`Handle` to select a non-default stream. Graph capture is unsupported.

## Gather

`SpblasGather::Call(y, x)` implements `mcsparseGather`. It overwrites only
`x.values[i]` with `y[x.indices[0, i]]`.

```python
import torch
import infini.ops as ops

device = "cuda"  # Use "mlu" on Cambricon.
y = torch.tensor([2., -3., 4., 5., -6., 7.], device=device)
indices = torch.tensor([[0, 2, 5]], dtype=torch.int32, device=device)
values = torch.tensor([3., 0., -2.], device=device)
x = ops.sparse_coo_tensor(indices, values, size=(6,))
assert ops.check_sparse_tensor_invariants(x)
ops.spblas_gather(y, x, implementation_index=0)
assert values.tolist() == [2., 4., 7.]
```

## Scatter

`SpblasScatter::Call(x, y)` implements `mcsparseScatter`. It overwrites
`y[x.indices[0, i]]` with `x.values[i]` without accumulation and preserves
all other entries. Starting with the same device and coordinates as above,
reinitialize both vectors before running this example.

```python
y = torch.tensor([2., -3., 4., 5., -6., 7.], device=device)
values = torch.tensor([3., 0., -2.], device=device)
x = ops.sparse_coo_tensor(indices, values, size=(6,))
ops.spblas_scatter(x, y, implementation_index=0)
assert y.tolist() == [3., -3., 0., 5., -6., -2.]
```
