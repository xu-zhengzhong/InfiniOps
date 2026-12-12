import infini.ops as ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(ops, "ToDense"):
    pytest.skip("ToDense is outside the selected operator set", allow_module_level=True)


def _check(x, implementation_index=None):
    out = torch.full(x.shape, torch.nan, device=x.device)
    result = ops.to_dense(
        x, out, stream=get_stream(x.device), implementation_index=implementation_index
    )
    assert result is None
    torch.testing.assert_close(out, x.to_dense())


@pytest.mark.smoke
@pytest.mark.parametrize("coalesce", [False, True])
def test_coo_duplicate_coordinates(device, implementation_index, coalesce):
    # The transposed input and the narrowed result of coalesce can both have
    # non-contiguous indices.
    indices = torch.tensor([[2, 1], [0, 3], [2, 1], [1, 0]], device=device).T
    values = torch.tensor([2.0, 0, -1, 0, 3, 0, 0, 0], device=device)[::2]
    x = torch.sparse_coo_tensor(indices, values, (3, 5), check_invariants=True)
    if coalesce:
        x = x.coalesce()
    _check(x, implementation_index)
    assert x.is_coalesced() == coalesce
    assert x._nnz() == (3 if coalesce else 4)


@pytest.mark.smoke
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_csr_empty_rows(device, implementation_index, index_dtype):
    rows = torch.tensor([0, 0, 2, 2, 3, 3], dtype=index_dtype, device=device)
    cols = torch.tensor([0, 2, 1], dtype=index_dtype, device=device)
    values = torch.tensor([4.0, 0, 0, 0, -3, 0], device=device)[::2]
    x = torch.sparse_csr_tensor(rows, cols, values, (5, 3), check_invariants=True)
    _check(x, implementation_index)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (3, 7)])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.sparse_csr])
def test_empty(device, layout, shape):
    x = torch.zeros(shape, device=device).to_sparse(layout=layout)
    _check(x)


def test_reuse_cache(device):
    for k in range(4):
        indices = torch.tensor([[0, 0], [k, k]], device=device)
        values = torch.tensor([2.0, float(k)], device=device)
        x = torch.sparse_coo_tensor(indices, values, (1, 4), check_invariants=True)
        _check(x)
    ops.ToDense.clear_cache()


def test_metadata_errors(device):
    matrix = torch.eye(3, device=device)
    x = matrix.to_sparse()
    for invalid in (matrix, matrix.to_sparse(1), matrix.to_sparse_csc(), x.double()):
        with pytest.raises(ValueError):
            ops.to_dense(invalid, matrix)
    for out in (matrix.T, matrix.ravel(), matrix.double(), x):
        with pytest.raises(ValueError):
            ops.to_dense(x, out)
    with pytest.raises(ValueError):
        ops.to_dense(x, matrix, implementation_index=123)
    torch.testing.assert_close(matrix, torch.eye(3, device=device))


def test_overlapping_storage_on_cache_hit(device):
    out = torch.arange(6, device=device, dtype=torch.float32).reshape(2, 3)
    indices = torch.tensor([[0, 1], [1, 2]], device=device)
    x = torch.sparse_coo_tensor(indices, out[1, :2], out.shape, check_invariants=True)
    _check(x)
    before = out.clone()
    with pytest.raises(ValueError, match="overlap"):
        ops.to_dense(x, out)
    torch.testing.assert_close(out, before)


def test_cpu_invalid_indices_preserve_output(device):
    if device != "cpu":
        pytest.skip("Only the CPU provider checks index contents synchronously")
    out = torch.full((2, 3), 7.0)
    values = torch.ones(2)
    invalid = [
        torch.sparse_coo_tensor(coords, values, out.shape, check_invariants=False)
        for coords in ([[0, -1], [0, 2]], [[0, 1], [0, 3]])
    ]
    invalid.extend(
        torch.sparse_csr_tensor(
            rows, columns, values, out.shape, check_invariants=False
        )
        for rows, columns in (
            ([1, 1, 2], [0, 1]),
            ([0, 3, 2], [0, 1]),
            ([0, 1, 1], [0, 1]),
            ([0, 0, 2], [0, 0]),
            ([0, 0, 2], [2, 1]),
            ([0, 1, 2], [2, 3]),
        )
    )
    for x in invalid:
        with pytest.raises(ValueError):
            ops.to_dense(x, out)
        torch.testing.assert_close(out, torch.full_like(out, 7))
