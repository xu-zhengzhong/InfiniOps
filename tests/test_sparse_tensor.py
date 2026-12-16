"""Installed sparse views, index validation and public C++ API."""

import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import weakref

import pytest
import torch

import infini.ops as ops

from tests.test_cpp_api import _compile_cpp, _run
from tests.utils import get_available_devices, get_stream


pytestmark = pytest.mark.skipif(
    not hasattr(ops, "SparseTensor"), reason="sparse bindings disabled"
)


@pytest.fixture(params=[d for d in get_available_devices() if d in ("cuda", "mlu")])
def accelerator(request):
    return request.param


def test_coo_ownership_and_rebinding(accelerator):
    indices = torch.tensor([[0, 2, 5]], dtype=torch.int32, device=accelerator)
    values = torch.tensor([3.0, 0, -2], device=accelerator)
    x = ops.sparse_coo_tensor(indices, values, size=(6,))
    refs = weakref.ref(indices), weakref.ref(values)
    del indices, values
    gc.collect()
    assert x.indices is refs[0]() and x.values is refs[1]()
    assert x.layout == ops.SparseLayout.kCoo
    assert x.crow_indices is None and x.col_indices is None
    assert x.nnz == 3 and x.ndim == 1 and x.shape == (6,)
    assert x.dtype == torch.float32 and x.device == x.values.device
    assert ops.check_sparse_tensor_invariants(x)
    x.indices.resize_(1, 2)

    with pytest.raises(ValueError):
        ops.check_sparse_tensor_invariants(x)

    del x
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("coordinates", [[-1, 2], [0, 6], [2, 2], [3, 2]])
def test_invalid_coo(accelerator, coordinates):
    indices = torch.tensor([coordinates], dtype=torch.int32, device=accelerator)
    values = torch.zeros(2, device=accelerator)
    x = ops.sparse_coo_tensor(indices, values, (6,))
    assert not ops.check_sparse_tensor_invariants(x)
    indices.copy_(torch.tensor([[0, 5]], dtype=torch.int32, device=accelerator))
    assert ops.check_sparse_tensor_invariants(x, stream=get_stream(accelerator))


@pytest.mark.parametrize(
    "rows, columns, valid",
    [
        ([0], [], True),
        ([0, 0, 0], [], True),
        ([0, 2, 2, 4], [0, 1, 1, 3], True),
        ([1, 2], [0, 1], False),
        ([0, 1], [0, 1], False),
        ([0, 2, 1, 2], [0, 1], False),
        ([0, -1, 2], [0, 1], False),
        ([0, 3, 2], [0, 1], False),
        ([0, 2], [0, 0], False),
        ([0, 2], [1, 0], False),
        ([0, 1], [-1], False),
        ([0, 1], [4], False),
    ],
)
def test_csr_invariants(accelerator, rows, columns, valid):
    crow = torch.tensor(rows, device=accelerator, dtype=torch.int32)
    col = torch.tensor(columns, device=accelerator, dtype=torch.int32)
    values = torch.zeros(len(columns), device=accelerator)
    shape = len(rows) - 1, 4
    matrix = ops.sparse_csr_tensor(crow, col, values, size=shape)
    refs = [weakref.ref(component) for component in (crow, col, values)]
    del crow, col, values
    assert matrix.crow_indices is refs[0]() and matrix.col_indices is refs[1]()
    assert matrix.values is refs[2]() and matrix.indices is None
    assert matrix.layout == ops.SparseLayout.kCsr
    assert matrix.nnz == len(columns) and matrix.shape == shape

    backend = getattr(torch, accelerator)
    stream = backend.Stream()
    backend.current_stream().synchronize()

    with backend.stream(stream):
        assert ops.check_sparse_tensor_invariants(matrix) is valid


def test_metadata_rejection(accelerator):
    indices = torch.zeros((1, 2), device=accelerator, dtype=torch.int32)
    values = torch.zeros(2, device=accelerator)

    for coords, data, size in (
        (indices, values, (1,)),
        (indices, values, (1, 2)),
        (indices[0], values, (2,)),
        (indices.long(), values, (2,)),
        (indices, values.half(), (2,)),
        (indices, values.cpu(), (2,)),
        (indices, values[:1], (2,)),
        (indices, values.repeat(2)[::2], (2,)),
    ):
        with pytest.raises(ValueError):
            ops.sparse_coo_tensor(coords, data, size)

    with pytest.raises((TypeError, OverflowError)):
        ops.sparse_coo_tensor(indices, values, (-1,))

    with pytest.raises(ValueError):
        ops.sparse_csr_tensor(indices[0], indices[0], values, (3, 4))


def test_installed_cpp(tmp_path, accelerator):
    if not all(hasattr(ops, op) for op in ("SpblasGather", "SpblasScatter")):
        pytest.skip("both sparse vector operators required")

    source = Path(__file__).with_name("sparse_consumer.cc").read_text()
    binary = _compile_cpp(tmp_path, "sparse_consumer", source)
    platform = {"cuda": "metax", "mlu": "cambricon"}[accelerator]
    result = _run(
        [str(binary), platform],
        env={
            **os.environ,
            "INFINI_OPS_TRACE_CALLS_DETAILED": "1",
            "INFINI_OPS_ENABLE_AUTO_TUNING": "1",
            "INFINI_OPS_TUNING_PATH": str(tmp_path / "tuning.json"),
        },
    )
    assert f"Sparse vector checks passed on {platform}:0, slot 0." in result.stdout
    prefix = "[INFINI_OPS_TRACE_CALLS_DETAILED] "
    traces = [
        json.loads(line[len(prefix) :])
        for line in result.stderr.splitlines()
        if line.startswith(prefix)
    ]
    assert {t["operator_name"] for t in traces} == {"SpblasGather", "SpblasScatter"}

    for trace in traces:
        assert trace["implementation"] == 0
        assert trace["tensors"][0]["device"] == platform
        meta = trace["sparse_tensors"][0]
        assert meta["layout"] == "coo"
        assert meta["first_component"] == int(trace["operator_name"] == "SpblasGather")
        assert meta["shape"] == [6] and meta["nnz"] == 3

    for name, operator in (("null", "SpblasGather"), ("overlap", "SpblasScatter")):
        invalid = subprocess.run(
            [str(binary), platform, name], text=True, capture_output=True, cwd=tmp_path
        )
        assert invalid.returncode == -signal.SIGABRT
        assert (
            f"Invalid `{operator}` metadata, storage or memory overlap."
            in invalid.stderr
        )
