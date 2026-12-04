"""Installation, numerical and execution tests for the native NVIDIA sparse provider."""

import gc
import os
import weakref
from pathlib import Path

import pytest
import torch

import infini.ops as ops
from tests.test_cpp_api import _install_prefixes, _run

OPERATORS = (
    "ToDense",
    "SparseMm",
    "ToSparseCoo",
    "SparseSampledAddmm",
    "Coalesce",
    "ToSparseCsr",
)


@pytest.fixture(scope="module", autouse=True)
def nvidia_install(request):
    selected = request.config.getoption("--devices")
    if selected and not {"nvidia", "cuda"}.intersection(selected):
        pytest.skip("NVIDIA was not selected")
    if not selected and not any(
        hasattr(ops, name)
        and getattr(ops, name).active_implementation_indices("nvidia")
        for name in OPERATORS
    ):
        pytest.skip("no NVIDIA sparse provider in this installation")


@pytest.fixture
def cuda_stream():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime has no accessible NVIDIA device")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield stream


def test_installed_registration():
    for name in OPERATORS:
        assert getattr(ops, name).active_implementation_indices("nvidia") == [0]


def test_installed_plan_api():
    for name in ("to_dense", "sparse_mm", "to_sparse_coo", "sparse_sampled_addmm"):
        assert callable(getattr(ops, f"prepare_{name}"))
    assert hasattr(ops.SparseSubmission, "wait_stream")
    x = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([2.0]), (1, 1), check_invariants=False
    )
    out = torch.full((1, 1), -7.0)
    with pytest.raises(NotImplementedError, match="UnsupportedCapability"):
        ops.prepare_to_dense(x, out)
    assert out.item() == -7.0


@pytest.fixture(scope="module")
def cpp_consumer(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("sparse_nvidia_cpp")
    source = Path(__file__).parent / "cpp/sparse_nvidia.cc"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\nproject(sparse_consumer LANGUAGES CXX)\n"
        "find_package(InfiniOps CONFIG REQUIRED)\n"
        "find_package(Threads REQUIRED)\n"
        f'add_executable(consumer "{source.resolve()}")\n'
        "target_compile_features(consumer PRIVATE cxx_std_17)\n"
        "target_link_libraries(consumer PRIVATE InfiniOps::infiniops Threads::Threads)\n"
    )
    build = tmp_path / "build"
    _run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_PREFIX_PATH=" + ";".join(map(str, _install_prefixes())),
        ]
    )
    _run(["cmake", "--build", str(build)])
    return str(build / "consumer")


def test_cpp_metadata_boundaries(cpp_consumer):
    _run([cpp_consumer])


def test_cpp_nondefault_stream_and_capture(cuda_stream, cpp_consumer):
    _run([cpp_consumer, "cuda"])


def coo(coords, values, shape, dtype=torch.float32, *, coalesced=False):
    return torch.sparse_coo_tensor(
        torch.tensor(coords, dtype=torch.int64, device="cuda"),
        torch.tensor(values, dtype=dtype, device="cuda"),
        size=shape,
        is_coalesced=coalesced,
        check_invariants=False,
    )


def csr(rows, cols, values, shape, index=torch.int64, dtype=torch.float32):
    return torch.sparse_csr_tensor(
        torch.tensor(rows, dtype=index, device="cuda"),
        torch.tensor(cols, dtype=index, device="cuda"),
        torch.tensor(values, dtype=dtype, device="cuda"),
        size=shape,
        check_invariants=False,
    )


def check(actual, expected):
    torch.testing.assert_close(
        actual.cpu(),
        torch.as_tensor(expected, dtype=actual.dtype),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "index", [None, torch.int32, torch.int64], ids=["coo", "csr32", "csr64"]
)
@pytest.mark.parametrize("width", [0, 1, 7])
def test_dense_and_mm(cuda_stream, dtype, index, width):
    if index is None:
        x = coo([[2, 0, 0, 0], [1, 0, 2, 0]], [-1, 5, 0, -2], (4, 3), dtype)
    else:
        x = csr([0, 2, 2, 3, 3], [0, 2, 1], [3, 0, -1], (4, 3), index, dtype)
    expected = torch.tensor([[3, 0, 0], [0, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=dtype)
    out = torch.full(x.shape, -71, device="cuda", dtype=dtype)
    rhs = torch.arange(3 * width, device="cuda", dtype=dtype).view(3, width)
    product = torch.full((4, width), -71, device="cuda", dtype=dtype)
    ops.to_dense(x, out)
    ops.sparse_mm(
        x, rhs, "sum", product, stream=cuda_stream.cuda_stream, implementation_index=0
    )
    check(out, expected)
    check(product, expected @ rhs.cpu())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("already_sorted", [False, True])
def test_dynamic_outputs(cuda_stream, dtype, already_sorted):
    x = coo([[2, 0, 2, 0], [0, 1, 0, 0]], [3, 2, -3, 5], (4, 3), dtype)
    if already_sorted:
        x = coo([[0, 0, 2], [0, 1, 0]], [5, 2, 0], (4, 3), dtype, coalesced=True)
    builder = ops.prepare_coalesce(x)
    capacity = x._nnz()
    indices = torch.full((2 * capacity + 1,), -77, device="cuda", dtype=torch.int64)
    values = torch.full((capacity + 1,), -77, device="cuda", dtype=dtype)
    required, _ = builder.requirements["workspace"]
    assert required > 0
    ws = torch.empty(required, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="InvalidWorkspace"):
        builder.execute(indices=indices[:-1], values=values[:-1], workspace=ws[:-1])
    check(indices, [-77] * indices.numel())
    builder.execute(indices=indices[:-1], values=values[:-1], workspace=ws)
    result = builder.finalize()
    assert result.is_coalesced() and result.indices().data_ptr() == indices.data_ptr()
    assert result.values().data_ptr() == values.data_ptr()
    check(indices, [0, 0, 2, 0, 1, 0] + [-77] * (indices.numel() - 6))
    check(values, [5, 2, 0] + [-77] * (values.numel() - 3))
    compressed = ops.to_sparse_csr(x)
    check(compressed.crow_indices(), [0, 2, 2, 3, 3])
    check(compressed.col_indices(), [0, 1, 0])
    check(compressed.values(), [5, 2, 0])


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0), (3, 4)])
def test_empty(cuda_stream, shape):
    x = coo([[], []], [], shape)
    assert ops.coalesce(x)._nnz() == 0
    y = ops.to_sparse_csr(x)
    check(y.crow_indices(), [0] * (shape[0] + 1))
    for sparse in (x, y):
        dense = torch.full(shape, -71.0, device="cuda")
        ops.to_dense(sparse, dense)
        check(dense, torch.zeros(shape))
        rhs = torch.empty((shape[1], 2), device="cuda")
        out = torch.full((shape[0], 2), -71.0, device="cuda")
        ops.sparse_mm(sparse, rhs, "sum", out)
        check(out, torch.zeros(shape[0], 2))


@pytest.mark.parametrize("index", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sample_and_csr_expansion(cuda_stream, index, dtype):
    x = csr([0, 2, 2], [0, 1], [0, 2], (2, 2), index, dtype)
    out = csr([-1, -1, -1], [-1, -1], [-1, -1], (2, 2), index, dtype)
    lhs = torch.tensor([[2, 3], [0, 0]], dtype=dtype, device="cuda")
    rhs = torch.tensor([[4, 5], [6, 7]], dtype=dtype, device="cuda")
    ops.sparse_sampled_addmm(x, lhs, rhs, 1, 1, out)
    check(out.values(), [26, 33])
    check(out.crow_indices(), [0, 2, 2])
    check(out.col_indices(), [0, 1])
    rebuilt = coo([[-1, -1], [-1, -1]], [-1, -1], (2, 2), dtype, coalesced=True)
    ops.to_sparse_coo(out, rebuilt)
    check(rebuilt.indices(), [[0, 0], [0, 1]])
    check(rebuilt.values(), [26, 33])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "value,lhs,alpha,beta,expected",
    [
        (float("nan"), [1], 1, 0, float("nan")),
        (float("inf"), [1], 1, 0, float("nan")),
        (2, [float("inf")], 0, 1, float("nan")),
        (2, [3], -2, -1, -8),
        (2, [], float("nan"), 3, 6),
    ],
)
def test_sampled_special_values(cuda_stream, dtype, value, lhs, alpha, beta, expected):
    x = csr([0, 1], [0], [value], (1, 1), dtype=dtype)
    out = csr([-7, -7], [-7], [-7], (1, 1), dtype=dtype)
    left = torch.tensor(lhs, device="cuda", dtype=dtype).view(1, len(lhs))
    right = torch.ones((len(lhs), 1), device="cuda", dtype=dtype)
    ops.sparse_sampled_addmm(x, left, right, beta, alpha, out)
    check(out.values(), [expected])


@pytest.mark.parametrize(
    "make,exc,code",
    [
        (
            lambda: csr([0, 3, 1], [0], [1], (2, 2)),
            ValueError,
            "InvalidStructure.*crow_indices",
        ),
        (
            lambda: csr([0, 2, 2], [1, 1], [1, 2], (2, 2)),
            ValueError,
            "InvalidStructure.*col_indices",
        ),
        (
            lambda: csr([0, 1, 1], [-1], [1], (2, 2)),
            IndexError,
            "IndexOutOfBounds.*col_indices",
        ),
        (lambda: coo([[0], [2]], [1], (2, 2)), IndexError, "IndexOutOfBounds.*indices"),
        (
            lambda: coo([[1, 0], [0, 0]], [1, 1], (2, 2), coalesced=True),
            ValueError,
            "InvalidCoalescedClaim.*indices",
        ),
    ],
)
def test_reject_before_output_write(cuda_stream, make, exc, code):
    out = torch.full((2, 2), -71.0, device="cuda")
    with pytest.raises(exc, match=code):
        ops.to_dense(make(), out)
    check(out, torch.full((2, 2), -71.0))


def test_recheck_and_stream(cuda_stream):
    x = coo([[0, 0], [1, 1]], [2, 3], (1, 2))
    builder = ops.prepare_coalesce(x)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(NotImplementedError, match="stream"),
    ):
        builder.execute()
    builder.execute()
    check(builder.finalize().values(), [5])
    out = torch.empty((1, 2), device="cuda")
    ops.to_dense(x, out)
    x._indices()[0, 0] = -1
    with pytest.raises(IndexError, match="IndexOutOfBounds"):
        ops.to_dense(x, out)
    check(out, [[0, 5]])


def test_sort_multiple_blocks_and_wide_coordinates(cuda_stream):
    width = 2**32 + 9
    n = 4097
    pos = torch.arange(n)
    coords = torch.stack([(pos * 17) % 11, 2**32 + (pos * 3) % 7])
    values = (pos % 5 - 2).float()
    reference = torch.sparse_coo_tensor(coords, values, (13, width)).coalesce()
    x = torch.sparse_coo_tensor(coords.cuda(), values.cuda(), (13, width))
    actual = ops.coalesce(x)
    check(actual.indices(), reference.indices())
    check(actual.values(), reference.values())
    compressed = ops.to_sparse_csr(x)
    check(compressed.col_indices(), reference.indices()[1])
    check(compressed.values(), reference.values())


def test_failed_execute_does_not_publish(cuda_stream):
    # Inference tensors have no version counter. Execute must inspect the indices again.
    with torch.inference_mode():
        x = coo([[0, 0], [0, 1]], [1, 2], (1, 2))
        builder = ops.prepare_to_sparse_csr(x)
        x._indices()[1, 0] = -1
        builder.execute()
        with pytest.raises(IndexError, match="IndexOutOfBounds"):
            builder.finalize()
        x._indices()[1, 0] = 0
        builder.execute()
        check(builder.finalize().values(), [1, 2])


def test_stored_float_subnormal(cuda_stream):
    tiny = torch.finfo(torch.float32).tiny / 2
    x = coo([[0, 0], [0, 0]], [tiny, 0], (1, 1))
    out = torch.empty((1, 1), device="cuda", dtype=torch.float32)
    ops.to_dense(x, out)
    check(out, [[tiny]])
    ops.sparse_mm(x, torch.ones_like(out), "sum", out)
    check(out, [[tiny]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sampled_overflow_before_add(cuda_stream, dtype):
    x = csr([0, 1], [0], [float("-inf")], (1, 1), dtype=dtype)
    out = csr([-1, -1], [-1], [-1], (1, 1), dtype=dtype)
    lhs = torch.full((1, 1), 2, dtype=dtype, device="cuda")
    ops.sparse_sampled_addmm(
        x, lhs, torch.ones_like(lhs), 1, torch.finfo(dtype).max, out
    )
    check(out.values(), [float("nan")])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "operation,index",
    [
        (op, index)
        for op in ("to_dense", "sparse_mm", "to_sparse_coo", "sparse_sampled_addmm")
        for index in (torch.int32, torch.int64)
    ]
    + [("to_dense", None), ("sparse_mm", None)],
)
def test_fixed_plan_and_enclosing_capture(cuda_stream, operation, index, dtype):
    if index is None:
        x = coo([[1, 0, 0], [0, 1, 1]], [3, -1, 3], (2, 2), dtype)
        values = x._values()
    else:
        x = csr([0, 1, 2], [1, 0], [2, 3], (2, 2), index, dtype)
        values = x.values()
    if operation == "to_sparse_coo":
        out = coo([[-1, -1], [-1, -1]], [-7, -7], (2, 2), dtype, coalesced=True)
        observed = out.values()
        args, first, second = (x, out), [2, 3], [4, 6]
    elif operation == "sparse_sampled_addmm":
        out = csr([-1, -1, -1], [-1, -1], [-7, -7], (2, 2), index, dtype)
        observed = out.values()
        args = (
            x,
            torch.eye(2, device="cuda", dtype=dtype),
            torch.ones(2, 2, device="cuda", dtype=dtype),
            1,
            1,
            out,
        )
        first, second = [3, 4], [5, 7]
    elif operation == "sparse_mm":
        observed = torch.full((2, 1), -7.0, device="cuda", dtype=dtype)
        args = (x, torch.tensor([[1], [2]], device="cuda", dtype=dtype), "sum", observed)
        first, second = [[4], [3]], [[8], [6]]
    else:
        observed = torch.full((2, 2), -7.0, device="cuda", dtype=dtype)
        args, first, second = (x, observed), [[0, 2], [3, 0]], [[0, 4], [6, 0]]

    plan = getattr(ops, f"prepare_{operation}")(*args, implementation_index=0)
    assert torch.all(observed == -7)
    plan.execute().wait()
    check(observed, first)
    if operation == "to_sparse_coo":
        check(out.indices(), [[0, 1], [1, 0]])
    elif operation == "sparse_sampled_addmm":
        check(out.crow_indices(), [0, 1, 2])
        check(out.col_indices(), [1, 0])

    if expected := os.getenv("INFINI_TEST_SPARSE_CAPTURE"):
        assert plan.can_capture == (expected == "1")
    graph = torch.cuda.CUDAGraph()
    published = torch.empty_like(observed)
    with torch.cuda.graph(graph, stream=cuda_stream):
        observed.zero_()
        if plan.can_capture:
            plan.capture()
        else:
            with pytest.raises(NotImplementedError, match="UnsupportedCapability"):
                plan.capture()
        published.copy_(observed)
    values.mul_(2)
    graph.replay()
    if plan.can_capture:
        check(published, second)
    else:
        check(published, torch.zeros_like(published, device="cpu"))
    plan.execute().wait()
    check(observed, second)


def test_fixed_plan_rejects_stale_structure_and_rebinds(cuda_stream):
    x = coo([[0, 0], [0, 1]], [2, 3], (1, 2))
    out = torch.empty((1, 2), device="cuda")
    plan = ops.prepare_to_dense(x, out)
    x._values().mul_(2)
    plan.execute().wait()
    check(out, [[4, 6]])
    x._indices()[1, 0] = 1
    with pytest.raises(RuntimeError, match="StaleStructure"):
        plan.execute()
    ops.prepare_to_dense(x, out).execute().wait()
    check(out, [[0, 10]])
    plan = ops.prepare_to_dense(x, out)
    out.resize_(2, 1)
    with pytest.raises(RuntimeError, match="StaleStructure"):
        plan.execute()


def test_cross_stream_join_and_python_owners(cuda_stream):
    x = csr([0, 1, 2], [1, 0], [2, 3], (2, 2))
    rhs = torch.zeros((2, 8), device="cuda")
    outputs = [torch.empty_like(rhs), torch.empty_like(rhs)]
    plans = [ops.prepare_sparse_mm(x, rhs, "sum", out) for out in outputs]
    refs = [weakref.ref(x), weakref.ref(rhs)]
    consumers = [torch.cuda.Stream(), torch.cuda.Stream()]
    torch.cuda._sleep(2_000_000)
    rhs.fill_(4)
    produced = cuda_stream.record_event()
    submissions = []
    for stream, plan in zip(consumers, plans):
        with torch.cuda.stream(stream):
            stream.wait_event(produced)
            submissions.append(plan.execute())
    del plan, plans, x, rhs
    gc.collect()
    assert all(ref() is not None for ref in refs)
    # Allocate on the producer while both nondefault consumers own the inputs.
    pressure = [torch.empty_like(outputs[0]).fill_(-7) for _ in range(128)]
    for submission in submissions:
        submission.wait_stream()
    total = outputs[0] + outputs[1]
    del submission, submissions, pressure
    gc.collect()
    check(total, [[16] * 8, [24] * 8])
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("sorted_input", [False, True])
def test_async_dynamic_join_workspace_and_drop_builder(cuda_stream, sorted_input):
    x = (
        coo([[0, 1], [0, 1]], [2, 0], (3, 2), coalesced=True)
        if sorted_input
        else coo([[1, 0, 1], [1, 0, 1]], [3, 2, -3], (3, 2))
    )
    first, second = ops.prepare_coalesce(x), ops.prepare_to_sparse_csr(x)
    size = max(b.requirements["workspace"][0] for b in (first, second))
    workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
    ready = cuda_stream.record_event()
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.current_stream().wait_event(ready)
        first.execute(workspace=workspace, asynchronous=True)
    second_stream = torch.cuda.Stream()
    with torch.cuda.stream(second_stream):
        first.wait_stream()
        second.execute(workspace=workspace, asynchronous=True)
    del workspace, x
    gc.collect()
    dense_coo = first.finalize()
    sparse_csr = second.finalize()
    assert first.query() and second.query()
    del first, second
    gc.collect()
    check(dense_coo.indices(), [[0, 1], [0, 1]])
    check(dense_coo.values(), [2, 0])
    check(sparse_csr.crow_indices(), [0, 1, 2, 2])
    check(sparse_csr.col_indices(), [0, 1])
    check(sparse_csr.values(), [2, 0])


@pytest.mark.parametrize("sorted_input", [False, True])
def test_async_dynamic_failure_and_retry(cuda_stream, sorted_input):
    with torch.inference_mode():
        x = coo([[0, 0], [0, 1]], [2, 3], (1, 2), coalesced=sorted_input)
        builder = ops.prepare_coalesce(x)
        coords = torch.full((4,), -9, dtype=torch.int64, device="cuda")
        values = torch.full((2,), -9.0, device="cuda")
        x._indices()[0, 0] = -1
        builder.execute(indices=coords, values=values, asynchronous=True)
        with pytest.raises(IndexError, match="IndexOutOfBounds"):
            builder.finalize()
        check(coords, [-9] * 4)
        check(values, [-9] * 2)
        x._indices()[0, 0] = 0
        builder.execute(indices=coords, values=values, asynchronous=True)
        del builder
        gc.collect()
        check(coords, [0, 0, 0, 1])
        check(values, [2, 3])


def test_dynamic_capture_rejects_before_allocation_or_publication(
    cuda_stream, monkeypatch
):
    x = coo([[0, 0], [0, 1]], [2, 3], (1, 2))
    builder = ops.prepare_to_sparse_csr(x)
    builder.execute(asynchronous=True)
    graph = torch.cuda.CUDAGraph()
    marker = torch.zeros(1, device="cuda")
    with torch.cuda.graph(graph, stream=cuda_stream), monkeypatch.context() as patch:
        patch.setattr(
            torch, "empty", lambda *a, **kw: pytest.fail("allocated during capture")
        )
        for action in (
            lambda: ops.prepare_coalesce(x),
            lambda: builder.execute(asynchronous=True),
            builder.query,
            builder.finalize,
        ):
            with pytest.raises(NotImplementedError, match="UnsupportedCapability"):
                action()
        marker.fill_(1)
    graph.replay()
    check(marker, [1])
    check(builder.finalize().values(), [2, 3])
