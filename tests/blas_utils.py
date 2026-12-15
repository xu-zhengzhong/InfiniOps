import ctypes
import os
import shutil

import pytest
import torch

from tests.utils import cuda_family_platform, get_stream


# Exercise both sides of the 1024-element tile with different increments.
VECTOR_CASES = (
    (0, 1, 1),
    (1, 2, 3),
    (31, 1, 2),
    (32, 1, 1),
    (33, 3, 1),
    (257, 2, 3),
    (1023, 1, 1),
    (1024, 1, 1),
    (1025, 1, 1),
    (65535, 3, 2),
)
UNARY_CASES = [(n, incx) for n, incx, _ in VECTOR_CASES]

# With 40 tasks the 8192-value update tiles leave a one-element tail.
UPDATE_CASES = VECTOR_CASES + ((327681, 1, 1), (327681, 2, 3))


def is_metax(device, op):
    return device == "cuda" and op is not None and cuda_family_platform(op) == "metax"


def prepare_cpp_test(device, op, monkeypatch):
    if device == "mlu":
        return "kCambricon"

    if is_metax(device, op):
        # MACA PyTorch can override `CXX` with a wrapper that adds unused
        # device flags to host-only C++ builds, which fails under `-Werror`.
        if os.environ.get("CXX", "").endswith("/cu-bridge/bin/gnu"):
            if mxcc := shutil.which("mxcc"):
                monkeypatch.setenv("CXX", mxcc)

        return "kMetax"

    pytest.skip("requires Cambricon or MetaX")


class Vector:
    """A device view with a CPU snapshot and guarded storage around each stride."""

    def __init__(self, n, increment, device, *, special_bits=False):
        self.initial = torch.rand(n, dtype=torch.float32) * 2 - 1

        if special_bits:
            # Include negative zero, a subnormal, infinities and a NaN with payload.
            bits = torch.tensor(
                [-(1 << 31), 1, 0x7F800000, -0x00800000, 0x7FC01234], dtype=torch.int32
            )
            self.initial.view(torch.int32)[: len(bits)] = bits[:n]

        self._elements = slice(1, -1, increment)
        storage = torch.full((n * increment + 2,), -12345.0, dtype=torch.float32)
        storage[self._elements] = self.initial
        self._storage = storage.to(device)
        self.tensor = self._storage[self._elements]

    def check(self, expected, *, exact=False):
        storage = self._storage.cpu()
        padding = torch.ones_like(storage, dtype=torch.bool)
        padding[self._elements] = False
        assert torch.all(storage[padding] == -12345.0)

        actual = storage[self._elements]

        if exact:
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        else:
            torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)


def check_wrong_device(op, function, args, implementation_index):
    """Reject wrong-device submissions on cached, prepared and cold calls."""
    out = args[-1]
    device = out.device.type
    accelerator = getattr(torch, device)

    if accelerator.device_count() < 2:
        pytest.skip("requires two devices to change the current device")

    prepared = op(*args)
    function(
        *args, stream=get_stream(device), implementation_index=implementation_index
    )
    before = out.cpu()

    with accelerator.device(1 if out.device.index == 0 else 0):
        with pytest.raises(ValueError, match="current device"):
            function(*args, implementation_index=implementation_index)

        with pytest.raises(ValueError, match="current device"):
            prepared(*args)

        op.clear_cache()

        with pytest.raises(ValueError, match="current device"):
            function(*args, implementation_index=implementation_index)

    assert torch.equal(out.cpu(), before)


def check_reduction(op, inputs, expected, implementation_index, *, atol=1e-4):
    """Check explicit and default dispatch, including the scalar write bounds."""
    device = inputs[0].device
    dtype = torch.int32 if isinstance(expected, int) else torch.float32

    for kwargs in ({"implementation_index": implementation_index}, {}):
        storage = torch.full((3,), -1234, dtype=dtype, device=device)
        result = op(*inputs, storage[1], stream=get_stream(device), **kwargs)
        assert result is None
        before, actual, after = storage.cpu().tolist()
        assert before == after == -1234

        if dtype == torch.int32:
            # The one-based index must be valid even when NaN handling varies.
            n = inputs[0].numel()
            assert 1 <= actual <= n if n else actual == 0
            assert actual == expected
        else:
            assert actual == pytest.approx(expected, rel=1e-4, abs=atol, nan_ok=True)


# Use mcBLAS directly for cases sensitive to FP32 evaluation order or NaNs.
def _mcblas_argument(value):
    if isinstance(value, torch.Tensor):
        return ctypes.c_void_p(value.data_ptr())

    if isinstance(value, float):
        return ctypes.byref(ctypes.c_float(value))

    return ctypes.c_int(value)


def _mcblas_call(name, *args, device_pointers=False):
    import infini.ops

    # Resolve symbols through the extension so the reference uses its mcBLAS.
    lib = ctypes.CDLL(infini.ops.__file__)

    def checked(symbol, *params):
        status = getattr(lib, symbol)(*params)

        if status:
            raise RuntimeError(f"`{symbol}` failed with status {status}.")

    handle = ctypes.c_void_p()
    checked("mcblasCreate", ctypes.byref(handle))

    try:
        checked("mcblasSetStream", handle, ctypes.c_void_p(get_stream("cuda")))
        checked("mcblasSetPointerMode", handle, int(device_pointers))
        checked(name, handle, *map(_mcblas_argument, args))
    finally:
        checked("mcblasDestroy", handle)


def mcblas_reduction(name, x, y=None):
    dtype = torch.int32 if name in ("mcblasIsamax", "mcblasIsamin") else torch.float32
    out = torch.empty((), dtype=dtype, device=x.device)
    other = () if y is None else (y, y.stride(0))
    _mcblas_call(name, x.numel(), x, x.stride(0), *other, out, device_pointers=True)

    return out.item()


def mcblas_gemv(a, x):
    """Compute `a @ x` for the cancellation test using column-major mcBLAS."""
    y = x.new_full((a.size(0),), float("nan"))
    trans = a.stride(0) != 1
    matrix = a.T if trans else a
    lda = matrix.stride(1)
    _mcblas_call(
        "mcblasSgemv", int(trans), *matrix.shape, 1.0, matrix, lda, x, 1, 0.0, y, 1
    )

    return y


def mcblas_ger(a, x, y, alpha):
    """Update a copy with the same storage order as the tested matrix."""
    result = a.clone()
    matrix = result

    if matrix.stride(0) != 1:
        matrix, x, y = result.T, y, x

    _mcblas_call(
        "mcblasSger", *matrix.shape, alpha, x, 1, y, 1, matrix, matrix.stride(1)
    )

    return result
