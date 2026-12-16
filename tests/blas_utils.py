"""Shared FP32 vector inputs and checks for the BLAS bindings."""

import pytest
import torch

from tests.utils import get_stream

X = torch.tensor([-3.0, 1.0, 3.0, -1.0])
Y = torch.tensor([4.0, 2.0, -5.0, 6.0])
ALPHA = torch.tensor(-2.0)

# Include both zeros, infinities, NaN payloads and subnormal values.
BITS = torch.tensor(
    [0, -0x80000000, 0x7F800000, -0x800000, 0x7FC12345, 0x7FCABCDE, 1, -0x7FFFFFFF],
    dtype=torch.int32,
).view(torch.float32)
LAYOUTS = ((0, 1, 1), (1, 2, 3), (8, 1, 1), (8, 2, 3))


def guarded(values, inc, device):
    host = torch.full((2 + values.numel() * inc,), 101.0)
    host[1:-1:inc] = values
    storage = host.to(device)

    return storage, storage[1:-1:inc], host


def assert_bits(actual, expected):
    assert torch.equal(actual.cpu().view(torch.int32), expected.view(torch.int32))


def assert_arithmetic(storage, before, inc, expected):
    actual = storage.cpu()
    logical = slice(1, -1, inc)
    # Allow two FP32 roundings for the bounded multiply and add.
    tol = 2 * torch.finfo(torch.float32).eps
    torch.testing.assert_close(actual[logical].double(), expected, rtol=tol, atol=0)
    actual[logical] = before[logical]
    assert_bits(actual, before)


def check_dispatch(op, cls, device, implementation_index, inputs, expected):
    assert implementation_index == 0
    assert cls.active_implementation_indices(device) == [0]
    cls.clear_cache()
    cold = [torch.zeros_like(t, device=device) for t in inputs]
    assert op(*cold) is None
    instance = cls(*cold)
    source = [t.to(device) for t in inputs]
    fresh = [t.clone() for t in cold]
    accelerator = getattr(torch, device)
    stream = accelerator.Stream()
    captured = [torch.empty_like(t) for t in fresh]
    accelerator.synchronize()

    # Delay the default stream and leave it current during the explicit call.
    delayed = None

    if device == "cuda":
        delayed = accelerator.Event()
        accelerator._sleep(200_000_000)
        delayed.record()

    try:
        with accelerator.stream(stream):
            handle = get_stream(device)
            assert handle

            for dst, src in zip(fresh, source, strict=True):
                dst.copy_(src)

        assert (
            op(*fresh, stream=handle, implementation_index=implementation_index) is None
        )

        with accelerator.stream(stream):
            for dst, src in zip(captured, fresh, strict=True):
                dst.copy_(src)

        stream.synchronize()

        if delayed is not None:
            assert not delayed.query(), "The default stream finished before the copy."
    finally:
        accelerator.synchronize()

    for actual, ref in zip(captured, expected, strict=True):
        assert_bits(actual, ref)

    for call in (instance, op):
        args = [t.clone() for t in source]
        assert call(*args) is None

        for actual, ref in zip(args, expected, strict=True):
            assert_bits(actual, ref)

    for tensor in cold:
        assert_bits(tensor, torch.zeros_like(tensor, device="cpu"))

    return fresh


def _reject(op, index, *args):
    before = [t.cpu().clone() for t in args]

    with pytest.raises(ValueError):
        op(*args, implementation_index=index)

    for actual, ref in zip(args, before, strict=True):
        assert torch.equal(actual.cpu(), ref)


def check_invalid(op, device, implementation_index, *inputs):
    args = [t.to(device) for t in inputs]
    paired = sum(t.ndim == 1 for t in args) == 2
    _reject(op, 8, *args)

    for i, t in enumerate(args):
        invalid = [t.half(), t.cpu(), t.unsqueeze(0)]

        if t.ndim:
            invalid.append(t[:1].expand_as(t))

            if paired:
                invalid.append(t[:-1])

        for bad in invalid:
            _reject(op, implementation_index, *args[:i], bad, *args[i + 1 :])


def check_overlap(op, implementation_index, *args):
    _reject(op, implementation_index, *args)
    # Warm the same metadata with independent buffers before changing addresses.
    good = [
        torch.empty_strided(t.shape, t.stride(), device=t.device).fill_(2.0)
        for t in args
    ]
    op(*good, implementation_index=implementation_index)
    _reject(op, implementation_index, *args)


def check_vector_overlap(op, device, implementation_index, *prefix):
    buf = torch.arange(8, dtype=torch.float32, device=device)

    for x, y in ((buf, buf), (buf[:-1], buf[1:]), (buf[::2], buf[1::2])):
        check_overlap(op, implementation_index, *prefix, x, y)
