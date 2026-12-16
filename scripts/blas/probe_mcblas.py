"""Probe the FP32 mcBLAS SDK in isolation before registering InfiniOps providers."""

import argparse
import ctypes as ct
import json
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import tempfile
import traceback

import torch

from matrix_cases import matrix_cases
from probe_cases import vector_cases


def _symbol(op):
    if op in ("iamax", "iamin"):
        return "mcblasIs" + op[1:]

    return "mcblasS" + op


def _signature(header, symbol):
    # Only handle the scalar, enum and pointer ABI of the single-call FP32 set.
    declaration = re.search(rf"\b{symbol}\s*\(([^)]*)\)\s*;", header)

    if not declaration:
        raise ValueError(f"Missing declaration for `{symbol}`.")

    types = []

    for param in declaration[1].split(","):
        name = param.strip().split()[0]

        if name == "mcblasHandle_t" or "*" in param:
            types.append(ct.c_void_p)
        elif name in {
            "int",
            "mcblas_int",
            "mcblasOperation_t",
            "mcblasFillMode_t",
            "mcblasDiagType_t",
            "mcblasSideMode_t",
        }:
            types.append(ct.c_int)
        else:
            raise ValueError(f"Unexpected parameter `{param}` of `{symbol}`.")

    return types


def _check_link(root, symbols, work):
    # Force a relocation for each symbol, even under an optimizing compiler.
    source = work / "link.cc"
    refs = [f"auto volatile ref_{s} = &{s};" for s in symbols]
    source.write_text(
        "#include <mcblas/mcblas.h>\n" + "\n".join(refs) + "\nint main() {}\n"
    )
    command = [
        str(root / "mxgpu_llvm/bin/mxcc"),
        "-std=c++17",
        f"-I{root}/include",
        str(source),
        f"-L{root}/lib",
        "-lmcblas",
        "-lmcruntime",
        "-o",
        str(work / "link"),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "stderr": str(exc)}

    return {"returncode": result.returncode, "stderr": result.stderr}


def _check(status, action):
    if status:
        raise RuntimeError(f"`{action}` returned mcBLAS status {status}.")


def _invoke(case, fn, handle, stream, row):
    # Pass the low address of each logical buffer, including for negative inc.
    buffers = {}
    args = []

    for i, arg in enumerate(case.args):
        if isinstance(arg, int):
            args.append(arg)
            continue

        flat = arg.reshape(-1)
        guarded = torch.full(
            (flat.numel() + 32,), -12345, dtype=arg.dtype, device="cuda"
        )
        view = guarded[16:-16].view_as(arg)
        view.copy_(arg)
        buffers[i] = guarded
        args.append(view.data_ptr())

    row["status"] = fn(handle, *args)
    stream.synchronize()
    row["synchronized"] = True
    if row["status"] != case.expected_status:
        raise AssertionError(
            f"`{fn.__name__}` returned {row['status']}, expected {case.expected_status}."
        )

    expected = {i if i >= 0 else len(args) + i: t for i, t in case.expected.items()}

    if not expected or expected.keys() - buffers.keys():
        raise ValueError("Expected outputs must identify tensor arguments.")

    for i, buffer in buffers.items():
        cpu = buffer.cpu()
        original = case.args[i]
        value = cpu[16:-16].view_as(original)

        if not (cpu[:16].eq(-12345).all() and cpu[-16:].eq(-12345).all()):
            raise AssertionError(f"Guard changed for argument {i}.")

        if i not in expected:
            if not torch.equal(value.view(torch.int32), original.view(torch.int32)):
                raise AssertionError(f"Read-only argument {i} changed.")

            continue

        row.setdefault("outputs", {})[str(i)] = str(value.tolist())

        if expected[i] is None:
            if not 1 <= value.item() <= case.args[0]:
                raise AssertionError("Invalid index returned for NaN input.")

            continue

        if case.expected_status or case.op in ("copy", "swap", "iamax", "iamin"):
            torch.testing.assert_close(
                value.view(torch.int32), expected[i].view(torch.int32), rtol=0, atol=0
            )
        else:
            # These sentinels mark the gaps and unselected triangle in the fixtures.
            padding = expected[i].eq(97) | expected[i].eq(101)

            if not torch.equal(value[padding], original[padding]):
                raise AssertionError(f"Padding changed for argument {i}.")

            atol = 0 if case.variant == "small" else 1e-5
            torch.testing.assert_close(
                value.double(), expected[i].double(), rtol=1e-5, atol=atol
            )


def _save(path, record):
    # Keep the last checkpoint readable if the worker is interrupted.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(record, temp, indent=2)
        temp.write("\n")

    os.replace(temp.name, path)


def _run_op(root, op, cases, path):
    symbol = _symbol(op)
    record = {"symbol": symbol, "cases": [], "passed": False}
    handle = ct.c_void_p()

    try:
        header = (root / "include/mcblas/mcblas.h").read_text()
        signature = _signature(header, symbol)
        record["declared"] = True
        lib = ct.CDLL(str(root / "lib/libmcblas.so"))
        fn = getattr(lib, symbol)
        record["exported"] = True
        fn.argtypes = signature
        stream = torch.cuda.Stream()
        record["device"] = torch.cuda.get_device_name()
        _check(lib.mcblasCreate(ct.byref(handle)), "mcblasCreate")
        version = ct.c_int()
        _check(lib.mcblasGetVersion(handle, ct.byref(version)), "mcblasGetVersion")
        record["version"] = version.value
        _check(
            lib.mcblasSetStream(handle, ct.c_void_p(stream.cuda_stream)),
            "mcblasSetStream",
        )
        device_mode = 1  # MCBLAS_POINTER_MODE_DEVICE
        _check(lib.mcblasSetPointerMode(handle, device_mode), "mcblasSetPointerMode")
        mode = ct.c_int()
        _check(lib.mcblasGetPointerMode(handle, ct.byref(mode)), "mcblasGetPointerMode")

        if mode.value != device_mode:
            raise RuntimeError("mcBLAS did not select device pointer mode.")

        rows = record["cases"]

        with torch.cuda.stream(stream):
            for case in cases:
                row = {
                    "variant": case.variant,
                    "expected_status": case.expected_status,
                    "passed": False,
                    "synchronized": False,
                }
                rows.append(row)
                _save(path, record)
                argtypes = [
                    ct.c_int if isinstance(a, int) else ct.c_void_p for a in case.args
                ]

                if [ct.c_void_p, *argtypes] != signature:
                    raise ValueError(f"Argument mismatch for `{symbol}`.")

                try:
                    _invoke(case, fn, handle, stream, row)
                    row["passed"] = True
                except (AssertionError, RuntimeError) as exc:
                    row["error"] = str(exc)

        record["passed"] = bool(rows) and all(r["passed"] for r in rows)
    except Exception:
        record["error"] = traceback.format_exc()
    finally:
        if handle.value:
            record["destroy_status"] = lib.mcblasDestroy(handle)
            record["passed"] &= record["destroy_status"] == 0

        _save(path, record)


def _worker(root, work, ops, sender):
    # Reuse the device context, but give every routine a new handle and stream.
    cases = (*vector_cases(), *matrix_cases())

    with sender:
        for op in ops:
            group = [case for case in cases if case.op == op]
            _run_op(root, op, group, work / f"{op}.json")
            sender.send(op)


def _probe(root, work, selected):
    # Restart only after a crash or timeout. Initializing another device
    # context for every routine can exhaust the driver's queue resources.
    ctx = multiprocessing.get_context("spawn")
    pending = list(selected)

    while pending:
        reader, writer = ctx.Pipe(duplex=False)
        child = ctx.Process(target=_worker, args=(root, work, pending, writer))
        child.start()
        writer.close()

        with reader:
            while pending:
                op = pending.pop(0)
                output = work / f"{op}.json"
                timed_out = not reader.poll(90)

                if timed_out:
                    child.kill()

                try:
                    completed = not timed_out and reader.recv() == op
                except EOFError:
                    completed = False

                result = json.loads(output.read_text()) if output.exists() else {}

                if not completed:
                    child.join()
                    result.update(
                        passed=False, exitcode=child.exitcode, timeout=timed_out
                    )
                    yield op, result
                    break

                yield op, result

        child.join(timeout=30)

        if child.is_alive():
            child.kill()
            child.join()
            raise RuntimeError("The mcBLAS probe worker did not exit.")


def main():
    """Write machine-readable per-routine results, including failed launches."""
    cases = (*vector_cases(), *matrix_cases())
    ops = sorted({case.op for case in cases})
    for variant in ("basic", "empty"):
        covered = sorted(case.op for case in cases if case.variant == variant)

        if len(ops) != 33 or covered != ops:
            raise ValueError(f"Each FP32 routine requires one `{variant}` probe.")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--op", choices=ops, help="Rerun one routine.")
    args = parser.parse_args()
    root = Path(os.environ.get("MACA_PATH", "/opt/maca")).resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    selected = [args.op] if args.op else ops
    results = {}
    report = {
        "sdk": str(root),
        "selected": selected,
        "torch": torch.__version__,
        "pointer_mode": "device",
        "routines": results,
    }

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        report["link"] = _check_link(root, [_symbol(op) for op in selected], work)

        for op, result in _probe(root, work, selected):
            results[op] = result
            print(op, "PASS" if result["passed"] else "FAIL", flush=True)
            _save(args.report, report)

    return int(
        report["link"]["returncode"] != 0
        or not all(r["passed"] for r in results.values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
