"""Exercise sparse dependency discovery without an accelerator SDK."""

import pathlib
import shutil
import subprocess

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    (
        ("cpu", "MetaX"),
        ("mixed_backends", "MetaX"),
        ("legacy", "SparseTensorView"),
        ("missing_symbols", "SparseTensorView"),
        ("missing_sdk", "mcSPARSE"),
        ("missing_cncc", "cncc"),
        ("available", ""),
    ),
)
def test_sparse_dependency_modes(tmp_path, case, diagnostic):
    cmake = shutil.which("cmake")
    compiler = shutil.which("g++") or shutil.which("clang++")

    if not cmake or not compiler:
        pytest.skip("cmake and a C++ compiler are required")

    # These stubs exercise only the compile and link probes.
    include = tmp_path / "include"
    backend = "metax" if case == "missing_sdk" else "cambricon"
    runtime = include / "infini/rt" / backend
    runtime.mkdir(parents=True)
    (runtime / "runtime_.h").touch()
    header = include / "infini/rt.h"

    if case == "legacy":
        header.touch()
    else:
        body = ";" if case == "missing_symbols" else " {}"
        header.write_text(
            "namespace infini::rt { struct SparseTensorView {\n"
            f"static void Coo(){body} static void Csr(){body}\n"
            "}; }\n"
        )

    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\n"
        "project(SparseProbe LANGUAGES CXX)\n"
        "set(CMAKE_CXX_STANDARD 17)\n"
        "add_library(infinirt INTERFACE IMPORTED)\n"
        "set(GENERATE_OPERATOR_CALL_INSTANTIATIONS ON)\n"
        'set(INFINI_RT_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include")\n'
        'set(NEUWARE_HOME "${CMAKE_CURRENT_SOURCE_DIR}")\n'
        f'include("{(ROOT / "cmake/Sparse.cmake").as_posix()}")\n'
        'message(STATUS "Wrapper flags: ${_sparse_generator_args}")\n'
    )

    if case == "missing_sdk":
        # Reconfigure with the same headers after moving the library out of
        # the selected SDK, while the old file still exists on disk.
        previous = tmp_path / "previous"

        for sdk in (previous, tmp_path):
            headers = sdk / "include/mcsparse"
            headers.mkdir(parents=True)
            (headers / "mcsparse.h").write_text(
                "void mcsparseGather(); void mcsparseScatter();\n"
            )

        (previous / "lib").mkdir()
        library = previous / "lib/libmcsparse.so"
        subprocess.run(
            [compiler, "-x", "c++", "-shared", "-fPIC", "-", "-o", str(library)],
            input="void mcsparseGather() {} void mcsparseScatter() {}",
            text=True,
            check=True,
        )

    for mode in ("OFF", "AUTO", "ON"):
        args = [
            cmake,
            "-S",
            str(tmp_path),
            "-B",
            str(tmp_path / "build"),
            f"-DCMAKE_CXX_COMPILER={compiler}",
            f"-DINFINI_OPS_ENABLE_SPARSE={mode}",
        ]

        if case != "cpu":
            args.append(f"-DWITH_{backend.upper()}=ON")

        if case == "mixed_backends":
            args.append("-DWITH_METAX=ON")

        if case != "missing_cncc":
            args.append(f"-DCNCC_COMPILER={compiler}")

        if case == "missing_sdk" and mode == "AUTO":
            enabled = subprocess.run(
                [*args, f"-DMACA_PATH={previous}"],
                capture_output=True,
                text=True,
                timeout=45,
                check=True,
            )
            assert "Wrapper flags: --enable-sparse" in enabled.stdout

        args.append(f"-DMACA_PATH={tmp_path}")
        result = subprocess.run(args, capture_output=True, text=True, timeout=45)
        output = result.stdout + result.stderr

        if mode == "ON" and diagnostic:
            assert result.returncode != 0, output
            assert diagnostic in output
        else:
            assert result.returncode == 0, output
            enabled = mode != "OFF" and not diagnostic
            assert ("Wrapper flags: --enable-sparse" in output) == enabled

            if mode == "AUTO" and diagnostic:
                assert diagnostic in output
