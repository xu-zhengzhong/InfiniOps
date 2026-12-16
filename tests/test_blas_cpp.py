import os
from pathlib import Path

import infini.ops as ops
import pytest

from tests.test_cpp_api import _compile_cpp, _install_prefix, _run


@pytest.mark.parametrize("implementation_index", (0,))
def test_blas_installed_api(tmp_path, monkeypatch, device, implementation_index):
    for name in ("BlasCopy", "BlasSwap", "BlasScal", "BlasAxpy"):
        op = getattr(ops, name, None)
        indices = op.active_implementation_indices(device) if op else ()

        if implementation_index not in indices:
            pytest.skip(f"native `{name}` unavailable on `{device}`")

    # The MetaX PyTorch extension overrides `CXX` with a device compiler.
    monkeypatch.setenv("CXX", os.environ.get("HOST_CXX", "c++"))

    if device == "cuda":
        include = Path(os.environ.get("MACA_PATH", "/opt/maca")) / "include"
        monkeypatch.setenv("CPLUS_INCLUDE_PATH", str(include), prepend=os.pathsep)

    source = Path(__file__).with_name("blas_vectors.cc")
    binary = _compile_cpp(tmp_path, source.stem, source.read_text())
    release = any(_install_prefix().glob("lib*/cmake/InfiniOps/*-release.cmake"))
    args = ["--check-prepared-rejection"] if release else []
    result = _run([str(binary), *args])

    if release:
        assert "invalid BLAS operands" in result.stderr
