import os
import subprocess
import sys
from pathlib import Path

import pytest


_GENERATOR = Path(__file__).resolve().parents[1] / "scripts" / "generate_wrappers.py"
_OPS = {
    "copy": ("Copy", "const Tensor src, const bool non_blocking, Tensor out"),
    "gemm": ("Gemm", "const Tensor a, const Tensor b, Tensor y"),
    "blas_copy": ("blas::Copy", "const Tensor x, Tensor y"),
    "blas_swap": ("blas::Swap", "Tensor x, Tensor y"),
    "blas_scal": ("blas::Scal", "const Tensor alpha, Tensor x"),
    "blas_axpy": ("blas::Axpy", "const Tensor alpha, const Tensor x, Tensor y"),
}


@pytest.mark.parametrize(
    "selection",
    [
        ("copy", "gemm"),
        tuple(_OPS),
        *((name,) for name in _OPS if name.startswith("blas_")),
    ],
    ids=",".join,
)
def test_blas_wrapper_selection(tmp_path, selection):
    base = tmp_path / "src" / "base"
    providers = tmp_path / "src" / "native" / "metax"
    base.mkdir(parents=True)
    providers.mkdir(parents=True)

    for name, (relative_type, params) in _OPS.items():
        namespace, _, cls = f"infini::ops::{relative_type}".rpartition("::")
        (base / f"{name}.h").write_text(
            f"""namespace {namespace} {{
class Tensor {{}};
class {cls} {{
 public:
  {cls}({params});
  virtual void operator()({params}) const = 0;
}};
}}
"""
        )
        (providers / f"{name}.h").write_text(
            f"class Operator<{relative_type}, Device::Type::kMetax, 0> {{}};\n"
        )

    subprocess.run(
        [
            sys.executable,
            str(_GENERATOR),
            "--devices",
            "metax",
            "--strict-ops",
            "--ops",
            *selection,
        ],
        cwd=tmp_path,
        env={**os.environ, "INFINI_OPS_WRAPPER_GEN_JOBS": "1"},
        check=True,
    )
    generated = tmp_path / "generated"
    bindings = generated / "bindings"
    module = (bindings / "ops.cc").read_text()
    header = (generated / "include/infini/operator_call_instantiations.h").read_text()
    source = "\n".join(
        path.read_text()
        for path in (generated / "src").glob("operator_call_instantiations_*.cc")
    )

    for name, (relative_type, _) in _OPS.items():
        op = f"::infini::ops::{relative_type}"
        symbol = "".join(part.capitalize() for part in name.split("_"))
        binding = bindings / f"{name}.h"
        selected = name in selection
        assert binding.exists() == selected
        assert (f"Bind{symbol}(m);" in module) == selected
        assert (f"Operator<{op}>::Call<" in header) == selected
        assert (f"struct detail::OperatorFactory<{op}>" in header) == selected
        assert (f'#include "native/metax/{name}.h"' in source) == selected
        assert (f"Operator<{op}>::Call<" in source) == selected

        if selected:
            text = binding.read_text()
            assert f"using Self = {op};" in text
            assert f'py::class_<Self>(m, "{symbol}")' in text
            assert f'm.def("{name}",' in text
