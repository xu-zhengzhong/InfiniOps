# 阶段 1 交接 · FP32 BLAS 向量复制、交换、缩放和累加

## 1. 范围与结论

**待 Cambricon 接手。MetaX 验收通过，新增专项 49/49 通过，三套回归新增失败均为 0。**

2026-12-16，MetaX 端完成本轮实现与验证，提交人为 `xuzhengzhong`。交接仓库为 [xu-zhengzhong/InfiniOps](https://github.com/xu-zhengzhong/InfiniOps)，分支为 `feat/blas-fp32`。Cambricon 端按第 4 节接收并复验本阶段四个算子。

- **准入。** [阶段 0 交接](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md)双端通过。接收时工作区干净，HEAD、远端跟踪分支和 GitHub 工作分支一致。固定 master 是祖先，从 `228f45bb5402c098f8ef6a6b4b7c6c68730480c5` 至接收提交只改了阶段 0 交接页。探针树仍为 `571b7dd824e343a2b8dc3a30d4a7681717fc0692`。
- **本轮交付。** [实施方案](implementation-plan.md)第 1 阶段，MetaX 新增并累计 4/33 项。C++ 使用 `infini::ops::blas`，Python 接受 `stream=0` 和 `implementation_index=None`，输出由调用方提供。[接口与存储约定](api.md)保持有效。
- **评审重点。** [生成器改动](https://github.com/xu-zhengzhong/InfiniOps/commit/c81c0f95677deade62047dc5792778cb5a641e18)只将 `blas` 加入既有命名空间前缀表，防止 `blas::Copy` 与旧 `Copy` 冲突，保留完整 Python 名。四个算子独立声明及注册。未改原有算子、公共分派、InfiniRT、构建选集或 smoke 标记。
- **需求方于 2026-12-16 确认。** 按包含步长间隙的完整字节跨度保守拒绝涉及写入的参数重叠，包括奇偶交错视图。两个只读参数可共享地址。BLAS 不新增 C++ 异常，普通调用由现有分派拒绝非法参数。缓存键加入校验布尔值，换址后仍检查重叠，合法换址复用缓存。已构造对象直接调用和库错误有独立诊断，Release 停止当前调用，调试版保留断言。每次调用重新读取地址、设备标量和流。
- **承接的决定。** 阶段 0 两端镜像来源及缺少摘要的处理保持不变。目标 mcBLAS 的两个 `nrm2` 极值限制仅适用于原输入和版本。Cambricon 的 `torch.uint32` 收集错误和 CNNL Extra 缺少工作区查询 v3 导致的全量构建失败保留在原记录中。阶段 0 的“不阻塞只记录”不自动延伸为阶段 1 的豁免。

## 2. 可复现的版本和环境

| 项目 | MetaX | Cambricon |
| --- | --- | --- |
| 固定基线 | [`a95428fa225de5862c51b382ffca1eb687b4bc68`](https://github.com/xu-zhengzhong/InfiniOps/commit/a95428fa225de5862c51b382ffca1eb687b4bc68)，接收时与远端 master 一致 | 同左 |
| 接收提交 | [`c6025c8abb31fd5a97672c82c8e690e617290ca8`](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md) | 待回填 |
| 实测代码 | [`612fccd770b82fa1d86df4ff0630eb096cf54545`](https://github.com/xu-zhengzhong/InfiniOps/commit/612fccd770b82fa1d86df4ff0630eb096cf54545)，独立导出干净提交 | 待回填 |
| InfiniRT | [`9efe3996ead72121413e17ea9edc0832a6316e64`](https://github.com/InfiniTensor/InfiniRT/commit/9efe3996ead72121413e17ea9edc0832a6316e64)，Release，CPU + MetaX | 待回填 |
| 镜像 | [CI 指定](../../.github/ci_config.yml)的 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`，沿用阶段 0 环境，Ubuntu 22.04.3，镜像摘要不可见 | 待回填 |
| 设备 | `mx-smi` 2.2.9 枚举 8 张 C550，驱动 3.3.12。物理卡 0，PCI `0000:1a:00.0`，进程仅见 `cuda:0` | 待回填 |
| 工具链 | MACA、mcruntime、mcBLAS 组件 3.2.1.10，mxcc 1.0.0（`03fefcc2c6`），GCC/G++ 11.4.0，CMake 3.31.10，Ninja 1.11.1.4 | 待回填 |
| Python | Python 3.10.10，PyTorch 2.4.0+metax3.2.1.3，NumPy 1.26.4，pytest 8.4.1，xdist 3.9.0，pip 24.3.1，scikit-build-core 1.2.0，pybind11 3.1.0，libclang 18.1.1 | 待回填 |
| 构建和加载 | Release，CPU + MetaX、Python 绑定，禁用自动检测、Torch 和 Linked。源码、构建、安装分别在 `$RUN/$mode`、`$RUN/build-$mode`、`$RUN/pkg-$mode` | 待回填 |
| 复跑和报告 | 本节命令及第 3 节归档索引，`--devices metax -n 1`，`OMP_NUM_THREADS=1` | 待回填 |

本轮复用已校验的阶段 0 虚拟环境、InfiniRT 安装和 nlohmann/json 3.12.0 源码。每套构建独立安装。检查 `ops.__file__` 和进程映射，扩展、`libinfiniops.so` 和 `libinfinirt.so` 均来自本套 `pkg-$mode/infini`，均加载 `/opt/maca-3.2.1/lib/` 的 `libmcblas.so`、`libmcruntime.so`、`libmcdnn.so` 和同 SDK 的 `mxgpu_llvm/lib/libmxomp.so`。实际 SDK 头、库和打包运行时与阶段 0 校验值一致。

```text
6803e5ef067561a3bce9dd90ac9e7ca95a7a312eedb9807873c3b97c0b5e21fe  /opt/maca/include/mcblas/mcblas.h
42ac4e18894ac6611286e00a2397ce43ad381174adec73aba2709c76eb41eb21  /opt/maca/lib/libmcblas.so
12f123b7a35ba4541734f51cc2c7b44a278dbbec0838553ec81d9e43e090469d  /opt/maca/lib/libmcruntime.so
32accbf23a88e75f68ad3d18f24769461d72b0e7d6d64a41cc633396f71674ab  rt/prefix/lib/libinfinirt.so
```

<details>
<summary>在目标镜像复跑构建、槽位检查、真机测试和差集</summary>

在可访问 C550 的进程中，从干净的交接分支根目录运行。新机器先按阶段 0 固定版本的[第 504–517 行](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md#L504-L517)及[第 528–547 行](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md#L528-L547)准备工具、固定 InfiniRT 和 JSON 依赖，将当时的 `R` 赋给 `S0`。本机使用下方默认路径。先确认卡号和版本，环境变更时同样重建固定基线。

```bash
set -euo pipefail
S0=${S0:-/tmp/infiniops-blas-stage0.vwNYihlK}
source "$S0/venv/bin/activate"
BASE=a95428fa225de5862c51b382ffca1eb687b4bc68
TESTED=612fccd770b82fa1d86df4ff0630eb096cf54545
ROOT=$(git rev-parse --show-toplevel)
git merge-base --is-ancestor "$BASE" "$TESTED"
git merge-base --is-ancestor "$TESTED" HEAD
test "$(git -C "$S0/rt/src" rev-parse HEAD)" = 9efe3996ead72121413e17ea9edc0832a6316e64
R=$(mktemp -d)
export MACA_PATH=/opt/maca MACA_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 PLATFORM=metax HOST_CXX=/usr/bin/g++
export INFINI_RT_ROOT="$S0/rt/prefix" CMAKE_BUILD_PARALLEL_LEVEL=48
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset INFINI_OPS_OPS INFINI_OPS_TORCH_OPS CMAKE_ARGS SKBUILD_CMAKE_DEFINE PYTHONPATH INFINI_OPS_INSTALL_PREFIX
mx-smi
mxcc --version
cat /opt/maca/Version.txt
grep -E '^(mcblas|mcruntime):' /opt/maca/.version.txt

run_set() {
  local tag=$1 rc=0
  shift
  python -m pytest "$@" --devices metax -n 1 -rs --tb=short \
    --report "$RUN/$tag.json" --junitxml="$RUN/$tag.xml" >"$RUN/test-$tag.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/$tag.exit"
  tail -n 2 "$RUN/test-$tag.log"
  test -s "$RUN/$tag.details.jsonl"
}

validate_build() (
  export RUN="$R/$1"
  mode=$2
  mkdir -p "$RUN/$mode"
  git -C "$ROOT" archive "$3" | tar -xC "$RUN/$mode"
  cd "$RUN/$mode"
  smoke=OFF
  options=()
  case "$mode" in
    smoke) smoke=ON; targets=(tests -m smoke) ;;
    special)
      ops=copy,gemm
      targets=(tests/test_copy.py tests/test_gemm.py)
      if [ "$1" = candidate ]; then
        ops+=,blas_copy,blas_swap,blas_scal,blas_axpy
        targets=(tests/test_blas_*.py "${targets[@]}")
      fi
      options=(-C "cmake.define.INFINI_OPS_OPS=$ops") ;;
    single) options=(-C cmake.define.INFINI_OPS_OPS=blas_copy)
      targets=(tests/test_blas_copy.py) ;;
    full) targets=(tests) ;;
  esac
  rc=0
  python -m pip install . --no-build-isolation --no-deps --no-index --no-cache-dir -v \
    --target "$RUN/pkg-$mode" -C "build-dir=$RUN/build-$mode" \
    -C "cmake.define.INFINI_RT_ROOT=$INFINI_RT_ROOT" \
    -C cmake.define.AUTO_DETECT_DEVICES=OFF -C cmake.define.AUTO_DETECT_BACKENDS=OFF \
    -C cmake.define.WITH_CPU=ON -C cmake.define.WITH_METAX=ON \
    -C "cmake.define.INFINI_OPS_SMOKE_BUILD=$smoke" "${options[@]}" \
    -C "cmake.define.CMAKE_CXX_FLAGS=-I$MACA_PATH/tools/cu-bridge/include" \
    -C cmake.define.OpenMP_CXX_LIB_NAMES=mxomp \
    -C "cmake.define.OpenMP_mxomp_LIBRARY=$MACA_PATH/mxgpu_llvm/lib/libmxomp.so" \
    -C "cmake.define.FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$S0/dep/json" \
    >"$RUN/build-$mode.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/build-$mode.exit"
  test "$rc" = 0
  export PYTHONPATH="$RUN/pkg-$mode" INFINI_OPS_INSTALL_PREFIX="$RUN/pkg-$mode/infini"
  export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
  INFINI_OPS_TRACE_CALLS=1 python -u -B - "$mode" <<'PY' >"$RUN/check-$mode.log" 2>&1 || rc=$?
import json, os, sys
from pathlib import Path
import infini.ops as ops
import torch
mode, run = sys.argv[1], Path(os.environ["RUN"])
prefix = Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert Path(ops.__file__).resolve().is_relative_to(prefix)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(ops.__file__, torch.__version__, torch.cuda.get_device_properties(0))
assert "C550" in torch.cuda.get_device_name(0)
slots = {k: {p: list(c.active_implementation_indices(p)) for p in ("metax","cuda","cpu")}
         for k,c in vars(ops).items() if isinstance(c,type) and hasattr(c,"active_implementation_indices")}
(run / f"{mode}.slots.json").write_text(json.dumps(slots, sort_keys=True, indent=2)+"\n")
assert all(v["cuda"] == v["metax"] for v in slots.values())
new = {"BlasCopy","BlasSwap","BlasScal","BlasAxpy"}
selected = new if run.name == "candidate" and mode != "smoke" else set()
if mode == "single":
    selected = {"BlasCopy"}
    assert slots.keys() == selected and not hasattr(ops, "copy")
else:
    assert slots["Gemm"]["metax"] == [0]
    if mode == "special":
        assert slots.keys() == selected | {"Copy","Gemm"}
assert {n for n in slots if n.startswith("Blas")} == selected
assert all(slots[n]["metax"] == [0] and not slots[n]["cpu"] for n in selected)
libs = {Path(s.split()[-1]) for s in Path("/proc/self/maps").read_text().splitlines()
        if any(k in s for k in ("libinfini","libmcblas","libmcruntime","libmcdnn","libmxomp"))}
print(*sorted(libs), sep="\n")
assert {prefix/"libinfiniops.so", prefix/"libinfinirt.so", Path("/opt/maca/lib/libmcblas.so").resolve()} <= libs
assert (prefix/"libinfinirt.so").read_bytes() == (Path(os.environ["INFINI_RT_ROOT"])/"lib/libinfinirt.so").read_bytes()
if selected:
    x = torch.tensor([-3.,1.,3.,-1.], device="cuda")
    y, a = torch.empty_like(x), torch.tensor(-2., device="cuda")
    ops.blas_copy(x,y,implementation_index=0)
    assert torch.equal(x,y)
    if selected == new:
        ops.blas_scal(a,x)
        ops.blas_swap(x,y,implementation_index=0)
        ops.blas_axpy(a,x,y)
        assert x.cpu().tolist() == [-3.,1.,3.,-1.] and y.cpu().tolist() == [12.,-4.,-12.,4.]
    torch.cuda.synchronize()
    print(x.cpu().tolist(), y.cpu().tolist())
PY
  echo "$rc" >"$RUN/check-$mode.exit"
  test "$rc" = 0
  run_set "$mode" "${targets[@]}"
  python - "$RUN/$mode.details.jsonl" <<'PY' >"$RUN/$mode.ids"
import json, sys
for row in map(json.loads, open(sys.argv[1])):
    if row["outcome"] == "failed":
        print(row["nodeid"])
PY
  mapfile -t ids <"$RUN/$mode.ids"
  if (( ${#ids[@]} )); then run_set "retest-$mode" "${ids[@]}"; fi
)
for mode in smoke special full; do validate_build baseline "$mode" "$BASE"; done
for mode in special single smoke full; do validate_build candidate "$mode" "$TESTED"; done
```

按配置核对控制进程合并明细，另用 JUnit 核对收集期跳过及错误。复跑失败项后对照日志和 JUnit 逐条核实失败原因，忽略地址、临时路径和耗时差异。

```bash
python - "$R" <<'PY'
from collections import Counter
from pathlib import Path
import json, sys, xml.etree.ElementTree as ET
root = Path(sys.argv[1])
def read(run, name):
    p = root/run
    rows = list(map(json.loads, (p/f"{name}.details.jsonl").open()))
    cases = {r["nodeid"]: r for r in rows}
    xml = ET.parse(p/f"{name}.xml").getroot()[0]
    skipped = Counter(t.get("name") for t in xml.findall("testcase[skipped]")
                      if t[0].get("message") == "collection skipped")
    assert len(rows) == len(cases) and not int(xml.get("errors"))
    assert int(xml.get("tests")) == len(cases) + sum(skipped.values())
    failed = {(r["nodeid"], r["stage"]) for r in rows if r["outcome"] == "failed"}
    assert len(failed) == int(xml.get("failures"))
    if failed and not name.startswith("retest-"):
        assert read(run, "retest-"+name)[1] == failed
    print(run, name, Counter(r["outcome"] for r in rows), sum(skipped.values()))
    print(Counter((r["module"],r["torch_device"],r["implementation_index"],r["outcome"])
                  for r in rows if r["module"].startswith("tests/test_blas_")))
    return cases, failed, skipped
for mode in ("smoke","special","full"):
    b,bf,bs = read("baseline",mode)
    c,cf,cs = read("candidate",mode)
    added = c.keys()-b.keys()
    print("new failures", cf-bf, "missing", b.keys()-c.keys(), "added", len(added))
    assert cf == bf and b.keys() <= c.keys() and bs == cs
    assert all(b[k][f] == c[k][f] for k in b
               for f in ("stage","outcome","torch_device","implementation_index"))
    assert all(b[k]["reason"] == c[k]["reason"] for k in b if b[k]["outcome"] == "skipped")
    assert len(added) == (0 if mode == "smoke" else 49)
    assert all(k.startswith("tests/test_blas_") and c[k]["outcome"] == "passed" for k in added)
single, failed, skipped = read("candidate","single")
assert len(single) == 6 and all(r["outcome"] == "passed" for r in single.values())
PY
```

</details>

## 3. 实测与基线差集

**构建与运行。** 基线 3 套、候选 4 套，编译、链接、安装、导入及设备核验退出码均为 0。基线依次运行 smoke、专项、全量，候选依次运行专项、单项裁剪、smoke、全量。各轮失败项使用同一安装包单独复跑。无 BLAS 的标准 smoke 没有新增收集项。

表格的测试计数依次为 **通过 / 失败 / 错误 / pytest 跳过**。括号内为退出码。收集期跳过的模块计入 pytest 跳过，未计入合并明细。

| 平台 / 配置 | 固定 master | 候选 | 差集与覆盖 | 报告前缀 |
| --- | --- | --- | --- | --- |
| MetaX 标准 smoke | 109 / 11 / 0 / 45（1） | 109 / 11 / 0 / 45（1） | 新增失败 0，149 条明细相同 | `smoke` |
| MetaX 累计专项 | 1542 / 0 / 0 / 1（0） | 1591 / 0 / 0 / 1（0） | 新增 49/49 通过，旧用例全部保持原结果 | `special` |
| MetaX 单独选 `blas_copy` | 不适用 | 6 / 0 / 0 / 0（0） | 仅有 `BlasCopy`，额外检查不重复计数 | `single` |
| MetaX 无裁剪全量 | 4033 / 40 / 0 / 6225（1） | 4082 / 40 / 0 / 6225（1） | 新增失败 0，新增 49 条均通过 | `full` |
| MetaX smoke 失败复跑 | 0 / 11 / 0 / 0（1） | 0 / 11 / 0 / 0（1） | 已复现，均为 call | `retest-smoke` |
| MetaX 全量失败复跑 | 0 / 40 / 0 / 0（1） | 0 / 40 / 0 / 0（1） | 已复现，均为 call | `retest-full` |
| Cambricon smoke、专项、全量 | 待回填 | 待回填 | 本轮未执行 | 待回填 |

- **标准 smoke。** 两侧 `generated/`、`libinfiniops.so` 和合并明细均逐字节相同，13 个类中 12 个有 MetaX 槽位，34 个标注 `cuda` 的 call 条目通过。两侧均有 29 条测试跳过、16 个收集期模块跳过。生成器均提示 `abs`、`clamp`、`exp` 在此配置不可用。
- **专项。** 固定 master 运行 `copy,gemm`，候选在同一名单后追加四项。旧 `copy` 42 项及 `gemm` 1500 项全部通过，唯一跳过是 `tests/test_gemm.py::test_aten_external_stream[cuda-0]`，需要未启用的 ATen 实现。候选的 1585 个 `cuda` 通过条目包含 42 条新算子测试和 1 条外部 C++ 测试。另有 6 条生成器测试。旧两项在专项及全量中的 Python 绑定头与基线逐字节一致。
- **全量。** 基线 68 个类中 62 个有 MetaX 实现，候选 72 个类中 66 个有 MetaX 实现。原有类逐一核对，槽位不变。合并明细从 10289 条增加到 10338 条，标注 `cuda` 的 call 通过数从 3837 增至 3880，两侧各有 25 条设备标记的失败记录。两侧均为 6216 条测试跳过、9 个收集期模块跳过，均有一条原有的 `conv1d` 警告。专项和全量中的 49 项是同一组用例，累计只计一次。
- **实现与裁剪。** 四个新类的 `active_implementation_indices("metax")` 和 `("cuda")` 均为 `[0]`，CPU 为空。专项及全量使用 `INFINI_OPS_TRACE_CALLS=1`，四项均跟踪到 `metax / 0`，同步回读符合第 4 节。动态引用检查发现专项含四个目标例程，单项仅有 `mcblasScopy`，smoke 无四项引用。裁剪对象为生成的入口、实例化及绑定，安装规则仍复制通用基类头目录。

### 已有失败与复现

以下每条 `nodeid` 均在 call 环节失败。按配置比较 `(nodeid, stage)` 和原因，单独核对收集、退出码、崩溃、跳过及覆盖。两侧 smoke 的 11 项和全量的 40 项分别单独复跑后，集合与失败原因均一致。与阶段 0 的原清单逐项相符。各套无新增失败或错误、消失用例、新增跳过、失败原因变化、进程崩溃或超时。

| 失败分组 | smoke / 全量 | 原因与复核 |
| --- | ---: | --- |
| 外部 C++ 测试 | 11 / 11 | 厂商 PyTorch 使测试选中 cu-bridge 的 `gnu`。CMake 试编译 1 项找不到 `gnu_wrapper`。7 项的 `-Xdevice -D__CUDA_ARCH__=800`、3 项语法检查的链接参数未使用，触发 `-Werror`。旧用例保持原样 |
| `convolution` | 0 / 8 | 四种卷积配置各含有偏置及无偏置用例，`torch.allclose` 在原 `rtol=1e-5, atol=1e-8` 下失败，未确定底层数值原因 |
| Flash Attention | 0 / 17 | 16 个变长用例和 1 个分页缓存用例在槽位 0 被拒绝，头维不符合既有 MetaX MLA 的 Q 576、V 512 要求 |
| `get_cutlass_moe_mm_data` | 0 / 4 | 此构建未提供被测绑定，1 项函数存在性断言失败，3 项找不到类 |

<details>
<summary>40 个已复现的固定基线失败条目，其中 test_cpp_api.py 的 11 条也出现在 smoke</summary>

```text
tests/test_convolution.py::test_convolution[cuda-False-1d]
tests/test_convolution.py::test_convolution[cuda-False-2d-groups]
tests/test_convolution.py::test_convolution[cuda-False-2d]
tests/test_convolution.py::test_convolution[cuda-False-3d]
tests/test_convolution.py::test_convolution[cuda-True-1d]
tests/test_convolution.py::test_convolution[cuda-True-2d-groups]
tests/test_convolution.py::test_convolution[cuda-True-2d]
tests/test_convolution.py::test_convolution[cuda-True-3d]
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/clamp.h]
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/moe_sum.h]
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/scaled_dot_product_attention.h]
tests/test_cpp_api.py::test_cpp_configless_calls_use_first_active_implementation
tests/test_cpp_api.py::test_cpp_operator_call_instantiation_smoke
tests/test_cpp_api.py::test_cpp_operator_call_trace_is_json
tests/test_cpp_api.py::test_cpp_polymorphic_context_smoke
tests/test_cpp_api.py::test_cpp_returning_call_smoke
tests/test_cpp_api.py::test_cpp_rms_norm_validation_in_release
tests/test_cpp_api.py::test_tuning_cache_round_trip
tests/test_cpp_api.py::test_tuning_disabled_by_default
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-128-q_lens5-k_lens5-32-2-True-window_size5-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-128-q_lens6-k_lens6-32-2-True-window_size6-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-128-q_lens7-k_lens7-4-2-True-window_size7-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-128-q_lens8-k_lens8-4-2-True-window_size8-None-True-True]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-64-q_lens5-k_lens5-32-2-True-window_size5-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-64-q_lens6-k_lens6-32-2-True-window_size6-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-64-q_lens7-k_lens7-4-2-True-window_size7-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype0-0.002-0.002-64-q_lens8-k_lens8-4-2-True-window_size8-None-True-True]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-128-q_lens5-k_lens5-32-2-True-window_size5-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-128-q_lens6-k_lens6-32-2-True-window_size6-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-128-q_lens7-k_lens7-4-2-True-window_size7-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-128-q_lens8-k_lens8-4-2-True-window_size8-None-True-True]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-64-q_lens5-k_lens5-32-2-True-window_size5-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-64-q_lens6-k_lens6-32-2-True-window_size6-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-64-q_lens7-k_lens7-4-2-True-window_size7-None-True-False]
tests/test_flash_attn_varlen_func.py::test_flash_attn_varlen_func[cuda-0-dtype1-0.02-0.02-64-q_lens8-k_lens8-4-2-True-window_size8-None-True-True]
tests/test_flash_attn_with_kvcache.py::test_flash_attn_with_kvcache_paged[cuda-0]
tests/test_get_cutlass_moe_mm_data.py::test_get_cutlass_moe_mm_data_binding_exists
tests/test_get_cutlass_moe_mm_data.py::test_get_cutlass_moe_mm_data_device_guard
tests/test_get_cutlass_moe_mm_data.py::test_linked_get_cutlass_moe_mm_data_rejects_unsupported_architecture
tests/test_get_cutlass_moe_mm_data.py::test_linked_get_cutlass_moe_mm_data_rejects_unsupported_gating
```

</details>

<details>
<summary>本机报告索引与 SHA-256</summary>

本轮归档根目录 `/tmp/infiniops-blas-stage1.DHIvKe4a`。在根目录运行 `sha256sum -c SHA256SUMS`。按 `baseline/` 和 `candidate/` 区分版本。构建及加载检查日志为 `build-<模式>.log` 和 `check-<模式>.log`，槽位为 `<模式>.slots.json`。按表中前缀查找 `test-<前缀>.log`、`.exit`、`.json`、`.details.jsonl`、`.summary.txt`、`.xml`，补验另见 `candidate/zero.log`。仅在本机保留原始报告，跨机使用本页脱敏摘要和复跑命令。复跑时路径、时间和运行标识会变化。

```text
824858152756ec50af038d49a79640dbb067725c205a3eb1ce131b9a992971cb  baseline/full.details.jsonl
60a91863de30a7e818e261e36f63b28250c8aaf76b21ed2e431fbcff1ea1d1c7  baseline/full.json
abc5495a760cf1b25b484ff168b2f8c30c0229820d525a3faf29d7dd3ce4b995  baseline/full.xml
f050e3e744f1c9819c4a2535a3448fa3f165c1caa5e92a708c0eee3c32943b22  baseline/retest-full.details.jsonl
a68278e97009b4b1508e0da32dab76c16ca47356e7c78bbfbfa02ec432d505dd  baseline/retest-full.json
5f85c2a26d52415a2840763d5bcd673b53aa357307dd203696d6107490060fbe  baseline/retest-full.xml
0eae3dc979afa3409efdcb87c071c22b644debd835a8c009aeafa02ca0f3d244  baseline/retest-smoke.details.jsonl
b3efb99db08b94abfb810c1df463a0b9bd7f8ceafa9c44d7c59f6439f0ae5bdb  baseline/retest-smoke.json
b10c129179f3f232008a4802b773359ec00f4e8249cb12f07a56e05726bef8f3  baseline/retest-smoke.xml
0bd19f496af3f3553f91b853db3434dbe416364acf43df9949a8bf537827e6e1  baseline/smoke.details.jsonl
d93ec84f6dd4aac77df9d44f6af49356850d91c73cfa2496ca3eb755178b19de  baseline/smoke.json
f0ef95e8a5b48208e9dc0b3078b792cec4a40c1f7ad58db0fa25095707d8eed5  baseline/smoke.xml
9362c21f9ee5d2552a9b1e1c2cef64ce9f40f9d2f89739fd3ed268d6ba3e58cc  baseline/special.details.jsonl
60ed20d18d3bec8e21c98360fd4c703ebe4dd46d6ccbea9e66eb34ee2075345c  baseline/special.json
31b8d4cec74a0d00b0ebfc7859367354ecb04e34b6d77af544378f4f0dda284f  baseline/special.xml
f0a379c10bdd494acb6e0c5228490607e627f5d0353057e245248b9df25fab07  candidate/full.details.jsonl
8390c2a5f6428f696b8c756bf18fb7b5d4622758fd4b25c1947beb8cf73db7db  candidate/full.json
d827b4e1bf2f3f828b8dfa36d7912b62078e6b48166ba68d30dc98a79e77597d  candidate/full.xml
743117fc537d8a2d7e2fd1956a94c26699ef8a7c0d47fa98b024c2fe31a7cb97  candidate/retest-full.details.jsonl
e77b922826b94e0a4888c94ce734e2cbd6c74bbe6fa1bfcb1747c50d1cfd7f4b  candidate/retest-full.json
2c0d4a72b99c4271fb6aa5086f08ea2a68629308ac1f95d0b7134ebeacf7c19b  candidate/retest-full.xml
0eae3dc979afa3409efdcb87c071c22b644debd835a8c009aeafa02ca0f3d244  candidate/retest-smoke.details.jsonl
c21b26cc954aa5729cb218a873a8641b99f82cc6cb764c528babf09eac152f6c  candidate/retest-smoke.json
656ef581a6e78fd4a8f3649546257a005dff08ab846e050c982998b603c575a2  candidate/retest-smoke.xml
2845c32e123157830a1fd4db1b7168859762b879f4802733b60ae730a48fd0a2  candidate/single.details.jsonl
1cd2b7f7414153f1883115257faec3b187689f70f56e675933a6c3a94470415a  candidate/single.json
f0a023b38660d3b475afa1611af3ce9d581a472036bb5c464ca19f15ce7484ac  candidate/single.xml
0bd19f496af3f3553f91b853db3434dbe416364acf43df9949a8bf537827e6e1  candidate/smoke.details.jsonl
63bb6efaab67db2a15c6230d75e4d8184c6833a90ce90bfc7f7902a31c017745  candidate/smoke.json
f4c9a1adbb57f2f790bd621760718706c87ba1765919b64da34107d75a382613  candidate/smoke.xml
bc49f1a6f89293dcb5bad0c61617993b5122444d4a32ed73fb7c0217b791b393  candidate/special.details.jsonl
e064178b4e6f4bc9da82c4bd05159bcc7da4f162f427f6a0a6acf6ba52002d41  candidate/special.json
5459fd4c9493e8cdd7cd9dc04a368eedab618c1db49adeb701eb2c27cea0a13a  candidate/special.xml
b96fd0047ee988b9dfd5b216690f0e7c3dfda45cc99fd64b834844ac3b97efae  candidate/zero.log
6e8d80c56a5044719734014d6bee0baae9d8c0cfb1d2d99a69220ffc3d6fc6c9  SHA256SUMS
```

</details>

## 4. MetaX 发出

### 专项结果与复测输入

四组测试使用[固定的 FP32 输入和哨兵值](../../tests/blas_utils.py)，不依赖随机序列。其余测试沿用仓库按测试路径 SHA-256 模 2³² 设置的种子及各用例原设置。算子测试数为每套中的 pytest 通过条目，含拒绝和空向量检查，不等于 SDK 调用次数。

| 接口与测试 | mcBLAS，槽位 0 | 通过数 | 核验内容 |
| --- | --- | ---: | --- |
| [`blas_copy(x,y)`](../../tests/test_blas_copy.py) | `mcblasScopy` | 6 | `y` 逐位复制，`x` 不变 |
| [`blas_swap(x,y)`](../../tests/test_blas_swap.py) | `mcblasSswap` | 6 | 依据交换前的两份快照，逐位检查两个输出 |
| [`blas_scal(alpha,x)`](../../tests/test_blas_scal.py) | `mcblasSscal` | 14 | 正增量原位缩放，标量与可写跨度相交时拒绝 |
| [`blas_axpy(alpha,x,y)`](../../tests/test_blas_axpy.py) | `mcblasSaxpy` | 16 | 使用原 `y` 累加。只读 `alpha` 与 `x` 可以重叠 |

- **数据和误差。** 复制、交换覆盖 0、1、8 元素，含正负零、无穷、NaN 载荷和次正规数。缩放、累加覆盖 0、1、4 元素和 `alpha ∈ {-2, 0, 0.1}`。对固定有界输入在 CPU 上转 FP64 计算参考，取 `rtol=2×eps(float32)`、`atol=0`，覆盖一次乘法和一次加法的舍入。非单位步长含 2、3，首尾、间隙和只读区域按原始位模式核对。
- **最小回读。** 取 `x=[-3,1,3,-1]`、零维设备 `alpha=-2`，依次执行 `copy(x,y)`、`scal(alpha,x)`、`swap(x,y)`、`axpy(alpha,x,y)`，这里省略 `blas_`。最终 `x=[-3,1,3,-1]`、`y=[12,-4,-12,4]`。另取 `x=[1,-2,4]`、`y=[-3,5,7]` 和相同标量，单步 AXPY 得 `y=[-5,9,-1]`。
- **流和缓存。** 每个线程按设备独立持有 DEVICE 模式句柄，调用前绑定当前传入流，和旧 GEMM 的主机标量句柄分离。预热后更换地址，非默认流先写入再调用并回读，在默认流的延迟事件完成前取得快照。另原址改变设备标量，验证更新值生效。错误槽位、设备、秩、类型、长度、零增量、完全及部分重叠均拒绝且不误写。
- **公共头。** [外部 C++ 真机用例](../../tests/blas_vectors.cc)通过 [pytest](../../tests/test_blas_cpp.py) 编译并链接安装后的 `<infini/ops.h>` 和运行库。仅在该用例局部选用 `HOST_CXX=/usr/bin/g++` 及 MACA 头文件。复制、交换、累加分别验证 `incx,incy ∈ {2,-2}` 四种组合。负步长从逻辑首元素换算到低地址，缩放拒绝负步长。另查超出 int32 的长度及增量、地址上溢和下溢、Release 预构造对象换址重叠的诊断与无写入。
- **生成与格式。** [生成器测试](../../tests/test_blas_codegen.py)验证只选旧两项、六项共存和各新项独立选择，共 6 项。clang-format 21.1.8、Ruff 0.15.22 检查及格式检查、`git diff --check` 均通过。

### 零系数与直接调用对照

用专项安装包和同一非默认流另行调用 `libmcblas.so`，`mcblasGetVersion=10`，指针模式读回为 1。下列三项 SDK 调用及同步均成功，封装与直接结果逐位相同，退出码 0。只记录当前输入和 SDK，不扩展其他例程的非有限值约定。

| `alpha=+0` | 输入 | 目标机实测 |
| --- | --- | --- |
| SCAL | `[-3,1,3,-1]` | `[-0,+0,+0,-0]` |
| SCAL | `[NaN,+Inf,-Inf,-0]` | `[NaN,NaN,NaN,-0]` |
| AXPY | `x=[NaN,+Inf]`，`y=[1,-2]` | `y=[1,-2]`，与阶段 0 相同 |

<details>
<summary>复跑零系数对照</summary>

沿用第 2 节的 shell 环境和候选专项安装包。

```bash
(
  export PYTHONPATH="$R/candidate/pkg-special"
  export INFINI_OPS_INSTALL_PREFIX="$PYTHONPATH/infini"
  export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
  INFINI_OPS_TRACE_CALLS=1 python -u -B - <<'PY'
import ctypes as c, os
from pathlib import Path
import infini.ops as ops
import torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert Path(ops.__file__).resolve().is_relative_to(Path(os.environ['INFINI_OPS_INSTALL_PREFIX']).resolve())
lib=c.CDLL('/opt/maca/lib/libmcblas.so')
ptr=c.c_void_p
handle=ptr()
stream=torch.cuda.Stream()
def check(status):
    assert status==0, status
check(lib.mcblasCreate(c.byref(handle)))
try:
    version=c.c_int()
    check(lib.mcblasGetVersion(handle,c.byref(version)))
    check(lib.mcblasSetStream(handle,ptr(stream.cuda_stream)))
    check(lib.mcblasSetPointerMode(handle,1))
    mode=c.c_int()
    check(lib.mcblasGetPointerMode(handle,c.byref(mode)))
    assert mode.value==1
    print('mcBLAS', version.value, 'mode', mode.value, torch.cuda.get_device_name(0))
    with torch.cuda.stream(stream):
        alpha=torch.tensor(0.0, device='cuda')
        for values in [[-3.,1.,3.,-1.],[float('nan'),float('inf'),float('-inf'),-0.0]]:
            x=torch.tensor(values,device='cuda')
            y=x.clone()
            check(lib.mcblasSscal(handle,x.numel(),ptr(alpha.data_ptr()),ptr(x.data_ptr()),1))
            ops.blas_scal(alpha,y,stream=stream.cuda_stream,implementation_index=0)
            stream.synchronize()
            print('scal',values,'SDK',x.cpu().tolist(),'operator',y.cpu().tolist())
            assert torch.equal(x.cpu().view(torch.int32),y.cpu().view(torch.int32))
        x=torch.tensor([float('nan'),float('inf')],device='cuda')
        y=torch.tensor([1.,-2.],device='cuda')
        z=y.clone()
        check(lib.mcblasSaxpy(handle,2,ptr(alpha.data_ptr()),ptr(x.data_ptr()),1,ptr(y.data_ptr()),1))
        ops.blas_axpy(alpha,x,z,stream=stream.cuda_stream,implementation_index=0)
        stream.synchronize()
        print('axpy',x.cpu().tolist(),'SDK',y.cpu().tolist(),'operator',z.cpu().tolist())
        assert y.cpu().tolist()==z.cpu().tolist()==[1.,-2.]
finally:
    check(lib.mcblasDestroy(handle))
PY
)
```

</details>

### 接收步骤

按[换机接收](implementation-plan.md#换机接收)设置 `N=1`，将发出方核对远端后给出的本页固定链接中的完整提交设为 `HANDOFF`。用第 2 节实测 SHA 作为 `TESTED`，核对祖先关系及两者之间仅有本轮文档和证据差异。接收时在本页回填 `HANDOFF`。

Cambricon 负责人按相同接口、输入及期望完成四项槽位 0 原生实现和同配置基线差集。专项使用同一组测试与白名单，切换到 `--devices cambricon` 及对应工具链，另跑标准 smoke 和无裁剪全量。保留阶段 0 遗留问题的复现证据，环境变化后重建受影响的固定 master 对照。如需调整共享代码、语义、用例或容差，先请需求方确认并转回 MetaX 复验。

## 5. Cambricon 回填

待 Cambricon 负责人接收后填写第 2、3、5 节。此轮未开发或验证 Cambricon 实现。

## 6. 结项与下一步

本阶段尚未双端结项。等待 Cambricon 完成同阶段验收，阶段 2 未启动。
