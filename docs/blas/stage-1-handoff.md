# 阶段 1 交接 · FP32 BLAS 向量复制、交换、缩放和累加

## 1. 范围与结论

**通过，2026-12-16。** MetaX 和 Cambricon 各通过同一组 49 项专项，累计交付 4/33 项。Cambricon 标准 smoke 和专项新增失败均为 0。**Cambricon 基线与候选的无裁剪构建均因 CNNL Extra 缺少 v3 接口失败，全量 pytest 未运行，无法计算全量用例差集。** 按本阶段需求方决定保留这一缺口，详见第 5 节。

Cambricon 负责人 `xuzhengzhong` 已完成接收、原生实现和回填。下一接手方为 MetaX，阶段 2 未启动。

<details>
<summary>MetaX 发出时的记录（Cambricon 接收前）</summary>

**待 Cambricon 接手。MetaX 验收通过，新增专项 49/49 通过，三套回归新增失败均为 0。**

2026-12-16，MetaX 端完成本轮实现与验证，提交人为 `xuzhengzhong`。交接仓库为 [xu-zhengzhong/InfiniOps](https://github.com/xu-zhengzhong/InfiniOps)，分支为 `feat/blas-fp32`。Cambricon 端按第 4 节接收并复验本阶段四个算子。

- **准入。** [阶段 0 交接](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md)双端通过。接收时工作区干净，HEAD、远端跟踪分支和 GitHub 工作分支一致。固定 master 是祖先，从 `228f45bb5402c098f8ef6a6b4b7c6c68730480c5` 至接收提交只改了阶段 0 交接页。探针树仍为 `571b7dd824e343a2b8dc3a30d4a7681717fc0692`。
- **本轮交付。** [实施方案](implementation-plan.md)第 1 阶段，MetaX 新增并累计 4/33 项。C++ 使用 `infini::ops::blas`，Python 接受 `stream=0` 和 `implementation_index=None`，输出由调用方提供。[接口与存储约定](api.md)保持有效。
- **评审重点。** [生成器改动](https://github.com/xu-zhengzhong/InfiniOps/commit/c81c0f95677deade62047dc5792778cb5a641e18)只将 `blas` 加入既有命名空间前缀表，防止 `blas::Copy` 与旧 `Copy` 冲突，保留完整 Python 名。四个算子独立声明及注册。未改原有算子、公共分派、InfiniRT、构建选集或 smoke 标记。
- **需求方于 2026-12-16 确认。** 按包含步长间隙的完整字节跨度保守拒绝涉及写入的参数重叠，包括奇偶交错视图。两个只读参数可共享地址。BLAS 不新增 C++ 异常，普通调用由现有分派拒绝非法参数。缓存键加入校验布尔值，换址后仍检查重叠，合法换址复用缓存。已构造对象直接调用和库错误有独立诊断，Release 停止当前调用，调试版保留断言。每次调用重新读取地址、设备标量和流。
- **承接的决定。** 阶段 0 两端镜像来源及缺少摘要的处理保持不变。目标 mcBLAS 的两个 `nrm2` 极值限制仅适用于原输入和版本。Cambricon 的 `torch.uint32` 收集错误和 CNNL Extra 缺少工作区查询 v3 导致的全量构建失败保留在原记录中。阶段 0 的“不阻塞只记录”不自动延伸为阶段 1 的豁免。

</details>

## 2. 可复现的版本和环境

| 项目 | MetaX | Cambricon |
| --- | --- | --- |
| 固定基线 | [`a95428fa225de5862c51b382ffca1eb687b4bc68`](https://github.com/xu-zhengzhong/InfiniOps/commit/a95428fa225de5862c51b382ffca1eb687b4bc68)，接收时与远端 master 一致 | 同左 |
| 接收提交 | [`c6025c8abb31fd5a97672c82c8e690e617290ca8`](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md) | [`01430d8c8d798b62d2d478075b76035e607c4165`](https://github.com/xu-zhengzhong/InfiniOps/blob/01430d8c8d798b62d2d478075b76035e607c4165/docs/blas/stage-1-handoff.md) |
| 实测代码 | [`612fccd770b82fa1d86df4ff0630eb096cf54545`](https://github.com/xu-zhengzhong/InfiniOps/commit/612fccd770b82fa1d86df4ff0630eb096cf54545)，独立导出干净提交 | [`a7b541f0bc4ec1a592dfc68435b0baef8d9e160e`](https://github.com/xu-zhengzhong/InfiniOps/commit/a7b541f0bc4ec1a592dfc68435b0baef8d9e160e)，四套配置各自导出干净提交 |
| InfiniRT | [`9efe3996ead72121413e17ea9edc0832a6316e64`](https://github.com/InfiniTensor/InfiniRT/commit/9efe3996ead72121413e17ea9edc0832a6316e64)，Release，CPU + MetaX | [`9efe3996ead72121413e17ea9edc0832a6316e64`](https://github.com/InfiniTensor/InfiniRT/commit/9efe3996ead72121413e17ea9edc0832a6316e64)，Release，CPU + Cambricon |
| 镜像 | [CI 指定](../../.github/ci_config.yml)的 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`，沿用阶段 0 环境，Ubuntu 22.04.3，镜像摘要不可见 | [CI 指定](../../.github/ci_config.yml)的 `cambricon/pytorch:v1.25.3-torch2.1-anolisos8.8-py310`，Anolis OS 8.8，aarch64。按阶段 0 决定以组件校验值核对，镜像摘要不可见 |
| 设备 | `mx-smi` 2.2.9 枚举 8 张 C550，驱动 3.3.12。物理卡 0，PCI `0000:1a:00.0`，进程仅见 `cuda:0` | `cnmon` 5.10.35 枚举 8 张 MLU590-M9C，固件 1.5.0，驱动 5.10.35。`MLU_VISIBLE_DEVICES=1`，物理卡 1，PCI `0000:14:00.0`，仅见 `mlu:0` |
| 工具链 | MACA、mcruntime、mcBLAS 组件 3.2.1.10，mxcc 1.0.0（`03fefcc2c6`），GCC/G++ 11.4.0，CMake 3.31.10，Ninja 1.11.1.4 | Neuware 4.1.2，cncc 5.1.2（Clang 11.1.0），`mtp_592`，CNRT 7.1.1，CNNL 2.0.3，CNNL Extra 2.1.0，CNPAPI 4.1.1，GCC/G++ 11.4.0，CMake 3.28.1，Ninja 1.11.1.4（Python 包） |
| Python | Python 3.10.10，PyTorch 2.4.0+metax3.2.1.3，NumPy 1.26.4，pytest 8.4.1，xdist 3.9.0，pip 24.3.1，scikit-build-core 1.2.0，pybind11 3.1.0，libclang 18.1.1 | Python 3.10.14，PyTorch 2.1.0，torch_mlu `1.25.3+torch2.1.0`，NumPy 1.26.4，pytest 8.4.1，xdist 3.9.0，pip 24.3.1，scikit-build-core 1.2.0，pybind11 3.1.0，libclang 18.1.1 |
| 构建和加载 | Release，CPU + MetaX、Python 绑定，禁用自动检测、Torch 和 Linked。源码、构建、安装分别在 `$RUN/$mode`、`$RUN/build-$mode`、`$RUN/pkg-$mode` | Release，CPU + Cambricon、Python 绑定，禁用自动检测、Torch 和 Linked。沿用左侧目录结构，测试时补齐 Neuware 头文件和库搜索路径 |
| 复跑和报告 | 本节命令及第 3 节归档索引，`--devices metax -n 1`，`OMP_NUM_THREADS=1` | 第 5 节命令及第 3 节归档，`--devices cambricon -n 4`，`OMP_NUM_THREADS=1` |

### MetaX 构建与复跑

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

**MetaX 构建与运行。** 基线 3 套、候选 4 套，编译、链接、安装、导入及设备核验退出码均为 0。基线依次运行 smoke、专项、全量，候选依次运行专项、单项裁剪、smoke、全量。各轮失败项使用同一安装包单独复跑。无 BLAS 的标准 smoke 没有新增收集项。

表格的测试计数依次为 **通过 / 失败 / 错误 / pytest 跳过**。括号内为退出码。收集期跳过的模块计入 pytest 跳过，未计入合并明细。

| 平台 / 配置 | 固定 master | 候选 | 差集与覆盖 | 报告前缀 |
| --- | --- | --- | --- | --- |
| MetaX 标准 smoke | 109 / 11 / 0 / 45（1） | 109 / 11 / 0 / 45（1） | 新增失败 0，149 条明细相同 | `smoke` |
| MetaX 累计专项 | 1542 / 0 / 0 / 1（0） | 1591 / 0 / 0 / 1（0） | 新增 49/49 通过，旧用例全部保持原结果 | `special` |
| MetaX 单独选 `blas_copy` | 不适用 | 6 / 0 / 0 / 0（0） | 仅有 `BlasCopy`，额外检查不重复计数 | `single` |
| MetaX 无裁剪全量 | 4033 / 40 / 0 / 6225（1） | 4082 / 40 / 0 / 6225（1） | 新增失败 0，新增 49 条均通过 | `full` |
| MetaX smoke 失败复跑 | 0 / 11 / 0 / 0（1） | 0 / 11 / 0 / 0（1） | 已复现，均为 call | `retest-smoke` |
| MetaX 全量失败复跑 | 0 / 40 / 0 / 0（1） | 0 / 40 / 0 / 0（1） | 已复现，均为 call | `retest-full` |
| Cambricon 标准 smoke | 100 / 1 / 4 / 64（1） | 100 / 1 / 4 / 64（1） | 新增失败及收集错误均为 0，149 条明细一致 | `smoke` |
| Cambricon 累计专项 | 292 / 0 / 0 / 1251（0） | 341 / 0 / 0 / 1251（0） | 新增 49/49 通过，原 1543 项结果不变 | `special` |
| Cambricon 单独选 `blas_copy` | 不适用 | 6 / 0 / 0 / 0（0） | 仅有 `BlasCopy`，不重复计数 | `single` |
| Cambricon 无裁剪全量 | 构建失败（1），未运行 | 构建失败（1），未运行 | 同一处缺少 v3，无用例级差集 | `build-full` |
| Cambricon smoke 失败复跑 | 0 / 1 / 0 / 0（1） | 0 / 1 / 0 / 0（1） | 同一 call 失败及原因均复现 | `retest-smoke` |

### MetaX 覆盖

- **标准 smoke。** 两侧 `generated/`、`libinfiniops.so` 和合并明细均逐字节相同，13 个类中 12 个有 MetaX 槽位，34 个标注 `cuda` 的 call 条目通过。两侧均有 29 条测试跳过、16 个收集期模块跳过。生成器均提示 `abs`、`clamp`、`exp` 在此配置不可用。
- **专项。** 固定 master 运行 `copy,gemm`，候选在同一名单后追加四项。旧 `copy` 42 项及 `gemm` 1500 项全部通过，唯一跳过是 `tests/test_gemm.py::test_aten_external_stream[cuda-0]`，需要未启用的 ATen 实现。候选的 1585 个 `cuda` 通过条目包含 42 条新算子测试和 1 条外部 C++ 测试。另有 6 条生成器测试。旧两项在专项及全量中的 Python 绑定头与基线逐字节一致。
- **全量。** 基线 68 个类中 62 个有 MetaX 实现，候选 72 个类中 66 个有 MetaX 实现。原有类逐一核对，槽位不变。合并明细从 10289 条增加到 10338 条，标注 `cuda` 的 call 通过数从 3837 增至 3880，两侧各有 25 条设备标记的失败记录。两侧均为 6216 条测试跳过、9 个收集期模块跳过，均有一条原有的 `conv1d` 警告。专项和全量中的 49 项是同一组用例，累计只计一次。
- **实现与裁剪。** 四个新类的 `active_implementation_indices("metax")` 和 `("cuda")` 均为 `[0]`，CPU 为空。专项及全量使用 `INFINI_OPS_TRACE_CALLS=1`，四项均跟踪到 `metax / 0`，同步回读符合第 4 节。动态引用检查发现专项含四个目标例程，单项仅有 `mcblasScopy`，smoke 无四项引用。裁剪对象为生成的入口、实例化及绑定，安装规则仍复制通用基类头目录。

### MetaX 已有失败与复现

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

### Cambricon 覆盖与复现

固定 master 的 smoke、专项和候选的专项、单项、smoke 均完成编译、链接、安装、导入及真机核验，退出码均为 0。五套安装都从各自的 `pkg-$mode/infini` 加载扩展、`libinfiniops.so` 和 `libinfinirt.so`。打包运行时与独立安装逐字节相同，CNRT、CNNL、CNNL Extra、CNPAPI 和驱动库均来自 `/usr/local/neuware/lib64`。基线 15 个、候选 19 个 `.mlu` 文件在各自每套配置均编译成功，含下述无裁剪构建。

- **标准 smoke。** 两侧 `generated/` 目录、槽位表和合并明细均逐字节一致。13 个类中 6 个具备 MLU 实现，15 个标记为 MLU 的 call 条目全部通过。64 项跳过包含 48 条测试明细和 16 个收集期模块。未选入 BLAS。
- **原有失败。** 两侧仅 `tests/test_cpp_api.py::test_cpp_configless_calls_use_first_active_implementation` 在 call 环节失败。外部 C++ 编译时 `infini::ops::Abs` 未声明，`ConfiglessSelection` 对应的 `OperatorFactory` 类型不完整。使用各自安装包单独复跑，诊断一致。
- **收集错误。** 两侧各 4 个 worker 在 `tests/test_topk_softmax.py:14` 因 PyTorch 2.1.0 缺少 `torch.uint32` 报同一 `AttributeError`。单进程 smoke 收集及该模块单独收集均退出 2。两侧其余选中的 149 个 `nodeid` 均逐一匹配执行明细，无重复和遗漏。
- **专项。** 两侧旧 `copy` 42 项、`gemm` 250 项通过。既有 GEMM 跳过包括转置 1125 项、BF16 125 项及未启用的 ATen 外部流 1 项。MLU call 通过数从 292 增至 335。新增 43 个 MLU 条目和 6 个生成器条目见第 5 节。专项和单项独立收集均退出 0，与执行明细一致。
- **差集。** 在 smoke、专项各自按 `(nodeid, stage)` 对齐，核对失败诊断、设备、槽位、跳过原因和收集结果。无新增失败或错误、消失用例、新增跳过、失败原因变化、崩溃或超时。
- **全量。** 两侧均关闭 smoke 且未设白名单。在编译 `operator_call_instantiations_1.cc` 时，唯一错误来自[原有 Flash Attention 启动器第 157 行](https://github.com/xu-zhengzhong/InfiniOps/blob/a95428fa225de5862c51b382ffca1eb687b4bc68/src/native/cambricon/ops/flash_attn_varlen_func/kernel.h#L157)。`cnnlextra-2.1.0-1.an8.aarch64` 的 `cnnl_extra.h:11478` 和 `libcnnl_extra.so.2.1.0` 仅声明和导出查询接口 v2，缺少 `cnnlGetFlashAttentionForwardWorkspaceSize_v3`。两侧均未完成链接、安装、加载、收集及设备测试。

<details>
<summary>Cambricon 归档索引及 SHA-256</summary>

归档根目录为 `/tmp/infiniops-cambricon-stage1.I7Htmbse`，在该目录用 `sha256sum -c SHA256SUMS` 核对。环境、生成物核验和差集摘要见 `meta/`。按 `baseline/` 与 `candidate/` 区分版本。各套的构建与加载日志为 `build-<模式>.log` 和 `check-<模式>.log`，槽位见 `<模式>.slots.json`。按表中前缀查找 `test-<前缀>.log`、`.exit`、`.json`、`.details.jsonl`、`.summary.txt` 和 `.xml`。独立收集和错误复现见 `collect-<模式>.log` 与 `topk-smoke.log`，额外检查见候选目录的 `zero.log` 和 `ranges.log`。原始日志留在本机，跨机按第 5 节复跑。

```text
dff40f67a9e0c5f51d4594800cd2ab04e3dce4995e5b3113272b51fb47207161  baseline/build-full.log
17596111f9b111a5d6f55ab60b02ce08bdbd05412640d65cf7d7521afac7c864  baseline/retest-smoke.details.jsonl
aff9bc2f274900054027222e39f2f7e92ada0cc453909e428b0a1b2d03dfe7a3  baseline/retest-smoke.json
ba426adfbf4a62714b1adda94b322f05b29158445522a52cd203ce8a8b5deaac  baseline/retest-smoke.xml
cb4d88834026707dd62615a693d01adfb963c3f1914b862b62fb9b8593e4eefc  baseline/smoke.details.jsonl
9414b48d157f3d21bdee53a8e2c7cdc6bd7f143a8b7edb2b0bd5897e6d588947  baseline/smoke.json
fbe3ffca4ecb0ef1c5f705e91773954cefa07751b0b093ab65924b2b9b2580d0  baseline/smoke.xml
0b3c2ca1cfe90dc1cbc9d3656d1996bea2f36d398778589e95922a096a7773c6  baseline/special.details.jsonl
afed30ecc1194d84333f4bc680bb7e77c114341c15e2dac4072dff7a2cfadddd  baseline/special.json
c57e21f7875cf57ce89ce8096b09a6df03f357da76dd2bff5e7f13231977b362  baseline/special.xml
15d302db9ca85a480948a020328578cf50e629a3d57c6f1406b9aa458156dcf2  candidate/build-full.log
4582e61a4dcbd6fd38ee10875ff25462022e93dd9f8d8eae6da29800b3371637  candidate/ranges.log
17596111f9b111a5d6f55ab60b02ce08bdbd05412640d65cf7d7521afac7c864  candidate/retest-smoke.details.jsonl
eaaaa43dc746d73389937c317d7656eb358f1a866f58033865ee61e66015d997  candidate/retest-smoke.json
fd0e26298f0ea83bf8e1cf0bf1de30b0b2fc81341e259427b2a10ae214debccb  candidate/retest-smoke.xml
af5fec86805a207853bfee9bb6795a5496c139fd8aae809cdd301367d26a758e  candidate/single.details.jsonl
e2bc3c816e5199c8e19549b39db492d0e05223acbe2d0b4e6226258a731ffa7d  candidate/single.json
7039609f7abb9fe56922ff9343c98f69669a99a0e411bc6c98b7c3dd38d7eb95  candidate/single.xml
cb4d88834026707dd62615a693d01adfb963c3f1914b862b62fb9b8593e4eefc  candidate/smoke.details.jsonl
66d054c44c66bc9b51e89c1f9171fd9ed4dcb4ed70079c789ef42ce2e0bfd3ed  candidate/smoke.json
b4b935cbbdd0a7d31fb6aa15344e6a07727caa9ff3f44038c40886b153fa5cc2  candidate/smoke.xml
65b2273396621332ed6816c2ec12d6fad75359ceacbb9cb499a4d451d59953f5  candidate/special.details.jsonl
eecf8d2cabef35693e69f104d1441cc682f950a45448e55b73e4657b469bb933  candidate/special.json
3b900ca265cba5ba2bb649ebafff28d9dbcad351e194464b6ff6869d5f19686a  candidate/special.xml
a4088dbb2d9207f90b0b369eca07627757a1a53670ad0c608ec9b492acbfbcc2  candidate/zero.log
47d4b148d8df3ae781c56ee1eadb2940b7f9ec4bf527199e845a655296321211  meta/compare.log
bf1b37f1781281586e42e673335a0afc21ce79f49f9d0e15516f1345859c5e33  SHA256SUMS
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

### 接收核对与实现

2026-12-16 接收时工作区干净，本地 HEAD、远端跟踪分支和 GitHub 工作分支均为第 2 节的 `01430d8c8d798b62d2d478075b76035e607c4165`，仅快进核对无变更。固定 master 与 GitHub 的 master 一致。固定基线和 MetaX 实测提交均为接收提交的祖先，MetaX 实测后仅修改 `api.md` 和本页。探针树仍为 `571b7dd824e343a2b8dc3a30d4a7681717fc0692`。

[Cambricon 实测提交](https://github.com/xu-zhengzhong/InfiniOps/commit/a7b541f0bc4ec1a592dfc68435b0baef8d9e160e)只增加四对 `kernel.h`、`kernel.mlu` 和一个平台私有的 [BLAS 启动辅助头](../../src/native/cambricon/ops/blas/vector.h)。沿用现有接口、校验、缓存键、生成器和测试。各内核按任务分配逻辑区间，从逻辑首地址用有符号 64 位偏移寻址。设备保护生效后在调用方队列上提交，使用本次传入的地址，在设备端读取零维标量。空向量校验后返回。未修改共享代码或 MetaX 实现。

### 同一组专项结果

| 接口或检查 | 设备与槽位 | 通过数 | 真机核验 |
| --- | --- | ---: | --- |
| [`blas_copy`](../../src/native/cambricon/ops/blas_copy/kernel.mlu) | MLU 0，槽位 0 | 6 | 按 32 位原始值复制，保留 NaN 载荷、正负零和次正规数 |
| [`blas_swap`](../../src/native/cambricon/ops/blas_swap/kernel.mlu) | MLU 0，槽位 0 | 6 | 每对先读取原值再交换，两个输出逐位一致 |
| [`blas_scal`](../../src/native/cambricon/ops/blas_scal/kernel.mlu) | MLU 0，槽位 0 | 14 | 仅正步长，原位乘设备标量，零系数也执行乘法 |
| [`blas_axpy`](../../src/native/cambricon/ops/blas_axpy/kernel.mlu) | MLU 0，槽位 0 | 16 | 按原 `y` 累加，零系数直接返回，只读 `alpha` 和 `x` 允许重叠 |
| 安装后外部 C++ | MLU 0，槽位 0 | 1 | 公共头、链接、设备调用和非法参数拒绝均通过 |
| 生成器选集 | 主机 | 6 | 复用原模拟 MetaX 声明，另检查本轮 Cambricon 实际生成物 |

- **输入和精度。** 完整复用第 4 节的固定输入、快照、哨兵和参考值。算术沿用 CPU FP64 参考及 `rtol=2×eps(float32)`、`atol=0`。其余测试沿用原有种子和容差。非单位步长、只读区、间隙、空向量、非法元数据、完整跨度重叠和拒绝后无写入均通过。
- **分派与流。** 四个类在 `cambricon` 和 `mlu` 上的活跃槽位均为 `[0]`，CPU 均为空。默认和显式分派、预构造对象、缓存换址及原址更新设备标量均通过。非默认流先写入、显式调用再取快照，CUDA 专属的延迟事件断言未在 MLU 执行。调用跟踪均为 `cambricon / 0`。第 4 节连续四步操作得到 `x=[-3,1,3,-1]`、`y=[12,-4,-12,4]`，独立 AXPY 得 `[-5,9,-1]`。
- **外部 C++。** `copy`、`swap` 和 `axpy` 通过 `incx,incy ∈ {2,-2}` 四种组合。`scal` 拒绝负增量。长度、增量与地址溢出检查通过，Release 下预构造对象换址重叠输出 `invalid BLAS operands` 并保持存储不变。
- **额外回读。** 第 4 节 `alpha=+0` 的两组 SCAL 分别得到 `[-0,+0,+0,-0]` 和 `[NaN,NaN,NaN,-0]`，AXPY 仍为 `[1,-2]`。核对零的符号和 NaN 分类，不据此约定跨平台算术 NaN 载荷。另以长度 39、40、41、79、81、257、65537 和步长对 `(1,1)`、`(2,3)` 复核四步操作及保护区，14 组均通过。额外核验不计入 49 项。
- **裁剪与格式。** 核对生成的 C++ 实例化、绑定和加载后的类。标准 smoke 无 BLAS，专项六项共存，单项只暴露 `BlasCopy`。原 `copy`、`gemm` 的专项绑定头和源文件逐字节一致。现有构建规则会将全部 `.mlu` 目标链接到库和扩展，裁剪范围是生成的入口、实例化和绑定。clang-format 21.1.8、私有辅助头独立语法检查和 `git diff --check` 均通过。

### 本阶段需求方决定

2026-12-16 需求方分别确认以下处置，仅适用于本轮同因问题。

1. 两侧无裁剪构建均在相同位置因 CNNL Extra 缺少 v3 查询接口受阻。保留失败记录和全量测试缺口，其他验收项均满足后本阶段可通过。未替换接口、屏蔽算子或用裁剪结果推算全量差集。
2. 两侧 `torch.uint32` 收集错误同因，其他可收集的选中用例已完整执行并核对差集。按固定基线已有问题单列，未修改类型、跳过条件或测试选择。

<details>
<summary>在指定镜像复跑 Cambricon 构建、设备核验、测试与差集</summary>

从干净交接分支根目录运行，使用可访问 MLU 的进程。新环境先按[阶段 0 固定版本第 656–694 行](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md#L656-L694)准备虚拟环境、InfiniRT 和 nlohmann/json 3.12.0，将该轮 `R` 赋给 `S0`。本机复用阶段 0 安装，11 项组件校验值及 InfiniRT 运行库均与[原归档](https://github.com/xu-zhengzhong/InfiniOps/blob/c6025c8abb31fd5a97672c82c8e690e617290ca8/docs/blas/stage-0-handoff.md#L844-L865)一致。两版固定同一物理卡，核实 PCI 地址、加载库和实际设备。各版按下方顺序独立构建，实测时上一套真机测试可与下一套编译并行，真机测试间串行。

```bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
BASE=a95428fa225de5862c51b382ffca1eb687b4bc68
TESTED=a7b541f0bc4ec1a592dfc68435b0baef8d9e160e
git merge-base --is-ancestor "$BASE" "$TESTED"
git merge-base --is-ancestor "$TESTED" HEAD
S0=${S0:-/tmp/infiniops-cambricon-stage0.scIJ48TV}
test "$(git -C "$S0/rt/src" rev-parse HEAD)" = 9efe3996ead72121413e17ea9edc0832a6316e64
source "$S0/venv/bin/activate"
R=$(mktemp -d)
export PATH="$VIRTUAL_ENV/bin:/usr/local/python3.10/bin:$PATH"
export NEUWARE_HOME=/usr/local/neuware MLU_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
export INFINI_RT_ROOT="$S0/rt/prefix" CMAKE_BUILD_PARALLEL_LEVEL=24 PLATFORM=cambricon
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/gcc-11.4.0/lib64:/lib:/usr/lib:/usr/local/lib:$NEUWARE_HOME/lib64
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset INFINI_OPS_OPS INFINI_OPS_TORCH_OPS CMAKE_ARGS SKBUILD_CMAKE_DEFINE PYTHONPATH
unset INFINI_OPS_INSTALL_PREFIX CPLUS_INCLUDE_PATH LIBRARY_PATH
cnmon all
cncc --version
rpm -q cntoolkit cnrt cnnl cnnlextra
grep -n cnnlGetFlashAttentionForwardWorkspaceSize "$NEUWARE_HOME/include/cnnl_extra.h"
nm -D "$NEUWARE_HOME/lib64/libcnnl_extra.so" | grep cnnlGetFlashAttentionForwardWorkspaceSize

run_set() {
  local tag=$1 rc=0 log="$RUN/test-$1.log"
  shift
  local opts=(-n 4)
  case "$tag" in
    collect-*|topk-*) opts=(--collect-only -q); log="$RUN/$tag.log" ;;
  esac
  python -m pytest "$@" --devices cambricon "${opts[@]}" -rs --tb=short \
    --report "$RUN/$tag.json" --junitxml="$RUN/$tag.xml" >"$log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/$tag.exit"
  tail -n 2 "$log"
}

validate_mlu() (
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
  echo "Building $RUN/$mode at $3"
  python -m pip install . --no-build-isolation --no-deps --no-index --no-cache-dir -v \
    --target "$RUN/pkg-$mode" -C "build-dir=$RUN/build-$mode" -C build.verbose=true \
    -C "cmake.define.INFINI_RT_ROOT=$INFINI_RT_ROOT" \
    -C cmake.define.AUTO_DETECT_DEVICES=OFF -C cmake.define.AUTO_DETECT_BACKENDS=OFF \
    -C cmake.define.WITH_CPU=ON -C cmake.define.WITH_CAMBRICON=ON \
    -C cmake.define.WITH_TORCH=OFF -C cmake.define.WITH_LINKED=OFF \
    -C cmake.define.GENERATE_PYTHON_BINDINGS=ON -C cmake.build-type=Release \
    -C "cmake.define.INFINI_OPS_SMOKE_BUILD=$smoke" "${options[@]}" \
    -C "cmake.define.FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$S0/dep/json" \
    >"$RUN/build-$mode.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/build-$mode.exit"
  if [ "$rc" != 0 ]; then
    grep -E 'FAILED:|: error:' "$RUN/build-$mode.log" || true
    test "$mode" = full
    exit 0
  fi
  export PYTHONPATH="$RUN/pkg-$mode" INFINI_OPS_INSTALL_PREFIX="$RUN/pkg-$mode/infini"
  export LD_LIBRARY_PATH="$INFINI_OPS_INSTALL_PREFIX:$LD_LIBRARY_PATH"
  export CPLUS_INCLUDE_PATH="$NEUWARE_HOME/include" LIBRARY_PATH="$NEUWARE_HOME/lib64"
  INFINI_OPS_TRACE_CALLS=1 python -u -B - "$mode" <<'PY' >"$RUN/check-$mode.log" 2>&1 || rc=$?
import ctypes as c, json, os, sys
from pathlib import Path
import infini.ops as ops
import torch, torch_mlu
mode, run = sys.argv[1], Path(os.environ["RUN"])
prefix = Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert Path(ops.__file__).resolve().parent == prefix
rt, n, bus = c.CDLL("libcnrt.so"), c.c_uint(), c.create_string_buffer(64)
assert rt.cnrtGetDeviceCount(c.byref(n)) == 0 and n.value == 1
assert rt.cnrtDeviceGetPCIBusId(bus, 64, 0) == 0
assert torch.mlu.is_available() and torch.mlu.device_count() == 1
print(ops.__file__, bus.value, torch.mlu.get_device_properties(0), torch.__version__, torch_mlu.__version__)
libs = {Path(s.split()[-1]) for s in Path("/proc/self/maps").read_text().splitlines()
        if any(k in s for k in ("libinfini", "libcn", "libtorch_mlu", "libtorch_cpu"))}
print(*sorted(libs), sep="\n")
assert {prefix/"libinfiniops.so", prefix/"libinfinirt.so"} <= libs
assert (prefix/"libinfinirt.so").read_bytes() == (Path(os.environ["INFINI_RT_ROOT"])/"lib/libinfinirt.so").read_bytes()
slots = {k: {p: list(cls.active_implementation_indices(p)) for p in ("cambricon","mlu","cpu")}
         for k,cls in vars(ops).items() if isinstance(cls,type) and hasattr(cls,"active_implementation_indices")}
(run/f"{mode}.slots.json").write_text(json.dumps(slots, sort_keys=True, indent=2)+"\n")
assert all(v["cambricon"] == v["mlu"] for v in slots.values())
new = {"BlasCopy","BlasSwap","BlasScal","BlasAxpy"}
want = new if run.name == "candidate" and mode != "smoke" else set()
if mode == "single":
    want = {"BlasCopy"}
    assert slots.keys() == want and not hasattr(ops,"copy")
if mode == "special":
    assert slots.keys() == want | {"Copy","Gemm"}
assert {k for k in slots if k.startswith("Blas")} == want
assert all(slots[k]["mlu"] == [0] and not slots[k]["cpu"] for k in want)
if want:
    s = torch.mlu.Stream()
    with torch.mlu.stream(s):
        x = torch.tensor([-3.,1.,3.,-1.], device="mlu")
        y, a = torch.empty_like(x), torch.tensor(-2., device="mlu")
        ops.blas_copy(x,y,stream=s.mlu_stream,implementation_index=0)
        if want == new:
            ops.blas_scal(a,x,stream=s.mlu_stream)
            ops.blas_swap(x,y,stream=s.mlu_stream,implementation_index=0)
            ops.blas_axpy(a,x,y,stream=s.mlu_stream)
    s.synchronize()
    assert x.cpu().tolist() == [-3.,1.,3.,-1.]
    assert y.cpu().tolist() == ([12.,-4.,-12.,4.] if want == new else x.cpu().tolist())
    if want == new:
        with torch.mlu.stream(s):
            x = torch.tensor([1.,-2.,4.], device="mlu")
            y = torch.tensor([-3.,5.,7.], device="mlu")
            ops.blas_axpy(a,x,y,stream=s.mlu_stream,implementation_index=0)
        s.synchronize()
        assert y.cpu().tolist() == [-5.,9.,-1.]
PY
  echo "$rc" >"$RUN/check-$mode.exit"
  test "$rc" = 0
  run_set "$mode" "${targets[@]}"
  run_set "collect-$mode" "${targets[@]}"
  if [[ $mode = smoke || $mode = full ]]; then run_set "topk-$mode" tests/test_topk_softmax.py; fi
  python - "$RUN/$mode.details.jsonl" <<'PY' >"$RUN/$mode.ids"
import json, sys
for row in map(json.loads, open(sys.argv[1])):
    if row["outcome"] == "failed":
        print(row["nodeid"])
PY
  mapfile -t ids <"$RUN/$mode.ids"
  if (( ${#ids[@]} )); then run_set "retest-$mode" "${ids[@]}"; fi
)
for mode in smoke special full; do validate_mlu baseline "$mode" "$BASE"; done
for mode in special single smoke full; do validate_mlu candidate "$mode" "$TESTED"; done
diff -qr "$R"/{baseline,candidate}/smoke/generated
for f in {copy,gemm}.{cc,h}; do cmp "$R"/{baseline,candidate}/special/generated/bindings/"$f"; done
```

接上面的环境执行。对照 JUnit 和失败复跑日志逐项复核原因，忽略临时路径和耗时差异。若收集错误导致其余条目未执行，保留原报告，按相同选择另加 `--continue-on-collection-errors` 补验。全量构建失败时单独核对编译日志。

```bash
python - "$R" <<'PY'
import json, sys, xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
def read(p, tag):
    lines = (p/f"collect-{tag}.log").read_text().splitlines()
    ids = Counter(k for k in lines if k.startswith("tests/") and "::" in k)
    rows = list(map(json.loads, (p/f"{tag}.details.jsonl").open()))
    cases = {r["nodeid"]: r for r in rows}
    assert ids == Counter(cases.keys()) and len(cases) == len(rows)
    xml = ET.parse(p/f"{tag}.xml").getroot()[0]
    errors = Counter((t.get("name"), e.text.replace(str(p), "<run>")) for t in xml.findall("testcase") for e in t.findall("error"))
    skips = Counter((t.get("name"), e.text.replace(str(p), "<run>")) for t in xml.findall("testcase")
                    for e in t.findall("skipped") if e.get("message") == "collection skipped")
    failures = {(r["nodeid"], r["stage"]) for r in rows if r["outcome"] == "failed"}
    assert len(failures) == int(xml.get("failures"))
    if failures:
        again = map(json.loads, (p/f"retest-{tag}.details.jsonl").open())
        assert {(r["nodeid"], r["stage"]) for r in again if r["outcome"] == "failed"} == failures
    print(p.name, tag, Counter(r["outcome"] for r in rows), errors.total(), skips.total(), failures)
    print(Counter((r["module"],r["torch_device"],r["implementation_index"],r["outcome"])
                  for r in rows if r["module"].startswith("tests/test_blas_")))
    return cases, failures, errors, skips, json.loads((p/f"{tag}.slots.json").read_text())
runs = [root/"baseline", root/"candidate"]
for mode in ("smoke","special","full"):
    rc = [int((p/f"build-{mode}.exit").read_text()) for p in runs]
    if any(rc):
        assert mode == "full" and rc == [1,1]
        for p in runs:
            errors = [s for s in (p/"build-full.log").read_text().splitlines() if ": error:" in s]
            assert len(errors) == 1 and "flash_attn_varlen_func/kernel.h:157:" in errors[0]
            assert "cnnlGetFlashAttentionForwardWorkspaceSize_v3" in errors[0]
            print(p.name, errors[0])
        print("Full pytest did not run. No test-level delta is available.")
        continue
    (b,bf,be,bs,bslots),(c,cf,ce,cs,cslots) = [read(p,mode) for p in runs]
    added = c.keys()-b.keys()
    print(mode,"new failures",cf-bf,"missing",b.keys()-c.keys(),"added",len(added))
    assert cf == bf and b.keys() <= c.keys() and be == ce and bs == cs
    assert all(bslots[k] == cslots[k] for k in bslots)
    assert all(b[k][f] == c[k][f] for k in b
               for f in ("stage","outcome","torch_device","implementation_index"))
    assert all(b[k]["reason"] == c[k]["reason"] for k in b if b[k]["outcome"] == "skipped")
    assert len(added) == (0 if mode=="smoke" else 49)
    assert all(k.startswith("tests/test_blas_") and c[k]["outcome"]=="passed" for k in added)
    assert all((c[k]["torch_device"],c[k]["implementation_index"]) == ("mlu",0)
               for k in added if c[k]["module"] != "tests/test_blas_codegen.py")
single = read(runs[1],"single")[0]
assert len(single)==6 and all(r["outcome"]=="passed" for r in single.values())
PY
```

</details>

<details>
<summary>使用候选专项包复跑零系数和任务边界检查</summary>

沿用上面的 `R`、`MLU_VISIBLE_DEVICES` 和虚拟环境。

```bash
(
  export PYTHONPATH="$R/candidate/pkg-special"
  export INFINI_OPS_INSTALL_PREFIX="$PYTHONPATH/infini"
  export LD_LIBRARY_PATH="$INFINI_OPS_INSTALL_PREFIX:$LD_LIBRARY_PATH"
  INFINI_OPS_TRACE_CALLS=1 python -B - <<'PY'
import infini.ops as ops
import torch, torch_mlu
s = torch.mlu.Stream()
opts = dict(stream=s.mlu_stream, implementation_index=0)
with torch.mlu.stream(s):
    a = torch.tensor(0.,device="mlu")
    x = torch.tensor([-3.,1.,3.,-1.],device="mlu")
    z = torch.tensor([float("nan"),float("inf"),-float("inf"),-0.],device="mlu")
    u = torch.tensor([float("nan"),float("inf")],device="mlu")
    y = torch.tensor([1.,-2.],device="mlu")
    ops.blas_scal(a,x,**opts)
    ops.blas_scal(a,z,**opts)
    ops.blas_axpy(a,u,y,**opts)
s.synchronize()
assert x.cpu().view(torch.int32).tolist() == [-2147483648,0,0,-2147483648]
assert torch.isnan(z.cpu()[:3]).all() and z.cpu().view(torch.int32)[3].item() == -2147483648
assert y.cpu().tolist() == [1.,-2.]
with torch.mlu.stream(s):
    a = torch.tensor(-2.,device="mlu")
    for n in (39,40,41,79,81,257,65537):
        original = torch.tensor([-3.,1.,3.,-1.]).repeat((n+3)//4)[:n]
        for dx,dy in ((1,1),(2,3)):
            hx,hy = torch.full((n*dx+2,),101.),torch.full((n*dy+2,),99.)
            hx[1:-1:dx],hy[1:-1:dy] = original,-4*original
            xb,yb = hx.to("mlu"),hy.to("mlu")
            x,y = xb[1:-1:dx],yb[1:-1:dy]
            ops.blas_copy(x,y,**opts)
            ops.blas_scal(a,x,**opts)
            ops.blas_swap(x,y,**opts)
            ops.blas_axpy(a,x,y,**opts)
            s.synchronize()
            assert torch.equal(xb.cpu(),hx) and torch.equal(yb.cpu(),hy)
PY
)
```

</details>

## 6. 结项与下一步

**阶段 1 通过。** MetaX 与 Cambricon 各完成 4 个原生算子和 49/49 项专项。公共头、Python 绑定、实现选择、独立裁剪、原有算子兼容性和第 4 节边界均已核验。MetaX 三套回归、Cambricon smoke 及专项均无新增失败。Cambricon 全量 pytest 未运行，缺口按第 5 节决定保留。

Cambricon 负责人取得兼容的 CNNL Extra v3 头文件和动态库后，记录组件变更并重建固定基线和候选对照，再执行全量回归。PyTorch 收集问题在环境变更后同样复核。保留阶段 0 已确认的镜像及两项 `nrm2` 限制，不扩大本轮决定的适用范围。

下一阶段可由 MetaX 在收到启动指示后，以本页推送并核对过的文档提交为接收版本，按[换机接收](implementation-plan.md#换机接收)核对第 2 节 Cambricon 实测 SHA 至该提交仅有交接文档变更。本轮未启动阶段 2。
