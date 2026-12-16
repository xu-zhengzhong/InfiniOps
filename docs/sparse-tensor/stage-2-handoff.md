# 阶段 2 · InfiniOps 接入与 Gather、Scatter 交接

**2026-12-16，整体待补验。** 本机完成公共接入和 MetaX 两个 slot `0` 算子的开发、安装和真机专项。CPU 和 MetaX 既有回归相对固定基线无新增失败。Cambricon 已交付独立源码和[接手与回填清单](stage-2-cambricon.md)，尚无本阶段执行记录。**阶段 3 未准入，未启动。**

| 项目 | 实际记录 |
| --- | --- |
| 准入与期限 | 2026-12-16 需求方明确批准阶段 2 准入，允许[阶段 1 Cambricon 剩余补验](stage-1-cambricon.md#下一轮补验要求)并行。风险是尚未执行的 MLU 旧测试可能隐藏回归。例外到阶段 2 交接为止，不核销待验项，不顺延 |
| 前序与契约 | 依照[实施方案](implementation-plan.md)、[阶段 0 数据](stage-0-handoff.md)和[阶段 1 复核](stage-1-handoff.md)。InfiniRT 后续统一合入，不列未决。SpMM 异常留到阶段 6 收尾，原始失败及写入约束保留 |
| 固定主分支 | InfiniRT `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`，InfiniOps `a95428fa225de5862c51b382ffca1eb687b4bc68`。既有回归以同环境逐项无新增失败验收，不修主分支原有问题 |
| 运行时依赖 | `RT_REV=073f3d3b49edc6d314222cb017247e55ed593ce9`，`xu-zhengzhong/InfiniRT` 的 `feat/sparse-tensor-view`，先构建本平台的头库。阶段 2 未改 InfiniRT |
| 本机交付及跨机待验 | `OPS_REV=668220ab44338f14020bc73df03c1911717ca6a1`，InfiniOps `feat/sparse-tensor-gather-scatter`，基于 `6891fceb1a08a92075387ac63dbbb6b8e90e206b`。代码与测试固定到 `OPS_REV`，随 GitHub 分支单独给出含本页的 `DOC_REV`。本次交接不创建 PR |
| 本机环境 | Linux x86_64，Xeon Gold 6530，MXC550，KMD 3.3.12，MACA 3.2.1.10，mxcc 1.0.0，GCC 11.4，C++17，CMake 3.31.10，Ninja，Python 3.10.10，PyTorch 2.4.0+metax3.2.1.3，C++11 ABI 1，pytest 8.4.1，pybind11 3.1.0，libclang 18.1.1，nlohmann/json 3.12.0 |

## GitHub 交接

2026-12-16 按需求方决定，本轮及后续阶段统一走[远端分支交接流程](implementation-plan.md#62-用-git-交接与回传)。从 [InfiniOps 阶段 2 分支](https://github.com/xu-zhengzhong/InfiniOps/tree/feat/sparse-tensor-gather-scatter) 获取代码、测试、方案和回填模板，从 [InfiniRT 依赖分支](https://github.com/xu-zhengzhong/InfiniRT/tree/feat/sparse-tensor-view) 获取运行时。原交接提交 `5dda25bfff259bf3cd53c60c445f9023c657515a` 保留。此次调整仅涉及文档，沿用原代码版本和验证结果。新机按[接手单第 1 节](stage-2-cambricon.md#1-获取固定版本)校验后，在独立分支回填。

## 分工与进展

| 范围 | 负责人及依赖 | 结果与下一步 |
| --- | --- | --- |
| 公共接口、生成、开关、测试和汇总 | 本机阶段负责人，依赖固定 RT 及冻结数据 | 已交付。收回 MLU 记录后按[第 6.3 节](implementation-plan.md#63-汇总与复验)核对实际版本及改动影响 |
| CPU、MetaX | 本机负责人，依赖公共代码、同平台 RT 和 MACA | 本页记录各轮结果。CPU 验兼容性，MetaX 验真实计算 |
| CPU + Cambricon | MLU 平台负责人，依赖公共提交、同平台 RT、Neuware 及可见 MLU | [阶段 2 清单](stage-2-cambricon.md)待接手，尚未回填。阶段 1 在[独立清单](stage-1-cambricon.md)追加第 2 轮。两组 Ops 版本不同 |

## 交付内容与决定

| 提交 | 范围 |
| --- | --- |
| `3b8b2937` | 记录前序复核、需求方决定和开工分工，保留历史 |
| `8ea07e3e` | 稀疏类型、生成器、公开头、分派、调优、缓存与跟踪 |
| `5043ed63` | 构建探测和选择、安装、Python 工厂及显式内容校验 |
| `d3c5b62d` | 共享向量检查、MetaX 适配和异步资源、Cambricon 公共逻辑 |
| `1d1b7e5c`、`1864cbc0` | 分别交付 Gather、Scatter 双端实现、测试和文档 |
| `cedb3bf5610aa8fc5ddefc812c95bc06bd63a036` | 安装后 C++ 消费者、Python 工厂、保活及 Release 检查 |
| `668220ab` | 重新配置时清除旧 mcSPARSE 库路径缓存。配置测试增加切换 SDK 的复现，工厂测试遵循 `--devices` |

### 接口、分派与缓存

- `<infini/ops.h>` 导出 `SparseTensor` 和 `SparseLayout`，对应 `infini::rt::SparseTensorView` 和 `SparseLayout`。C++ 视图借用存储。Python `sparse_coo_tensor(indices, values, size)`、`sparse_csr_tensor(crow_indices, col_indices, values, size)` 保持分量强引用。[绑定入口](../../src/sparse_pybind.h)的 `SparseTensorFromPybind11Handle` 每次从分量重建视图，`SparseOperandFromPybind11Handle` 复用稠密转换并拒绝惰性负号。调用者保证执行完成前存储有效。
- `CheckSparseTensorInvariants(x, stream)` 和 `check_sparse_tensor_invariants(x, stream=...)` 在指定流同步后只读取索引，校验 COO 或 CSR 的范围和严格递增性，以及 CSR 行指针的起点、单调性和终点。普通调用要求输入已规范化，避免在主机扫描索引。`CanMake` 仅判断元数据。执行另查设备、类型、连续性、整数和字节范围、指针、别名与实例匹配。C++ 执行保护在 Release 仍会诊断和终止危险访问。
- **绑定规范差异** [贡献规范](../../CONTRIBUTING.md)要求 C++ 不使用异常。新增原生检查和内核未显式抛出异常，沿用已有设备守卫和分派。为使 Python 调用者可捕获非法参数错误，[稀疏绑定](../../src/sparse_pybind.h)有 6 处显式使用 `py::value_error` 或 `py::type_error`，沿用[已有 Python 边界](../../src/pybind11_utils.h)的做法。贡献规范未明列绑定豁免。
- [分派](../../src/operator.h)和[生成器](../../scripts/generate_wrappers.py)按精确参数类型支持稠密或稀疏首参、稀疏输出，生成公开头、实例化、分派及 Python 绑定。无新增旧版 C 包装。缓存键含实现索引、属性、布局、逻辑形状、nnz、分量顺序及各分量元数据，地址、索引内容和流不入键。每次调用重绑，详细跟踪含 `sparse_tensors`。`clear_cache()` 沿用框架的代次失效机制。
- [构建开关](../build.md) `INFINI_OPS_ENABLE_SPARSE` 默认 `AUTO`，只有匹配加速后端、RT 头库、厂商依赖和实际选择均满足时启用。`ON` 缺依赖时配置失败。`OFF` 排除新算子和绑定。显式选择不可用的算子会报错。smoke 白名单不含这两个算子。未交付的五项无占位，旧稠密接口继续独立使用。

### 两个算子与共用参考

| 选择名、Python、测试文件 | C++ 及厂家调用 | 写入及预期 |
| --- | --- | --- |
| `spblas_gather(y, x)` · [测试](../../tests/test_spblas_gather.py) | `SpblasGather::Call(y, x)`，`mcsparseGather` | 仅覆盖 `x.values`，结果 `[2, 4, 7]` |
| `spblas_scatter(x, y)` · [测试](../../tests/test_spblas_scatter.py) | `SpblasScatter::Call(x, y)`，`mcsparseScatter` | 仅覆盖命中位置，不累加，结果 `[3, -3, 0, 5, -6, -2]` |

两例各自从长度 6 的 FP32 向量 `y=[2,-3,4,5,-6,7]`、零基 int32 坐标 `[[0,2,5]]`、FP32 值 `[3,0,-2]` 开始。调用示例见 [Python 工厂与两例](vector-ops.md)及 [C++ 安装消费者](../../tests/sparse_consumer.cc)。[共用数据和参考](../../tests/spblas_vector.py)覆盖零长度、非零长度空 COO、单点负零、首尾与显式零、长度 262145 和 nnz 131073 的非整块尾部。按位比较输入、输出和前后保护区。

MetaX 在[共享提交队列](../../src/native/cuda/sparse_vector.h)按调用设备、流创建 handle 和描述符，使用 HOST 指针模式，以事件管理寿命，清理等待对应事件。SDK 映射在 [MetaX 适配层](../../src/native/cuda/metax/sparse.h)。Cambricon 的 [Gather](../../src/native/cambricon/ops/spblas_gather/kernel.mlu) 和 [Scatter](../../src/native/cambricon/ops/spblas_scatter/kernel.mlu) 按 nnz 分块，队列来自调用流。两端空 nnz 直接返回。无 CPU 或 ATen 计算回退，无整矩阵稠密化，不支持图捕获。

## 本机复现

按[接收流程](implementation-plan.md#62-用-git-交接与回传)校验对象并设置 `OPS_REPO`、`OPS_REV`、`RT_REV`、`BASE_OPS` 和 `BASE_RT`。先按[阶段 1 构建步骤](stage-1-handoff.md#构建安装及-ctest)准备独立的 CPU 和 CPU + MetaX 运行时前缀，含两套固定主分支对照。已核对本机相同 RT 提交、两层 CTest 和安装库，本阶段沿用其结果。设 `RT_CPU`、`RT_MX`、`BASE_CPU`、`BASE_MX` 为对应路径。使用[阶段 1 Python 依赖](stage-1-handoff.md#既有-infiniops-smoke)，在 Bash 设置 `JSON_SRC`、`MACA_PATH` 和分配的 `CARD`。MetaX 版 PyTorch 的 CPU 构建需要 `USE_MACA`，通用 CPU 版省略该宏及 SDK 环境。

```bash
set -eo pipefail
WORK=$(mktemp -d)
export HOST_CXX=/usr/bin/g++ OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export INFINI_OPS_WRAPPER_GEN_JOBS=16
export LD_LIBRARY_PATH="$MACA_PATH/lib:$LD_LIBRARY_PATH"
build_ops() (
  local dest="$WORK/$1" rev="$2" rt="$3" platform="$4"
  shift 4
  mkdir -p "$dest"/{source,home,tmp}
  export HOME="$dest/home" TMPDIR="$dest/tmp" INFINI_RT_ROOT="$rt"
  git -C "$OPS_REPO" archive "$rev" | tar -xC "$dest/source"
  cd "$dest"
  local flags=(-DWITH_METAX=ON)
  if test "$platform" = cpu; then
    flags=(-DWITH_METAX=OFF -DCMAKE_CXX_FLAGS=-DUSE_MACA=1)
  fi
  cmake -G Ninja -S source -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$dest/prefix/infini" -DINFINI_RT_ROOT="$rt" \
    -DAUTO_DETECT_DEVICES=OFF -DWITH_CPU=ON -DWITH_TORCH=ON \
    -DGENERATE_PYTHON_BINDINGS=ON -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$JSON_SRC" \
    "${flags[@]}" "$@" |& tee config.log
  cmake --build build -j 24 |& tee build.log
  cmake --install build |& tee install.log
  cmp prefix/infini/libinfinirt.so "$rt/lib/libinfinirt.so"
)
build_ops sparse "$OPS_REV" "$RT_MX" metax -DINFINI_OPS_ENABLE_SPARSE=ON \
  -DINFINI_OPS_OPS=spblas_gather,spblas_scatter -DINFINI_OPS_TORCH_OPS=gather,scatter
build_ops old-cpu "$BASE_OPS" "$BASE_CPU" cpu -DINFINI_OPS_SMOKE_BUILD=ON
build_ops smoke-cpu "$OPS_REV" "$RT_CPU" cpu -DINFINI_OPS_SMOKE_BUILD=ON
build_ops old-mx "$BASE_OPS" "$BASE_MX" metax -DINFINI_OPS_SMOKE_BUILD=ON
build_ops smoke-mx "$OPS_REV" "$RT_MX" metax -DINFINI_OPS_SMOKE_BUILD=ON
build_ops base-full "$BASE_OPS" "$BASE_MX" metax
build_ops full "$OPS_REV" "$RT_MX" metax -DINFINI_OPS_ENABLE_SPARSE=ON
```

不同构建各用自己的源码、生成目录和前缀。本机候选全量构建使用 `-j 48`，绑定和 Torch 编译并行数分别设为 26 和 20，基线全量及候选专项用 `-j 24` 与 12 和 12。并行度仅影响构建调度。以下按次保留退出码和 JUnit，以各次实际结果为准。旧测试的失败不会中断下一组独立采证。

```bash
use_ops() {
  export D="$WORK/$1" INFINI_RT_ROOT="$2" CXX=/usr/bin/g++ CUDA_HOME="$MACA_PATH"
  export HOME="$D/home" TMPDIR="$D/tmp" PYTHONPATH="$D/prefix"
  export INFINI_OPS_INSTALL_PREFIX="$D/prefix/infini"
  export MACA_VISIBLE_DEVICES="$3" CUDA_VISIBLE_DEVICES="$3"
  if test -n "$3"; then
    export CPLUS_INCLUDE_PATH="$MACA_PATH/include:$MACA_PATH/include/mcr"
  fi
  ulimit -c 0
  cd "$D/source"
  ldd "$INFINI_OPS_INSTALL_PREFIX/libinfiniops.so" >"$D/ldd.log"
  if grep 'not found' "$D/ldd.log"; then return 1; fi
  python - <<'PY'
import os, pathlib, torch, infini.ops as ops
print(ops.__file__, torch.__version__, torch.cuda.device_count())
assert pathlib.Path(ops.__file__).resolve().parent == pathlib.Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert torch.cuda.device_count() == int(bool(os.environ["MACA_VISIBLE_DEVICES"]))
PY
}
record_tests() {
  local tag="$1" rc=0
  shift
  python -m pytest "$@" -q -rs --junitxml="$D/$tag.xml" >"$D/$tag.log" 2>&1 || rc=$?
  printf '%s exit=%s\n' "$tag" "$rc" | tee -a "$D/steps.log"
  tail -10 "$D/$tag.log"
}
(
  use_ops sparse "$RT_MX" "$CARD"
  INFINI_OPS_TRACE_CALLS=1 INFINI_OPS_TRACE_CALLS_DETAILED=1 \
    record_tests sparse tests/test_spblas_gather.py tests/test_spblas_scatter.py --devices metax -s
  record_tests factory tests/test_sparse_tensor.py --devices metax
)
(
  use_ops smoke-cpu "$RT_CPU" ''
  record_tests gen tests/test_generate_wrappers.py tests/test_generate_public_operator_header.py \
    tests/test_generate_torch_ops.py tests/test_generate_ninetoothed_ops.py tests/build_config/test_sparse.py
  record_tests smoke tests -m smoke
)
(use_ops old-cpu "$BASE_CPU" ''; record_tests smoke tests -m smoke)
(use_ops old-mx "$BASE_MX" "$CARD"; record_tests smoke tests -m smoke)
(use_ops smoke-mx "$RT_MX" "$CARD"; record_tests smoke tests -m smoke)
for label in base-full full; do
  (
    rt="$RT_MX"
    if test "$label" = base-full; then rt="$BASE_MX"; fi
    use_ops "$label" "$rt" "$CARD"
    record_tests dense tests/test_onnx_gather.py tests/test_torch_ops.py \
      -k 'gather or scatter or sparse_sampled_addmm'
    record_tests all
  )
done
```

### 提前释放与计时

在专项安装环境中执行。MLU 端使用其接手单的 `use_ops sparse "$PREFIX"` 并把参数 `cuda` 换成 `mlu`。保持分量和稠密向量存活，提交后立即释放已构造的算子实例。独立检查同步回读。预热 10 次后每轮连续调用 100 次再同步，取 5 轮每次平均耗时的中位数，包含 Python 入口和轮末同步。

```bash
(
use_ops sparse "$RT_MX" "$CARD"
python - cuda <<'PY'
from statistics import median
from time import perf_counter
import sys
import torch
import infini.ops as ops

device = sys.argv[1]
if device == "mlu":
    import torch_mlu
backend = getattr(torch, device)
assert backend.is_available() and backend.device_count() == 1
s = backend.Stream()
with backend.stream(s):
    n = 262145
    idx = torch.arange(0, n, 2, dtype=torch.int32).reshape(1, -1)
    ref = torch.arange(n, dtype=torch.float32)
    y = ref.to(device)
    x = ops.sparse_coo_tensor(idx.to(device), torch.zeros(idx.numel(), device=device), (n,))
    assert ops.check_sparse_tensor_invariants(x)
    for cls, fun, args in (
        (ops.SpblasGather, ops.spblas_gather, (y, x)),
        (ops.SpblasScatter, ops.spblas_scatter, (x, y)),
    ):
        assert cls.active_implementation_indices(device) == [0]
        if cls is ops.SpblasScatter:
            x.values.neg_()
            ref[::2].neg_()
        instance = cls(*args)
        instance(*args)
        del instance
        s.synchronize()
        assert torch.equal(y.cpu(), ref) and torch.equal(x.values.cpu(), ref[::2])
        for _ in range(10):
            fun(*args, implementation_index=0)
        s.synchronize()
        samples = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(100):
                fun(*args, implementation_index=0)
            s.synchronize()
            samples.append(round((perf_counter() - start) * 1e4, 2))
        print(device, cls.__name__, "us/call", samples, median(samples))
        assert torch.equal(y.cpu(), ref) and torch.equal(x.values.cpu(), ref[::2])
        assert torch.equal(x.indices.cpu(), idx)
        cls.clear_cache()
PY
)
```

## 验收证据

统计顺序为通过 / 失败 / 跳过，未选中单列。复跑、内层消费者和分项不累加。原始记录位于对应构建目录的 `config.log`、`build.log`、`install.log`、各测试名的 `.log` 和 `.xml`。原交付附件 `stage-2-evidence.zip` 提供逐项对照、稀疏调用跟踪摘要和配置结果。该附件未纳入 Git，Cambricon 接手所需的源码、测试和步骤均在两仓指定提交中。

### 开发与复验轮次

1. 开发树首轮 MetaX 算子专项 18 / 0 / 0。追加消费者后的联合运行 36 / 1 / 0，退出 1。多任务同卡时 `mxkwCreateQueueBlock` 超时，终止卡住的本次消费者进程。独立运行消费者成功，未据此核销原失败。后续隔离物理卡并分别限定 `MACA_VISIBLE_DEVICES`、`CUDA_VISIBLE_DEVICES`，每个进程只见逻辑卡 0。未认定超时根因。
2. `cedb3bf5` 对应代码的专项分别为 18 / 0 / 0、19 / 0 / 0。AUTO smoke 的 CPU 为 148 / 1 / 36，另 11742 未选中，CPU + MetaX 为 209 / 1 / 54，另 23323 未选中。发现同目录换 SDK 的库缓存和工厂测试设备选择问题，由 `668220ab` 修复。首次全量构建的生产代码对应 `cedb3bf5`，测试前补齐 `668220ab` 的三处文件并核对源码。此轮在物理卡 1 记录 24360 / 250 / 8971，退出 1，所有 33513 条基线记录状态一致。该混合轮仅保留过程证据。
3. 从最终 `OPS_REV` 重新独立导出专项、两种 smoke、完整构建和配置矩阵，以下为复验。基线使用固定的两仓主分支提交。基线全量与最终全量先后使用物理卡 0，带跟踪的专项使用物理卡 2。CPU 测试隐藏所有 GPU。新旧版本使用各自的 RT。各次核对安装扩展路径、`cmp`、`ldd`、实际可见设备和参数。

### 真机与安装

| 项目 | 设备、结果和退出码 | 判定 |
| --- | --- | --- |
| Release 配置、构建、安装 | CPU smoke、CPU + MetaX smoke、专项及完整构建，各步骤退出 0 | 候选专项和完整构建发现两个稀疏算子，安装库解析到匹配的 `libinfinirt.so` 和 MACA `libmcsparse.so`。smoke 不注册稀疏算子 |
| Gather | `metax:0`，native `0`，9 / 0 / 0，未选中 0 | `sparse.xml` 的 `cuda-0` 参数和 `sparse.log` 详细跟踪，含非空精确回读。两个文件联合退出 0 |
| Scatter | `metax:0`，native `0`，9 / 0 / 0，未选中 0 | 同轮联合退出 0，保留全部未命中位置，显式零按位覆盖 |
| 工厂、索引、存储、安装消费者 | `cuda` 参数 19 / 0 / 0，未选中 0，退出 0 | `factory.xml`。COO/CSR 保活、拒绝元数据错误、越界、重复、乱序、非法行指针。`test_installed_cpp[cuda]` 断言两算子 `CanMake`、`Make`、`Call`、显式及隐式实现选择、非默认流、调优和跟踪。空指针及偏移重叠子进程按预期 SIGABRT |
| 双选复跑 | `INFINI_OPS_OPS=spblas_gather,spblas_scatter`，不限制 Torch 生成清单，37 / 0 / 0，退出 0 | 无跳过。另带四个旧算子的小构建分别为 18 / 0 / 0、19 / 0 / 0，文档两例在完整安装包上跑通 |
| 无 Torch 的安装消费者 | MXC550，两个实现均为 `0`，配置、构建、安装、独立编译、运行均退出 0 | 实际输出 `Sparse vector checks passed on metax:0, slot 0.`，4 条详细 `Call` 记录。`ldd` 确认安装目录两库及 mcSPARSE |
| Cambricon | 两个算子、消费者和回归均未执行 | 本机无 cncc、Neuware 及 MLU。主机侧分块逻辑检查不构成 BANG C 编译或 MLU 运行证据 |

每个算子的专项有 5 个精确写入参数及缓存切流、准备实例、缓存命中重叠、拒绝不支持输入各 1 项。同元数据更换地址，原地更新合法坐标，以隐式当前流及显式流提交，清缓存后再调。每个算子的 Python 函数入口各有 11 条 `metax` slot `0` 记录，9 条非空、2 条空，结合实际结果判定。另各有 1 条显式请求 slot `8` 的拒绝跟踪。入口跟踪不等同于内核启动次数。

补充检查使用已启用稀疏的 CPU + MetaX 安装包。附件 `cpu-probe.py` 在 CPU 上验证 COO 和 CSR 合法及非法索引、COO 保活，两个计算入口均拒绝 CPU slot `0`。设备可见及隐藏时分别退出 0。隐藏 GPU 时 InfiniRT 的设备守卫另有 4 次 `read previous device error=3` 告警，保留该现象。此检查不替代加速器测试，也不改变全量 CPU 参数的跳过状态。

提前释放脚本在专项安装包上退出 0。非默认流测得 Gather **53.08 µs/次**，Scatter **85.41 µs/次**。先前带旧接口的小构建仅计时分别为 55.49、87.30 µs/次。无吞吐门槛。两项调用者工作区均为 0 字节，未量测驱动或厂商库内部峰值。Cambricon 按源码每任务暂存 1024 个元素，Gather 坐标 4 KiB，Scatter 坐标和值共 8 KiB，实际编译资源和耗时待测。

### 开关与兼容性

22 项真实配置在独立源码树和前缀复验，14 项配置成功，8 项按预期配置失败。失败的配置没有继续构建或运行，观察到拒绝仅满足负例检查。成功配置逐项核对生成绑定、实例化、宏、源文件、链接依赖及安装排除。另有 7 个模拟依赖探针，与真实 SDK 结果分列。

| 平台与输入 | AUTO / OFF / ON 配置退出码 | 结果 |
| --- | --- | --- |
| 仅 CPU，基线和新 RT | 各 0 / 0 / 1 | AUTO 提示无合适加速后端，OFF 保留常规算子 |
| CPU + MetaX，旧 RT | 0 / 0 / 1 | 无稀疏工厂时常规构建不引入稀疏依赖 |
| CPU + MetaX，新 RT，无 mcSPARSE | 0 / 0 / 1 | 从隔离 SDK 路径排除稀疏库，ON 报缺库 |
| CPU + MetaX，新 RT，依赖齐全 | 0 / 0 / 0 | AUTO、ON 双选启用，OFF 配 `relu` 关闭 |
| 其余 7 项 | 非法模式、OFF 显式选 Gather、OFF JSON 选 Scatter、ON 新头旧库各 1。AUTO smoke、ON 单 Gather、ON JSON 单 Scatter 各 0 | 单选另一项不暴露。JSON 用 `{"spblas_scatter":{"implementations":[0]}}` 作为 `INFINI_OPS_OPS` 文件 |

- 同目录额外切换 SDK，先 ON 选 Gather，再移除 mcSPARSE 用 ON、AUTO 配常规算子，恢复 SDK 后 AUTO 选 Scatter，配置依次 0 / 1 / 0 / 0。新旧轮 22 项结果一致。
- 无 Torch 的五组构建、安装、外部编译和运行均为 0。旧 CPU OFF、旧 MetaX AUTO 用 `relu` 验 CPU 调用，新 MetaX ON 验两项单选及双选的安装头、符号和类型。真实设备执行另见上表。复现时在相同构建命令关闭 `WITH_TORCH` 和 `GENERATE_PYTHON_BINDINGS`，按行选择模式和算子。无 Torch 的 MetaX 初次构建在既有头文件处缺 `cuda_bf16.h`，复验增加 `-DCMAKE_CXX_FLAGS=-I$MACA_PATH/tools/cu-bridge/include`。独立消费者用 `mxcc -std=c++17 -DNDEBUG`、两前缀头库和 `-L$MACA_PATH/mxgpu_llvm/lib -linfiniops -linfinirt -lomp`。
- 生成器和开关探针 `gen.xml` 为 88 / 0 / 0，未选中 0，退出 0。改动的 9 个 Python 文件用 Ruff 0.15.22 检查及核对格式，C++ 和 MLU 源码用 clang-format 21.1.8 检查，均为 0。

### 固定主分支对照

对照键为 JUnit 类名和含参数的用例名。检查用例缺失、重复、状态变化、失败诊断和跳过原因。新项单列。`smoke` 及全量保留各自原始退出码。CPU + MetaX 覆盖 CPU 和可见的单张 MXC550。

| 范围 | 固定基线 → 候选，另列未选中 | 结果 |
| --- | --- | --- |
| CPU smoke | 144 / 1 / 36 → 148 / 1 / 36，11697 → 11742 未选中，均退出 1 | 181 条旧记录一致，4 项新增生成器测试通过 |
| CPU + MetaX smoke | 205 / 1 / 54 → 209 / 1 / 54，23260 → 23342 未选中，均退出 1 | 260 条旧记录一致，含 61 条通过的 CUDA 参数。新增 4 项通过 |
| 完整构建同名接口筛选 | 两侧 43 / 0 / 131，各 9486 未选中，均退出 0 | 174 条记录一致。CPU ONNX 43 项通过，MetaX ONNX 无实现跳过 41 项。Torch 参考参数或参考函数不适用跳过 90 项，含筛选命中的 `scatter_add` 和 `scatter_reduce` |
| CPU + MetaX 全量 | 24311 / 250 / 8952 → 24360 / 250 / 8971，两侧未选中 0，均退出 1 | 两侧同一张物理卡 0。33513 条基线记录无缺失、无状态变化、无新增失败。候选新增 49 项通过和 19 项跳过 |

- 两套 smoke 及基线的外部编译失败都是 `test_cpp_configless_calls_use_first_active_implementation`，诊断为 `OperatorFactory<ConfiglessSelection>` 类型不完整。阶段 1 原始记录已保留。
- 最终全量的 33581 条记录无重复或收集错误。新增通过来自生成器 5 项、配置探针 7 项、MetaX 工厂及消费者 19 项、算子 18 项。新增跳过均为需要稀疏加速设备的 CPU 参数。旧项失败原因、跳过原因逐项一致。去掉本机路径和地址后，另核对了 6 项 `tensordot` 参数错误中打印的输出缓冲内容差异，以及 1 项外部编译的头文件行号差异，接口诊断及关键编译错误未变。
- 250 项原始失败按测试文件统计为 `add` 144、`mse_loss` 18、`torch_ops` 18、`flash_attn_varlen_func` 16、`embedding` 15、`tensordot` 12、`convolution` 8、`huber_loss` 8、`get_cutlass_moe_mm_data` 4、`mul` 4、`flash_attn_with_kvcache` 1、`cpp_api` 1、`test_ci_build` 1。详见附件 `full-failures.tsv`。最后一项缺少 `scikit_build_core`，在隔离路径补充 scikit-build-core 1.2.0 后，两版分别执行 `python -m pytest --noconftest -p no:cacheprovider tests/build_config/test_ci_build.py::test_wheel_metadata_accepts_sdist_configuration -q`，各 1 / 0 / 0，退出 0。保留两次原始全量失败。
- 完整构建直接调用旧接口。输入 `[[4,5,6]]`、int64 索引 `[[2,0]]`、维度 1，`gather` 输出 `[[6,4]]`，以输出加 10 为源的 `scatter` 输出 `[[14,5,16]]`。基线与候选在 CPU、MetaX 的 slot `8` 均一致，CPU `onnx_gather` 一致。两侧 `sparse_sampled_addmm` 的稠密输入均报告后端不支持，PyTorch 原生 CSR 均报无存储数据指针，CPU、MetaX 各两项失败，保留未获正向证据的限制。早期小构建筛选 43 / 0 / 95，仅作诊断。复现见附件 `legacy-check.py`。
- 完整安装头和生成产物按算子对照，公开声明 573 → 575。573 组既有公开签名、Python 绑定和旧 C 包装逐项一致。仅新增 `SpblasGather`、`SpblasScatter`，均不生成旧 C 包装。动态符号对照有一项内部 `Copy::Make` 右值布尔参数的弱符号仅见于基线，不属于公开实例化列表。使用基线头库编译同一消费者，分别装载两组库，在 `metax:0` 调用 `Copy::Make` 和 `Copy::Call`，slot `0` 回读均正确，退出 0。这项复验只覆盖该调用路径。

## 遗留事项与下一步

1. **Cambricon 平台负责人** 先在[阶段 1 清单](stage-1-cambricon.md#下一轮补验要求)按原版本追加第 2 轮。第 1 轮 CTest 16 / 1 / 0，图销毁在两版均退出 139。旧 smoke 因 `torch.uint32` 收集中断，0 / 0 / 16，1 个收集错误，MLU 测试体实际执行 0。仅在两版同文件同因中断时临时排除 `tests/test_topk_softmax.py` 后再比较其余旧测试。保留原始结果及排除范围。
2. **Cambricon 阶段 2 待验** 先读[接手单第 1 节](stage-2-cambricon.md#1-获取固定版本)，用其两条 `git clone --no-checkout` 命令开始，预期三个 Git 对象、基线及材料齐全。独立验证 cncc 编译和链接、实际安装头库、MLU 设备与队列、两算子各自 slot `0` 非空回读、工厂和消费者、开关、旧接口、smoke 和全量。BANG C 尚未在目标工具链编译。MLU 本轮执行数为 0，不能从主机逻辑或 MetaX 结果推断通过。
3. **阶段负责人** 验证回填引用、两仓版本、实际调用和修复差异。两轮资料分别追加。后端改动在对应端复验，共享变更两端重跑受影响项。保留阶段 0 的 SpMM 每轮 336 项失败至最终收尾。InfiniRT 后续统一合入。未经确认不变更数据、索引、写入或准入契约。
4. **阶段 3 保持关闭。** 以后评估准入前先读[实施方案](implementation-plan.md)、[阶段 0](stage-0-handoff.md)、[阶段 1](stage-1-handoff.md)、本页和两份 MLU 回填。先复跑本阶段的 `python -m pytest tests/test_spblas_gather.py tests/test_spblas_scatter.py --devices metax -q -rs`，另一端换 `cambricon`，各自预期 18 项通过并核对真机 slot `0`。可复用稀疏视图、显式校验、分派和流处理。仅凭本机完成或此前并行批准不能进入下一阶段。
