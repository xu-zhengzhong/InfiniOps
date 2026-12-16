# 阶段 1 · InfiniRT 稀疏视图交接

## 2026-12-16 复核与准入决定

**阶段 1 尚有 Cambricon 旧 smoke 对照待验。** 需求方明确批准[阶段 2](stage-2-handoff.md)与该补验并行。潜在风险是 MLU 旧测试可能存在未暴露的回归。例外仅限阶段 2，到阶段 2 交接为止，不授权阶段 3。下方 12 月 15 日原记录包括当时的阻塞判断，均保留供追溯。以本节及[实施方案](implementation-plan.md)更新后的口径评估准入。

### 冻结版本与证据来源

- InfiniRT 固定主分支基线 `1960d2c69ccd6d6c8f18742d734d8333a2cdc422` → `073f3d3b49edc6d314222cb017247e55ed593ce9`，后者是 `xu-zhengzhong/InfiniRT` 的 `feat/sparse-tensor-view`。差异为稀疏视图、公共导出、构建、测试及文档，未改稠密视图和图销毁路径。依赖按需求方决定后续统一合入，不作为未决事项。未提供 PR 编号，继续使用该提交的同平台头库。
- InfiniOps 固定主分支及阶段 1 代码均为 `a95428fa225de5862c51b382ffca1eb687b4bc68`。其子提交 `bf7cfdfdaab73ea1cdadb00c8d2308b8b8adc6f3` 仅加五份交接材料，随后 `6891fceb1a08a92075387ac63dbbb6b8e90e206b` 仅加 [Cambricon 第 1 轮记录](stage-1-cambricon.md)，分别对应 `xu-zhengzhong/InfiniOps` 的 `docs/sparse-tensor` 和 `docs/stage-1-cambricon`。已核实引用、父子关系及 `git diff --name-status`。两仓均无随轮修复提交。目标机清理环境、选择编译器和补齐 SDK 的步骤保留在平台记录中。
- 比对原机导出树和 Git 对象，原 CPU、Debug、MetaX 运行时源码与候选仅有四份文档差异，两套 Ops 源码与基线一致。重新隔离导出两版，按下文构建步骤在同环境做完整对照，检查 CTest 两层日志、`ldd`、`cmp`，新构建的两套候选 Release 库与原候选库一致。MLU 只依据回填及对应源码复核，原始日志及独立 CNRT 程序留在该机，本机没有 MLU 或 CNRT，未独立复跑该端。

### 回归与新增能力

统计按通过 / 失败 / 跳过，复跑和分项不累加。旧回归按固定基线无新增失败判定，未执行项不计通过。两版分别设 `RT_REV` 为上面的基线、候选，均以固定 Ops 代码执行下文完整命令，各用新目录。保留两套 `smoke-<platform>.xml` 和终端摘要，按 JUnit 类名、含参数的用例名及状态逐项对照，另核对诊断、跳过原因和未选中数。

| 范围 | 基线 → 候选及退出码 | 判定和证据 |
| --- | --- | --- |
| CPU Release、Debug 完整 CTest | 各 12 / 0 / 0 → 14 / 0 / 0，退出 0 | 保留全部旧项，新增视图及 CPU 分量通过。Debug 候选沿用原轮日志 |
| CPU + MetaX 完整 CTest | 14 / 0 / 0 → 17 / 0 / 0，退出 0 | MXC550 新增 3 项通过，外层分量、内层安装视图和设备运行时均有执行标记 |
| CPU 旧 smoke | 两版均 144 / 1 / 36，另 11,697 未选中，退出 1 | 181 条结果一致，回归无新增失败 |
| CPU + MetaX 旧 smoke | 两版均 205 / 1 / 54，另 23,260 未选中，退出 1 | 260 条结果一致，含 61 个通过的 CUDA 参数，14 个显式 `cuda-0`，回归无新增失败 |
| CPU + Cambricon Release 第 1 轮 | 两仓配置、构建、安装各退出 0。候选完整 CTest 16 / 1 / 0，退出 8 | MLU590-M9C，Neuware 4.1.2、CNRT 7.1.1。CPU 和 `cambricon:0` 均有分量通过标记，内层安装视图使用 CPU 数组，另有 `Installed runtime passed on cambricon:0.`。稠密布局与符号一致。原机缺 CNRT 的配置失败保留 |
| Cambricon 图测试 | 父版和候选原测试均退出 139，独立 CNRT 诊断同样退出 139 | 唯一 CTest 失败，销毁栈含 `cnrtTaskTopoEntityDestroy`，两版测试与运行时相关文件相同。该项无新增失败，具体根因未定 |
| Cambricon 旧 smoke | 候选退出 2，0 / 0 / 16，另 1 收集错误、22,845 未选中 | PyTorch 2.1.0 缺少 `torch.uint32`，导入 `tests/test_topk_softmax.py` 第 14 行中断，第 326 行也引用该类型。MLU 测试体执行 0，外部编译对照未触发。15 个既有 MLU 内核编译不能代替执行。按[下一轮清单](stage-1-cambricon.md#下一轮补验要求)补齐 |

原机两端均以 G++ 做最终对照，唯一失败为 `ConfiglessSelection` 的安装头工厂不完整，两版诊断相同，四次单独语法检查均退出 1。更早的 cu-bridge 试跑 CPU 134 / 11 / 36、MetaX 195 / 11 / 54 及 CPU 缺宏的构建失败独立保留。主分支已有问题不要求本任务修复。稀疏视图不经过算子 slot 分派。

### 阶段 0 遗留与处置

复核[原始矩阵及限制](stage-0-handoff.md)的两轮完整日志，每轮 1,135 个不同用例，799 / 336 / 0，全部失败均为 SpMM（72 返回不支持、224 尾部保护区被写、40 数值错误）。分段审计合计 39 / 42 / 0，省略预处理对照 24 / 8 / 0。重新编译探针与原二进制一致，在同版本单张 MXC550 复跑 Gather、Scatter 各 3 / 0 / 0，SpVV DEVICE 4 / 0 / 0。五个 SpMM 最小复现均先报告 `pre_execute=intact` 再退出 1。以上都是 SDK 直调，不算阶段 2 验收。

需求方决定将 SpMM 异常留至阶段 6 最终收尾，不阻塞整体框架。保持原数学和写入范围，风险组合不得直接认定受支持。SpVV HOST 配设备结果的原始对照 2 / 2 / 0，两种空输入退出 139，设备结果继续用 DEVICE。HOST 配主机结果、SDK 零长度空地址、非基线同步行为、并发共享 handle、大规模及其他 SDK/算法仍无验证结论。阶段 1 超大形状仅有元数据证据。

## 2026-12-15 原始交接

| 项目 | 实际记录 |
| --- | --- |
| 结论与日期 | **待补验，2026-12-15**。InfiniRT 的 CPU 和 CPU + MetaX 全部 CTest 通过。CPU + Cambricon 缺少 CNRT，配置失败。InfiniOps 两套既有 smoke 各有同一项外部 C++ 编译失败，在旧版运行时头上也能复现。 |
| 前序交接 | [阶段 0 交接](stage-0-handoff.md)仍为待补验。需求方已明确批准仅阶段 1 例外准入、独立验收。[实施方案](implementation-plan.md)中的共同语义和阶段 2 准入条件保持不变。 |
| 交付版本 | InfiniRT 本地分支 `feat/sparse-tensor-view`，提交 `073f3d3b49edc6d314222cb017247e55ed593ce9`，父提交 `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`。尚未推送、创建 PR 或合入。InfiniOps 基线 `a95428fa225de5862c51b382ffca1eb687b4bc68`，本阶段仅新增本文，无提交或 PR。先合入运行时依赖。 |
| 运行环境 | Linux x86_64，Intel Xeon Gold 6530，GCC 11.4.0，C++17，CMake/CTest 3.31.10，Ninja。MetaX 单张 MXC550，KMD 3.3.12，MACA 3.2.1.10，mxcc 1.0.0。Python 3.10.10，PyTorch 2.4.0+metax3.2.1.3。Cambricon 未取得设备、驱动和 SDK 版本。 |

## 交付内容与决定

### 准入和影响评估

阶段 0 每轮 336 例 SpMM 异常包括 72 例不支持、224 例越界写、40 例数值错误。另有 SpVV 在 HOST 模式配设备结果指针时的空输入崩溃。上述问题发生在 SDK 执行路径。本阶段只检查元数据，构造不调用 mcSPARSE、BANG C 或设备运行时，不依据异常结果调整类型、缩放、转置或写入语义。本阶段的真机验证不能核销阶段 0 的问题。

未修改 InfiniOps 框架、生成器、绑定或算子，未增加生产计算路径或显式索引内容检查。未进入阶段 2。

### 接口和生命周期

InfiniRT 在 `include/infini/rt/sparse_tensor_view.h` 声明两个公共类型，`src/sparse_tensor_view.cc` 实现工厂。通过 `<infini/rt.h>` 使用，沿用公共头目录安装和 `InfiniRT::infinirt` 链接目标。类型说明见该提交的 `docs/api/core-types.md`，已更新兼容性页面和 Doxygen 输入。

| 布局 | 工厂及逻辑形状 | 分量 |
| --- | --- | --- |
| `SparseLayout::kCoo` | `SparseTensorView::Coo(indices, values, {N})` | int32 坐标 `[1,nnz]`，FP32 值 `[nnz]` |
| `SparseLayout::kCsr` | `SparseTensorView::Csr(crow_indices, col_indices, values, {M,N})` | int32 行指针 `[M+1]` 和列索引 `[nnz]`，FP32 值 `[nnz]` |

- 两个工厂接收 `const TensorView&` 分量和 `const TensorView::Shape&` 逻辑形状，返回 `std::optional<SparseTensorView>`。非法元数据在 Debug 和 Release 均返回 `std::nullopt`。
- 暴露 `layout()`、`shape()`、`ndim()`、`nnz()`、`dtype()` 和 `device()`。存储位置数包括显式零。顶层无 `data()` 或 `strides()`。原有 `TensorView` 的布局、构造、哈希和隐式转换规则保持不变。
- 视图按值保存形状和分量描述。左值的 `shape()` 返回借用的 `TensorView::ShapeView`，右值返回拥有元数据的 `TensorView::Shape`。`values()` 返回只读引用，`indices()`、`crow_indices()`、`col_indices()` 返回只读指针，布局不匹配返回 `nullptr`。禁止从右值视图借用分量。须保存工厂结果或其中的视图，避免通过临时 `optional` 的箭头运算符留下悬空引用或指针。
- 复制、移动保留数据地址。底层存储由调用者持有，须保活至所有相关流上的最后一次使用完成。构造不读取索引或数值，也不做同步。已分配但未初始化的 CSR 输出可先构造再写入。
- 分量必须连续，设备类型及非负设备编号一致。只有零长度分量允许空地址。零行 CSR 仍须一个行指针。空 COO 的 `[1,0]` 索引接受 `[0,1]` 和 `[1,1]` 步幅，该处理仅用于稀疏工厂。
- 逻辑维度沿用 `TensorView::Size`。拒绝行指针长度或分量字节范围溢出，以及超过逻辑容量的 `nnz`。COO 最多有 `INT32_MAX + 1` 个互异非负坐标。CSR 末行指针存储 `nnz`，因此上限为 `INT32_MAX`。大规模边界仅用元数据测试，未分配对应规模的真机缓冲区。
- 输入坐标须零基、范围合法且严格递增。CSR 行指针须从零开始、单调不减、以 `nnz` 结束，每行列索引严格递增。调用者负责保证内容规范及实际缓冲区容量。工厂不扫描分量，也不证明某一后端支持后续计算。

### 最小构造示例

以下示例与阶段 0 的向量和矩阵 A 使用同一组数据，可保存为 `$WORK/view.cc`。

```cpp
#include <infini/rt.h>

#include <cstdint>

int main() {
  using namespace infini::rt;
  const Device cpu{Device::Type::kCpu};
  std::int32_t indices[]{0, 2, 5};
  float x[]{3, 0, -2};
  const auto vector =
      SparseTensorView::Coo({indices, {1, 3}, DataType::kInt32, cpu},
                            {x, {3}, DataType::kFloat32, cpu}, {6});

  std::int32_t rows[]{0, 2, 2, 4};
  std::int32_t cols[]{0, 1, 1, 3};
  float a[]{1, 2, -1, 3};
  const auto matrix = SparseTensorView::Csr(
      {rows, {4}, DataType::kInt32, cpu}, {cols, {4}, DataType::kInt32, cpu},
      {a, {4}, DataType::kFloat32, cpu}, {3, 4});

  if (!vector || !matrix) return 1;
  if (vector->nnz() != 3 || vector->indices()->data() != indices) return 1;
  if (matrix->shape()[0] != 3 || matrix->values().data() != a) return 1;
  return 0;
}
```

## 复现步骤

### 构建、安装及 CTest

在 InfiniOps 根目录使用 Bash。需要本地已有上述 InfiniRT 提交，设置 `RT_REPO` 指向该仓库。每次复现使用新的 `WORK`，各平台独立导出源码，避免配置时写回的生成头交叉污染。将 `platform` 依次设为 `cpu`、`debug`、`metax`、`cambricon`，每个平台在独立 shell 中执行。MetaX 需要 `MACA_PATH` 和已分配的 `GPU_ID`。Cambricon 需要含 `cnrt.h`、`libcnrt.so` 的 `NEUWARE_HOME` 和可见 MLU。

```bash
set -eo pipefail
WORK=$(mktemp -d)
RT_REV=073f3d3b49edc6d314222cb017247e55ed593ce9
platform=cpu
RT_SRC="$WORK/rt-$platform"
BUILD="$WORK/build-$platform"
PREFIX="$WORK/prefix-$platform"
mkdir -p "$RT_SRC"
git -C "$RT_REPO" archive "$RT_REV" | tar -xC "$RT_SRC"
mode=Release
flags=()
case "$platform" in
  cpu) ;;
  debug) mode=Debug ;;
  metax)
    flags+=(-DWITH_METAX=ON)
    export CUDA_VISIBLE_DEVICES="${GPU_ID:?}"
    export LD_LIBRARY_PATH="$MACA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ;;
  cambricon)
    flags+=(-DWITH_CAMBRICON=ON)
    export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$NEUWARE_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ;;
  *) exit 2 ;;
esac
cmake -S "$RT_SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DWITH_CPU=ON \
  -DINFINI_RT_BUILD_TESTING=ON "${flags[@]}"
cmake --build "$BUILD" -j 8
ctest --test-dir "$BUILD" --output-on-failure
cmake --install "$BUILD"
grep -Ei 'skipp|COO and CSR|Installed runtime' \
  "$BUILD/Testing/Temporary/LastTest.log" \
  "$BUILD/tests/install_consumer_build/Testing/Temporary/LastTest.log"
```

`test_install` 使用 `$BUILD/tests/install_consumer_prefix`，`test_install_consumer` 在独立 CMake 工程中查找安装包并执行消费者。确认日志有目标设备的 `COO and CSR buffer checks passed`、`Installed COO and CSR views passed` 和 `Installed runtime passed`。无设备时新增设备测试返回 77，设备查询或选择出错会失败。部分既有测试在无设备时仍可能返回 0，须核对实际执行标记和跳过信息。

在 CPU 前缀验证最小示例，预期退出 0。可直接从本文提取示例。

```bash
awk '/^```cpp$/ {copy=1; next} copy && /^```$/ {exit} copy' \
  docs/sparse-tensor/stage-1-handoff.md > "$WORK/view.cc"
g++ -std=c++17 -I"$PREFIX/include" "$WORK/view.cc" -L"$PREFIX/lib" \
  -Wl,-rpath,"$PREFIX/lib" -linfinirt -o "$WORK/view"
"$WORK/view"
```

MetaX 前缀使用 `"$RT_SRC/scripts/mxcc_wrapper.sh"` 替换 `g++`，增加 `-I"$MACA_PATH/include"`。示例使用 CPU 缓冲区，真机证据单独取自设备 CTest。

### 补充检查

- 稠密兼容性对照使用父提交重新导出并安装同平台的 InfiniRT。在两个前缀分别执行下列命令并比较输出。MetaX 额外设置 `CPLUS_INCLUDE_PATH="$MACA_PATH/include:$MACA_PATH/include/mcr"`。
- CPU Debug 另建目录并加 `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"`，构建 `test_sparse_tensor_view`、`test_cpu_sparse_tensor_view`，执行 `ctest --test-dir "$SAN_BUILD" -R sparse_tensor_view --output-on-failure`。沙箱内 LeakSanitizer 无法检查线程，在宿主环境保持检查开启后复跑通过。
- 文档使用 CPU 独立副本，配置 `-DINFINI_RT_BUILD_DOCS=ON` 并执行 `cmake --build "$DOC_BUILD" --target infinirt_docs`。本机使用 Doxygen 1.9.1 和经项目 SHA-256 校验的 doxygen-awesome-css 2.4.2，通过 `FETCHCONTENT_SOURCE_DIR_DOXYGEN_AWESOME` 指定已解包目录。

```bash
printf '%s\n' '#include <infini/rt.h>' | \
  g++ -std=c++17 -I"$PREFIX/include" -x c++ -fsyntax-only \
  -fdump-lang-class=/dev/stdout - | grep -A2 '^Class infini::rt::TensorView$'
nm -D -C --defined-only "$PREFIX/lib/libinfinirt.so" | \
  sed -E 's/^[^ ]+ +. //' | grep '^infini::rt::TensorView::' | sort -u
```

### 既有 InfiniOps smoke

只在隔离的 InfiniOps 导出副本构建已有算子。以下命令在每个 Release 平台的前一节环境中运行。需要 PyTorch、pytest、pybind11、libclang、PyYAML、Jinja2 和 packaging，本次使用 pybind11 3.1.0、libclang 18.1.1、pytest 8.4.1。令 `JSON_SRC` 指向已解包的 nlohmann/json 3.12.0。

```bash
OPS_SRC="$WORK/ops-$platform"
OPS_BUILD="$WORK/ops-build-$platform"
OPS_PREFIX="$WORK/ops-install-$platform"
mkdir -p "$OPS_SRC"
git archive a95428fa225de5862c51b382ffca1eb687b4bc68 | tar -xC "$OPS_SRC"
export HOST_CXX=/usr/bin/g++ OMP_NUM_THREADS=4 INFINI_OPS_WRAPPER_GEN_JOBS=5
export INFINI_RT_ROOT="$PREFIX"
ops_flags=()
case "$platform" in
  cpu)
    export CUDA_VISIBLE_DEVICES=''
    ops_flags+=(-DWITH_METAX=OFF -DCMAKE_CXX_FLAGS=-DUSE_MACA=1)
    ;;
  metax) ops_flags+=(-DWITH_METAX=ON) ;;
  cambricon) ops_flags+=(-DWITH_CAMBRICON=ON) ;;
  *) exit 2 ;;
esac
cmake -G Ninja -S "$OPS_SRC" -B "$OPS_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$OPS_PREFIX/infini" -DINFINI_RT_ROOT="$PREFIX" \
  -DAUTO_DETECT_DEVICES=OFF -DWITH_CPU=ON -DWITH_TORCH=ON \
  -DGENERATE_PYTHON_BINDINGS=ON -DINFINI_OPS_SMOKE_BUILD=ON \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$JSON_SRC" \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DINFINI_OPS_BINDING_COMPILE_JOBS=4 -DINFINI_OPS_TORCH_COMPILE_JOBS=3 \
  "${ops_flags[@]}"
cmake --build "$OPS_BUILD" -j 6
cmake --install "$OPS_BUILD"
export INFINI_OPS_INSTALL_PREFIX="$OPS_PREFIX/infini" PYTHONPATH="$OPS_PREFIX"
export CXX=/usr/bin/g++
if [[ "$platform" == cpu || "$platform" == metax ]]; then
  export CUDA_HOME="$MACA_PATH"
fi
if [[ "$platform" == metax ]]; then
  export CPLUS_INCLUDE_PATH="$MACA_PATH/include:$MACA_PATH/include/mcr"
fi
cd "$OPS_SRC"
python -m pytest tests -m smoke -q -rs --junitxml="$WORK/smoke-$platform.xml"
```

CPU 构建初次因本机 MetaX 版 PyTorch 的 C++ 头要求 `USE_MACA` 而失败。仅在该环境的 InfiniOps CPU 构建增加此宏，仍关闭 MetaX 后端并隐藏 GPU。普通 CPU 版 PyTorch 环境应省略该宏及 `CUDA_HOME` 设置。此处 PyTorch 默认选择的 cu-bridge 编译器还导致外部消费者编译失败，测试时以 `CUDA_HOME`、`CXX` 和 `HOST_CXX` 选用 G++ 后复跑。最终统计仅取完整复跑结果。Cambricon 命令供具备匹配 PyTorch 和 Neuware 的环境补验，未在本机执行。

### 外部编译失败对照

两组 smoke 唯一失败均为 [test_cpp_configless_calls_use_first_active_implementation](../../tests/test_cpp_api.py)。该用例定义 `ConfiglessSelection`，调用单张量和向量两种 `Make`。已安装的 `operator.h` 第 394、407 行都要求 `detail::OperatorFactory<ConfiglessSelection>`，编译器报告类型不完整，未生成可执行文件。未修改生成器、分派或测试来规避此项。

在相同平台、同一套已安装 InfiniOps 头下，将 `BASE_PREFIX` 设为按上文用父提交构建的安装前缀。单独执行以下命令。四次语法检查均返回 1，两个平台各自的前后诊断一致。此对照只比较该编译失败，未在旧版运行时上重跑整套 smoke。

```bash
cd "$OPS_SRC"
python - <<'PY' > "$WORK/configless.cc"
from runpy import run_path
print(run_path("tests/test_cpp_api.py")["_CONFIGLESS_ACTIVE_IMPLEMENTATION_SOURCE"])
PY
for rt in "$BASE_PREFIX" "$PREFIX"; do
  g++ -std=c++17 -Werror -Wno-error=deprecated-declarations -fsyntax-only \
    -I"$INFINI_OPS_INSTALL_PREFIX/include" -I"$rt/include" \
    "$WORK/configless.cc" || printf 'compile exit=%s\n' "$?"
done
```

## 验收证据

数量按“通过 / 失败 / 跳过”记录。CTest 按注册测试项计数，子项用于说明覆盖，不能与全量结果相加。InfiniRT 视图和设备运行时不经过 InfiniOps 分派，实现索引不适用。

| 验收项 | 平台和实现索引 | 实际结果与用例数 | 结论 | 证据链接或复现命令 |
| --- | --- | --- | --- | --- |
| 配置、构建、安装及完整 CTest | CPU Release | 14 / 0 / 0 | 通过 | 上文 `platform=cpu` |
| 配置、构建、安装及完整 CTest | CPU Debug | 14 / 0 / 0 | 通过 | `platform=debug` |
| 配置、构建、安装及完整 CTest | CPU + MetaX Release，MXC550 | 17 / 0 / 0，含 MetaX 运行时、图和分派 | 通过 | `platform=metax`，实际直通单卡 |
| COO、CSR 工厂与访问器 | 以上三种构建 | 每种 1 / 0 / 0，覆盖空张量、空行、显式零、复制移动、临时对象、未初始化输出、非法形状、类型、设备、长度、步幅、指针和溢出 | 通过 | `test_sparse_tensor_view` |
| 分量分配、上传、构造、视图销毁后回读及释放 | CPU、MXC550 | 三种构建的 CPU 用例各 1 / 0 / 0，MetaX 真机 1 / 0 / 0。两种布局共用调用者缓冲区，回读内容不变 | 通过 | `test_cpu_sparse_tensor_view`、`test_metax_sparse_tensor_view` 及日志标记 |
| 安装及外部消费者 | 以上三种构建 | 每种 2 / 0 / 0。仅用 `<infini/rt.h>` 读取两种视图，嵌套日志均确认目标运行时执行。临时和正式安装库逐字节一致 | 通过 | `test_install`、`test_install_consumer`，`ldd` 与 `cmp` |
| 稠密视图回归 | 以上三种构建 | 每种 2 / 0 / 0，覆盖构造、哈希、转换和分配。两套 Release 前后对照均为 160 字节、对齐 8，19 个去重后的 `TensorView` 成员符号签名一致 | 通过 | `test_core`、`test_tensor_view_allocations` 及稠密兼容性对照 |
| 地址、泄漏及未定义行为检查 | CPU Debug | 稀疏专项 2 / 0 / 0 | 通过 | 上文消毒器复跑 |
| 格式和类型文档 | CPU、CPU + MetaX 安装前缀 | clang-format 21.1.8、`git diff --check` 通过。Doxygen 生成类型页与类页，示例编译运行 2 / 0 / 0 | 通过 | `infinirt_docs` 和最小示例。Doxygen 对既有配置项和链接有警告 |
| 配置 | CPU + Cambricon Release | 0 / 1 / 0。缺少 `NEUWARE_HOME` 和 CNRT，`CMakeLists.txt:334` 查找 `cnrt` 失败 | **失败** | `platform=cambricon` |
| 构建、安装、完整 CTest、真机分量及下游 smoke | CPU + Cambricon | 未执行，无可用设备及匹配 SDK | **待验** | 配置恢复后执行上文命令，核对 `test_cambricon_sparse_tensor_view` |
| InfiniOps 既有 smoke | CPU，原有实现 | 144 / 1 / 36，另有 11,697 项未选中 | **失败** | `python -m pytest tests -m smoke -q -rs` |
| InfiniOps 既有 smoke | CPU + MetaX，原有实现 | 205 / 1 / 54，另有 23,260 项未选中。通过项含 61 个 MetaX 设备参数用例，其中 14 个显式 `cuda-0` | **失败** | 同上，核对 JUnit 和外部编译对照 |
| 新稀疏算子、Python 绑定和 slot 0 验收 | 全平台 | 本阶段无该类实现，既有 smoke 不作为稀疏算子证据 | 不适用 | [实施方案](implementation-plan.md)第 4 节 |

两份 smoke 结果各含 16 项收集阶段跳过，其余跳过涉及设备限制、未启用的 Triton 或 ATen 实现、smoke 未构建的接口等。两组各有 10 个外部 C++ 测试通过。跳过、未选中和未执行项目均未计入通过。

## 遗留事项与下一步

1. **Cambricon 平台维护者**需在可见 MLU 且已安装匹配 Neuware、CNRT 和 PyTorch 的环境中补跑 CPU + Cambricon 配置、构建、安装、完整 CTest 和既有 smoke。记录设备、驱动、SDK 版本、实际运行标记及所有失败和跳过。
2. **InfiniOps 框架维护者**需单独处理 `ConfiglessSelection` 安装消费者的工厂问题，复跑上述失败用例及两套 smoke。本阶段保留失败结果。
3. **MetaX 验证负责人**仍须按[阶段 0 交接](stage-0-handoff.md)补验 SpMM 并确认处理决定。阶段 1 的例外准入到此为止。
4. **运行时维护者**需评审并合入 InfiniRT 变更，补记实际 PR、合入提交及其验证结果。后续接入应使用包含 `073f3d3` 变更且复验通过的同一平台、同一构建的 `<infini/rt.h>` 和 `libinfinirt.so`，通过 `INFINI_RT_ROOT="$PREFIX"` 指向对应安装前缀。仅凭包版本 `0.1.0` 无法区分此变更。
5. **阶段 2 尚未准入**。待前序验收及依赖合入后，先读[实施方案](implementation-plan.md)、[阶段 0 交接](stage-0-handoff.md)和本文。首条核查命令为 `ctest --test-dir "$BUILD" -R 'sparse_tensor_view|test_install_consumer' --output-on-failure`，预期所选测试全部通过，且目标设备和安装消费者均有执行标记。
