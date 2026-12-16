# 阶段 2 · Cambricon 接手与回填

**待接手，无本平台实测轮次。** MLU 平台负责人负责 CPU + Cambricon 的构建、安装、稀疏专项、既有接口及回归。共享代码、BANG C 源码与测试由阶段负责人提供。阅读[实施方案](implementation-plan.md)第 1–6 节、[阶段 0 参考](stage-0-handoff.md)、[阶段 1 复核](stage-1-handoff.md)、[阶段 2 汇总](stage-2-handoff.md)及[调用说明](vector-ops.md)。[阶段 1 第 2 轮](stage-1-cambricon.md#下一轮补验要求)已获准并行，仍须在原固定版本独立完成，另开文档分支，不能用阶段 2 的结果替代。

## 1. 获取固定版本

按[第 6.2 节](implementation-plan.md#62-用-git-交接与回传)从 GitHub 的两仓分支接收。用 Bash，先将 `DOC_REV` 设为发出方给出的完整文档提交号。缺对象或校验不符即停止，交由发出方补齐。以下命令将远端命名为 `xuzz`，只在新目录创建本地回填分支。

```bash
set -eo pipefail
: "${DOC_REV:?Set DOC_REV to the supplied full documentation commit}"
RT_URL=https://github.com/xu-zhengzhong/InfiniRT.git
OPS_URL=https://github.com/xu-zhengzhong/InfiniOps.git
RT_BRANCH=feat/sparse-tensor-view
OPS_BRANCH=feat/sparse-tensor-gather-scatter
RT_REV=073f3d3b49edc6d314222cb017247e55ed593ce9
OPS_REV=668220ab44338f14020bc73df03c1911717ca6a1
BASE_RT=1960d2c69ccd6d6c8f18742d734d8333a2cdc422
BASE_OPS=a95428fa225de5862c51b382ffca1eb687b4bc68
WORK=$(mktemp -d)
RT_REPO="$WORK/InfiniRT"
OPS_REPO="$WORK/InfiniOps"
git clone --no-checkout -o xuzz -b "$RT_BRANCH" "$RT_URL" "$RT_REPO"
git clone --no-checkout -o xuzz -b "$OPS_BRANCH" "$OPS_URL" "$OPS_REPO"
test "$(git -C "$RT_REPO" rev-parse --verify "$RT_REV^{commit}")" = "$RT_REV"
git -C "$RT_REPO" merge-base --is-ancestor "$RT_REV" "refs/remotes/xuzz/$RT_BRANCH"
test "$(git -C "$RT_REPO" rev-parse "$RT_REV^")" = "$BASE_RT"
git -C "$RT_REPO" switch --detach "$RT_REV"
test -s "$RT_REPO/include/infini/rt/sparse_tensor_view.h"
cd "$OPS_REPO"
for rev in "$BASE_OPS" "$OPS_REV" "$DOC_REV"; do
  test "$(git rev-parse --verify "$rev^{commit}")" = "$rev"
done
git merge-base --is-ancestor "$BASE_OPS" "$OPS_REV"
git merge-base --is-ancestor "$OPS_REV" "$DOC_REV"
git merge-base --is-ancestor "$DOC_REV" "refs/remotes/xuzz/$OPS_BRANCH"
git diff --exit-code "$OPS_REV" "$DOC_REV" -- . ':(exclude)docs/sparse-tensor/**'
git switch -c docs/stage-2-cambricon "$DOC_REV"
for f in implementation-plan stage-0-handoff stage-1-handoff stage-1-cambricon \
         stage-2-handoff stage-2-cambricon vector-ops; do
  test -s "docs/sparse-tensor/$f.md"
done
test -s docs/sparse-tensor/spblas_stage0.cpp
for f in tests/spblas_vector.py tests/test_sparse_tensor.py tests/sparse_consumer.cc \
         tests/build_config/test_sparse.py cmake/Sparse.cmake; do
  git cat-file -e "$OPS_REV:$f"
done
for op in spblas_gather spblas_scatter; do
  for ext in h mlu; do
    git cat-file -e "$OPS_REV:src/native/cambricon/ops/$op/kernel.$ext"
  done
  git cat-file -e "$OPS_REV:tests/test_$op.py"
done
```

阶段 1 补验另用 `git worktree add -b docs/stage-1-cambricon-round-2 "$WORK/ops-stage-1-docs" "$DOC_REV"`，只在该工作树追加 `stage-1-cambricon.md`，按[下一轮要求](stage-1-cambricon.md#下一轮补验要求)在独立环境用 `BASE_OPS` 构建两组对照。不要覆盖本页的 `OPS_REV` 或混用安装前缀。

不在文档分支改代码。若需修复，从 `OPS_REV` 单独开 `fix/cambricon-sparse-vector` 等分支，保留失败最小复现，提交后从该实际提交重新导出运行。公共接口、参考数据、索引与写入约束不得自行调整。公共改动交回后由负责人协调两端复验。

## 2. 准备设备、运行时和对照

目标环境参考[阶段 1 第 1 轮](stage-1-cambricon.md)的 MLU590-M9C、Neuware 4.1.2、CNRT、CNNL、CNNL Extra、CNPAPI、支持 `mtp_592` 的 cncc、PyTorch 与 torch-mlu。设置 `NEUWARE_HOME`、分配的物理卡 `MLU_VISIBLE_DEVICES` 及 nlohmann/json 3.12.0 源目录 `JSON_SRC`，清除旧安装的环境变量影响。准备 C++17、Ninja、OpenMP 和[阶段 1 构建依赖](stage-1-handoff.md#既有-infiniops-smoke)。只见 CPU、cncc 缺失、内核跳过、工具链不匹配均不能交付真机结论。

```bash
export NEUWARE_HOME
export PATH="${NEUWARE_HOME:?}/bin:$PATH"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$NEUWARE_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPLUS_INCLUDE_PATH="$NEUWARE_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export MLU_VISIBLE_DEVICES="${MLU_VISIBLE_DEVICES:?}"
cncc --version
python - <<'PY'
import torch, torch_mlu
print(torch.__version__, torch.compiled_with_cxx11_abi(), torch.mlu.device_count())
assert torch.mlu.is_available() and torch.mlu.device_count() == 1
assert str(torch.empty(1, device="mlu:0").device) == "mlu:0"
PY
```

按[阶段 1 接手单第 2 节](stage-1-cambricon.md#2-验证-infinirt)在两个独立子 shell 中分别导出 `BASE_RT` 和 `RT_REV`，完成配置、构建、CTest 及安装。该节会重设 `WORK`，回到本页环境后分别设置基线 `BASE_PREFIX` 和候选 `PREFIX` 为实际安装路径，保留本页的 `WORK` 和两仓路径。AArch64 上按实际安装位置使用 `lib64` 或 `lib`。复用同提交、同环境的该机独立前缀时核对 `cmp` 和两层执行标记。旧 RT 没有稀疏视图测试。只输出图销毁旧故障时完整 CTest 仍记失败，单项对照后继续独立验证。候选缺稀疏视图或无有效安装时停止依赖步骤。

## 3. 构建与核查

下例各轮在新目录执行。保留每条命令退出码，失败后仅继续不依赖该步骤的检查。当前平台无须 MACA 宏、头或库。

```bash
export HOST_CXX=/usr/bin/g++ OMP_NUM_THREADS=4 INFINI_OPS_WRAPPER_GEN_JOBS=5
build_ops() (
  local dest="$WORK/$1" rev="$2" rt="$3"
  shift 3
  unset PYTHONPATH INFINI_OPS_INSTALL_PREFIX
  export INFINI_RT_ROOT="$rt"
  cd "$OPS_REPO"
  mkdir -p "$dest/src"
  git -C "$OPS_REPO" archive "$rev" | tar -xC "$dest/src"
  cmake -G Ninja -S "$dest/src" -B "$dest/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$dest/pkg/infini" \
    -DINFINI_RT_ROOT="$rt" -DAUTO_DETECT_DEVICES=OFF \
    -DWITH_CPU=ON -DWITH_CAMBRICON=ON -DWITH_TORCH=ON \
    -DGENERATE_PYTHON_BINDINGS=ON -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="${JSON_SRC:?}" "$@" \
    |& tee "$dest/config.log"
  cmake --build "$dest/build" -j 6 --verbose |& tee "$dest/build.log"
  cmake --install "$dest/build" |& tee "$dest/install.log"
)
build_ops sparse "$OPS_REV" "$PREFIX" -DINFINI_OPS_ENABLE_SPARSE=ON \
  -DINFINI_OPS_OPS=spblas_gather,spblas_scatter \
  -DINFINI_OPS_TORCH_OPS=gather,scatter
grep -E 'Sparse operators enabled|cncc' "$WORK/sparse/config.log"
for op in spblas_gather spblas_scatter; do
  grep -E "cncc .*$op/kernel.mlu" "$WORK/sparse/build.log"
done
ninja -C "$WORK/sparse/build" -t commands | grep 'spblas_gather/kernel.o' | \
  grep 'spblas_scatter/kernel.o' | grep -E 'libinfiniops.so|ops[^ ]*\.so'
```

核对两份 `kernel.mlu` 以 `mtp_592` 和 `INFINI_OPS_HAS_SPARSE=1` 编译，且其目标文件均链接进本次安装库。核对 PyTorch 与 CMake 报出的 C++ ABI，保留实际 cncc 和外部消费者命令。专项不依赖 ATen 算子，限制 Torch 生成范围以免带入整套旧算子。以下每次使用安装前缀均放在子 shell 中，保留上层构建环境。

```bash
use_ops() {
  export D="$WORK/$1" INFINI_RT_ROOT="$2" CXX=/usr/bin/g++
  export PYTHONPATH="$D/pkg" INFINI_OPS_INSTALL_PREFIX="$D/pkg/infini"
  cd "$D/src" || return 1
  ldd "$D/pkg/infini"/ops*.so "$D/pkg/infini/libinfiniops.so" >"$D/ldd.log" || return 1
  if grep 'not found' "$D/ldd.log"; then return 1; fi
  grep -E 'infini|cnrt' "$D/ldd.log"
  local lib=lib
  if test -f "$2/lib64/libinfinirt.so"; then lib=lib64; fi
  cmp "$D/pkg/infini/libinfinirt.so" "$2/$lib/libinfinirt.so" || return 1
  python - <<'PY'
import os, pathlib, torch, torch_mlu, infini.ops as ops
print(ops.__file__)
assert pathlib.Path(ops.__file__).resolve().parent == pathlib.Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert torch.mlu.is_available() and torch.mlu.device_count() == 1
PY
}
record_tests() {
  local label="$1" rc=0
  shift
  python -m pytest "$@" -q -rs --junitxml="$D/$label.xml" >"$D/$label.log" 2>&1 || rc=$?
  printf '%s exit=%s\n' "$label" "$rc" | tee -a "$D/steps.log"
  tail -20 "$D/$label.log"
}
(
use_ops sparse "$PREFIX"
python - <<'PY'
import torch, torch_mlu, infini.ops as ops
print(ops.__file__)
for cls in (ops.SpblasGather, ops.SpblasScatter):
    assert cls.active_implementation_indices("cambricon") == [0]
    assert cls.active_implementation_indices("mlu") == [0]
    assert not cls.active_implementation_indices("cpu")
PY
ulimit -c 0
INFINI_OPS_TRACE_CALLS=1 INFINI_OPS_TRACE_CALLS_DETAILED=1 \
  record_tests vector tests/test_spblas_gather.py tests/test_spblas_scatter.py \
  --devices cambricon -s
record_tests views tests/test_sparse_tensor.py --devices cambricon
)
```

分别核对两个文件的 `mlu-0` 参数、本平台设备名、实现索引、非空执行、回读和保护区。每项当前 9 个参数用例，含空路径和拒绝用例。显式请求 slot 8 的负例会先留下入口跟踪再被拒绝，不算实际执行。检查 `views.xml` 中 `test_installed_cpp[mlu]` 通过。该用例在子进程内断言 `Sparse vector checks passed on cambricon:0, slot 0.`、跟踪和 Release 诊断，成功时不向外打印该标记。无标记、跳过、回退、错误、未执行逐项单列。另按[汇总](stage-2-handoff.md)记录非默认队列同步计时和临时空间。

## 4. 兼容回归与回传

保留下列两份原始结果。`record_tests` 在各自的 `steps.log` 单独记录 pytest 退出码，让一侧的测试失败不妨碍另一侧取证。以实际退出码、日志和 JUnit 为准。

```bash
build_ops old "$BASE_OPS" "$BASE_PREFIX" -DINFINI_OPS_SMOKE_BUILD=ON
build_ops smoke "$OPS_REV" "$PREFIX" -DINFINI_OPS_SMOKE_BUILD=ON
(use_ops old "$BASE_PREFIX" && record_tests smoke tests -m smoke)
(use_ops smoke "$PREFIX" && record_tests smoke tests -m smoke)
```

仅当以上两份日志均因 `tests/test_topk_softmax.py` 缺少 `torch.uint32` 同因中断时，按[已批准方法](stage-1-cambricon.md#下一轮补验要求)临时运行下列对照。排除文件保持未执行。若单边中断或存在其他错误，不扩大排除范围。

```bash
(use_ops old "$BASE_PREFIX" && record_tests comparison tests -m smoke --ignore=tests/test_topk_softmax.py)
(use_ops smoke "$PREFIX" && record_tests comparison tests -m smoke --ignore=tests/test_topk_softmax.py)
```

全量及同名接口回归分别运行，按参数及诊断逐项比较。全量收集中断时保留原错误和待验范围，专项复跑不重复累加。基线没有新增的配置测试。

```bash
build_ops base-full "$BASE_OPS" "$BASE_PREFIX"
build_ops full "$OPS_REV" "$PREFIX" -DINFINI_OPS_ENABLE_SPARSE=ON
for label in base-full full; do
  (
    if test "$label" = full; then
      use_ops full "$PREFIX"
      record_tests generators tests/test_generate_*.py tests/build_config/test_sparse.py
    else
      use_ops base-full "$BASE_PREFIX"
      record_tests generators tests/test_generate_*.py
    fi
    record_tests dense tests/test_onnx_gather.py tests/test_torch_ops.py \
      -k 'gather or scatter or sparse_sampled_addmm'
    record_tests all
  )
done
cd "$OPS_REPO"
```

- 以独立前缀检查 AUTO 有依赖且选中两项时启用、OFF 配常规白名单时排除、只选单项时另一项不编译不注册。旧 RT 或缺 cncc 应使 AUTO 提示并禁用稀疏，ON 配置报错。可在新目录用 `-DCNCC_COMPILER:FILEPATH=`、`-DINFINI_OPS_OPS=add` 模拟缺编译器，仅验配置。记录其他既有构建限制。
- 在 `$OPS_REPO` 从本页末尾追加新轮次，仅提交本页。按授权把独立回填分支推到 `xuzz`，核对远端引用后交回分支、两仓实际代码和回填的完整提交号、修复情况及复验范围。新失败先记录和定位，公共改动交负责人，保留所有历史，不自行准入阶段 3。

## 回填模板（未执行）

复制以下小节，按时间追加，勿用模板代替执行结论。

### 第 N 轮 · 日期、执行人

- 接收的 `DOC_REV`、`RT_REV`、`OPS_REV`、对照及实际构建提交、修复分支和差异。
- 设备物理/逻辑编号、驱动、Neuware、CNRT、cncc、架构、Python、PyTorch、torch-mlu、C++ ABI、编译器、构建选项与前缀变量。

| 命令与验证范围 | 设备、实现索引 | 退出码、通过 / 失败 / 跳过、未选中 | 实际执行标记、日志位置及结论 |
| --- | --- | --- | --- |
| RT 安装及内外层 CTest | 待填 | 待填 | 待填 |
| Ops 配置、两内核编译、链接、安装和库核对 | 待填 | 待填 | 待填 |
| Gather / Scatter 分列 | 待填 | 待填 | 待填 |
| 工厂、保活、显式校验、安装消费者与 Release 负例 | 待填 | 待填 | 待填 |
| 开关与单选、生成器、旧接口 | 待填 | 待填 | 待填 |
| 两版 smoke 原记录、临时对照、全量差异 | 待填 | 待填 | 待填 |

补充失败最小复现、跳过及未执行原因、最后完成步骤、遗留风险、下一位负责人和第一条命令。

### 第 1 轮 · 2026-12-16 UTC · Cambricon 平台（Codex 执行，Git 署名 xuzhengzhong）

**本轮结论**　Gather、Scatter 真机专项及安装消费者通过。已执行旧回归无新增失败。默认完整构建、原始 pytest 及未执行范围见下文，阶段仍有待补验项。

#### 版本与环境

| 用途 | 本轮实际提交 |
| --- | --- |
| 文档起点 | `4cc96377fe1ff07222384132da6c4b2bca1a7a5d`，来自 `xuzz/feat/sparse-tensor-gather-scatter`，回填分支 `docs/stage-2-cambricon` |
| InfiniOps | 基线 `a95428fa225de5862c51b382ffca1eb687b4bc68`，候选 `668220ab44338f14020bc73df03c1911717ca6a1` |
| InfiniRT | 基线 `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`，候选 `073f3d3b49edc6d314222cb017247e55ed593ce9`，来自 `xuzz/feat/sparse-tensor-view` |

已按第 1 节核验两仓 GitHub 引用、完整对象、直接父提交及祖先关系。文档起点相对候选 Ops 只改了三份交接文档。每次从对应代码提交用 `git archive` 独立导出，生成、构建、安装、临时文件及日志分别隔离。未使用其他机器的生成物。

- Anolis OS 8.8 AArch64，MLU590-M9C 物理卡 0，驱动 5.10.35，Neuware 4.1.2，CNRT 7.1.1，CNNL 2.0.3，CNNL Extra 2.1.0，CNPAPI 4.1.1，cncc 5.1.2。宿主机 `MLU_VISIBLE_DEVICES=0`，进程仅见一张卡，`mlu:0` 分配与回读成功。各组串行用卡。
- GCC 11.4.0、C++17、OpenMP 4.5、CMake 3.28.1、Ninja 1.11.1、Python 3.10.14、PyTorch 2.1.0（C++11 ABI 0，与 CMake 一致）、torch-mlu 1.25.3+torch2.1.0、pytest 9.1.1、libclang 18.1.1、pybind11 2.13.6、nlohmann/json 3.12.0。清除旧 Infini 路径，按第 2、3 节设置环境，`HOST_CXX` 和测试用 `CXX` 均为 `/usr/bin/g++` 8.5.0。外部消费者链接环境的调整见下文。
- 复用本机同轮新建的两套 RT 前缀 `$WORK/rt-{base,candidate}/prefix`。阶段 1 第 2 轮在独立分支 `docs/stage-1-cambricon-round-2`。两版配置、构建、安装均退出 0，正式库与各自临时安装库 `cmp` 一致。CTest 分别为 13 / 1 / 0 和 16 / 1 / 0，均退出 8。两版均仅 `test_cambricon_graph` 失败，单跑退出 139，堆栈均有 `cnrtTaskTopoEntityDestroy`。候选外层有 CPU 和 `cambricon:0` 分量通过标记，内层有 `Installed COO and CSR views passed.` 和 `Installed runtime passed on cambricon:0.`。保留原始失败，旧项无新增失败。

#### 双算子专项与安装消费

按第 3 节构建 `$WORK/sparse`，CPU + Cambricon Release，关闭自动探测，开启 Torch、Python 绑定和稀疏，双选两个 `spblas_` 算子，Torch 仅选 `gather,scatter`。配置、构建、安装、`ldd`、`cmp` 和导入均退出 0。两份 `kernel.mlu` 使用 `--bang-mlu-arch=mtp_592 -DINFINI_OPS_HAS_SPARSE=1`，两个目标文件同时出现在 `libinfiniops.so` 及 Python 扩展的链接命令中。实际导入路径和进程加载的两库均在本次安装目录。所带 RT 与 `$PREFIX/lib64/libinfinirt.so` 一致。

以下按通过 / 失败 / 跳过统计。专项各次未选中均为 0。消费者单跑及跟踪仅作分项证据，不重复累加。

| 命令或检查 | 设备和实现 | 退出码与结果 | 核对依据 |
| --- | --- | --- | --- |
| `test_spblas_gather.py` | `mlu:0`，native 0 | 联合退出 0，9 / 0 / 0 | `vector.xml` 的 9 个 `mlu-0` 参数。例子读回 `values=[2,4,7]`，坐标和稠密输入不变 |
| `test_spblas_scatter.py` | `mlu:0`，native 0 | 联合退出 0，9 / 0 / 0 | 同轮 9 个 `mlu-0` 参数。读回 `y=[3,-3,0,5,-6,-2]`，命中处写入显式零，保留未命中背景 |
| `test_sparse_tensor.py` 首次 | `mlu` 参数 | 退出 1，18 / 1 / 0 | `views.xml`。仅 `test_installed_cpp[mlu]` 在外部链接失败，未进入消费者执行 |
| 同文件整组复验 | `mlu` 参数 | 退出 0，19 / 0 / 0 | `views-relink.xml`。COO/CSR 工厂、分量保活、元数据拒绝、越界、重复、乱序和非法行指针，含安装消费者 |
| 已安装 C++ 接口独立复核 | `cambricon:0`，native 0 | 编译及正例退出 0，负例各 134 | `consumer.log` 有 `Sparse vector checks passed on cambricon:0, slot 0.` 及各 2 条非空详细跟踪。空地址 Gather 和偏移重叠 Scatter 均按预期 SIGABRT 并给出对应诊断 |
| [文档示例](vector-ops.md)和 CPU 补充检查 | MLU 0、CPU | 退出 0 | `supplemental.log`。两个例子分别重新初始化。CPU 上 COO/CSR 显式校验、COO 保活通过，两个计算入口均拒绝 CPU slot 0 |

- 两算子的 `active_implementation_indices` 对 `cambricon`、`mlu` 均为 `[0]`，CPU 为空。各含零长度、空 COO、单点负零、首尾与显式零、非整块尾部五个逐位结果及保护区检查，另覆盖缓存命中换地址、原地换索引、切换两条非默认流、清缓存、准备实例和拒绝路径。`vector.log` 中各有 9 条非空和 2 条空的 slot 0 入口跟踪，各 1 条显式请求 slot 8 后拒绝的跟踪。入口数不作为内核启动数。
- 首次外部编译器默认选择 GCC 8 的 `libstdc++`，链接已安装库时报缺 `GLIBCXX_3.4.26`、`GLIBCXX_3.4.29`、`CXXABI_1.3.13`。保留原始诊断。测试时增加 `export LIBRARY_PATH=/usr/local/gcc-11.4.0/lib64`，运行时同目录在 `LD_LIBRARY_PATH`，沿用同一安装、编译器和源码。原命令重链接、消费者和整组复验成功。后续两侧回归均使用该环境。
- 消费者按 `tests/test_cpp_api.py` 的编译方式，使用 `-std=c++17 -Werror -Wno-error=deprecated-declarations`、两套安装头、包内两库和对应 rpath。执行 `"$binary" cambricon`，再分别附加 `null`、`overlap`。正例覆盖 `CanMake`、`Make`、`Call`、显式和隐式选择、调优、非默认队列、同步回读与工作区断言。
- 按[阶段 2 汇总](stage-2-handoff.md#提前释放与计时)使用 `mlu` 的非默认队列。长度 262145、nnz 131073，提交后释放实例，保留输入输出至同步，精确回读通过。预热 10 次，5 轮各 100 次，轮末同步，含 Python 开销的中位数为 Gather **2475.22 µs/次**、Scatter **655.81 µs/次**。原始样本见 `timing.log`，另有 CNNL 旧填充接口弃用告警。调用者工作区均为 0 字节。按原编译选项附加 `-Xbang-cnas --verbose` 单独核对，每内核 NRAM 分别 4376、8472 字节，SRAM 均 280 字节，WRAM 均 0。未测驱动内部峰值，不设吞吐阈值。

#### 开关、生成器与 smoke

沿用第 3 节的安装函数，每次另设源码树及前缀。下表配置除专项和 smoke 外均以 `INFINI_OPS_TORCH_OPS=abs` 限制 Torch 生成，常规白名单为 `add`。检查各自的 `config.log`、`ninja.log`、生成绑定，已安装项另核对编译、链接、安装头、动态符号和导入后的实现。普通 MLU 内核 15 个，选中一项或两项时分别为 16、17 个。

| 输入 | 配置 / 构建 / 安装退出码 | 结果 |
| --- | --- | --- |
| `cfg-auto`，新 RT，AUTO 双选 | 0 / 0 / 0 | 两项均启用，MLU 只有 0，CPU 无计算实现 |
| `cfg-off`，新 RT，OFF 常规白名单 | 0 / 0 / 0 | 两项均排除 |
| `cfg-gather` 和 `cfg-scatter`，新 RT，ON 单选 | 各 0 / 0 / 0 | 另一项无内核、安装头、导出符号或注册。各自执行已选算子文件，`single.xml` 各 9 / 0 / 0，未选中 0，退出 0 |
| `cfg-old-auto` 和 `cfg-old-reject`，旧 RT | AUTO 0 / 0 / 0，ON 1 / 未执行 / 未执行 | AUTO 提示缺少匹配的稀疏 RT，两项均排除。ON 按预期报缺 `SparseTensorView`，未运行下游测试 |
| `cfg-missing-auto` 和 `cfg-missing-reject`，新 RT，`-DCNCC_COMPILER:FILEPATH=` | AUTO 0，ON 1 | 仅配置。AUTO 提示缺少 cncc 并禁用稀疏，ON 按预期拒绝。两者均未构建、安装或上卡 |

独立从两版 Ops 提交导出，使用 `python -m pytest --noconftest tests/test_generate_*.py -q -rs`，候选追加 `tests/build_config/test_sparse.py`，分别 76 / 0 / 0 和 88 / 0 / 0，未选中 0，均退出 0。原 76 项一致，新增 5 个生成器用例和 7 个模拟依赖探针通过。实际构建配置另见上表。

按第 4 节在 `$WORK/s2-old` 和 `$WORK/s2-smoke` 独立构建各自对应的两仓代码。两版 smoke 配置、构建、安装、库及导入检查均退出 0，均未编译或注册稀疏算子。

| 旧测试对照 | 基线 → 候选 | 判定 |
| --- | --- | --- |
| 原始 smoke | 均 0 / 0 / 16，另有 1 收集错误，22845 → 22927 未选中，均退出 2 | `smoke.xml`。两侧均仅在 `tests/test_topk_softmax.py:14` 因缺少 `torch.uint32` 中断，16 项为收集跳过，执行测试体 0 |
| 同时临时排除该文件 | 186 / 3 / 69 → 190 / 3 / 69，22845 → 22927 未选中，均退出 1 | `comparison.xml`。258 条旧记录无缺失、重复或状态变化。新增 4 条生成器测试通过。被排除文件未执行 |
| 其中 MLU 参数 | 均 44 / 0 / 33 | 跳过原因一致。全部 69 项跳过含收集跳过 16 项，其他涉及平台、设备实现或白名单限制 |

三个失败均在 `tests/test_cpp_api.py`。两侧 `test_tuning_cache_round_trip` 与 `test_tuning_disabled_by_default` 均链接不到 C++11 ABI 的 `LoadTuningCache`，在外部编译器仅加 `-D_GLIBCXX_USE_CXX11_ABI=0` 单独用 `--noconftest` 复跑各 2 / 0 / 0，退出 0。`test_cpp_configless_calls_use_first_active_implementation` 均报 `OperatorFactory<ConfiglessSelection>` 类型不完整，`operator.h` 错误行从 394、407 移到 449、478。固定 `s2-smoke` 候选 Ops 头仅切换 RT 头，`g++ -fsyntax-only` 均退出 1，`configless-{base,candidate}.log` 逐字节相同。已逐项复核诊断，保留原始失败。

补充独立 C++ 构建见 `$WORK/cpp-only`。候选双选，关闭 `WITH_TORCH` 和 `GENERATE_PYTHON_BINDINGS`，开启 `GENERATE_OPERATOR_CALL_INSTANTIATIONS`。配置、构建、安装各退出 0。首次独立编译沿用 Python 包根目录作为库目录，报找不到 `-linfiniops`，退出 1，未运行。改用实际安装的 `lib64`，G++ 11.4.0 编译、`ldd` 和运行均退出 0，加载本轮两库。输出 `Sparse vector checks passed on cambricon:0, slot 0.`，两算子各有 2 条非空 slot 0 详细跟踪。以下在导出源码目录运行，`OPS_PREFIX` 为该次 C++ 安装前缀。

```bash
g++ -std=c++17 -DNDEBUG -I"$OPS_PREFIX/include" -I"$PREFIX/include" \
  tests/sparse_consumer.cc -L"$OPS_PREFIX/lib64" -L"$PREFIX/lib64" \
  -linfiniops -linfinirt -Wl,-rpath,"$OPS_PREFIX/lib64:$PREFIX/lib64" -o "$D/consumer"
INFINI_OPS_TRACE_CALLS_DETAILED=1 INFINI_OPS_ENABLE_AUTO_TUNING=1 \
  INFINI_OPS_TUNING_PATH="$D/tuning.json" "$D/consumer" cambricon
```

#### 默认完整构建受阻

按第 4 节从固定的两仓基线及候选分别构建 `base-full`、`full`。两侧均未设置算子白名单，候选显式启用稀疏。完整配置均退出 0，编译 `cmake --build "$D/build" -j 18 --verbose` 均退出 1。原始安装、从这两个安装包运行的生成器、同名接口和全量 pytest 均未执行。保留这一缺口。

- 两侧在 `operator_call_instantiations_15.cc` 引用的既有 `flash_attn_varlen_func/kernel.h` 第 157 行出现相同错误，缺少 `cnnlGetFlashAttentionForwardWorkspaceSize_v3`。两版该头逐字节一致。本机 CNNL Extra 2.1.0 的头文件和动态库只找到 v2。独立于两仓的下列编译同样退出 1，证据见 `$WORK/cnnl-extra.log`、`extra-check.log`。未替换 SDK 调用或改动旧算子。
- 在编译前生成的公开声明与绑定中，基线 537 组、候选 539 组。537 组既有签名、Python 绑定及旧 C 包装逐项一致，新增两项稀疏算子均无旧 C 包装。两侧 Torch 元数据一致，496 个算子共 644 个重载，生成器各跳过 23 项且原因一致。详见 `generated-api.json` 及两份 `config.log`。此处仅核对生成物。

```bash
printf '%s\n' '#include <cnnl_extra.h>' \
  'int main() { auto p = &cnnlGetFlashAttentionForwardWorkspaceSize_v3; return !p; }' |
  g++ -std=c++17 -I"$NEUWARE_HOME/include" -x c++ -fsyntax-only -
nm -D "$NEUWARE_HOME/lib64/libcnnl_extra.so" | grep cnnlGetFlashAttentionForwardWorkspaceSize
```

在上述两份失败构建各继续执行 `cmake --build "$D/build" -j 24 --verbose -- -k 0`，仍各退出 1。`diagnostic-build.log` 各有两个编译单元失败，分别是 `operator_call_instantiations_15.cc` 和 `generated_dispatch_15.cc`，均指向同一行缺少 v3 的诊断。

#### 旧接口独立补验

在 `base-legacy` 和 `full-legacy` 分别选择 `gather,scatter,onnx_gather,sparse_sampled_addmm`，候选另开稀疏并选择双算子。Torch 只选 `gather,scatter,sparse_sampled_addmm`。两侧配置、构建、安装、库及导入检查各退出 0。以下结果单列，不并入全量。

- 第 4 节 `dense` 命令两侧各 84 / 0 / 54，未选中 0，退出 0，MLU 参数各 41 / 0 / 27。84 条通过均为 ONNX Gather，含一条 MLU int64 转 int32 警告。其余为 Torch 测试跳过，Gather 的布尔位置参数不被接受、Scatter 索引类型不符、`sparse_sampled_addmm` 缺参考函数各 18 项。两侧 138 条状态和跳过原因一致。
- 另以独立进程显式调用旧 slot 8，两个设备各 5 例。两版各 **6 通过、3 失败、0 跳过、1 未执行**，脚本退出 1。CPU 和 `mlu:0` 均用输入 `[[4,5,6]]`、索引 `[[2,0]]` 和维度 1，Gather 回读 `[[6,4]]`，Scatter 另以 `[[16,14]]` 写回得到 `[[14,5,16]]`，ONNX Gather 得到 `[[[6,4]]]`。MLU 使用当前流并同步后比较。
- 旧 `sparse_sampled_addmm` 的稠密输入在 CPU 和 MLU 均失败。MLU 先进入 slot 8，`MLUFallback.cpp:50` 提示回退 CPU，随后同报 CPU 不支持 `aten::sparse_sampled_addmm.out`。CPU 原生 CSR 调用时报张量无 storage，无法获取指针。MLU 原生 CSR 在构造输入时即报 `Unsupported device type for SparseCsr layout: mlu`，未调用。两版在去除路径和栈地址后诊断一致，见各自的 `legacy.log`、`legacy.json`。这些结果仅涉及原有接口。

#### 经确认的兼容构建

2026-12-16 需求方允许两侧通过 `INFINI_OPS_OPS` 只移除 `flash_attn_varlen_func`，并在两份原始全量 pytest 均仅因同一 `torch.uint32` 错误中断时再同时排除 `tests/test_topk_softmax.py` 进行对照。各自从第 4 节原始配置的完整算子集合生成白名单。使用全新目录 `base-full-compat`、`full-compat`，保留原 Torch 选择和对应 RT。以下为等价的名单提取和配置命令，构建函数中本轮并行度改为 `-j 42`。

```bash
export INFINI_OPS_WRAPPER_GEN_JOBS=36
for label in base-full full; do
  header="$WORK/$label/src/generated/include/infini/operator_call_instantiations.h"
  ops=$(sed -n 's!^#include "base/\(.*\)\.h"$!\1!p' "$header" |
    LC_ALL=C sort | grep -vx flash_attn_varlen_func | paste -sd, -)
  flags=(-DINFINI_OPS_OPS="$ops" -DINFINI_OPS_BINDING_COMPILE_JOBS=28
         -DINFINI_OPS_TORCH_COMPILE_JOBS=26)
  if test "$label" = full; then
    build_ops full-compat "$OPS_REV" "$PREFIX" -DINFINI_OPS_ENABLE_SPARSE=ON "${flags[@]}"
  else
    build_ops base-full-compat "$BASE_OPS" "$BASE_PREFIX" "${flags[@]}"
  fi
done
```

两侧实际生成清单与该方法逐项核对相同，分别为 537 → 536、539 → 538。Torch 元数据与各自原始构建逐字节相同，23 条生成跳过原因未变。见 `verify-selection.log`、各目录的 `actual-operators.txt` 和 `config.log`。

两版配置、构建、安装、`ldd`、RT `cmp` 和导入均退出 0。MLU 内核分别 15 和 17 个。候选两内核均按 `mtp_592` 编译并链接至库和 Python 扩展，仍仅注册 MLU slot 0。进程实际加载的扩展和两库来自各自本轮前缀。

**安装接口复核**

- `api.json` 记录 536 组原有公开签名、Python 绑定和旧 C 包装均一致。仅新增两个算子，均无旧 C 包装。安装头 627 → 629，新增两个算子头，更新 `infini/operator_call_instantiations.h`、`operator.h`、`tensor.h`、`tuning.h`，其余 623 个逐字节一致。
- 首次动态符号比较退出 1，`libinfiniops.so` 定义符号 36830 → 37631，新增 955 个，154 个仅基线有。按[兼容性约定](../compatibility.md)逐类复核，154 个均为弱符号，含 105 个哈希表内部查找、46 个私有 `MakeWithDevice`、3 个 `detail::CacheKey::Build`。对照基线头中的显式实例化和工厂声明，6641 个对应导出在候选中均保留且 ELF 类型相同。基线 Python 扩展引用并由旧库提供的 3214 个符号均在新库中，详见 `abi-review.log`。检查未覆盖任意外部二进制。
- 补充消费者均由基线安装头库编译，使用 GCC 11、C++17、ABI 0、Release。首次 `Floor` 基线运行通过，切换至候选时 `ldd` 仍指向基线 RPATH，路径断言退出 1，阻止了该次运行。重链接加 `-Wl,--enable-new-dtags`，再用 `LD_LIBRARY_PATH` 分别选择两套配对的库。每次通过 `ldd` 核实两库路径后运行同一可执行文件。CPU slot 8 的 `Floor`、`special::Round` 均通过 `CanMake`、`Make`、`Call` 及逐值回读，后者另重复调用。两侧均退出 0，保留编译弃用告警。

**兼容包回归**

按第 4 节分别对两套安装包执行 `generators`、`dense`、`all`。原始全量错误核对后，在同一对目录中追加 `record_tests all-comparison --ignore=tests/test_topk_softmax.py`。两侧除这一文件外未增加测试排除。所有计数含收集跳过，按命令单列。

| 项目 | 基线 → 候选 | 判定和覆盖 |
| --- | --- | --- |
| 生成器及配置探针 | 76 / 0 / 0 → 88 / 0 / 0，均退出 0，未选中 0 | 76 条旧记录一致，12 条新增均通过 |
| 同名旧接口筛选 | 均为 84 / 0 / 90，均退出 0，各 9414 未选中 | 174 条一致，MLU 各 41 / 0 / 45。除小构建的 54 条跳过外，`scatter_add` 索引类型及 `scatter_reduce` 参数不被 PyTorch 接受各 18 项。两侧各有 1 条 int64 转 int32 警告 |
| 原始全量 pytest | 均为 0 / 0 / 16，另有 1 收集错误，均退出 2，未选中 0 | `all.xml` 及 `all.log` 均仅报 `tests/test_topk_softmax.py:14` 缺 `torch.uint32`，未运行任何测试体 |
| 兼容包全量对照 | **20402 / 328 / 12222 → 20451 / 328 / 12241**，均退出 1，未选中 0 | 原有 32952 条无缺失、重复、状态变化或跳过原因变化。各有 217 条警告。新增 68 条，49 通过、19 跳过 |
| 其中 MLU 参数 | 9329 / 195 / 6944 → 9366 / 195 / 6944 | 新增 37 条全部通过，Gather 和 Scatter 各 9 条，工厂及已安装消费者 19 条。其余新增为生成器和配置 12 通过，工厂文件的 19 个 CPU 参数因要求稀疏加速设备而跳过 |

- 两个全量对照各含 16 项收集跳过。单列 `tests/test_flash_attn_varlen_func.py:10`，两侧均因兼容包缺少旧算子而整文件跳过，未执行该算子的功能测试。其余 15 项收集跳过均为旧平台接口不可用。另一个文件 `tests/test_topk_softmax.py` 在两版原始运行中均收集中断，临时对照中未执行。未用其余通过项抵消缺口。
- 用同一基线编译的 `Copy` 消费者分别加载两套配对库，`ldd` 及运行各退出 0，`cambricon:0` 上 slot 0 的 `Call` 和 `Make` 均同步回读 `[4,5,6]`。兼容包复跑前述旧 slot 8 十例，两侧仍为 6 通过、3 失败、1 未执行，退出 1。与独立补验的输出及失败阶段一致。小构建和兼容包各有两条稠密失败的栈地址或偏移差异，保留初筛退出 1 及逐项复核。两项旧调优链接失败用 ABI 0 另跑，两版各 2 通过，退出 0。
- 按 JUnit 类名和带参数用例名核对。旧失败涉及 26 个测试文件，每个文件两侧内容相同。328 对失败的异常类别一致。108 对原文一致，1 对仅根路径不同。初筛标记的另外 219 对中，16 对为临时文件或对象地址，88 对为运行时堆栈路径、地址或偏移，88 对为输出缓冲打印上下文，1 对为 `ConfiglessSelection` 头文件行号，剩余 26 对详见下文。
- 失败记录按文件归组如下。可在两版安装环境中用 `python -m pytest -q -rs 'tests/文件名.py::带参数用例名'` 复现相应单项。数值和具体报错位置有波动，保留全量首次结果。

| 主要诊断 | 测试文件名去掉 `test_` 前缀和扩展名，每侧失败数 |
| --- | --- |
| 数值、重叠、极端值或输出比较 | `accumulate_grad` 8、`adam_accumulate_grad` 21、`embedding_dense_backward` 8、`linear` 12、`relu` 12、`rsqrt_backward` 1 |
| 参数、类型、参考实现或输入限制 | `add` 60、`binary_cross_entropy` 6、`cross_entropy_backward` 6、`embedding` 15、`huber_loss` 8、`max_pool2d` 9、`mse_loss` 18、`mul` 4、`nll_loss` 8、`scaled_dot_product_attention` 6、`softmax` 4、`tensordot` 6、`tril` 30、`triu` 30、`vocab_parallel_cross_entropy_backward` 3 |
| CNNL 参数或能力限制 | `matmul` 3、`reshape_and_cache` 18 |
| Torch 池化类型或反池化输出 | `torch_ops` 27 |
| 外部编译、链接或缺少绑定 | `cpp_api` 3、`get_cutlass_moe_mm_data` 2 |

**数值与报错位置复核**

1. 26 对中，Adam 重叠检查 16 对的误差值或索引不同，包含有限值变 NaN 5 对、反向 2 对、均为 NaN 1 对、均有限 8 对。Linear 5 对和 `max_unpool` 4 对有张量输出差异。还有 1 对 `max_unpool3d` 在基线先报旧接口比较失败（第 535 行），候选先报常规调用比较失败（第 518 行），最终均为第 437 行 `allclose` 断言。未将报错文本视为完全相同。
2. 从两侧全量均失败的用例选取 Adam 重叠 20 条、Linear 12 条、Torch 反池化 FP32 6 条共 38 条，三轮交替复跑。基线每轮 0 / 38 / 0，候选依次 1 / 37 / 0、1 / 37 / 0、0 / 38 / 0。均退出 1，未选中 0，每轮各 8 条警告。前两轮通过的均为 `13x4x4-max_unpool3d`。Adam 的最大绝对误差为 NaN 的条数，基线三轮分别 7、6、6，候选 5、6、6。保留 `numerical-ids.txt`、`numerical-review.tsv` 及各侧 `round-{1,2,3}.xml`。
3. 单跑下列同一参数，两版均在第 518 行失败，各 0 / 1 / 0，未选中 0，退出 1。再用该测试原种子逐次重置、直接调用原 `test_op` 函数各 32 次。按第 518 行失败 / 第 535 行失败 / 通过，基线为 21 / 7 / 4，候选为 23 / 1 / 8，均退出 1。按有无批次分组，在失败现场逐次核对 CPU 回读字节的 SHA-256。两组的源张量、池化值和索引各自均只有一个摘要，跨版本相同。带批次的 PyTorch 参考输出在基线和候选分别出现 5 和 3 种摘要，实际输出各有 5 种。两种失败位置和波动在固定基线均能复现。未确定底层原因。

```bash
python -m pytest -q -rs \
  'tests/test_torch_ops.py::test_op[mlu-dtype0-1e-05-1e-05-4x4x5632-max_unpool3d]'
```

#### 本轮判定与交回

- **已执行的既有回归相对固定主分支无新增失败**。两项新算子已在 MLU slot 0 完成正向验证，安装消费、开关及生成器满足本平台已验要求。未发现需要本阶段修复的代码问题，两仓均无修复提交，无修复分支。未改冻结契约。
- **默认完整构建仍失败，相关范围待补验**。两套默认安装及其下游测试未运行。兼容构建的旧 `flash_attn_varlen_func` 功能及因 `torch.uint32` 中断的文件均未执行。各轮跳过和未选择项均不计通过。RT 图销毁、外部编译、数值波动及其他原有失败交对应 SDK、运行时或框架维护者跟进。
- 本轮最后完成旧接口、同一参数复跑及逐项对照。各构建目录保留 `commands.log`、`steps.log`、各步日志和 JUnit。逐项结果见 `$WORK/diff-s2-{smoke,comparison}`、`$WORK/diff-compat-{generators,dense,all,all-comparison}` 的 `cases.tsv`、`by-file.tsv` 和 `diagnostics.jsonl`。另有 `baseline-review.tsv`、`review-all/`、`unpool-review.log` 及两侧 `review-{failures,skips}.tsv`、`unpool-{only,probe}.log`。原始记录在执行机归档，未提交到文档仓。
- 阶段负责人先执行 `git show xuzz/docs/stage-2-cambricon -- docs/sparse-tensor/stage-2-cambricon.md` 核对回填及提交。具备 v3 接口和支持 `torch.uint32` 的匹配环境后，Cambricon 平台负责人先复跑上述独立 SDK 编译，再在两套新目录按第 4 节重跑不设白名单的构建、原始 smoke 与全量。整体验收由阶段负责人汇总。InfiniRT 后续统一合入，SpMM 留至最终收尾。未创建 PR、合入主分支或启动阶段 3。
