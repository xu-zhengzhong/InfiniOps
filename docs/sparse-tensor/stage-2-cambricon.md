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
