# 阶段 1 · Cambricon 接手与回填

**当前状态** 第 1 轮已回填，仍待补验。目标机的 CPU 和 MLU 稀疏分量、安装消费者及稠密兼容性检查通过。完整 CTest 中的图测试失败，InfiniOps smoke 在收集阶段中断。原机器因缺 CNRT 配置失败，构建及后续验证未执行，原记录保留在[阶段 1 汇总](stage-1-handoff.md)。阶段负责人收到回填后更新汇总。

**任务边界** 只补 CPU + Cambricon Release 的 InfiniRT 验证及既有 InfiniOps smoke。遵守两仓贡献规范和[实施方案](implementation-plan.md)第 4–6 节。可先解决目标机环境问题。若发现阶段 1 范围内的 InfiniRT 缺陷，保留原提交上的最小复现，另开修复分支，按新提交复验并回传。涉及契约或范围的决定先确认。不修改 InfiniOps 框架、测试预期或算子，不处理[阶段 0 的 MetaX 问题](stage-0-handoff.md)，不启动阶段 2。

## 1. 取得本轮材料

| 输入 | 本轮值 |
| --- | --- |
| InfiniRT `RT_REV` | `073f3d3b49edc6d314222cb017247e55ed593ce9`，发出端本地分支 `feat/sparse-tensor-view` |
| InfiniRT 对照提交 | `1960d2c69ccd6d6c8f18742d734d8333a2cdc422` |
| InfiniOps `OPS_REV` | `a95428fa225de5862c51b382ffca1eb687b4bc68`，仅用于构建和回归 |
| InfiniOps `DOC_REV` | 由发出方提供包含下列五个文件的 Git 提交。不可用 `OPS_REV` 代替 |

**发出前的待办（第 1 轮已核实）** 编写本清单时，InfiniRT 变更仍在本地，InfiniOps 的五个文件尚未提交。发出方需先让接手端能从两仓获取指定提交，提供 `RT_URL`、`OPS_URL`、对应引用和三个完整提交号。拿不到所需提交或文件时回报缺项，不能据此开始验收。

按[实施方案](implementation-plan.md)第 6.2 节在新目录接收，以下步骤沿用同一 Bash 环境。在 InfiniOps 文档提交上核验材料，并为回填建立独立分支。若已有上一轮回填，从包含该轮的最新指定文档提交接手，使用新的分支名。

```bash
cd "$OPS_REPO"
test "$(git rev-parse HEAD)" = "$DOC_REV"
test "$OPS_REV" = a95428fa225de5862c51b382ffca1eb687b4bc68
test "$RT_REV" = 073f3d3b49edc6d314222cb017247e55ed593ce9
test "$(git -C "$RT_REPO" rev-parse "$RT_REV^")" = 1960d2c69ccd6d6c8f18742d734d8333a2cdc422
for file in implementation-plan.md stage-0-handoff.md spblas_stage0.cpp \
            stage-1-handoff.md stage-1-cambricon.md; do
  test -s "docs/sparse-tensor/$file" || { echo "Missing $file" >&2; exit 1; }
done
git switch -c docs/stage-1-cambricon
```

以上版本仅适用于本轮。若有新修复，先在新一轮任务中明确替代提交、对照版本及复验范围，更新该轮版本检查和构建命令，保留本轮结果。

## 2. 验证 InfiniRT

准备 Linux、C++17、OpenMP、Python、CMake/CTest、Ninja、匹配驱动和 Neuware。导出 `NEUWARE_HOME`，按机器分配设置 `MLU_VISIBLE_DEVICES`，确认目标卡映射到逻辑设备 0。记录设备、驱动及 SDK 版本。这一步无需 PyTorch。

```bash
test -r "${NEUWARE_HOME:?}/include/cnrt.h"
test -r "$NEUWARE_HOME/lib64/libcnrt.so"
export NEUWARE_HOME
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$NEUWARE_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORK=$(mktemp -d)
platform=cambricon
RT_SRC="$WORK/rt-$platform"
BUILD="$WORK/build-$platform"
PREFIX="$WORK/prefix-$platform"
mkdir -p "$RT_SRC"
git -C "$RT_REPO" archive "$RT_REV" | tar -xC "$RT_SRC"
cmake -S "$RT_SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DAUTO_DETECT_DEVICES=OFF \
  -DWITH_CPU=ON -DWITH_CAMBRICON=ON -DINFINI_RT_BUILD_TESTING=ON
cmake --build "$BUILD" -j 8
ctest_rc=0
ctest --test-dir "$BUILD" --output-on-failure || ctest_rc=$?
printf 'CTest exit=%s\n' "$ctest_rc"
cmake --install "$BUILD"
```

配置、构建或安装失败时，记录失败步骤、退出码和首条相关诊断。保留已有证据，缺少有效安装前缀时不运行依赖它的下游测试。此处单独保存 CTest 退出码以便继续收集独立证据，安装成功不抵消测试失败。

| 核验位置 | 应取得的证据 |
| --- | --- |
| 完整 CTest | 记录总数及各项状态。检查 `test_sparse_tensor_view`、CPU 和 Cambricon 分量用例、`test_cambricon_runtime`、`test_cambricon_graph`、`test_runtime_dispatch`、`test_core` 和 `test_tensor_view_allocations` |
| `$BUILD/Testing/Temporary/LastTest.log` | `test_cambricon_sparse_tensor_view` 实际输出 `COO and CSR buffer checks passed on cambricon:0.`。核对原有运行时和分派有无内部跳过 |
| `$BUILD/tests/install_consumer_build/Testing/Temporary/LastTest.log` | `test_install` 和 `test_install_consumer` 通过，内层同时有 `Installed COO and CSR views passed.` 和 `Installed runtime passed on cambricon:0.` |
| 安装与兼容性 | 核对消费者加载的库、临时和正式前缀的库。按[阶段 1 汇总](stage-1-handoff.md)“补充检查”用相同工具链和选项另建父提交前缀 `BASE_PREFIX`，比较 `TensorView` 大小、对齐和公开符号 |

```bash
grep -Ei 'skipp|COO and CSR|Installed runtime' \
  "$BUILD/Testing/Temporary/LastTest.log" \
  "$BUILD/tests/install_consumer_build/Testing/Temporary/LastTest.log"
ldd "$BUILD/tests/install_consumer_build/infinirt_install_consumer" | grep infinirt
cmp "$BUILD/tests/install_consumer_prefix/lib/libinfinirt.so" "$PREFIX/lib/libinfinirt.so"
```

设备用例返回 77、日志显示跳过、仅有 CPU 标记或缺少内层真机标记时，对应真机项保持待验。InfiniRT 的设备编号 0 与 InfiniOps 实现索引无关，本阶段无稀疏算子 slot 验收。

## 3. 验证既有 InfiniOps smoke

另需 CNNL、CNNL Extra、CNPAPI、`cncc`、匹配的 PyTorch 和带 C++ 开发文件的 `torch-mlu`。按[阶段 1 汇总](stage-1-handoff.md)“既有 InfiniOps smoke”准备 Python 依赖和 `JSON_SRC`。当前构建使用 `mtp_592`，需核对目标机支持情况。缺少 `cncc` 时 CMake 可能仅告警并跳过 MLU 内核编译。

```bash
cd "$OPS_REPO"
export PATH="$NEUWARE_HOME/bin:$PATH"
cncc --version
python - <<'PY'
from importlib.metadata import version

import torch
import torch_mlu

print(torch.__version__, version("torch-mlu"))
if not torch.mlu.is_available() or torch.mlu.device_count() < 1:
    raise SystemExit("No visible MLU")
print(torch.empty(1, device="mlu:0").device)
PY
```

1. 保留 `platform=cambricon`、`WORK`、`PREFIX`，从 `$OPS_REPO` 执行“既有 InfiniOps smoke”完整 Bash 块。它从指定 `OPS_REV` 导出源码，使用 `INFINI_RT_ROOT="$PREFIX"` 和 `INFINI_OPS_SMOKE_BUILD=ON`。不套用 MetaX 的宏、头路径或编译器设置。为在失败后保留当前 shell 做对照，可在最后一条 pytest 命令前设置 `smoke_rc=0`，在同一条 pytest 命令末尾加 `|| smoke_rc=$?`，随后记录 `"$smoke_rc"`。
2. 保留 `python -m pytest tests -m smoke -q -rs` 的退出码和 `$WORK/smoke-cambricon.xml`。核对实际编译了 MLU 内核，逐项检查 JUnit 中带 `mlu` 设备参数的通过、失败和跳过数量。仅有 CPU 用例或因设备不可用发生回退时，MLU 覆盖仍待验。
3. 如 `test_cpp_configless_calls_use_first_active_implementation` 失败，按汇总“外部编译失败对照”使用同一套 InfiniOps 头分别对照父提交和候选提交，记录两次结果。既有问题由框架维护者跟进，不能删测或计为通过。其余失败另附最小复现。

## 4. 目标机回填

后续每轮追加同样的小节。即使中途受阻也交回已执行的结果。原机器的配置失败不计入目标机统计。

**交回** 在本轮末尾写明最后完成的步骤、尚需处理的问题、影响范围、负责人和下一条命令。回到 `$OPS_REPO`，在文档分支上只提交本页。按[实施方案](implementation-plan.md)第 6.2 节交回可获取的 Git 引用、代码及回填提交号、本轮编号。由阶段负责人复核并汇总，保留两端历史结果及未决项。

### 第 1 轮 · 2026-12-16 UTC · Cambricon 平台（Codex 执行，Git 署名 xuzhengzhong）

#### 接收版本与环境

| 输入 | 实际提交和引用 |
| --- | --- |
| `DOC_REV` | `bf7cfdfdaab73ea1cdadb00c8d2308b8b8adc6f3`，`xu-zhengzhong/InfiniOps` 的 `docs/sparse-tensor`。已核对五份交接材料，回填分支为 `docs/stage-1-cambricon` |
| `OPS_REV` | `a95428fa225de5862c51b382ffca1eb687b4bc68`，文档提交的直接父提交，仅用于构建和回归 |
| `RT_REV` | `073f3d3b49edc6d314222cb017247e55ed593ce9`，`xu-zhengzhong/InfiniRT` 的 `feat/sparse-tensor-view` |
| `BASE_REV` | `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`，候选直接父提交。两仓均无代码修复提交 |

- 环境为 Anolis OS 8.8 AArch64、MLU590-M9C 物理卡 0、驱动 5.10.35、Neuware 4.1.2、CNRT 7.1.1、CNDrv 用户态库 3.1.2、CNNL 2.0.3、CNNL Extra 2.1.0、CNPAPI 4.1.1、cncc 5.1.2。沙箱内 CNRT 枚举为 0 张卡，真机测试在宿主机设置 `MLU_VISIBLE_DEVICES=0`，PyTorch 可见 1 张卡，实际在 `mlu:0` 分配成功。
- 使用 GCC 11.4.0、C++17、OpenMP 4.5、CMake/CTest 3.28.1、Ninja 1.11.1、Python 3.10.14、PyTorch 2.1.0（C++11 ABI 0）、torch-mlu 1.25.3+torch2.1.0、pytest 9.1.1、pybind11 2.13.6、libclang 18.1.1 和经项目 SHA-256 校验的 nlohmann/json 3.12.0。按原 smoke 脚本设置 `HOST_CXX` 和测试时的 `CXX` 为 `/usr/bin/g++`（8.5.0）。
- 在新目录从远端接收并校验 Git 对象，分别导出三个代码版本。在独立 Bash 环境排除旧 Infini 安装路径，将 Ninja 加入 `PATH`，将 `$NEUWARE_HOME/include` 加入 `CPLUS_INCLUDE_PATH`。第 2、3 节均为 Release，关闭自动检测，只启用 CPU 和 Cambricon 后端。本机 `CMAKE_INSTALL_LIBDIR=lib64`，下文的库检查及[稠密对照](stage-1-handoff.md#补充检查)相应使用 `lib64`。

#### 验收结果

完整 CTest 按外层注册项计数。分项、内层消费者和诊断对照均不重复计入总数。InfiniRT 不经过算子分派，本轮不验收稀疏算子实现索引。分步退出码保存在 `$WORK/steps.log`，全量 CTest 输出及两层日志副本为 `$WORK/ctest.log`、`$WORK/ctest-full-outer.log` 和 `$WORK/ctest-full-consumer.log`。

| 验收项 | 退出码及通过 / 失败 / 跳过，另列未选中 | 结论 | 实际标记、跳过原因或失败复现 |
| --- | --- | --- | --- |
| InfiniRT 配置、构建、安装 | 候选及父提交各为 0、0、0 | 通过 | 均按第 2 节使用 Ninja、`-j 8`、`INFINI_RT_BUILD_TESTING=ON`，分别安装到 `$PREFIX`、`$BASE_PREFIX` |
| 完整 CTest | 退出 8，16 / 1 / 0，未选中 0 | **失败** | 17 项全部执行，唯一失败为 `test_cambricon_graph`（SIGSEGV）。外层和内层 `LastTest.log` 均无跳过信息 |
| 稀疏工厂、CPU 和 MLU 分量 | 3 / 0 / 0 | 通过 | `test_sparse_tensor_view` 及两个分量用例通过。外层有 `COO and CSR buffer checks passed on cpu:0.` 和 `COO and CSR buffer checks passed on cambricon:0.` |
| MLU 运行时、图和分派 | 2 / 1 / 0 | **失败** | `test_cambricon_runtime` 和 `test_runtime_dispatch` 通过，无内部跳过。图失败的父提交及 CNRT 对照见下文 |
| 安装消费者 | 2 / 0 / 0 | 通过 | `test_install`、`test_install_consumer` 通过。内层有 `Installed COO and CSR views passed.` 和 `Installed runtime passed on cambricon:0.`。`ldd` 指向临时安装库，与正式库 `cmp` 退出 0 |
| 稠密兼容性 | 2 / 0 / 0，布局与符号比较均退出 0 | 通过 | `test_core` 和 `test_tensor_view_allocations` 通过。前后 `TensorView` 均为 160 字节、对齐 8，19 个去重后的公开成员符号签名一致 |
| InfiniOps 配置、构建、安装 | 依次退出 0、0、0 | 通过 | 第 3 节 smoke 构建，`INFINI_RT_ROOT="$PREFIX"`，启用 Torch 和 Python 绑定，`-j 6`。确认 15 个 MLU 内核按 `mtp_592` 编译并链接。安装扩展的 `ldd` 指向本轮安装目录，所带 `libinfinirt.so` 与候选正式库 `cmp` 退出 0 |
| 既有 smoke 总计 | 退出 2，0 / 0 / 16，另有 1 个收集错误，22,845 项未选中 | **失败** | `tests/test_topk_softmax.py:14` 读取 `torch.uint32` 失败，未进入测试体。16 项均为收集阶段因当前平台或构建未提供对应算子而跳过 |
| 其中 MLU 参数用例 | JUnit 中 0 / 0 / 0，实际执行 0 | **待验** | 没有带 `mlu` 设备参数的结果。无法从本轮输出拆分 MLU 未选中数。设备探测和 MLU 内核编译不计作 smoke 通过 |
| 外部编译失败对照 | 未执行 | 不适用（触发条件未满足） | 收集中断，`test_cpp_configless_calls_use_first_active_implementation` 未运行，本平台该用例仍待验。原 CPU 和 MetaX 失败记录保留 |

#### 图测试失败对照

保留首轮全量日志后，在相同工具链、设备和 SDK 下分别运行两版原始测试。按第 2 节将父提交单独导出到 `$BASE_SRC`，替换构建、安装目录为 `$BASE_BUILD` 和 `$BASE_PREFIX`。两版的 `tests/test_native_graph.cc` 和 `src/native/cambricon/runtime_.h` 内容一致。

```bash
export MLU_VISIBLE_DEVICES=0
ulimit -c 0
for b in "$BASE_BUILD" "$BUILD"; do
  exe="$b/tests/test_cambricon_graph"
  ldd "$exe" | grep -E 'infinirt|cnrt'
  rc=0
  "$exe" || rc=$?
  printf '%s exit=%d\n' "$b" "$rc"
  catchsegv "$exe" || printf 'catchsegv exit=%d\n' "$?"
done
```

- `ldd` 确认两版各自加载对应构建库。父提交和候选单跑均退出 139，经 `catchsegv` 诊断也均退出 139。两次故障栈都包含 `libcnrt.so!cnrtTaskTopoEntityDestroy` 和 `libcndrv.so!cnTaskTopoEntityDestroy`。
- 独立诊断 `$WORK/graph-cnrt.cc` 仅链接 CNRT，按原用例在非默认队列以 relaxed 模式捕获 16 字节设备间拷贝，实例化后用两组不同输入重放，每次同步队列并回读。两次数据均匹配，调用 `cnrtTaskTopoEntityDestroy` 时退出 139。该故障在本机可脱离 InfiniRT 复现，具体原因待 SDK 维护者确认。保留完整 CTest 失败，以上诊断不计入通过项。

#### smoke 收集中断

在第 3 节的安装环境中，原命令为 `python -m pytest tests -m smoke -q -rs --junitxml="$WORK/smoke-cambricon.xml"`。PyTorch 2.1.0 加载 torch-mlu 后仍无 `uint32` 属性。[既有测试](../../tests/test_topk_softmax.py#L14)在模块导入时求值参数列表，报 `AttributeError: module 'torch' has no attribute 'uint32'`。最小复现语句为 `python -c 'import torch, torch_mlu; print(torch.uint32)'`。

已逐项核对 `$WORK/smoke-cambricon.xml` 的 17 条记录，全部为收集错误或跳过。未选中数来自 `$WORK/smoke-cambricon.log` 的终端摘要。按需求方确认，仅保留原命令结果，未忽略收集错误、筛除模块、替换类型或修改测试。

#### 交回与下一步

本轮最后完成了 smoke 原命令及日志、JUnit 核查。目标机已补齐原机器缺少 CNRT 后未能取得的构建、安装和稀疏视图真机证据。图测试和 smoke 仍阻塞验收，未发现需要在阶段 1 稀疏视图中修复的缺陷。仅回填本页，不核销阶段 0 问题，不进入阶段 2。

1. **InfiniRT Cambricon 维护者与 SDK 维护者**先执行 `MLU_VISIBLE_DEVICES=0 "$BUILD/tests/test_cambricon_graph"`，核查图实例销毁故障。处理后在新轮次重跑完整 CTest 并复核内外层标记。
2. **InfiniOps 框架维护者**确认测试收集与 Cambricon 版 PyTorch 的兼容性。确定可复验版本后，由平台负责人按第 3 节在新目录重跑原 smoke 命令，核对 MLU 覆盖。若触发外部编译失败，补做父提交对照。
3. **阶段负责人**按[实施方案第 6 节](implementation-plan.md#6-跨平台开发与交接)复核第 1 轮及对应 Git 提交，保留两端历史和未决项。后续结果在本页追加。

## 下一轮补验要求

2026-12-16 需求方批准与阶段 2 并行。以下为任务单，尚无第 2 轮实测。保留上文第 1 轮。先按第 1 节核对两仓固定代码和新的文档提交，从指定 `DOC_REV` 单独建立 `docs/stage-1-cambricon-round-2`。本轮 Ops 仍用 `a95428fa225de5862c51b382ffca1eb687b4bc68`。使用第 2、3 节在同台可见 MLU 上分别重建基线和候选，InfiniRT 依次为 `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`、`073f3d3b49edc6d314222cb017247e55ed593ce9`，各自独立源码、安装和日志目录。不要混入阶段 2 改动。

在各自安装环境中先执行原 smoke，记录 `revision=base` 或 `revision=candidate`，分别保存原命令的日志、退出码和 JUnit。**仅当两版均因同一个文件缺少 `torch.uint32` 中断**，经需求方确认，两版统一临时排除该文件，均执行下列命令。若收集正常则直接对照原结果。出现单边中断或其他错误，保留证据并上报，不扩大排除范围。

```bash
rc=0
python -m pytest tests -m smoke -q -rs --ignore=tests/test_topk_softmax.py \
  --junitxml="$WORK/smoke-$revision-comparison.xml" \
  >"$WORK/smoke-$revision-comparison.log" 2>&1 || rc=$?
printf 'comparison exit=%s\n' "$rc"
tail -20 "$WORK/smoke-$revision-comparison.log"
```

逐项比对同参数旧用例的状态、缺失、跳过及失败原因。核对 `mlu` 实际执行数和第 3 节外部编译对照。基线已有问题保留失败，不负责修复。被排除文件仍未执行，不能算通过。无 MLU 实测则继续待验。在本文末尾按[第 6.5 节](implementation-plan.md#65-平台接手与回填模板)新起第 2 轮，分别列出原命令与对照结果，仅提交本页并交回完整 Git 引用。

### 第 2 轮 · 2026-12-16 UTC · Cambricon 平台（Codex 执行，Git 署名 xuzhengzhong）

**补验结论**　同环境对照的旧项无新增失败。候选新增的三个 RT 测试全部通过。排除获准的单个文件后，两侧各有 44 个 MLU 参数实际通过。原始图测试失败、smoke 收集中断、外部编译失败及所有跳过、未执行范围继续保留。

#### 固定输入与复现环境

| 输入 | 实际版本 |
| --- | --- |
| `DOC_REV` | `4cc96377fe1ff07222384132da6c4b2bca1a7a5d`，从 `xuzz/feat/sparse-tensor-gather-scatter` 核验，回填分支 `docs/stage-1-cambricon-round-2` |
| 两侧 InfiniOps | 均为 `a95428fa225de5862c51b382ffca1eb687b4bc68`，分别独立导出，未引入阶段 2 代码 |
| 基线 InfiniRT | `1960d2c69ccd6d6c8f18742d734d8333a2cdc422` |
| 候选 InfiniRT | `073f3d3b49edc6d314222cb017247e55ed593ce9`，`xuzz/feat/sparse-tensor-view`，直接父提交为上述基线。两仓无修复提交 |

已核对两仓 GitHub 引用、完整 SHA、父子关系和材料。按第 2、3 节从 Git 对象重新导出，使用独立的 `$WORK/rt-{base,candidate}` 和 `$WORK/s1-{base,candidate}`，各有源码、构建、安装和日志目录。RT 前缀为各自的 `prefix`，库在 `lib64`，Ops 在 `pkg/infini`。同卡串行执行，保留各目录 `commands.log`、`steps.log` 和各步输出。

- Anolis OS 8.8 AArch64，物理卡 0 为 MLU590-M9C，驱动 5.10.35，Neuware 4.1.2，CNRT 7.1.1，CNNL 2.0.3，CNNL Extra 2.1.0，CNPAPI 4.1.1，cncc 5.1.2。宿主机设置 `MLU_VISIBLE_DEVICES=0`，PyTorch 只见一张卡，`mlu:0` 分配和回读通过。
- Release、C++17、OpenMP 4.5、GCC 11.4.0、CMake 3.28.1、Ninja 1.11.1、Python 3.10.14、PyTorch 2.1.0（C++11 ABI 0）、torch-mlu 1.25.3+torch2.1.0、pytest 9.1.1、pybind11 2.13.6、libclang 18.1.1、nlohmann/json 3.12.0。关闭自动探测，启用 CPU + Cambricon。清除旧 Infini 路径，设置 Neuware 头库。外部测试将 `HOST_CXX` 和 `CXX` 均设为 `/usr/bin/g++`（8.5.0），两侧均把 GCC 11 的 `lib64` 加入 `LIBRARY_PATH` 和 `LD_LIBRARY_PATH` 以匹配已构建的库。

#### 原始结果与对照

按通过 / 失败 / 跳过统计，分项和复跑不累加。RT 设备编号与算子实现索引分开记录，阶段 1 不验收稀疏算子 slot。

| 验收项 | 基线 → 候选 | 核验依据与未执行范围 |
| --- | --- | --- |
| RT 配置、构建、安装 | 两侧各退出 0 / 0 / 0 | Ninja `-j 8`，测试开启。两版 `ldd` 均指向各自的临时安装库，临时与正式库 `cmp` 均退出 0 |
| 完整 CTest | 13 / 1 / 0 → 16 / 1 / 0，均退出 8，未选中 0 | 各自的 `ctest.log`、`ctest-outer.log`、`ctest-inner.log`。原有运行时、分派、稠密分配、安装及消费者均通过，无内部跳过。唯一失败为图测试 |
| 候选稀疏工厂及分量 | 基线无此三项 → 3 / 0 / 0 | 外层有 `COO and CSR buffer checks passed on cpu:0.` 和 `COO and CSR buffer checks passed on cambricon:0.`。内层有 `Installed COO and CSR views passed.` 和 `Installed runtime passed on cambricon:0.`。旧消费者无这些输出 |
| 稠密视图 | 两侧 160 字节、对齐 8，19 个公开成员签名一致 | 按[补充检查](stage-1-handoff.md#补充检查)使用 `lib64`，布局及去重符号文件比较均退出 0 |
| 原始 Ops smoke 构建 | 两侧配置、构建、安装各退出 0 | `INFINI_OPS_SMOKE_BUILD=ON`，启用 Torch 和 Python 绑定，`-j 6`，各编译 15 个 `mtp_592` 内核。核对安装导入路径、进程加载库、`ldd` 和 RT `cmp` 均通过 |
| 原命令 `python -m pytest tests -m smoke -q -rs` | 两侧均退出 2，0 / 0 / 16，另有 1 收集错误，22845 未选中 | 各自的 `smoke.log`、`smoke.xml`。均仅在 `tests/test_topk_softmax.py:14` 访问不存在的 `torch.uint32` 时中断。16 条为收集跳过，测试体和 MLU 参数实际执行均为 0 |
| 原命令追加 `--ignore=tests/test_topk_softmax.py` | 两侧均退出 1，186 / 3 / 69，22845 未选中 | 各自的 `comparison.log`、`comparison.xml`。两侧只临时忽略这一文件，该文件未执行。69 项含 16 个收集跳过，其余 53 项涉及设备限制、缺少对应实现或 smoke 未构建的接口 |
| 其中 MLU 参数 | 两侧均 44 / 0 / 33 | JUnit 中各有 77 条带 `mlu` 参数的记录，实际通过中各有 12 条显式 `mlu-0`。未选中数只按整个命令统计 |

两次原始命令的 17 条收集记录一致。临时对照按 JUnit 类名及含参数用例名逐一核对，两侧各 258 条，无缺失、重复、增项或状态改变。去除路径和临时目标文件名差异后，失败诊断和跳过原因一致。逐项表在 `$WORK/diff-s1-{smoke,comparison}/cases.tsv`，原始诊断在同目录 `diagnostics.jsonl`。

#### 失败复现和交回

1. 两版单跑 `"$BUILD/tests/test_cambricon_graph"` 及 `catchsegv` 均退出 139。`graph-stack.log` 都含 `cnrtTaskTopoEntityDestroy` 和 `cnTaskTopoEntityDestroy`，与首轮独立 CNRT 诊断一致。保留 SDK 根因待查。
2. 两个 `tests/test_cpp_api.py` 调优用例 `test_tuning_cache_round_trip`、`test_tuning_disabled_by_default` 均因外部编译器默认 C++11 ABI 与 PyTorch ABI 0 不同，链接 `LoadTuningCache(std::__cxx11::basic_string<...> const&)` 失败。用仅附加 `-D_GLIBCXX_USE_CXX11_ABI=0` 的 `/usr/bin/g++` 包装器作为 `CXX`，以 `python -m pytest --noconftest tests/test_cpp_api.py::test_tuning_cache_round_trip tests/test_cpp_api.py::test_tuning_disabled_by_default -q -rs` 单独验证这两项，两版各 2 / 0 / 0，退出 0，见 `tuning-abi0.xml`。原失败不抵消。
3. `test_cpp_configless_calls_use_first_active_implementation` 两版均编译失败。按[外部编译失败对照](stage-1-handoff.md#外部编译失败对照)固定候选侧的原版 Ops 安装头，仅替换两版 RT 头，`g++ -fsyntax-only` 均退出 1，`configless-{base,candidate}.log` 完全一致。两种 `Make` 在 `operator.h` 第 394、407 行均报 `OperatorFactory<ConfiglessSelection>` 类型不完整。

最后完成两侧旧测试逐项比较和外部消费者对照。阶段负责人可先执行 `git show xuzz/docs/stage-1-cambricon-round-2 -- docs/sparse-tensor/stage-1-cambricon.md` 复核本轮。原图销毁和测试工具链问题由相应运行时、SDK 及框架维护者跟进。兼容环境就绪后，先在两侧各重跑 `python -m pytest tests -m smoke -q -rs`，保留未排除的原始结果。InfiniRT 后续统一合入。
