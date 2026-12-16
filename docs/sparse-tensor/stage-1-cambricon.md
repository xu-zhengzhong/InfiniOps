# 阶段 1 · Cambricon 接手与回填

**当前状态** 待接手，尚无目标机实测结果。本页由 Cambricon 平台负责人追加记录，阶段负责人收到回填后更新[阶段 1 汇总](stage-1-handoff.md)。原机器因缺 CNRT 配置失败，构建及后续验证未执行。

**任务边界** 只补 CPU + Cambricon Release 的 InfiniRT 验证及既有 InfiniOps smoke。遵守两仓贡献规范和[实施方案](implementation-plan.md)第 4–6 节。可先解决目标机环境问题。若发现阶段 1 范围内的 InfiniRT 缺陷，保留原提交上的最小复现，另开修复分支，按新提交复验并回传。涉及契约或范围的决定先确认。不修改 InfiniOps 框架、测试预期或算子，不处理[阶段 0 的 MetaX 问题](stage-0-handoff.md)，不启动阶段 2。

## 1. 取得本轮材料

| 输入 | 本轮值 |
| --- | --- |
| InfiniRT `RT_REV` | `073f3d3b49edc6d314222cb017247e55ed593ce9`，发出端本地分支 `feat/sparse-tensor-view` |
| InfiniRT 对照提交 | `1960d2c69ccd6d6c8f18742d734d8333a2cdc422` |
| InfiniOps `OPS_REV` | `a95428fa225de5862c51b382ffca1eb687b4bc68`，仅用于构建和回归 |
| InfiniOps `DOC_REV` | 由发出方提供包含下列五个文件的 Git 提交。不可用 `OPS_REV` 代替 |

**发出前的待办** 编写本清单时，InfiniRT 变更仍在本地，InfiniOps 的五个文件尚未提交。发出方需先让接手端能从两仓获取指定提交，提供 `RT_URL`、`OPS_URL`、对应引用和三个完整提交号。拿不到所需提交或文件时回报缺项，不能据此开始验收。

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

**尚未回填。** 首轮接手时填写下表，后续每轮追加同样的小节。即使中途受阻也交回已执行的结果。原机器的配置失败不计入目标机统计。

### 第 1 轮 · 待执行

- 执行日期、负责人、接收的 `DOC_REV`、实际 `RT_REV`、`OPS_REV`、修复提交及对照版本待填。
- 设备型号和编号、驱动、Neuware、CNRT、编译器、CMake、Python、PyTorch、torch-mlu 版本、构建选项和相对上述步骤的差异待填。

| 验收项 | 退出码及通过 / 失败 / 跳过，另列未选中 | 结论 | 实际标记、跳过原因或失败复现 |
| --- | --- | --- | --- |
| InfiniRT 配置、构建、安装，逐步记录 | 未执行 | 待验 | — |
| 完整 CTest | 未执行 | 待验 | — |
| MLU 分量、运行时、图和分派 | 未执行 | 待验 | — |
| 安装消费者及稠密兼容性对照 | 未执行 | 待验 | — |
| InfiniOps 配置、构建、安装 | 未执行 | 待验 | — |
| 既有 smoke 总计及其中 MLU 实测 | 未执行 | 待验 | — |
| 外部编译失败对照 | 未执行 | 待验 | 未触发时注明不适用原因 |

**交回** 在本轮末尾写明最后完成的步骤、尚需处理的问题、影响范围、负责人和下一条命令。回到 `$OPS_REPO`，在文档分支上只提交本页。按[实施方案](implementation-plan.md)第 6.2 节交回可获取的 Git 引用、代码及回填提交号、本轮编号。由阶段负责人复核并汇总，保留两端历史结果及未决项。
