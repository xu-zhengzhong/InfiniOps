# 阶段 0 交接 · FP32 BLAS 接口、基线与库能力

## 1. 范围与结论

**待补验，2026-12-16。下一接手方为 MetaX，阶段 1 尚未启动。** 先在指定 MetaX CI 镜像补验，完成本页第 4 节后再交给 Cambricon。两端均通过后才进入阶段 1。

从 [xu-zhengzhong/InfiniOps](https://github.com/xu-zhengzhong/InfiniOps) 的 `feat/blas-fp32` 分支按 [GitHub 跨平台交接](implementation-plan.md#github-跨平台交接)接收本页，使用 `N=0`。首次接收核对下表基线和探针提交，再执行第 4 节。补验后在本页追加接收 SHA、实测 SHA、环境、证据和结论，更新状态及接手方，推送至同一分支。当前推送只交接阻塞记录。

- [接口清单](api.md)覆盖 11 个 Level 1、16 个 Level 2、6 个 Level 3 单精度实数例程。其余 10 个复数专属算子和已有算子的复数形式留待后续。
- [实施方案](implementation-plan.md)列出了各阶段准入和验收条件。当前仅新增文档和独立 SDK 探针，没有新增算子注册、修改绑定或改变已有算子。
- 指定镜像为 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`。本机没有 OCI 容器运行时，匿名读取该镜像清单返回 HTTP 401。当前 MACA 3.5.3 的结果仅供预查。当前环境也未安装 Neuware 和 `cncc`。

## 2. 本机预查环境

| 项目 | 版本或路径 |
| --- | --- |
| InfiniOps | `master` 和 `origin/master` 均为 `a95428fa225de5862c51b382ffca1eb687b4bc68`，分别通过 `git archive` 导出干净源码 |
| SDK 探针 | 实测脚本提交 `42c07efdaa64f83fe4b48d228866476993502584`，首次接收时 `git rev-parse HEAD:scripts/blas` 应为 `571b7dd824e343a2b8dc3a30d4a7681717fc0692` |
| InfiniRT | `9efe3996ead72121413e17ea9edc0832a6316e64`，CPU + MetaX，Release |
| 设备 | MetaX C550，驱动 3.3.12。基线使用物理卡 7（`0000:da:00.0`），最终探针使用空闲的物理卡 6（`0000:cb:00.0`），分别映射为逻辑卡 0 |
| SDK | MACA 3.5.3.18，`/opt/maca-3.5.3/lib/libmcblas.so`，`mcblasGetVersion` 返回 10 |
| 编译环境 | Ubuntu 24.04，mxcc 1.0.0，GCC 13.3，CMake 3.31.10，Ninja 1.11.1 |
| 测试环境 | Python 3.12.11，PyTorch 2.8.0+metax3.5.3.9，pybind11 3.1.0，libclang 18.1.1，pytest 8.4.1，pytest-xdist 3.9.0 |
| GitHub 可获取的证据 | 第 3 节的基线统计、失败分组、逐例程预查结果及探针源码。原始报告文件名仅供本机追溯，换机按第 4 节重新生成 |

## 3. 本机预查结果

首次使用旧版 InfiniRT `05865f0`，其设备枚举缺少主分支依赖的 `kKunlun`。改用第 2 节的独立 InfiniRT 安装后重新构建，未修改主分支。首次仅启用 MetaX 的 smoke 构建中，外部 C++ 用例选中了本机 cu-bridge 的 `gnu` 包装器。该轮 pytest 有 102 项通过、18 项失败、45 项跳过，其中 11 项为 C++ 用例、7 项为 `matmul` 比较失败。后续预查显式启用 CPU + MetaX，并在 shell 中设置 `CXX=/usr/bin/g++ HOST_CXX=/usr/bin/g++`。测试日志显示外部 C++ 用例仍调用了 cu-bridge 的 `gnu`。两轮 smoke 的 18 个失败用例及失败阶段相同。

### CPU + MetaX 主分支

本机使用独立 Release 构建，开启 `WITH_CPU`、`WITH_METAX` 和 `GENERATE_PYTHON_BINDINGS`，关闭自动检测及可选 Torch、Linked 后端。使用 `mxcc_wrapper.sh`、cu-bridge 头和 `libmxomp.so`。两个独立的构建目录分别启用和关闭 smoke 白名单，均完成构建、安装、导入及设备核对。执行 `python -m pytest tests -n 1 -q --tb=short --devices metax`，smoke 另加 `-m smoke`。运行时 `MACA_VISIBLE_DEVICES=7`，`OMP_NUM_THREADS=2`。

| 配置 | 通过 | 失败 | pytest 跳过 | JSON 跳过 | 退出码 | 报告文件名前缀 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| smoke | 102 | 18 | 45 | 29 | 1 | `log/cpu-smoke` |
| 无算子裁剪 | 3912 | 161 | 6225 | 6216 | 1 | `log/cpu-full` |

全部失败发生在 `call` 环节。smoke 的 18 个失败也出现在无裁剪测试中。两套 JSON 的 `cuda` 实际通过数分别为 27 和 3717，均在 C550 执行。可按 `.details.jsonl` 中的 `nodeid`、`stage` 和测试日志复查。

| 无裁剪失败分组 | 数量 | 观测现象 |
| --- | ---: | --- |
| 外部 C++ API 和编译器测试 | 11 + 1 | cu-bridge 编译命令失败或工作区测试编译时 `std::string` 类型不完整 |
| `matmul`、`convolution` | 33 + 8 | 数值对比未通过 |
| `add`、`mul`、`topk_softmax` | 36 + 39 + 12 | PyTorch `copy_` 对无符号类型报未实现 |
| 两组 Flash Attention | 16 + 1 | 参数不受所选实现支持 |
| `get_cutlass_moe_mm_data` | 4 | 未提供被测绑定 |

以上为本机原始主分支的观测结果，不在此次任务中修复，不得用作指定镜像的失败豁免清单。没有运行候选算子测试，尚不能计算新增失败差集。

### SDK 直接调用

初次在卡 7 并发跑主分支全量测试和 SDK 探针时，创建队列超时。最终探针在卡 6 单独运行，复用设备上下文，各例程独立创建句柄和流。主分支代码未参与 SDK 调用。

**本机 144 个探针用例，142 个通过，2 个数值差异，退出码 1。** 33 个入口均通过声明、链接、符号解析、设备指针模式和基本样例检查。全部 144 次调用完成流同步。报告为 `log/stage-0-final.json`，SHA-256 为 `a492312be5fbb30b1ada1fd51446e57043a99ef49fb7c2506095ed0200c3fcac`。

| 样例 | 本机实测 |
| --- | --- |
| 33 个基本用例与 33 个空输入用例 | 均符合预期。空向量归约写零，空内维的 `gemm`、`syrk`、`syr2k` 按 β 缩放目标区域 |
| 非单位正步长、单向负增量、转置值 2、单位对角、旋转标志以及零系数 | 探针中已列出的组合通过，具体参数见用例源码 |
| `gemv` 和 `gemm` 的 `m=2, lda=1` | 均返回 `MCBLAS_STATUS_INVALID_VALUE`（7），输出与保护区未变 |
| `[3, NaN, 1]` | `iamax` 和 `iamin` 分别返回 1 和 3，仅记录这一版本的观察值 |
| `nrm2([1e20, -1e20])` | 状态成功，输出 `inf`，FP64 参考约为 `1.41421359e20` |
| `nrm2([1e-30, -1e-30])` | 状态成功，输出 `0`，FP64 参考约为 `1.41421357e-30` |

两个范数差异在本机两张卡上均可复现。保持参考值和容差不变。若目标 CI 版本也有差异，先确认特殊值契约，再完成 MetaX 交接。

<details>
<summary>MACA 3.5.3 预查明细，33 个例程、144 个用例</summary>

下表取自上述报告的 `routines`。用例名对应探针的 `variant`。每项均完成同步且返回预期状态，其中两项 `invalid_lda` 返回 7，其余返回 0。数值差异单列。

| mcBLAS 入口 | 通过的用例 | 数值差异 |
| --- | --- | --- |
| `mcblasSasum` | `basic`、`strided`、`empty` | 无 |
| `mcblasSaxpy` | `basic`、`strided`、`empty`、`negative_x`、`negative_y`、`zero_alpha` | 无 |
| `mcblasScopy` | `basic`、`strided`、`empty`、`negative_x`、`negative_y` | 无 |
| `mcblasSdot` | `basic`、`strided`、`empty`、`negative_x`、`negative_y` | 无 |
| `mcblasSgbmv` | `basic`、`trans_c`、`negative`、`empty` | 无 |
| `mcblasSgemm` | `basic`、`trans_c`、`empty`、`invalid_lda`、`zero_alpha`、`zero_beta` | 无 |
| `mcblasSgemv` | `basic`、`trans_c`、`negative`、`empty`、`invalid_lda`、`zero_alpha`、`zero_beta` | 无 |
| `mcblasSger` | `basic`、`negative`、`empty`、`zero_alpha` | 无 |
| `mcblasIsamax` | `basic`、`strided`、`empty`、`nan_order` | 无 |
| `mcblasIsamin` | `basic`、`strided`、`empty`、`nan_order` | 无 |
| `mcblasSnrm2` | `basic`、`strided`、`empty` | `large`、`small` |
| `mcblasSrot` | `basic`、`strided`、`empty`、`negative_x`、`negative_y` | 无 |
| `mcblasSrotm` | `flag_-2`、`basic`、`flag_0`、`flag_1`、`strided`、`empty`、`negative_x`、`negative_y` | 无 |
| `mcblasSsbmv` | `basic`、`empty`、`negative` | 无 |
| `mcblasSscal` | `basic`、`strided`、`empty` | 无 |
| `mcblasSspmv` | `basic`、`empty`、`negative` | 无 |
| `mcblasSspr` | `basic`、`empty`、`zero_alpha`、`negative` | 无 |
| `mcblasSspr2` | `basic`、`empty`、`zero_alpha`、`negative` | 无 |
| `mcblasSswap` | `basic`、`strided`、`empty`、`negative_x`、`negative_y` | 无 |
| `mcblasSsymm` | `basic`、`empty` | 无 |
| `mcblasSsymv` | `basic`、`empty`、`negative` | 无 |
| `mcblasSsyr` | `basic`、`empty`、`zero_alpha`、`negative` | 无 |
| `mcblasSsyr2` | `basic`、`empty`、`zero_alpha`、`negative` | 无 |
| `mcblasSsyr2k` | `basic`、`trans_c`、`empty` | 无 |
| `mcblasSsyrk` | `basic`、`trans_c`、`empty` | 无 |
| `mcblasStbmv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |
| `mcblasStbsv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |
| `mcblasStpmv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |
| `mcblasStpsv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |
| `mcblasStrmm` | `empty`、`basic`、`trans_c` | 无 |
| `mcblasStrmv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |
| `mcblasStrsm` | `empty`、`basic`、`trans_c`、`zero_alpha` | 无 |
| `mcblasStrsv` | `basic`、`empty`、`unit`、`trans_c`、`negative` | 无 |

</details>

## 4. MetaX 复跑及发出条件

### 直接探测 SDK

在核对过交接提交的 InfiniOps 根目录内运行。使用 CI 分配的单卡，记录镜像摘要、驱动、`MACA_PATH`、`mxcc --version` 和实际的 SDK 版本。

```bash
export MACA_PATH=/opt/maca
export OMP_NUM_THREADS=1
PROBE=$(mktemp -d)
all_status=0
nrm2_status=0
python -B scripts/blas/probe_mcblas.py --report "$PROBE/probe.json" || all_status=$?
python -B scripts/blas/probe_mcblas.py --op nrm2 --report "$PROBE/nrm2.json" || nrm2_status=$?
printf 'all=%s\nnrm2=%s\n' "$all_status" "$nrm2_status" | tee "$PROBE/status.txt"
sha256sum "$PROBE/probe.json" "$PROBE/nrm2.json"
test "$all_status" = 0 && test "$nrm2_status" = 0
```

[探针](../../scripts/blas/probe_mcblas.py)不导入 InfiniOps。它先用 mxcc 编译链接对 SDK 入口的引用，再由子进程逐项执行。遇到崩溃或单例程超过 90 秒时记录异常，重启子进程继续余下例程。每个例程使用独立句柄、非默认流和 DEVICE 指针模式。报告保留头文件声明、导出符号、调用状态、流同步、实际输出和异常。进程退出异常时检查最后一个未完成用例并单独复现。

[向量输入](../../scripts/blas/probe_cases.py)和[矩阵输入](../../scripts/blas/matrix_cases.py)使用固定小样例，无随机种子依赖。矩阵以列主序平铺，测试数据包含步长间隙、未选三角和填充。负增量按 SDK 约定从低地址传入。探针按位检查只读输入、复制和交换，整数索引精确比较，浮点样例使用 `rtol=1e-5`、`atol=1e-5`，极小范数用 `atol=0`。索引遇 NaN 时记录实际索引并检查范围，正式约定需要目标版本实测。该小样例容差仅用于阶段 0 探针。

### 主分支复跑

以下命令在目标镜像内执行，保持仓库 [CI 配置](../../.github/ci_config.yml)的编译器和设备分配。准备好 Python 构建依赖及对应平台的 InfiniRT，记录实际提交和安装前缀。在上游版本变化后要重建同配置对照。每轮用独立安装目录，避免导入其他构建。先设置 `PLATFORM=metax` 执行，获准交接后再在 Cambricon 环境中独立执行。

```bash
set -euo pipefail
BASE=a95428fa225de5862c51b382ffca1eb687b4bc68
ROOT=$(git rev-parse --show-toplevel)
RUN=$(mktemp -d)
: "${INFINI_RT_ROOT:?Set INFINI_RT_ROOT to the installed runtime}"
export PLATFORM
case "${PLATFORM:?Set PLATFORM to metax or cambricon}" in
  metax)
    export MACA_PATH=/opt/maca HOST_CXX=/usr/bin/g++
    backend=WITH_METAX
    workers=1
    ;;
  cambricon)
    command -v cncc
    backend=WITH_CAMBRICON
    workers=4
    ;;
  *) exit 2 ;;
esac
for mode in smoke full; do (
  SRC="$RUN/$mode"
  mkdir -p "$SRC"
  git -C "$ROOT" archive "$BASE" | tar -xC "$SRC"
  cd "$SRC"
  smoke=OFF
  selection=()
  if [ "$mode" = smoke ]; then
    smoke=ON
    selection=(-m smoke)
  fi
  python -m pip install . --no-build-isolation --no-deps \
    --target "$RUN/pkg-$mode" \
    -C "cmake.define.INFINI_RT_ROOT=$INFINI_RT_ROOT" \
    -C cmake.define.AUTO_DETECT_DEVICES=OFF -C cmake.define.AUTO_DETECT_BACKENDS=OFF \
    -C "cmake.define.$backend=ON" -C cmake.define.WITH_CPU=ON \
    -C "cmake.define.INFINI_OPS_SMOKE_BUILD=$smoke" \
    >"$RUN/build-$mode.log" 2>&1
  export PYTHONPATH="$RUN/pkg-$mode"
  export INFINI_OPS_INSTALL_PREFIX="$PYTHONPATH/infini"
  python -c 'import infini.ops as ops, os, torch
p = os.environ["PLATFORM"]
if p == "cambricon":
    import torch_mlu
dev = torch.mlu if p == "cambricon" else torch.cuda
assert dev.is_available() and ops.Gemm.active_implementation_indices(p)
assert os.path.commonpath([ops.__file__, os.environ["PYTHONPATH"]]) == os.environ["PYTHONPATH"]
print(ops.__file__, torch.__version__, dev.get_device_name(0))'
  status=0
  python -m pytest tests "${selection[@]}" --devices "$PLATFORM" \
    -n "$workers" -rs --tb=short --report "$RUN/$mode.json" \
    --junitxml="$RUN/$mode.xml" >"$RUN/test-$mode.log" 2>&1 || status=$?
  printf '%s\n' "$status" >"$RUN/$mode.exit"
)
done
```

归档两个模式的构建日志、测试日志、退出码、JSON、`.details.jsonl` 和 JUnit。保留收集期跳过和报错，pytest 汇总可能与仅含测试条目的 JSON 数量不同。后续按同平台、同配置比较 `nodeid`、失败环节和原因，另外检查新增跳过和消失用例。仓库 `scripts/report/compare.py` 的算子汇总可作辅助，外部 C++ 等无算子名的用例须单独核对。

MetaX 交接前逐项核对全部 33 个例程及边界结果。目标版本的同名例程缺失、设备指针模式不支持或数值语义有争议时，附复现命令、报告和设备版本向需求方确认，不能用其他例程代替。补齐基线后记录实测提交和设备信息，随本页提交目标版本的脱敏报告摘要、原始报告校验值及复现入口。MetaX 验收通过后将状态改为“待 Cambricon 接手”，推送并核对固定链接。

## 5. Cambricon 回填

尚未接手。MetaX 通过后，由 Cambricon 验证环境在 `cambricon/pytorch:v1.25.3-torch2.1-anolisos8.8-py310` 中记录 MLU 型号、驱动、Neuware、CNRT、cncc、PyTorch 和 torch_mlu 版本，核实 `mtp_592` 编译及实际设备可用性。以 `PLATFORM=cambricon` 按第 4 节的主分支流程复跑并填入 smoke 和全量结果、退出码以及已有失败清单。

## 6. 下一阶段

只有两端完成阶段 0 后，才开始 `blas_copy`、`blas_swap`、`blas_scal`、`blas_axpy` 和生成器接入。当前没有可用于判定候选版本新增失败的双端正式基线。
