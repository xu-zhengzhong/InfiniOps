# 阶段 0 交接 · FP32 BLAS 接口、基线与库能力

## 1. 范围与结论

**待 Cambricon 接手，2026-12-16。MetaX 阶段 0 补验通过，阶段 1 尚未启动。**

目标镜像上 33 个 FP32 mcBLAS 入口均已真机调用。144 项中 142 项通过，`nrm2` 两项数值差异经需求方确认作为已知限制保留。固定 master 的 smoke 和全量基线已建立，全部 40 个已有失败均复现。详见[本轮结果与复现命令](#2026-12-16-metax-目标镜像补验)。接手方只需按第 5 节核验 Cambricon 阶段 0 环境与基线。

<details>
<summary>首次交接记录（以下为补验前的历史状态）</summary>

**待补验，2026-12-16。下一接手方为 MetaX，阶段 1 尚未启动。** 先在指定 MetaX CI 镜像补验，完成本页第 4 节后再交给 Cambricon。两端均通过后才进入阶段 1。

从 [xu-zhengzhong/InfiniOps](https://github.com/xu-zhengzhong/InfiniOps) 的 `feat/blas-fp32` 分支按 [GitHub 跨平台交接](implementation-plan.md#github-跨平台交接)接收本页，使用 `N=0`。首次接收核对下表基线和探针提交，再执行第 4 节。补验后在本页追加接收 SHA、实测 SHA、环境、证据和结论，更新状态及接手方，推送至同一分支。当前推送只交接阻塞记录。

- [接口清单](api.md)覆盖 11 个 Level 1、16 个 Level 2、6 个 Level 3 单精度实数例程。其余 10 个复数专属算子和已有算子的复数形式留待后续。
- [实施方案](implementation-plan.md)列出了各阶段准入和验收条件。当前仅新增文档和独立 SDK 探针，没有新增算子注册、修改绑定或改变已有算子。
- 指定镜像为 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`。本机没有 OCI 容器运行时，匿名读取该镜像清单返回 HTTP 401。当前 MACA 3.5.3 的结果仅供预查。当前环境也未安装 Neuware 和 `cncc`。

</details>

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

### 2026-12-16 MetaX 目标镜像补验

#### 接收版本与环境

| 项目 | 本轮记录 |
| --- | --- |
| 接收与实测 | [`6226f6b19b4775b47cc4e72e5be82e4f90177108`](https://github.com/xu-zhengzhong/InfiniOps/blob/6226f6b19b4775b47cc4e72e5be82e4f90177108/docs/blas/stage-0-handoff.md)，接收时工作区干净，`HEAD` 与远端 `feat/blas-fp32` 一致。探针提交及 `scripts/blas` 树与第 2 节相同，之后至接收提交仅改文档 |
| 基线与运行时 | InfiniOps [`a95428fa225de5862c51b382ffca1eb687b4bc68`](https://github.com/xu-zhengzhong/InfiniOps/commit/a95428fa225de5862c51b382ffca1eb687b4bc68)，已核对祖先关系。InfiniRT [`9efe3996ead72121413e17ea9edc0832a6316e64`](https://github.com/InfiniTensor/InfiniRT/commit/9efe3996ead72121413e17ea9edc0832a6316e64)，独立 Release 构建，CPU + MetaX |
| 镜像来源 | 需求方于 2026-12-16 确认使用 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`，接受镜像摘要缺失。容器内无可核对的摘要，匿名读取清单返回 HTTP 401。下列组件版本和文件校验值取自运行环境 |
| 设备与驱动 | `mx-smi` 2.2.9 枚举 8 张 MetaX C550，内核驱动 3.3.12。探针和两套基线均用物理卡 0（`0000:1a:00.0`），进程只见逻辑卡 `cuda:0`，`OMP_NUM_THREADS=1` |
| MACA 与 mcBLAS | `/opt/maca` 指向 `/opt/maca-3.2.1`。SDK、mcruntime、mcBLAS 组件均为 3.2.1.10，库为 `/opt/maca-3.2.1/lib/libmcblas.so`，33 个句柄的 `mcblasGetVersion` 均返回 10 |
| 工具链 | Ubuntu 22.04.3，mxcc 1.0.0（`03fefcc2c6`），GCC/G++ 11.4.0，CMake 3.31.10，Ninja 1.11.1.4，pip 24.3.1，scikit-build-core 1.2.0，pybind11 3.1.0，libclang 18.1.1 |
| Python 环境 | Python 3.10.10，PyTorch 2.4.0+metax3.2.1.3，NumPy 1.26.4，pytest 8.4.1，pytest-xdist 3.9.0。先用镜像 Python 探测 SDK，后用继承同一 PyTorch 的独立虚拟环境测试基线 |

#### mcBLAS 结果与需求方决定

**全量 142/144 通过，独立 `nrm2` 3/5 通过，退出码均为 1。** 两轮编译链接均成功。33 个入口均有头文件声明及导出符号，均成功创建句柄、绑定非默认流、设置并读回 DEVICE 指针模式、执行基本与空输入用例、销毁句柄。144 次调用均完成流同步，无崩溃、超时或缺项。

本轮逐项复核了第 3 节折叠表中的 33 行，例程、用例名和通过情况逐项相同。下表按本轮报告列出通过数和总数，例程名对应 [API 表](api.md) 中的 mcBLAS 入口。

| 级别 | 各入口通过数 / 用例数 |
| --- | --- |
| Level 1 | `nrm2` 3/5、`dot` 5/5、`scal` 3/3、`axpy` 6/6、`copy` 5/5、`swap` 5/5、`iamax` 4/4、`iamin` 4/4、`asum` 3/3、`rot` 5/5、`rotm` 8/8 |
| Level 2 | `gemv` 7/7、`gbmv` 4/4、`trmv` 5/5、`tbmv` 5/5、`tpmv` 5/5、`trsv` 5/5、`tbsv` 5/5、`tpsv` 5/5、`symv` 3/3、`sbmv` 3/3、`spmv` 3/3、`ger` 4/4、`syr` 4/4、`spr` 4/4、`syr2` 4/4、`spr2` 4/4 |
| Level 3 | `gemm` 6/6、`syrk` 3/3、`syr2k` 3/3、`symm` 2/2、`trmm` 3/3、`trsm` 4/4 |

- 140 项返回 0 且结果通过。另两项 `gemv`、`gemm` 的 `invalid_lda`（`m=2, lda=1`）按预期返回 7，输出和保护区不变。步长间隙、填充、只读输入、未选三角区及探针覆盖的负增量、转置值 2、单位对角、零系数、四种 `rotm` 标志均通过。
- 空向量归约与索引写零。零内维的 `gemm`、`syrk`、`syr2k` 在相应区域按 β 缩放。并列极值选择首个 1 基逻辑位置。`[3, NaN, 1]` 的 `iamax`、`iamin` 分别返回 1、3，探针只断言索引范围。
- 其余两项为 `mcblasSnrm2` 数值差异。全量和独立复测的五条记录逐字段一致，均返回 0 且同步成功。`basic` 和 `strided` 均为 `4.4721360206604`，`empty` 为 0。

| 固定输入（`n=2, incx=1`） | FP32 输入转 FP64 后求范数 | 两轮实测 | 相对误差 |
| --- | ---: | ---: | ---: |
| `[1e20, -1e20]` | `1.4142135907151756e20` | `inf` | `inf` |
| `[1e-30, -1e-30]` | `1.4142135668576749e-30` | `0` | `1` |

两项真值均在 FP32 可表示范围内。若直接按 FP32 平方，中间值约为 `1e40` 和 `1e-60`，分别会溢出及下溢为零。现象与此相符，未核实库内部算法。保留 `rtol=1e-5`、常规 `atol=1e-5`、极小范数 `atol=0` 及原始失败记录。

**2026-12-16 需求方决定。** 接受上表两个输入在本目标 mcBLAS 上的实测行为为已知限制，其他条件满足后可交接。决定只适用于这两项，不扩展到其他输入、SDK 或平台。未修改数学参考、探针、接口或容差。

#### 固定 master 基线

首次构建 smoke 时，`deepseek_moe/kernel.cuh:21` 找不到 `cuda_bf16.h`。临时脚本在运行中更新，未完整保留该轮日志，已用另一份干净源码和原参数独立复现同一编译错误（`baseline/recheck/build-smoke.log`，退出码 1）。SDK 的头文件实际位于 `tools/cu-bridge/include`。正式两轮都显式指定该目录及 `libmxomp.so`，未改源码。nlohmann/json 使用与基线 CMake 校验值一致的 3.12.0 归档。

两轮都用 `git archive` 导出固定提交，分别以 `mxcc_wrapper.sh` 构建 Release，启用 CPU、MetaX 和 Python 绑定，关闭自动检测、Torch 和 Linked 后端。smoke 使用标准裁剪，full 关闭裁剪且算子名单为空。构建、安装、导入均成功。两轮测试均为 `--devices metax -n 1`，沿用测试种子规则（默认按测试路径的 SHA-256 模 2³² 设置 Python 和 PyTorch 种子，个别测试另行设种）。

- 本机归档根目录 `R=/tmp/infiniops-blas-stage0.vwNYihlK`，`INFINI_RT_ROOT=$R/rt/prefix`。核对 `ops.__file__` 和进程加载映射，扩展、`libinfiniops.so` 和 `libinfinirt.so` 均来自各自的 `$R/baseline/pkg-{smoke,full}/infini`。两份 InfiniRT 的 SHA-256 与独立安装一致。实际加载 MACA 的 `libmcblas.so`、`libmcruntime.so`、`libmcdnn.so` 及 `mxgpu_llvm/lib/libmxomp.so`。
- 逐个查询已安装算子的 `active_implementation_indices`，`metax` 与 `cuda` 完全一致。smoke 13 个类中 12 个启用槽位 0，`Cast` 无 MetaX 实现。full 68 个类中 62 个启用槽位 0，另有 `RowL2Normalize`、`SeparateTableRope`、`TopKTopPSampleInfinilm`、`TopKTopPSampler`、`TopKTopPSamplingFromLogits` 与 `Cast` 无 MetaX 槽位。两轮 `Gemm` 均为 `[0]`。

| 配置 | pytest 条目数¹ | 通过 | 失败 | 错误 | pytest 跳过 | JSON 跳过 | 退出码 | C550 上 `cuda` 条目通过 / 失败 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke | 149 | 109 | 11 | 0 | 45 | 29 | 1 | 34 / 0 |
| 无裁剪 | 10289 | 4033 | 40 | 0 | 6225 | 6216 | 1 | 3837 / 25 |
| 无裁剪失败项复跑 | 40 | 0 | 40 | 0 | 0 | 0 | 1 | 0 / 25 |

¹ 条目数取 xdist 收集结果。pytest 另计收集期跳过的模块（smoke 16 个、全量 9 个），JUnit 分别记 165 和 10298 项。JSON 跳过由 setup 和 call 两阶段组成，分别为 23 + 6 和 5901 + 315。全量有 5762 项因缺少对应包装而跳过。全量仅有一条 `conv1d` 的 PyTorch `padding='same'` 警告。无收集错误、进程崩溃或超时。

两套基线有 147 个完全相同的 `nodeid`，结果均一致。仅在 smoke 中出现的两条 `fused_add_rms_norm`（`shape2`、`shape4`）因裁剪跳过，full 对应 ID 加入实现槽位 0，均通过。全量中的两条显式 CPU 用例均跳过。未带设备参数的测试分别通过 75 和 196 项，未计入 C550 通过数。

**已有失败。** 所有失败都发生在 `call`。smoke 的 11 项在 full 中原样复现。再用 full 安装包按 40 个失败 `nodeid` 单独复跑，40 项的失败环节和原因均复现。此处只登记固定 master 的结果。阶段 0 没有候选算子，候选版新增失败差集不适用。

| 失败分组 | smoke / full | 现象及定位 |
| --- | ---: | --- |
| 外部 C++ API | 11 / 11 | `tests/conftest.py` 导入 `torch.utils.benchmark` 时，厂商 `torch.utils.cpp_extension` 将 `CXX` 设为 cu-bridge 的 `gnu`，尽管 `HOST_CXX=/usr/bin/g++`。1 项 CMake 试编译找不到 `gnu_wrapper`，7 项因未使用 `-Xdevice -D__CUDA_ARCH__=800`、3 项因仅检查语法时未使用链接参数而触发 `-Werror` |
| `convolution` | 0 / 8 | 一维、二维、三维、分组二维各含有偏置和无偏置两种输入。与 `torch.convolution` 比较时 `torch.allclose` 失败（`rtol=1e-5`、`atol=1e-8`），未定位底层数值差异来源 |
| 两组 Flash Attention | 0 / 17 | 16 个变长预填充用例和 1 个分页 KV 缓存用例在槽位 0 被拒绝。测试头维为 64 或 128，MetaX 原生 MLA 实现要求 Q 末维 576、V 末维 512。记录为参数拒绝，未计为设备内核成功执行 |
| `get_cutlass_moe_mm_data` | 0 / 4 | 该配置未导出所测函数和类。1 项绑定存在性断言失败，3 项在查询 NVIDIA 实现前访问缺失的类时抛出 `AttributeError` |

<details>
<summary>固定 master 的 40 个失败 nodeid（均为 call，均已复现）</summary>

`tests/test_cpp_api.py` 下的 11 项同时出现在 smoke 和 full，其他 29 项只在 full 中失败。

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
<summary>C550 上有非跳过 call 记录的算子及实现槽位</summary>

只计控制进程合并后的 `.details.jsonl` 中 `torch_device=cuda` 且 `stage=call` 的通过和失败条目。计数单位为测试条目，同一条目可能多次调用，也可能在参数校验时失败。下表“未标”表示测试未显式参数化槽位，所列算子查询到的 MetaX 活跃槽位均为 `[0]`。“—”表示该配置无对应非跳过记录。

| 报告算子 | 测试槽位 | smoke 通过 / 失败 | full 通过 / 失败 |
| --- | --- | ---: | ---: |
| `add` | 0 | 3 / 0 | 133 / 0 |
| `add_rms_norm` | 0 | — | 120 / 0 |
| `argmax` | 0 | — | 4 / 0 |
| `cat` | 未标 | 2 / 0 | 30 / 0 |
| `causal_softmax` | 未标 | 2 / 0 | 18 / 0 |
| `causal_softmax_infinilm` | 未标 | 2 / 0 | 18 / 0 |
| `chunk_gated_delta_rule` | 未标 | — | 8 / 0 |
| `conv1d` | 未标 | — | 12 / 0 |
| `conv2d` | 未标 | — | 18 / 0 |
| `conv3d` | 未标 | — | 12 / 0 |
| `conv_infinilm` | 未标 | — | 30 / 0 |
| `convolution` | 未标 | — | 0 / 8 |
| `copy` | 未标 | — | 42 / 0 |
| `deepseek_moe` | 未标 | — | 3 / 0 |
| `embedding` | 0 | — | 63 / 0 |
| `fill` | 未标 | — | 54 / 0 |
| `flash_attn_varlen_func` | 0 | — | 0 / 16 |
| `flash_attn_with_kvcache` | 0 | — | 0 / 1 |
| `fused_add_rms_norm` | 0 | — | 434 / 0 |
| `gelu` | 0 | — | 56 / 0 |
| `gelu_infinilm` | 未标 | — | 64 / 0 |
| `gelutanh_infinilm` | 未标 | — | 64 / 0 |
| `gemm` | 0 | 2 / 0 | 1500 / 0 |
| `kv_caching_infinilm` | 未标 | — | 42 / 0 |
| `linear` | 未标 | 2 / 0 | 72 / 0 |
| `matmul` | 未标 | 7 / 0 | 39 / 0 |
| `moe_fused_dense` | 未标 | — | 2 / 0 |
| `mul` | 未标 | 5 / 0 | 183 / 0 |
| `paged_attention_infinilm` | 0 | — | 12 / 0 |
| `paged_attention_prefill_infinilm` | 0 | — | 24 / 0 |
| `paged_caching_infinilm` | 未标 | — | 30 / 0 |
| `per_tensor_quant_i8` | 未标 | — | 9 / 0 |
| `random_sample_infinilm` | 未标 | — | 18 / 0 |
| `rearrange_infinilm` | 未标 | — | 24 / 0 |
| `recurrent_gated_delta_rule` | 未标 | — | 8 / 0 |
| `relu` | 0 | 3 / 0 | 47 / 0 |
| `relu_infinilm` | 未标 | — | 30 / 0 |
| `reshape_and_cache_flash` | 0 | — | 33 / 0 |
| `rms_norm` | 0 | 2 / 0 | 37 / 0 |
| `rotary_embedding` | 0 | — | 24 / 0 |
| `rotary_embedding_infinilm` | 未标 | — | 57 / 0 |
| `sigmoid` | 0 | — | 18 / 0 |
| `sigmoid_infinilm` | 未标 | — | 45 / 0 |
| `silu` | 0 | — | 24 / 0 |
| `silu_and_mul` | 0 | 2 / 0 | 25 / 0 |
| `silu_and_mul_infinilm` | 未标 | — | 18 / 0 |
| `softmax` | 0 | — | 12 / 0 |
| `softmax_infinilm` | 未标 | — | 36 / 0 |
| `swiglu` | 0 | 2 / 0 | 24 / 0 |
| `topk_softmax` | 未标 | — | 45 / 0 |
| `topksoftmax_infinilm` | 未标 | — | 18 / 0 |
| `tril` | 未标 | — | 45 / 0 |
| `triu` | 未标 | — | 45 / 0 |
| `zeros_infinilm` | 未标 | — | 108 / 0 |

smoke 显式槽位 0 通过 14 项，未标槽位通过 20 项。full 显式槽位 0 通过 2590 项、失败 17 项，未标槽位通过 1247 项、失败 8 项。槽位 8 的 21 条记录全部跳过。跳过占位项不计入执行数。

full 的 62 个 MetaX 活跃类中，51 个有同名通过记录，3 个仅有同名失败。其余 8 个中，`PerTensorDequantI8` 由 `per_tensor_quant_i8` 的 3 个往返用例间接验证，`CausalConv1d`、`FusedGatedDeltaNetGating`、`LayerNorm`、`MambaSelectiveScan`、`Mrope`、`Sum`、`Take` 无同名独立通过记录。以上为原主分支的覆盖情况，33 个 mcBLAS 入口的证据来自独立探针。

</details>

<details>
<summary>归档索引与 SHA-256</summary>

本机目录按上文的 `R` 定位。探针保存于 `probe/`，环境和依赖构建记录在 `meta/`、`logs/`。测试归档在 `baseline/`，每套包含 `build-<模式>.log`、`build-<模式>.exit`、`check-<模式>.log`、`<模式>.slots.json`、`test-<模式>.log`、`<模式>.exit`、JSON、合并明细、文本摘要及 JUnit。复跑沿用 full 构建，测试报告前缀为 `retest`。原始文件留在本机，在 `$R` 下用 `sha256sum -c SHA256SUMS` 核对。GitHub 提供本页脱敏摘要和复现命令。

```text
6803e5ef067561a3bce9dd90ac9e7ca95a7a312eedb9807873c3b97c0b5e21fe  /opt/maca/include/mcblas/mcblas.h
42ac4e18894ac6611286e00a2397ce43ad381174adec73aba2709c76eb41eb21  /opt/maca/lib/libmcblas.so
12f123b7a35ba4541734f51cc2c7b44a278dbbec0838553ec81d9e43e090469d  /opt/maca/lib/libmcruntime.so
32accbf23a88e75f68ad3d18f24769461d72b0e7d6d64a41cc633396f71674ab  rt/prefix/lib/libinfinirt.so
6fcee8a931de06ee66651df7158dc16441b910ff063eb60a206c5e5e6007774a  probe/probe.json
89afdf22b599fcc6dc1c39a5834d1aea820a492800d0323c7ce48d8fb9211815  probe/nrm2.json
5b03df587e25132a245289ef9a01c0ca462ff2a12db56d4498e0a61a7da9b213  baseline/smoke.json
0bd19f496af3f3553f91b853db3434dbe416364acf43df9949a8bf537827e6e1  baseline/smoke.details.jsonl
8f9541cd5fd906b0780a85310113f7dc65069a290f718932ed53440ff5d1391b  baseline/smoke.xml
6d6627785b4c4a73e259362d4e0ed8abe504f3c6c1bfad029053dc82039602f2  baseline/full.json
139ffa2372f553a3f06127d9cedf97fa45302bc3c25278a113d35d4c8136e256  baseline/full.details.jsonl
e857b8386293e99dba10bbaba8ef6e294f81bcc0d6c7c802bd7a40f809a62ee4  baseline/full.xml
f9ea551c8f3297fd8aecf5d0990a308e763451e0688ecef50c2dad51389494e4  baseline/retest.json
4da61080ebcaf5e380446f1f7360e4d7a1ff520b7b54e80d1babed4bcd54bb5f  baseline/retest.details.jsonl
a9459795f06772f41f4d8f08ed3fee9ede8b214197c2c9f4193c8f40286b3870  baseline/retest.xml
59fbe32af773f5cf010d34c38f4316d9ff72d7ac9cf18282e031099fb1e94329  SHA256SUMS
```

</details>

<details>
<summary>复现本轮 MetaX 探针、构建和测试</summary>

从上表接收提交的干净仓库根目录运行。分配其他卡时同步替换两个可见设备变量，先核实物理卡号。依次运行全部探针、单独的 `nrm2`、smoke 和全量测试。本轮两次探针均未满足上方通用命令的零退出码检查。复跑时须检查两个 JSON，确认失败仅限已批准的两个 `nrm2` 输入，其他差异仍须单独确认。

```bash
set -euo pipefail
BASE=a95428fa225de5862c51b382ffca1eb687b4bc68
RT=9efe3996ead72121413e17ea9edc0832a6316e64
test "$(git rev-parse HEAD:scripts/blas)" = 571b7dd824e343a2b8dc3a30d4a7681717fc0692
R=$(mktemp -d)
RUN="$R/baseline"
PROBE="$R/probe"
mkdir -p "$PROBE" "$RUN" "$R/rt" "$R/dep/json"
export MACA_PATH=/opt/maca MACA_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
mx-smi
mxcc --version
cat "$MACA_PATH/Version.txt"
grep -E '^(mcblas|mcruntime):' "$MACA_PATH/.version.txt"
python -B -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.cuda.get_device_properties(0))'
for op in probe nrm2; do
  args=()
  if [ "$op" = nrm2 ]; then args=(--op nrm2); fi
  rc=0
  python -B scripts/blas/probe_mcblas.py "${args[@]}" --report "$PROBE/$op.json" \
    >"$PROBE/$op.log" 2>&1 || rc=$?
  printf '%s=%s\n' "$op" "$rc" | tee -a "$PROBE/status.txt"
done
sha256sum "$PROBE/"*.json

python -m venv --system-site-packages "$R/venv"
source "$R/venv/bin/activate"
python -m pip install --index-url https://pypi.org/simple pip==24.3.1 \
  scikit-build-core==1.2.0 cmake==3.31.10 pybind11==3.1.0 libclang==18.1.1 \
  pytest-xdist==3.9.0 packaging pyyaml jinja2
export PLATFORM=metax HOST_CXX=/usr/bin/g++ INFINI_RT_ROOT="$R/rt/prefix"
git clone --no-checkout --depth 1 https://github.com/InfiniTensor/InfiniRT.git "$R/rt/src"
git -C "$R/rt/src" cat-file -e "$RT^{commit}" || git -C "$R/rt/src" fetch --depth 1 origin "$RT"
git -C "$R/rt/src" checkout --detach "$RT"
cmake -S "$R/rt/src" -B "$R/rt/build" -G Ninja -DWITH_CPU=ON -DWITH_METAX=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_RT_ROOT"
cmake --build "$R/rt/build" -j24
cmake --install "$R/rt/build"

# The run used a local copy of this exact archive.
curl -fL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o "$R/dep/json.tar.xz"
echo "42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa  $R/dep/json.tar.xz" | sha256sum -c
tar -xf "$R/dep/json.tar.xz" --strip-components=1 -C "$R/dep/json"
unset INFINI_OPS_OPS INFINI_OPS_TORCH_OPS CMAKE_ARGS SKBUILD_CMAKE_DEFINE PYTHONPATH
export CMAKE_BUILD_PARALLEL_LEVEL=48
for mode in smoke full; do (
  mkdir "$RUN/$mode"
  git archive "$BASE" | tar -xC "$RUN/$mode"
  cd "$RUN/$mode"
  smoke=OFF
  sel=()
  if [ "$mode" = smoke ]; then smoke=ON; sel=(-m smoke); fi
  rc=0
  python -m pip install . --no-build-isolation --no-deps --no-index --no-cache-dir -v \
    --target "$RUN/pkg-$mode" -C "build-dir=$RUN/build-$mode" \
    -C "cmake.define.INFINI_RT_ROOT=$INFINI_RT_ROOT" \
    -C cmake.define.AUTO_DETECT_DEVICES=OFF -C cmake.define.AUTO_DETECT_BACKENDS=OFF \
    -C cmake.define.WITH_CPU=ON -C cmake.define.WITH_METAX=ON \
    -C "cmake.define.INFINI_OPS_SMOKE_BUILD=$smoke" \
    -C "cmake.define.CMAKE_CXX_FLAGS=-I$MACA_PATH/tools/cu-bridge/include" \
    -C cmake.define.OpenMP_CXX_LIB_NAMES=mxomp \
    -C "cmake.define.OpenMP_mxomp_LIBRARY=$MACA_PATH/mxgpu_llvm/lib/libmxomp.so" \
    -C "cmake.define.FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$R/dep/json" \
    >"$RUN/build-$mode.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/build-$mode.exit"
  test "$rc" = 0
  export PYTHONPATH="$RUN/pkg-$mode" INFINI_OPS_INSTALL_PREFIX="$RUN/pkg-$mode/infini"
  export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH"
  python -B - "$RUN/$mode.slots.json" <<'PY' | tee "$RUN/check-$mode.log"
import hashlib, json, os, sys
from pathlib import Path
import infini.ops as ops
import torch
assert Path(ops.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(ops.__file__, torch.__version__, torch.cuda.get_device_properties(0))
slots = {k: {p: list(c.active_implementation_indices(p)) for p in ("metax", "cuda", "cpu")}
         for k, c in vars(ops).items() if isinstance(c, type) and hasattr(c, "active_implementation_indices")}
assert slots["Gemm"]["metax"] and all(v["metax"] == v["cuda"] for v in slots.values())
Path(sys.argv[1]).write_text(json.dumps(slots, sort_keys=True, indent=2) + "\n")
libs = {Path(s.split()[-1]) for s in Path("/proc/self/maps").read_text().splitlines()
        if any(k in s for k in ("libinfini", "libmcblas", "libmcruntime", "libmcdnn", "libmxomp"))}
print(*sorted(libs), sep="\n")
prefix = Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert {prefix / "libinfiniops.so", prefix / "libinfinirt.so"} <= libs
rt = (prefix / "libinfinirt.so").read_bytes()
assert rt == (Path(os.environ["INFINI_RT_ROOT"]) / "lib/libinfinirt.so").read_bytes()
print(hashlib.sha256(rt).hexdigest())
PY
  python -m pytest tests "${sel[@]}" --devices metax -n 1 -rs --tb=short \
    --report "$RUN/$mode.json" --junitxml="$RUN/$mode.xml" \
    >"$RUN/test-$mode.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/$mode.exit"
  sha256sum "$RUN/$mode".{json,details.jsonl,xml}
); done
```

接上面的环境复跑全量失败项。对比时按 `nodeid` 和 `stage` 对齐，用日志和 JUnit 复核原因。运行标识、路径和耗时会改变，复跑文件的校验值也会变化。

```bash
(
  cd "$RUN/full"
  export PYTHONPATH="$RUN/pkg-full" INFINI_OPS_INSTALL_PREFIX="$RUN/pkg-full/infini"
  export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH"
  python - "$RUN/full.details.jsonl" <<'PY' >"$RUN/retest.ids"
import json, sys
with open(sys.argv[1]) as src:
    for row in map(json.loads, src):
        if row["outcome"] == "failed":
            print(row["nodeid"])
PY
  mapfile -t ids <"$RUN/retest.ids"
  if (( ${#ids[@]} )); then
    rc=0
    python -m pytest "${ids[@]}" --devices metax -n 1 -rs --tb=short \
      --report "$RUN/retest.json" --junitxml="$RUN/retest.xml" \
      >"$RUN/test-retest.log" 2>&1 || rc=$?
    echo "$rc" >"$RUN/retest.exit"
    python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
def failed(name):
    with (Path(sys.argv[1]) / (name + ".details.jsonl")).open() as src:
        return {(r["nodeid"], r["stage"]) for r in map(json.loads, src) if r["outcome"] == "failed"}
smoke, full, retest = map(failed, ("smoke", "full", "retest"))
print(len(smoke & full), sorted(smoke - full), sorted(full ^ retest))
PY
  fi
)
```

</details>

#### MetaX 发出结论

**阶段 0 MetaX 验收通过，待 Cambricon 接手。** 已核对 33 个同名入口、全部固定样例、两项已确认限制及同配置回归基线。本轮只更新交接文档。接收方使用推送后核对的本页固定链接，按[换机接收](implementation-plan.md#换机接收)设置 `N=0`，以本轮文档提交为 `HANDOFF`、`6226f6b19b4775b47cc4e72e5be82e4f90177108` 为 `TESTED`，核对差异仅为本页后再回填。后续如发现影响约定或证据的新问题，转回 MetaX 补验。

## 5. Cambricon 回填

待 Cambricon 接手。仅核验阶段 0 环境及基线，在 `cambricon/pytorch:v1.25.3-torch2.1-anolisos8.8-py310` 中记录 MLU 型号、驱动、Neuware、CNRT、cncc、PyTorch 和 torch_mlu 版本，核实 `mtp_592` 编译及实际设备可用性。以 `PLATFORM=cambricon` 按第 4 节的主分支流程复跑并填入 smoke 和全量结果、退出码以及已有失败清单。

## 6. 下一阶段

只有两端完成阶段 0 后，才开始 `blas_copy`、`blas_swap`、`blas_scal`、`blas_axpy` 和生成器接入。MetaX 基线已建立，Cambricon 基线待回填。当前仍未满足阶段 1 准入条件。
