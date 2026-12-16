# 阶段 0 交接 · FP32 BLAS 接口、基线与库能力

## 1. 范围与结论

**通过，2026-12-16。阶段 0 双端验收完成，下一接手方为 MetaX，等待阶段 1 启动。**

MetaX 的 33 个 FP32 入口已真机验证，保留第 4 节的两项 `nrm2` 已知限制。Cambricon 已验证 `mtp_592` 编译、MLU590-M9C 真机执行和固定 master 的标准 smoke。补齐外部 C++ 搜索路径后，100 项通过、1 项失败，15 个 MLU 调用条目全部通过。另有一个已确认的收集问题。

**Cambricon 无裁剪构建两次均因 CNNL Extra 缺少工作区查询接口 v3 失败，全量 pytest 未执行。** 需求方确认本轮仅记录该问题，不阻塞阶段 0。详见[第 5 节的决定与复现命令](#5-cambricon-回填)。

<details>
<summary>MetaX 发出时的状态（Cambricon 补验前）</summary>

**待 Cambricon 接手，2026-12-16。MetaX 阶段 0 补验通过，阶段 1 尚未启动。**

目标镜像上 33 个 FP32 mcBLAS 入口均已真机调用。144 项中 142 项通过，`nrm2` 两项数值差异经需求方确认作为已知限制保留。固定 master 的 smoke 和全量基线已建立，全部 40 个已有失败均复现。详见[本轮结果与复现命令](#2026-12-16-metax-目标镜像补验)。接手方只需按第 5 节核验 Cambricon 阶段 0 环境与基线。

</details>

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

### 2026-12-16 Cambricon 接收与环境

| 项目 | 本轮记录 |
| --- | --- |
| 接收提交 | [`228f45bb5402c098f8ef6a6b4b7c6c68730480c5`](https://github.com/xu-zhengzhong/InfiniOps/blob/228f45bb5402c098f8ef6a6b4b7c6c68730480c5/docs/blas/stage-0-handoff.md)，接收时工作区干净，`HEAD`、`origin/feat/blas-fp32` 与 GitHub 分支一致 |
| 实测源码 | [固定 master `a95428fa225de5862c51b382ffca1eb687b4bc68`](https://github.com/xu-zhengzhong/InfiniOps/commit/a95428fa225de5862c51b382ffca1eb687b4bc68)，接收时与远端 master 一致。smoke、full 和 full 独立复现均从该提交单独导出 |
| InfiniRT | [`9efe3996ead72121413e17ea9edc0832a6316e64`](https://github.com/InfiniTensor/InfiniRT/commit/9efe3996ead72121413e17ea9edc0832a6316e64)，Release，CPU + Cambricon，安装到 `$R/rt/prefix` |
| 镜像与系统 | 需求方于 2026-12-16 确认使用 `cambricon/pytorch:v1.25.3-torch2.1-anolisos8.8-py310`，接受缺少镜像摘要，以第 5 节组件校验值辅助核对。Anolis OS 8.8，aarch64 |
| 硬件与驱动 | `cnmon` 5.10.35 枚举 8 张 MLU590-M9C，每卡 39761 MiB，固件 1.5.0。CNRT 查询驱动 5.10.35，`MLU_VISIBLE_DEVICES=1` 时仅见 `mlu:0`，PCI `0000:14:00.0` 对应物理卡 1 |
| SDK | `NEUWARE_HOME=/usr/local/neuware`，Neuware 4.1.2，cncc 5.1.2（Clang 11.1.0），CNRT 7.1.1，CNNL 2.0.3，CNNL Extra 2.1.0，CNPAPI 4.1.1 |
| 构建工具 | GCC/G++ 11.4.0，CMake 3.28.1，Ninja 1.11.1.4（Python 包），pip 24.3.1，scikit-build-core 1.2.0，pybind11 3.1.0，libclang 18.1.1，nlohmann/json 3.12.0 |
| 测试环境 | Python 3.10.14，PyTorch 2.1.0，torch_mlu 包版本 `1.25.3+torch2.1.0`（模块 `__version__` 为 `1.25.3-torch2.1.0`），NumPy 1.26.4，pytest 8.4.1，pytest-xdist 3.9.0，`OMP_NUM_THREADS=1` |
| 安装与加载 | 本机 `R=/tmp/infiniops-cambricon-stage0.scIJ48TV`。smoke 的 Python 扩展、`libinfiniops.so`、`libinfinirt.so` 均从 `$R/baseline/pkg-smoke/infini` 加载，后者与独立安装逐字节相同。进程映射中的 CNRT、CNNL、CNNL Extra、CNPAPI 和 `libcndrv.so.3.1.2` 均来自 `$NEUWARE_HOME/lib64`。full 未生成安装包 |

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

### 2026-12-16 Cambricon 固定 master 基线

两种配置均为 Release，仅启用 CPU、Cambricon 和 Python 绑定，关闭自动检测、Torch 和 Linked 后端。smoke 使用标准选集，full 关闭裁剪且未传入任何算子名单。下表按各轮原始退出码记录。本阶段未注册 BLAS 算子，候选版本和新增失败差集均不适用。

| 配置与报告前缀 | 选中条目 | 通过 | 失败 | 收集错误 | pytest / JSON 跳过 | MLU 通过 / 失败 | 退出码 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke 构建、安装、设备核验 | — | — | — | — | — | — | 构建安装 0，核验 0 |
| 首次 `smoke` | 149 | 91 | 10 | 4 | 64 / 48 | 15 / 0 | 1 |
| 首次失败项 `retest-smoke` | 10 | 0 | 10 | 0 | 0 / 0 | 0 / 0 | 1 |
| 补齐搜索路径 `smoke-sdk`（采用） | 149 | 100 | 1 | 4 | 64 / 48 | 15 / 0 | 1 |
| 最终失败项 `retest-smoke-sdk` | 1 | 0 | 1 | 0 | 0 / 0 | 0 / 0 | 1 |
| full 构建及独立复现 | 未收集 | — | — | — | — | 未运行 | 两次构建均为 1 |

**收集与覆盖。** 两次标准 smoke 的 4 个 worker 各报告一次相同的 `tests/test_topk_softmax.py:14` 收集错误。PyTorch 2.1.0 无 `torch.uint32`，模块在参数化时抛出 `AttributeError`，未进入 MLU 跳过判断。单进程收集和单模块复现均退出 2。两轮 JUnit 的 `tests=169`，同一收集节点下合并了 4 个 `error`，共 166 个 `testcase`。pytest 另计 16 个收集期跳过模块，明细中的 48 项跳过为 setup 40 项、call 8 项。独立收集的 149 个 smoke `nodeid` 与两轮合并明细逐项一致，无缺项、重复、意外新增跳过、进程崩溃或超时，无需追加继续收集模式。

**2026-12-16 收集错误的初始判定。** 需求方确认，仅上述 `torch.uint32` 收集错误可按固定 master 已有问题登记，前提是两套测试的其余可收集用例完整执行且其他证据齐全。随后对 full 构建失败的单独决定见[第 5 节](#5-cambricon-回填)。

**设备执行。** 两轮 smoke 共用同一安装包，查询到的 13 个类在 `cambricon` 和 `mlu` 下的活跃槽位逐类一致。下表取控制进程合并明细中 `torch_device=mlu`、`stage=call` 的非跳过条目，按单轮计。最终另有 85 个未标设备的通过条目。无实现的占位项不计入 MLU 执行数。

| 算子 | 活跃槽位 | 测试槽位 | 通过 / 失败 |
| --- | --- | --- | ---: |
| `add` | 0 | 0 | 3 / 0 |
| `gemm` | 0 | 0 | 2 / 0 |
| `mul` | 0 | 未标 | 3 / 0 |
| `relu` | 0 | 0 | 3 / 0 |
| `rms_norm` | 0 | 0 | 2 / 0 |
| `silu_and_mul` | 0 | 0 | 2 / 0 |

`Cast`、`Cat`、`CausalSoftmax`、`CausalSoftmaxInfinilm`、`Linear`、`Matmul` 和 `Swiglu` 无 Cambricon 活跃槽位。实际使用的 smoke 包另行调用已有 FP32 ReLU，跟踪记录为 `Relu / cambricon / 0`。向当前 MLU 队列提交 `[-3, 0, 2, 4]`，同步后从 `mlu:0` 回读 `[0, 0, 2, 4]`，精确匹配。该检查独立于 pytest 计数。

**外部 C++ 用例。** 首次的 10 项失败均在 call 环节，单独复跑全部复现。外部 `c++` 编译器包含 InfiniRT 的 Cambricon 头时找不到 `cnrt.h`。复用同一安装包，仅为测试进程设置 Neuware 的 `CPLUS_INCLUDE_PATH` 和 `LIBRARY_PATH`，9 项恢复通过。剩余 1 项的错误原因改变，按新环境单独复跑仍失败。

<details>
<summary>首次 10 个失败 nodeid 及最终保留项</summary>

首行是最终保留项。其 C++ 代码调用 `infini::ops::Abs`，本配置生成器已提示 `abs`、`clamp`、`exp` 不可用，编译时报告 `Abs` 未声明。同时，测试自定义的 `ConfiglessSelection` 在 `operator.h:394,407` 实例化时报告 `OperatorFactory` 类型不完整。失败发生于编译，未执行该用例的二进制。

```text
tests/test_cpp_api.py::test_cpp_configless_calls_use_first_active_implementation
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/clamp.h]
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/moe_sum.h]
tests/test_cpp_api.py::test_cpp_base_headers_compile_with_metadata_views[base/scaled_dot_product_attention.h]
tests/test_cpp_api.py::test_cpp_operator_call_trace_is_json
tests/test_cpp_api.py::test_cpp_polymorphic_context_smoke
tests/test_cpp_api.py::test_cpp_returning_call_smoke
tests/test_cpp_api.py::test_cpp_rms_norm_validation_in_release
tests/test_cpp_api.py::test_tuning_cache_round_trip
tests/test_cpp_api.py::test_tuning_disabled_by_default
```

</details>

**全量构建失败（已确认不阻塞本轮）。** smoke 和两次独立的 full 构建均已用 `cncc --bang-mlu-arch=mtp_592` 编译全部 15 个既有 `.mlu` 文件。smoke 的链接命令包含全部 15 个目标文件。full 在主机编译 `operator_call_instantiations_1.cc` 时于 [Flash Attention 启动器第 157 行](https://github.com/xu-zhengzhong/InfiniOps/blob/a95428fa225de5862c51b382ffca1eb687b4bc68/src/native/cambricon/ops/flash_attn_varlen_func/kernel.h#L157)引用了未声明的 `cnnlGetFlashAttentionForwardWorkspaceSize_v3`。安装包 `cnnlextra-2.1.0-1.an8.aarch64` 的 `cnnl_extra.h:11478` 和 `libcnnl_extra.so.2.1.0` 均只提供该查询的 v2。第二次干净构建在相同位置报同一错误。full 尚未完成链接、安装、加载、收集及设备测试，不能推断其用例通过率。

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

### 2026-12-16 验收与需求方决定

**Cambricon 阶段 0 通过。** 已核对固定基线、MetaX 实测提交 `6226f6b19b4775b47cc4e72e5be82e4f90177108` 和接收提交的祖先关系。MetaX 实测后仅本页有变化，探针树仍为 `571b7dd824e343a2b8dc3a30d4a7681717fc0692`。接收时第 4 节已确认的 33 个入口、142/144、两项 `nrm2` 限制和 40 个 master 失败记录完整。本轮只补验环境和固定 master，未修改源码、测试、接口、容差或生成器，未开发 BLAS 或 BANG C 实现。

需求方先确认镜像来源及摘要缺失的处理方式，并允许按第 3 节所述条件保留 `torch.uint32` 收集错误。后续两次无裁剪构建均在同一处失败，需求方于 2026-12-16 对此明确决定“**不阻塞只记录**”。本轮据此保留 full 构建失败及其后的测试缺口，按已完整执行的 smoke、真机核验和固定 master 失败复现证据验收。未替换 CNNL Extra 接口、屏蔽模块或使用裁剪构建代替 full。

**尚缺的对照。** 当前可以按 `smoke-sdk` 复核 smoke 回归。full 只有编译失败记录，尚无用例级失败集合可作差集。Cambricon 负责人取得与环境兼容、同时声明和导出 `cnnlGetFlashAttentionForwardWorkspaceSize_v3` 的头文件和动态库后，记录变更的组件版本及校验值，按下方命令从固定 master 重建受影响的对照。任何需要改动主分支代码、接口或测试预期的处理方式另行确认。

<details>
<summary>复现 Cambricon 环境、构建、真机检查、测试及失败项</summary>

从已核对的交接分支根目录在指定镜像内执行。进程须能访问 MLU，沙箱内曾报 `CN_ERROR_NO_DEVICE`，以下真机记录均来自可访问硬件的进程。按实际分配替换物理卡号，先用 `cnmon` 和 CNRT 核对 PCI 地址。沿用测试按模块和用例路径的 SHA-256 模 2³² 设置 Python 和 PyTorch 种子以及各用例原始容差。

```bash
set -euo pipefail
BASE=a95428fa225de5862c51b382ffca1eb687b4bc68
RT=9efe3996ead72121413e17ea9edc0832a6316e64
ROOT=$(git rev-parse --show-toplevel)
R=$(mktemp -d)
RUN="$R/baseline"
mkdir -p "$RUN" "$R/rt" "$R/dep/json" "$R/recheck"
export NEUWARE_HOME=/usr/local/neuware MLU_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
export PLATFORM=cambricon INFINI_RT_ROOT="$R/rt/prefix" CMAKE_BUILD_PARALLEL_LEVEL=24
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/gcc-11.4.0/lib64:/lib:/usr/lib:/usr/local/lib:$NEUWARE_HOME/lib64
unset INFINI_OPS_OPS INFINI_OPS_TORCH_OPS CMAKE_ARGS SKBUILD_CMAKE_DEFINE PYTHONPATH
unset CPLUS_INCLUDE_PATH LIBRARY_PATH INFINI_OPS_INSTALL_PREFIX
cnmon all
cncc --version
cat "$NEUWARE_HOME/version.txt"
rpm -q cntoolkit cnrt cnnl cnnlextra
grep -n cnnlGetFlashAttentionForwardWorkspaceSize "$NEUWARE_HOME/include/cnnl_extra.h"
nm -D "$NEUWARE_HOME/lib64/libcnnl_extra.so" | grep cnnlGetFlashAttentionForwardWorkspaceSize

python -m venv --system-site-packages "$R/venv"
source "$R/venv/bin/activate"
export PATH="$VIRTUAL_ENV/bin:/usr/local/python3.10/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install --no-cache-dir --index-url https://pypi.org/simple pip==24.3.1 \
  scikit-build-core==1.2.0 pybind11==3.1.0 libclang==18.1.1 \
  pytest==8.4.1 pytest-xdist==3.9.0 packaging pyyaml jinja2
git clone --depth 1 --no-checkout https://github.com/InfiniTensor/InfiniRT.git "$R/rt/src"
git -C "$R/rt/src" cat-file -e "$RT^{commit}" || git -C "$R/rt/src" fetch --depth 1 origin "$RT"
git -C "$R/rt/src" checkout --detach "$RT"
cmake -S "$R/rt/src" -B "$R/rt/build" -G Ninja -DWITH_CPU=ON -DWITH_CAMBRICON=ON \
  -DAUTO_DETECT_DEVICES=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_PREFIX="$INFINI_RT_ROOT"
cmake --build "$R/rt/build" -j24
cmake --install "$R/rt/build"

# The run used a local copy of this exact archive.
curl -fL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o "$R/dep/json.tar.xz"
echo "42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa  $R/dep/json.tar.xz" | sha256sum -c
tar -xf "$R/dep/json.tar.xz" --strip-components=1 -C "$R/dep/json"

build_baseline() (
  mode=$1
  mkdir "$RUN/$mode"
  git -C "$ROOT" archive "$BASE" | tar -xC "$RUN/$mode"
  cd "$RUN/$mode"
  smoke=OFF
  if [ "$mode" = smoke ]; then smoke=ON; fi
  rc=0
  python -m pip install . --no-build-isolation --no-deps --no-index --no-cache-dir -v \
    --target "$RUN/pkg-$mode" -C "build-dir=$RUN/build-$mode" -C build.verbose=true \
    -C "cmake.define.INFINI_RT_ROOT=$INFINI_RT_ROOT" \
    -C cmake.define.AUTO_DETECT_DEVICES=OFF -C cmake.define.AUTO_DETECT_BACKENDS=OFF \
    -C cmake.define.WITH_CPU=ON -C cmake.define.WITH_CAMBRICON=ON \
    -C cmake.define.WITH_TORCH=OFF -C cmake.define.WITH_LINKED=OFF \
    -C cmake.define.GENERATE_PYTHON_BINDINGS=ON -C cmake.build-type=Release \
    -C "cmake.define.INFINI_OPS_SMOKE_BUILD=$smoke" \
    -C "cmake.define.FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$R/dep/json" \
    >"$RUN/build-$mode.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/build-$mode.exit"
  grep -E 'cncc -c --bang-mlu-arch=mtp_592| -o src/libinfiniops.so |: error:' "$RUN/build-$mode.log" || true
  find "$RUN/build-$mode/src" -name kernel.o -size +0 | wc -l
)
build_baseline smoke
build_baseline full
if [ "$(cat "$RUN/build-full.exit")" != 0 ]; then
  (RUN="$R/recheck"; build_baseline full)
fi
```

接上面的 shell 环境。每套构建成功后独立核验设备、实现槽位和加载路径。保留原始退出码，构建失败时禁止导入另一套包。当前镜像仅 smoke 进入此步骤。

```bash
run_tests() {
  local name=$1 rc=0
  shift
  python -m pytest "$@" --devices cambricon -n 4 -rs --tb=short \
    --report "$RUN/$name.json" --junitxml="$RUN/$name.xml" >"$RUN/test-$name.log" 2>&1 || rc=$?
  echo "$rc" >"$RUN/$name.exit"
}
retest_failures() {
  local name=$1
  local -a ids
  python - "$RUN/$name.details.jsonl" <<'PY' >"$RUN/$name.ids"
import json, sys
for row in map(json.loads, open(sys.argv[1])):
    if row["outcome"] == "failed":
        print(row["nodeid"])
PY
  mapfile -t ids <"$RUN/$name.ids"
  if (( ${#ids[@]} )); then run_tests "retest-$name" "${ids[@]}"; fi
}
for mode in smoke full; do
  if [ "$(cat "$RUN/build-$mode.exit")" != 0 ]; then continue; fi
  (
    cd "$RUN/$mode"
    export PYTHONPATH="$RUN/pkg-$mode" INFINI_OPS_INSTALL_PREFIX="$RUN/pkg-$mode/infini"
    export LD_LIBRARY_PATH="$INFINI_OPS_INSTALL_PREFIX:$LD_LIBRARY_PATH"
    rc=0
    INFINI_OPS_TRACE_CALLS=1 python -u -B - "$RUN/$mode.slots.json" <<'PY' >"$RUN/check-$mode.log" 2>&1 || rc=$?
import ctypes as c, json, hashlib, os, sys
from pathlib import Path
import infini.ops as ops
import torch, torch_mlu
prefix = Path(os.environ["INFINI_OPS_INSTALL_PREFIX"]).resolve()
assert Path(ops.__file__).resolve().is_relative_to(prefix)
print("ops", ops.__file__, torch.__version__, torch_mlu.__version__)
print("uint32", hasattr(torch, "uint32"))
rt = c.CDLL("libcnrt.so")
for fn in ("cnrtDriverGetVersion", "cnrtGetLibVersion"):
    ver = [c.c_int() for _ in range(3)]
    assert getattr(rt, fn)(*(c.byref(x) for x in ver)) == 0
    print(fn, *[x.value for x in ver])
bus = c.create_string_buffer(64)
n = c.c_uint()
assert rt.cnrtGetDeviceCount(c.byref(n)) == 0 and n.value == 1
assert rt.cnrtDeviceGetPCIBusId(bus, 64, 0) == 0
print("MLU_VISIBLE_DEVICES", os.environ["MLU_VISIBLE_DEVICES"], "PCI", bus.value)
assert torch.mlu.is_available() and torch.mlu.device_count() == 1
print("current", torch.mlu.current_device(), torch.mlu.get_device_properties(0))
slots = {k: {p: list(cls.active_implementation_indices(p)) for p in ("cambricon", "mlu", "cpu")}
         for k, cls in vars(ops).items() if isinstance(cls, type) and hasattr(cls, "active_implementation_indices")}
Path(sys.argv[1]).write_text(json.dumps(slots, indent=2, sort_keys=True) + "\n")
print("classes", len(slots), "active", sum(bool(x["cambricon"]) for x in slots.values()), "Gemm", slots["Gemm"], "Relu", slots["Relu"])
assert all(v["cambricon"] == v["mlu"] for v in slots.values())
assert 0 in slots["Gemm"]["cambricon"] and 0 in slots["Relu"]["cambricon"]
x = torch.tensor([-3.0, 0.0, 2.0, 4.0], dtype=torch.float32, device="mlu:0")
y = torch.full_like(x, -99.0)
ops.relu(x, y, stream=torch.mlu.current_stream().mlu_stream, implementation_index=0)
torch.mlu.synchronize()
print("relu", y.device, y.cpu().tolist())
assert y.device == torch.device("mlu:0") and y.cpu().tolist() == [0.0, 0.0, 2.0, 4.0]
libs = {Path(s.split()[-1]) for s in Path("/proc/self/maps").read_text().splitlines()
        if any(k in s for k in ("libinfini", "libcnrt", "libcnnl", "libcnpapi", "libtorch_mlu", "libcndrv", "libtorch_cpu", "/infini/ops"))}
for f in sorted(libs):
    print(hashlib.sha256(f.read_bytes()).hexdigest(), f)
assert {prefix / "libinfiniops.so", prefix / "libinfinirt.so"} <= libs
assert (prefix / "libinfinirt.so").read_bytes() == (Path(os.environ["INFINI_RT_ROOT"]) / "lib/libinfinirt.so").read_bytes()
PY
    echo "$rc" >"$RUN/check-$mode.exit"
    test "$rc" = 0
    sel=()
    if [ "$mode" = smoke ]; then
      sel=(-m smoke)
      run_tests smoke tests -m smoke
    fi
    for check in collect topk; do
      targets=(tests "${sel[@]}")
      if [ "$check" = topk ]; then targets=(tests/test_topk_softmax.py); fi
      rc=0
      name="$check-$mode"
      python -m pytest "${targets[@]}" --devices cambricon --collect-only -q -rs --tb=short \
        --report "$RUN/$name.json" --junitxml="$RUN/$name.xml" >"$RUN/$name.log" 2>&1 || rc=$?
      echo "$rc" >"$RUN/$name.exit"
    done
    if [ "$mode" = smoke ]; then retest_failures smoke; fi
    export CPLUS_INCLUDE_PATH="$NEUWARE_HOME/include" LIBRARY_PATH="$NEUWARE_HOME/lib64"
    name=$mode
    if [ "$mode" = smoke ]; then name=smoke-sdk; fi
    run_tests "$name" tests "${sel[@]}"
    retest_failures "$name"
    python - "$RUN" "$mode" "$name" <<'PY'
from collections import Counter
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
mode, name = sys.argv[2:]
ids = [s for s in (root / f"collect-{mode}.log").read_text().splitlines()
       if s.startswith("tests/") and "::" in s]
for tag in dict.fromkeys((mode, name)):
    rows = list(map(json.loads, (root / f"{tag}.details.jsonl").open()))
    assert Counter(ids) == Counter(r["nodeid"] for r in rows)
    print(tag, Counter((r["stage"], r["outcome"]) for r in rows))
    print(Counter((r["operator"], r["implementation_index"], r["outcome"]) for r in rows
                  if r["torch_device"] == "mlu" and r["stage"] == "call" and r["outcome"] != "skipped"))
    failed = {(r["nodeid"], r["stage"]) for r in rows if r["outcome"] == "failed"}
    if failed:
        again = map(json.loads, (root / f"retest-{tag}.details.jsonl").open())
        print("failure changes", failed ^ {(r["nodeid"], r["stage"]) for r in again if r["outcome"] == "failed"})
PY
  )
done
```

逐项核对日志和 JUnit 中的失败原因。若收集错误导致其他条目缺失，保留原始结果，另用相同选择及 `--continue-on-collection-errors` 生成独立报告。不得通过更换类型、忽略模块或放宽容差掩盖差异。

</details>

<details>
<summary>本机归档与 SHA-256</summary>

在第 2 节的 `$R` 下执行 `sha256sum -c SHA256SUMS` 和 `sha256sum -c meta/components.sha256`。设备、软件版本和核对结果见 `meta/`，依赖与 InfiniRT 构建见 `logs/`。各轮构建、测试和单独复现保留在 `baseline/` 与 `recheck/`。按表中报告前缀查找 `.exit`、`.json`、`.details.jsonl`、`.summary.txt`、`.xml` 和对应的 `test-*.log`，收集诊断使用 `collect-smoke.log`、`topk-smoke.log`。构建和导入日志使用 `build-*`、`check-*`。跨机按上方命令重建，时间、路径和运行标识会改变文件校验值。

```text
0f559029c7996a55ce41d167da1765001c46fcbfc2891f8dbc4e743b7b54c1e7  /usr/local/neuware/bin/cncc
2b00a4aa94021be68c26e606991f9e31a13b4f4e388270a53e00083bb65e4fcc  /usr/local/neuware/include/cnrt.h
bada6576148b82e6e469a72e2acc21cfde75f22ee59aa96e2cb3346cab219ff4  /usr/local/neuware/include/cnnl_extra.h
fa471f26aa0314d8dd0b17cf8df435fe68435755879364718981f053f70de64b  /usr/local/neuware/lib64/libcnnl_extra.so
47c850e8c0eca434a80b9bfc9832ed07f1008d7938b08f9a890e9d14fcee2597  /usr/local/neuware/lib64/libcnnl.so
7feb195d8ba8c87fb7cf0039803a617ed1c56be3965f3cb988c3168a7da94d4a  /usr/local/neuware/lib64/libcnrt.so
24248461b26308726c13f0b84ee7560533745433160e1433751ba0c3aa049ca7  /usr/local/neuware/lib64/libcnpapi.so
8864fe349a1b65b800ae3f41b561cd6ffb2a8cf5fda7a5005ffb168218f0a77d  /usr/local/neuware/lib64/libcndrv.so
9658e02459beca2410c1d3325a33e4190afcf2ff3d4cb9195b091f4dcf254ab5  /usr/local/python3.10/lib/python3.10/site-packages/torch/lib/libtorch_cpu.so
89e32683ff6f98a61b27dae6cfe03a5f0560b5c2d0871ee24617892d99ceee0a  /usr/local/python3.10/lib/python3.10/site-packages/torch_mlu/csrc/lib/libtorch_mlu.so
f7c7d1156997841e63d136ed986cfe6276971d3ca431fb04e7ce7abb71699469  /usr/local/python3.10/lib/python3.10/site-packages/torch_mlu/csrc/lib/libtorch_mlu_python.so
464e08e4a90c3bcbc046e786a504fffd4a2e368c0672b32dd32111e67d16a072  meta/components.sha256
ee9f093fdacf68ed671b9a680923af63d6275a81ec2f1f5b49c1f460feae1594  rt/prefix/lib/libinfinirt.so
2ceb106b0ec1a89afb3397ab1903a4df87b14852196125c8f9318cca36258654  baseline/build-smoke.log
c33a38487c41402b8fba5591ddcf255a8971cded351568b5ac198d75018f8a2a  baseline/check-smoke.log
3615c1272ef6de046afd71a2ba52cd6c6ac17ea758bd640157084f6d37010b78  baseline/smoke.slots.json
ffd24fc0342f228176593aca866a769c735779eac7a3aba854bafb2d8af1a967  baseline/collect-smoke.log
3e71690b206b5031a41d4946d36a43f29f78293e7ad2b672be333528912fcb9d  baseline/topk-smoke.log
39ee69a35f59dd301e88a5c4dbf64ad7fe1f715e6446e141cb3c404a93328624  baseline/test-smoke-sdk.log
781e852b64404ea5154f059a6598671701bbcdb2787afde2aad93f37851c4867  baseline/build-full.log
5c56d108f97fcc8eb4aab6add42b0ff69813ad5b946914b4513ba0de6f1c8e48  recheck/build-full.log
c760a85c787a353b66eb76f2c18e7e811adbd26f553e09947a88303a263fec01  baseline/smoke.json
5afbbff92ba63816407a45b27beaaf38aaa0e5222cd2f704a5106960dac300a4  baseline/smoke.details.jsonl
d0ab1f6368d3eaba217cf708c49d61583091129e8e5b39563ca0fd4d1bba8fc8  baseline/smoke.xml
d2e357951a2a7c11cc1b377ea80e6d6ab481abb636408d4ebbce9e2f0ff93d74  baseline/retest-smoke.json
eb0319e56cbf5b85281b66c35dba105610304dbb2c211366780b42b736648df0  baseline/retest-smoke.details.jsonl
1518af9aba9947b9112fa407dff15b667754edae22789b033a6a2f0e1f99a1e1  baseline/retest-smoke.xml
0434082d2758a50e7b0f0492ff6068b45624369663e05bf78540f5956a83f31b  baseline/smoke-sdk.json
cb4d88834026707dd62615a693d01adfb963c3f1914b862b62fb9b8593e4eefc  baseline/smoke-sdk.details.jsonl
4dd2ee4efe4fd0b7813f40628be4644d7fbbb2388e2d054fdf82785e9e2b4fb5  baseline/smoke-sdk.xml
05e03d6aa78465453d1ab8c3f2d54ba3d4b9a54ead5d374283fabcc7a31160d6  baseline/retest-smoke-sdk.json
17596111f9b111a5d6f55ab60b02ce08bdbd05412640d65cf7d7521afac7c864  baseline/retest-smoke-sdk.details.jsonl
1ccc960e59ab84937839531d905e2bdc8d6170f0f7139e88702c9a0ee0c78b8a  baseline/retest-smoke-sdk.xml
530437bc21a17e652656261278b7b9bea4989bd1520cedc2810fc352d0182a2b  SHA256SUMS
```

</details>

<details>
<summary>本轮接收时的 Cambricon 待办</summary>

待 Cambricon 接手。仅核验阶段 0 环境及基线，在 `cambricon/pytorch:v1.25.3-torch2.1-anolisos8.8-py310` 中记录 MLU 型号、驱动、Neuware、CNRT、cncc、PyTorch 和 torch_mlu 版本，核实 `mtp_592` 编译及实际设备可用性。以 `PLATFORM=cambricon` 按第 4 节的主分支流程复跑并填入 smoke 和全量结果、退出码以及已有失败清单。

</details>

## 6. 下一阶段

**阶段 0 通过，下一接手方为 MetaX，等待阶段 1 启动。** 43 个算子族与本期 33 个 FP32 入口的范围及接口保持冻结，累计注册 0 项。MetaX 的目标镜像探针和两套固定 master 基线已验收。Cambricon 的工具链、设备和 smoke 已核验，全量构建缺口依第 5 节决定保留。两端均无本阶段候选算子差集。MetaX 的两个 `nrm2` 限制仍只适用于第 4 节列明的输入和版本。

本轮仅交接文档。后续 MetaX 按[换机接收](implementation-plan.md#换机接收)使用推送后核对的本页固定链接及完整文档提交作为 `HANDOFF`，以 `228f45bb5402c098f8ef6a6b4b7c6c68730480c5` 核对本轮仅修改本页，以 `a95428fa225de5862c51b382ffca1eb687b4bc68` 复现两端主分支基线。下一轮回填交接 SHA。本轮未启动阶段 1。

<details>
<summary>本轮接收时的下一阶段记录</summary>

只有两端完成阶段 0 后，才开始 `blas_copy`、`blas_swap`、`blas_scal`、`blas_axpy` 和生成器接入。MetaX 基线已建立，Cambricon 基线待回填。当前仍未满足阶段 1 准入条件。

</details>
