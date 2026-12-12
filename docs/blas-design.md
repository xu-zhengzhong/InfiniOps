# InfiniOps BLAS 算子实施方案

**状态**　PR 0 · 设计评审稿，基于 InfiniOps `9d38d249`。本次提交仅包含设计文档。评审通过后，从向量更新算子开始逐组实现和验收。

## 1. 评审范围

首轮交付 14 个 FP32 算子，共用一套 Tensor 接口。评审时请重点检查每个调用会修改哪些 Tensor、各后端如何保持相同的布局和数值语义，以及每批变更能否单独验证和回退。

| 后端 | 计算方式 | 本轮边界 |
| --- | --- | --- |
| Cambricon | BANG C 原生内核，使用调用方的 CNRT 队列 | 实现、正确性测试、通用路径与优化路径对比 |
| MetaX | MACA 的 mcBLAS | 只评审映射和适配方案，暂不注册或链接新实现 |
| Mars | HPCC 的 hcBLAS | 只评审映射和适配方案，暂不注册或链接新实现 |

本轮只处理实数稠密运算。暂不覆盖其余 Level 2/3 算子、低精度、复数、批量矩阵乘、稀疏 BLAS、负步长及广播。CPU 用于计算参考值和回归验证。

**建议优先确认的约定**　下文对两个容易影响调用方的边界给出建议。首轮保守拒绝读写地址区间相交的交错视图，IAMAX 和 IAMIN 遇到 NaN 时都返回首个 NaN 的 1 基位置。后续厂商适配需要单独核对这两项。

## 2. 公共接口与现有算子的分界

数学语义以 Reference BLAS 对应的单精度例程为基准。按 [InfiniOps 接口规范](operator-api-alignment.md) 适配为 Tensor 调用，从形状和元素步长推导长度、增量及主维间距。所有结果由调用方提供存储，C++ 返回 `void`，Python 返回 `None`。下表列出必传参数，Python 另沿用关键字参数 `stream` 和 `implementation_index`。

| Level | Python 调用（省略 `infini.ops.`） | 写入目标与运算 |
| --- | --- | --- |
| 1 | `blas_axpy(x, alpha, y)` | `y ← alpha*x + y` |
| 1 | `blas_scal(x, alpha)` | `x ← alpha*x` |
| 1 | `blas_copy(x, y)` | `y ← x`，仅等长一维向量 |
| 1 | `blas_swap(x, y)` | 交换 `x`、`y` |
| 1 | `blas_rot(x, y, c, s)` | 用原值同时写回 `(c*x + s*y, c*y - s*x)` |
| 1 | `blas_rotm(x, y, param)` | 以修正旋转矩阵左乘每对原值，写回 `x`、`y` |
| 1 | `blas_dot(x, y, out)` | `out ← Σ xᵢ*yᵢ` |
| 1 | `blas_asum(x, out)` | `out ← Σ abs(xᵢ)` |
| 1 | `blas_nrm2(x, out)` | `out ← √(Σ xᵢ²)` |
| 1 | `blas_iamax(x, out)` | 写入首个绝对值最大元素的逻辑索引 |
| 1 | `blas_iamin(x, out)` | 写入首个绝对值最小元素的逻辑索引 |
| 2 | `blas_gemv(a, x, alpha, beta, trans, y)` | `y ← alpha*op(A)*x + beta*y` |
| 2 | `blas_ger(x, y, alpha, a)` | `A ← alpha*x*yᵀ + A` |
| 3 | `blas_sgemm(a, b, alpha, beta, trans_a, trans_b, c)` | `C ← alpha*op(A)*op(B) + beta*C` |

BLAS 沿用 `linalg` 的公共命名规则。C++ 将算子类放在 `infini::ops::blas` 命名空间下，头文件名和构建清单使用完整的 `blas_*` 算子名。以 AXPY 为例，C++ 包含 `<infini/ops.h>` 后调用 `infini::ops::blas::Axpy::Call(x, alpha, y)`，也可在首参数前传入 `Handle` 和 `Config`。Python 通过 `infini.ops.blas_axpy(x, alpha, y)` 调用，通过 `infini.ops.BlasAxpy` 查询实现。两种语言的业务参数顺序相同。

**与现有算子的分界**　`blas::Copy` 只复制等长向量，`Copy` 支持广播。`blas::Iamax` 返回绝对值最大元素的 1 基索引，`Argmax` 返回从零开始的最大值索引。矩阵乘使用单精度例程名 `blas_sgemm`，对应 `blas::Sgemm`，按 beta 原地更新 C。现有 `Gemm::EffectiveBeta` 将 beta 固定为零。各入口独立注册和分发。

### 2.1 标量、布局与别名

- 所有 Tensor 在同一设备上。数据、累加和结果使用 FP32，索引结果使用 INT32。`alpha`、`beta`、`c`、`s` 是主机 `float`，转置参数是 `bool`。五项归约的 `out` 都是零维设备 Tensor。
- 向量必须是一维正步长视图。Level 1 的成对向量等长，步长可不同。逻辑下标 `i` 对应起始地址后的第 `i*inc` 个元素，IAMAX、IAMIN 返回 `i+1`。长度超出 INT32 可表示范围时拒绝索引归约。
- 对物理形状 `(r, c)`，接受行主序步长 `(ld, 1)` 且 `ld ≥ max(1,c)`，或列主序 `(1, ld)` 且 `ld ≥ max(1,r)`。先检查物理布局，再按转置标志交换逻辑维度与步长。各矩阵可混合布局，禁止写入填充区。
- GEMV 要求 `op(A)` 为 `(len(y), len(x))`。GER 要求 `A` 为 `(len(x), len(y))`。GEMM 要求 `op(A)、op(B)、C` 依次为 `(M,K)、(K,N)、(M,N)`。例如行主序 `A[3,5]` 的步长为 `(8,1)`，转置后 GEMV 读长度 3 的 `x`，写长度 5 的 `y`，每行的 3 个填充元素保持原值。
- 允许同一形参按表中语义原地更新，允许两个只读输入共享存储。不同形参只要一方可写，就按实际首地址和最大可达偏移检查字节区间，区间相交即拒绝，包括同一缓冲区中的交错视图。空视图无访问区间。维度、偏移、字节数和地址加法均先检查溢出。

### 2.2 数值边界

| 条件 | 规定行为 |
| --- | --- |
| 空向量 | 更新类直接返回。数值归约写 `0.0`，索引归约写 `0` |
| IAMAX、IAMIN | 绝对值相同取最小逻辑索引，包括正负零。首轮约定存在 NaN 时返回首个 NaN 的位置 |
| NRM2 | 全零返回正零。NaN 优先传播，否则含无穷返回正无穷。有限值用缩放平方和处理 |
| AXPY 或 GER 的 `alpha=0` | 保持目标不变，跳过乘积 |
| GEMV 或 GER 的任一矩阵维度为零 | 直接返回，即使 GEMV 的 `y` 非空也不缩放 |
| GEMM 的 `M=0` 或 `N=0` | 直接返回 |
| GEMM 的 `M,N>0` 且 `K=0` | 只缩放 C。若 `beta=0`，直接写零，不读旧 C |
| 非空 GEMV、GEMM | `alpha=0` 时跳过乘积。`beta=0` 时不读取旧输出，两者同时为零时写零 |

ROTM 的 `param` 为连续的 FP32 设备向量 `[flag, h11, h21, h12, h22]`。调用方保证 flag 合法，设备端按下表选择系数，忽略未用项。主机只校验元数据，避免为读取 flag 引入队列同步。

| flag | 新 x | 新 y |
| --- | --- | --- |
| -2 | 原值 | 原值 |
| -1 | `h11*x + h12*y` | `h21*x + h22*y` |
| 0 | `x + h12*y` | `h21*x + y` |
| 1 | `h11*x + y` | `-x + h22*y` |

## 3. Cambricon 原生实现

### 3.1 文件与调用链

以 AXPY 为例，其他算子使用相同的目录规则。基础头保留在生成器扫描的顶层，后端代码集中在 BLAS 目录中。

```text
src/base/blas_axpy.h                          # infini::ops::blas::Axpy 公共签名
src/native/cambricon/ops/blas/
├── common/                                  # 仅供 BLAS 使用的辅助函数
├── axpy/
│   ├── kernel.h                             # Operator 特化、布局校验和启动参数
│   └── kernel.mlu                           # 启动函数和 BANG C 内核
└── sgemm/                                   # 其他算子各自独立
tests/test_blas_axpy.py                      # 对应算子的行为与边界测试
```

基础类显式声明构造函数和调用签名。绑定生成器和 PyTorch 算子生成器都将 `blas` 识别为 C++ 命名空间前缀。绑定生成器用 `blas::Axpy` 匹配 `infini::ops` 下的 `Operator<blas::Axpy, Device::Type::kCambricon>` 特化，用完整算子名生成 Python 和 C 接口。后端的布局检查、启动函数和 BANG C 内核放在 `infini::ops::cambricon::blas` 中。

每个算子只注册一个 Cambricon native 实现，使用 slot 0。在这个实现内选择通用或优化路径，避免在线调优多次执行原地操作。沿用 `WITH_CAMBRICON` 和递归发现 `.mlu` 文件的构建方式，保持默认 smoke 清单不变。手写代码不进入 `generated/`。

一次调用经过以下步骤。

1. **检查元数据。** `supports()` 检查设备、类型、秩、形状、步长、转置和可表示范围。构造时只记录稳定的几何信息与启动参数。直接调用已构造对象时也校验实际元数据，防止沿用失效的分块参数。
2. **检查本次存储。** [算子缓存](api/operators.md) 可复用相同几何形状的对象。每次执行都重新检查非空视图的指针、自然对齐、别名和工作空间，使用本次传入的标量、数据地址和流。非法参数在提交内核前报错，Release 构建保留检查。
3. **选择路径。** 先执行空输入及零系数规则。复用现有 `cnrt_utils::GetLaunchConfig` 获取设备资源，按有效工作量限制任务数。连续且满足优化条件时走批量搬运，其余受支持的布局走按步长访问的通用路径。
4. **提交作业。** 启动函数将 `Handle` 的流传给 CNRT，在同一队列提交全部阶段并检查启动错误。归约结果保留在设备端，正常调用不引入主机回读或全设备同步。计算全部由 BANG C 完成，现有 CNNL 依赖和旧 Gemm 保持原状。

### 3.2 分块与复用策略

参考 Cambricon `mlu-ops` 修订 `a352094` 中 `kernels/abs/abs.cpp` 的校验与路径选择、`kernels/binary_op/binary_op_host.cpp` 的分核方式及同目录 `binary_op_3pipeline.h` 的双缓冲调度。复用这些设计思路，避免引入额外运行时依赖或整套宏。首次出现的逻辑写在算子内，出现第二个实际调用者时再提取到 `blas/common/`。

| 算子族 | 首个可验证版本 | 独立优化提交 |
| --- | --- | --- |
| AXPY、SCAL、COPY、SWAP | 按逻辑下标分配互不相交的区间，按各自步长搬入和写回 | 单位步长批量搬运、向量乘加、两组 NRAM 缓冲区交替使用 |
| ROT、ROTM | 整块读取两个输入，算出两组结果再写回。按 flag 选择系数 | 复用向量分块，合并计算，减少重复搬运 |
| DOT、ASUM、NRM2 | 分块计算局部结果，按固定顺序合并 | 向量归约、跨核分层合并，分别测量短向量和长向量 |
| IAMAX、IAMIN | 保存绝对值、NaN 标记和原始逻辑索引，局部与全局合并使用相同的比较规则 | 分块向量比较，保留首个并列候选 |
| GEMV | 每个任务负责一组输出，沿内积方向分块累加，最后应用 alpha 和 beta | 按连续维选择向量化方向，在多个输出间复用 x |
| GER | 每个任务独占 A 的一个输出块，加载相应的 x、y 片段并更新 | 沿连续维执行向量乘加，复用向量片段 |
| SGEMM | 每个任务独占 C 的二维块，沿 K 轴分块，用 FP32 累加完整内积后只应用一次 alpha 和 beta | 复用 A、B 子块，流水搬运。仅在保持 FP32 精度时启用专用矩阵指令 |

**NRAM 预算。** 从当前平台可用容量扣除临时空间和对齐开销，再按并存的输入、输出、累加和缓冲区份数确定块长。不能容纳双缓冲时保留单缓冲。尾块只搬运有效元素，求和补零，索引归约屏蔽无效位置，写回时排除填充。不得让无工作任务提前退出仍需全体参与的同步点。

**稳定归约。** NRM2 以 `(scale, ssq)` 表示局部平方和 `scale²*ssq`。合并时取较大 scale，将另一项按两者比值的平方缩放后相加，最后输出 `scale*sqrt(ssq)`。单独处理全零、NaN 和无穷，避免零除或无穷相除。

**临时空间。** 基线归约在单个任务内分块完成，默认 Python 调用无需显式工作空间。长向量优化可通过 `workspace_size_in_bytes()` 报告各任务部分结果的空间，在同一流上分两次启动完成合并。优先使用显式空间，其次使用 `Handle` 提供的租约。显式空间不足、与数据重叠或对齐非法时拒绝执行。未提供空间且无租约时走基线。缓存对象不持有跨流复用的可写临时缓冲区。

## 4. MetaX 与 Mars 接入设计

本节仅供后续实现评审。沿用 MetaX 的 `WITH_METAX`、`MACA_PATH`、`mcblas` 和 Mars 的 `WITH_MARS`、`HPCC_PATH`、`hcblas`。两套现有适配头已提供句柄创建、销毁、绑定流及 `GemmStridedBatchedEx` 调用。下表列出候选映射，仍需用各自目标 SDK 的头文件、链接库和真机逐项确认。

| 运算 | MetaX 候选符号 | Mars 候选符号 |
| --- | --- | --- |
| AXPY、SCAL | `mcblasAxpyEx`、`mcblasScalEx` | `hcblasAxpyEx`、`hcblasScalEx` |
| COPY、SWAP | `mcblasCopyEx`、`mcblasSwapEx` | `hcblasCopyEx`、`hcblasSwapEx` |
| ROT、ROTM | `mcblasRotEx`、`mcblasSrotm` | `hcblasRotEx`、`hcblasSrotm` |
| DOT、ASUM、NRM2 | `mcblasDotEx`、`mcblasAsumEx`、`mcblasNrm2Ex` | `hcblasDotEx`、`hcblasAsumEx`、`hcblasNrm2Ex` |
| IAMAX、IAMIN | `mcblasIamaxEx`、`mcblasIaminEx` | `hcblasIamaxEx`、`hcblasIaminEx` |
| GEMV、GER | `mcblasSgemv`、`mcblasSger` | `hcblasSgemv`、`hcblasSger` |
| SGEMM | `mcblasGemmStridedBatchedEx`，批量为 1 | `hcblasGemmStridedBatchedEx`，批量为 1 |

后续按以下顺序接入，每个平台分别验证。

1. 在 CUDA 兼容层的 `ops/blas/` 中共享以 Backend 为参数的布局转换、范围检查和库调用流程。厂商目录仅负责 SDK 类型、常量、状态转换和算子注册。新算子使用独立句柄，按线程和设备管理生命周期，每次调用先绑定当前流。
2. 主机标量使用 host pointer mode，设备归约结果和 ROTM 的设备参数使用相应的 device 模式。逐项确认指针位置、索引类型和起点、并列值及 NaN 规则。缺少所需语义时暂不注册该算子，防止暴露无法正确执行的实现。
3. 对列主序库，行主序矩阵按转置视图解释，保留原始 ld。GEMV 合并布局转换与逻辑转置。GER 更新行主序 A 时交换 x 和 y 及其增量。SGEMM 写行主序 C 时计算 `Cᵀ ← alpha*op(B)ᵀ*op(A)ᵀ + beta*Cᵀ`，交换输入和 M、N 后再分别折算布局与转置。
4. SDK 调用前检查所有窄化转换，指定 FP32 计算模式并核验实际精度。测试主机标量和设备结果交替调用、多设备和非默认流，回归现有 Gemm。按平台分别记录编译、链接、加载和数值结果。

## 5. 提交与验收

### 5.1 可独立评审的变更

| 批次 | 内容 | 本批需证明的行为 |
| --- | --- | --- |
| PR 0 | 本设计稿 | 确认范围、API、数值规则和验证方法 |
| PR 1 | 命名空间生成规则及 AXPY、SCAL、COPY、SWAP | 验证 `blas::Copy` 与 `Copy` 独立分发、完整调用、步长和别名检查 |
| PR 2 | ROT、ROTM | 两个输出均使用原值，四种 flag 均正确 |
| PR 3 | DOT、ASUM、NRM2 | 空输入、长向量归约、极端量级下的稳定性 |
| PR 4 | IAMAX、IAMIN | 1 基索引、跨块并列值、NaN |
| PR 5 | GEMV、GER | 行列主序、填充、转置和非单位向量步长 |
| PR 6 | SGEMM | 四种转置组合、混合布局、K 尾块和非零 beta |
| PR 7 起 | 每次优化一个算子族 | 同输入对照基线，有实测收益且通用路径仍通过 |

每批同时提交基础接口、实际可执行的 provider、对应 pytest 和用户接口说明。各批只依赖已合入的代码，不预注册未来算子。优化提交可单独回退，保留通用实现。

### 5.2 测试矩阵

使用 `tests/test_blas_<name>.py` 与现有 `device, implementation_index` 参数化。先保存输入原值，再在 CPU 上独立计算参考结果，同时检查所有输出、只读输入和填充区。默认分发和显式 slot 0 都要覆盖。

| 类别 | 必测用例与判定 |
| --- | --- |
| 向量 | 长度 0、1、31、32、33、257、65535 及实际块长前后各一项。组合步长 1、2、3 和非零存储偏移。COPY、SWAP 逐位比较，未使用的存储位置保持哨兵值 |
| 旋转与索引 | ROTM 未用系数填 NaN。IAMAX、IAMIN 把并列极值放在不同任务，覆盖正负零、NaN、无穷和非单位步长，INT32 结果精确比较 |
| 数值 | 将 FP32 输入转为 CPU FP64 计算参考值。对有界输入，逐元素误差阈值取 `rtol=atol=1e-5`，归约和矩阵内积取 `rtol=atol=1e-4`。DOT 和矩阵内积覆盖正负项相消 |
| NRM2 | 分别测试全零、仅含 `1e-30`、仅含 `1e30` 及两种量级混合的输入。非零有限范数取 `rtol=1e-4, atol=0`，避免误将下溢为零判为正确。单独断言 NaN 和无穷 |
| 矩阵 | 方阵、非方阵、单行列、空维度及非整块尺寸。交叉行列主序、ld 填充、全部转置组合，alpha 和 beta 分别取 `0、1、-1、0.5`。用 NaN 填充应跳过的乘积输入或旧输出 |
| 错误与缓存 | 错误秩、类型、长度、设备，非法 stride、ld、溢出、别名、空间不足。先合法调用再用同形状的重叠视图命中缓存，确认拒绝且无写入。C++ 覆盖 Release 下的负步长和直接调用 |
| 队列与工作空间 | 相同元数据在不同流上交替调用，验证调用顺序、无跨流污染。分别覆盖无工作空间、显式空间、租约，以及短向量和长向量路径 |

### 5.3 可复现的验收步骤

以下命令面向实现完成后的仓库根目录。使用已安装构建和测试依赖的隔离环境，设置匹配的 `INFINI_RT_ROOT`。MLU 环境还需要 `NEUWARE_HOME`、cncc、torch_mlu 和可用设备。当前构建目标为 `mtp_592`。不同构建会更新同一份 `generated/`，应串行执行。修改共享设备头后使用干净构建目录复验。

默认 smoke 清单没有 BLAS。定向构建显式列出 14 项，分批验收时只列已实现项。清单控制生成的绑定和分发，Cambricon 的 `.mlu` 仍由构建系统递归收集。

```bash
export BLAS_OPS=blas_axpy,blas_scal,blas_copy,blas_swap,blas_rot,blas_rotm,blas_dot,blas_asum,blas_nrm2,blas_iamax,blas_iamin,blas_gemv,blas_ger,blas_sgemm
python -m pip install '.[dev]' --no-build-isolation --no-deps \
  -Ccmake.define.INFINI_RT_ROOT="$INFINI_RT_ROOT" \
  -Ccmake.define.AUTO_DETECT_DEVICES=OFF -Ccmake.define.AUTO_DETECT_BACKENDS=OFF \
  -Ccmake.define.WITH_CPU=ON -Ccmake.define.WITH_CAMBRICON=ON \
  -Ccmake.define.INFINI_OPS_OPS="$BLAS_OPS,gemm,copy"

python - <<'PY'
import os
import torch
import torch_mlu
import infini.ops as ops

assert torch.mlu.is_available()
for name in os.environ["BLAS_OPS"].split(","):
    cls = getattr(ops, "".join(part.capitalize() for part in name.split("_")))
    assert callable(getattr(ops, name))
    assert cls.active_implementation_indices("cambricon") == [0], name
    assert not cls.active_implementation_indices("cpu"), name
PY

export INFINI_OPS_INSTALL_PREFIX="$(python -c 'import infini, pathlib; print(pathlib.Path(infini.__file__).parent)')"
export CPLUS_INCLUDE_PATH="$NEUWARE_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
python -m pytest -v -rs tests/test_blas_*.py tests/test_gemm.py tests/test_copy.py \
  --devices cambricon
```

核对每个 BLAS 模块都有 MLU 实际通过的用例。裁剪构建允许缺失模块跳过，整轮验收中任何一项全部跳过均须排查。用安装后的 `<infini/ops.h>` 补充 C++ 编译、链接和调用测试，覆盖简单调用和显式 Handle 两种形式，记录 `INFINI_OPS_INSTALL_PREFIX` 与 InfiniRT 版本。现有 C++ smoke 不能替代这项检查。

在独立的 CPU 环境验证已有 smoke 用例以及无 MLU 依赖时的构建。

```bash
python -m pip install '.[dev]' --no-build-isolation --no-deps \
  -Ccmake.define.INFINI_RT_ROOT="$INFINI_RT_ROOT" \
  -Ccmake.define.AUTO_DETECT_DEVICES=OFF -Ccmake.define.AUTO_DETECT_BACKENDS=OFF \
  -Ccmake.define.WITH_CPU=ON -Ccmake.define.INFINI_OPS_SMOKE_BUILD=ON
export INFINI_OPS_INSTALL_PREFIX="$(python -c 'import infini, pathlib; print(pathlib.Path(infini.__file__).parent)')"
python -m pytest tests -m smoke -q -rs --devices cpu
```

### 5.4 性能证据

优化前后使用同一台设备、同一队列和相同输入，对比通用实现与候选提交。至少覆盖短向量、长向量、非单位步长、矩阵整块和尾块，以及应保留通用路径的样例。每组预热 20 次，测量 100 次，用设备事件计时并同步结束事件。原地操作在计时区间外恢复输入，先核对结果，再报告中位数和 P95。

PR 中附上硬件、驱动、SDK、编译器、提交号、尺寸、布局、分支条件、计时方法和复测数据。只在收益可重复且边界用例正确时启用优化，未验证的设备或路径标记为待验证。首轮不设对厂商库的性能倍率要求。
