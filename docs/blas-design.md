# InfiniOps FP32 BLAS 接口与实现设计

## 1. 功能范围与架构

Cambricon 和 MetaX 均提供 14 个稠密 FP32 BLAS 算子。调用方提供结果存储，算子在指定流上写入设备张量。Python 返回 `None`，C++ 返回 `void`。每个算子在这两个后端各有一个原生实现，索引为 `0`。构建时可按算子选择要注册的实现。

| 后端 | 执行方式 | 主要源码 |
| --- | --- | --- |
| Cambricon | 在调用方的 CNRT 队列上启动 BANG C 内核 | [算子目录](../src/native/cambricon/ops/blas/) |
| MetaX | 通过 MACA 的 mcBLAS 在当前设备上执行 | [CUDA 兼容层](../src/native/cuda/ops/blas/)和 [MetaX 注册目录](../src/native/cuda/metax/ops/blas/) |

这些入口没有 CPU、ATen 或 Mars 实现。接口支持实数向量和二维矩阵，不提供批量矩阵乘、稀疏运算、复数、低精度输入、广播或负步长。

[公共接口](../src/base/)按算子声明在 `blas_*.h` 中。[绑定生成器](../scripts/generate_wrappers.py)和 [PyTorch 算子生成器](../scripts/generate_torch_ops.py)都识别 `blas` 命名空间前缀。以 AXPY 为例，Python 函数 `infini.ops.blas_axpy` 通过生成的分发入口调用 `Operator<blas::Axpy>::Call`。现有[算子分发与缓存](api/operators.md)按设备选择实现，两个后端共用[布局与地址校验](../src/common/op_utils/blas.h)，再执行各自的计算路径。

## 2. 公共接口与使用示例

### 2.1 算子速查

这组接口面向已有的 FP32 BLAS 调用方。为保留原位更新、显式转置、旋转参数和 1 基索引等约定，选择公开的 BLAS 例程作为[对齐目标](operator-api-alignment.md)。除 `ISAMIN` 外，上游均为 [Netlib Reference BLAS 的单精度例程](https://netlib.org/blas/blas.pdf)。`blas_iamin` 对照 [Netlib SCILIB 的 `ISAMIN`](https://netlib.org/scilib/blass.f)。

下表省略 Python 的 `infini.ops.` 和 C++ 的 `infini::ops::` 前缀。C++ 类的 `Call` 与 Python 函数采用相同的业务参数顺序。Python 可另传关键字参数 `stream` 和 `implementation_index`。公式右侧使用更新前的值，`op(A)` 由对应的转置标志决定。

| Level | 上游例程 | Python 调用 | C++ 类 | 写入目标与运算 |
| --- | --- | --- | --- | --- |
| 1 | `SAXPY` | `blas_axpy(x, alpha, y)` | `blas::Axpy` | `y ← αx + y` |
| 1 | `SSCAL` | `blas_scal(alpha, x)` | `blas::Scal` | `x ← αx` |
| 1 | `SCOPY` | `blas_copy(x, y)` | `blas::Copy` | `y ← x`，不做类型转换 |
| 1 | `SSWAP` | `blas_swap(x, y)` | `blas::Swap` | 交换 `x`、`y` |
| 1 | `SROT` | `blas_rot(c, s, x, y)` | `blas::Rot` | `(x, y) ← (c·x + s·y, c·y − s·x)` |
| 1 | `SROTM` | `blas_rotm(param, x, y)` | `blas::Rotm` | 按修正旋转矩阵更新 `x`、`y`，见第 3.3 节 |
| 1 | `SDOT` | `blas_dot(x, y, out)` | `blas::Dot` | `out ← Σ xᵢ·yᵢ` |
| 1 | `SASUM` | `blas_asum(x, out)` | `blas::Asum` | `out ← Σ abs(xᵢ)` |
| 1 | `SNRM2` | `blas_nrm2(x, out)` | `blas::Nrm2` | `out ← √(Σ xᵢ²)` |
| 1 | `ISAMAX` | `blas_iamax(x, out)` | `blas::Iamax` | 向 `out` 写入绝对值最大元素的 1 基索引 |
| 1 | `ISAMIN` | `blas_iamin(x, out)` | `blas::Iamin` | 向 `out` 写入绝对值最小元素的 1 基索引 |
| 2 | `SGEMV` | `blas_gemv(a, x, trans, alpha, beta, y)` | `blas::Gemv` | `y ← α·op(A)·x + βy` |
| 2 | `SGER` | `blas_ger(x, y, alpha, a)` | `blas::Ger` | `A ← α·x·yᵀ + A` |
| 3 | `SGEMM` | `blas_sgemm(a, b, trans_a, trans_b, alpha, beta, c)` | `blas::Sgemm` | `C ← α·op(A)·op(B) + βC` |

**从 BLAS 例程到张量接口**

- 向量长度、矩阵维度、向量增量和主维间距均从张量的形状与步长推导。向量仅接受正步长，矩阵同时支持行主序与列主序。地址重叠限制见第 3.2 节。
- 按[贡献指南](../CONTRIBUTING.md)将只读张量放在属性之前，所有可写张量放在末尾。因而 SCAL 先传 `alpha`，ROT 先传 `c`、`s`，ROTM 先传只读设备张量 `param`。五项归约将上游标量返回值写入调用方提供的零维设备张量 `out`。
- 每组内保留上游的参数顺序。`SGEMV` 和 `SGEMM` 先传布尔转置标志，再传 `alpha`、`beta`。所有属性均须显式传入。

**与相近 PyTorch 接口的区别**

- [`torch.dot`](https://docs.pytorch.org/docs/stable/generated/torch.dot.html) 和 `blas_dot` 都对两个等长的一维张量求内积。`torch.dot` 返回张量，关键字参数 `out` 可省略。`blas_dot` 采用 `SDOT` 的单精度约定，与其他 BLAS 归约一样要求传入设备标量 `out`，写入后返回 `None`。
- [`torch.addmv`](https://docs.pytorch.org/docs/stable/generated/torch.addmv.html)、[`torch.addr`](https://docs.pytorch.org/docs/stable/generated/torch.addr.html) 和 [`torch.addmm`](https://docs.pytorch.org/docs/stable/generated/torch.addmm.html) 将可广播的加数 `input` 放在首位，允许另传 `out`。GEMV、GER 和 SGEMM 直接更新末尾的 `y`、`a` 和 `c`，要求形状完全匹配。GEMV 和 SGEMM 显式指定转置，GER 对原矩阵的系数固定为 1。
- [`torch.argmax`](https://docs.pytorch.org/docs/stable/generated/torch.argmax.html) 和现有 [Argmax](../src/base/argmax.h) 按元素值取从 0 开始的索引。`blas_iamax` 按绝对值取从 1 开始的索引。

**如何选择仓库入口**

需要广播时使用原有 [Copy](../src/base/copy.h)，等长向量复制可用 `blas_copy`。现有 [Gemm](../src/base/gemm.h) 单独写入 `y`，当前有效 β 固定为 0。要在已有 `c` 上累加矩阵乘积，可调用 `blas_sgemm(a, b, False, False, 1.0, 1.0, c)`。

### 2.2 Python 调用

下列两个示例都计算 `y ← 2x + y`。将当前流的原始句柄传给 `stream`，使计算与同一流上的张量初始化顺序一致。示例末尾的 `.cpu()` 仅用于核对结果。

**Cambricon** 使用 `torch_mlu` 提供的设备和队列。

```python
import torch
import torch_mlu
import infini.ops as ops

x = torch.tensor([1.0, 2.0], device="mlu", dtype=torch.float32)
y = torch.tensor([3.0, 4.0], device="mlu", dtype=torch.float32)
stream = torch.mlu.current_stream().mlu_stream
ops.blas_axpy(x, 2.0, y, stream=stream)
assert y.cpu().tolist() == [5.0, 8.0]
```

**MetaX** 使用 MACA 版 PyTorch 的 CUDA 兼容接口。

```python
import torch
import infini.ops as ops

x = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32)
y = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float32)
stream = torch.cuda.current_stream().cuda_stream
ops.blas_axpy(x, 2.0, y, stream=stream)
assert y.cpu().tolist() == [5.0, 8.0]
```

函数名用于计算，类名用于查询实现。例如，在对应构建中，`ops.BlasAxpy.active_implementation_indices("cambricon")` 或 `ops.BlasAxpy.active_implementation_indices("metax")` 返回 `[0]`。通常省略实现索引即可，测试时可显式传入 `implementation_index=0`。

### 2.3 C++ 调用

包含 `<infini/ops.h>` 后可直接调用 `infini::ops::blas::Axpy::Call(x, 2.0f, y)`。需要指定流时，将流写入 [Handle](api/core-types.md)，再传入 `Handle` 和 `Config`。下例假设调用方已选中张量所在设备。

```cpp
#include <infini/ops.h>

void UpdateY(infini::ops::Tensor x, infini::ops::Tensor y, void* stream) {
  infini::ops::Handle handle;
  handle.set_stream(stream);
  infini::ops::Config config;
  infini::ops::blas::Axpy::Call(handle, config, x, 2.0f, y);
}
```

## 3. 共享校验与数值语义

### 3.1 数据类型与布局

所有张量须在同一设备上，调用方须在执行前选中该设备。两个后端在每次执行时都会[检查当前设备](../src/common/op_utils/blas.h)，即使遇到空向量更新、`alpha=0` 的 AXPY 等无需写入的调用，也会在提前返回前完成检查。当前设备不匹配时，Python 调用抛出 `ValueError`，输出保持不变。

输入数据和普通结果使用 FP32。系数 `alpha`、`beta` 及 ROT 的 `c`、`s` 为主机 `float`，转置标志为 `bool`。两个后端的归约都无需调用方分配工作空间。五项归约都写入形状为 `()` 的零维设备张量，DOT、ASUM、NRM2 写 FP32，IAMAX、IAMIN 写 INT32。例如，索引结果可用 `torch.empty((), device=x.device, dtype=torch.int32)` 分配。

Python 绑定拒绝 `is_neg()` 为真的惰性取负视图，例如复数张量 `z` 的 `z.conj().imag`。这类视图的取负标记无法从数据地址和步长还原。[函数调用、类构造和实例调用](../tests/test_blas_copy.py)都会在读写前抛出 `ValueError`。只读输入可先用 [`torch.resolve_neg(x)`](https://docs.pytorch.org/docs/stable/generated/torch.resolve_neg.html) 得到实际取负后的张量，再传入算子。可写目标应直接传入需要更新的普通张量。

- **向量**必须是一维正步长视图，空向量也要求正步长。Level 1 的成对向量等长，允许步长不同。步长以元素计，逻辑下标 i 对应偏移 `i × inc`。索引归约写入 `i + 1`，两端均要求长度不超过 `INT32_MAX`。
- **矩阵**的物理形状为 `(r, c)` 时，行主序接受步长 `(ld, 1)` 且 `ld ≥ c`，列主序接受 `(1, ld)` 且 `ld ≥ r`。主维间距 ld 允许包含填充，写入只覆盖逻辑元素。空矩阵也按此规则判断，例如形状 `(3, 0)` 可用步长 `(0, 1)`。
- **转置**只改变逻辑维度和步长的解释，与物理存储顺序独立。SGEMM 的三个矩阵可分别采用不同布局。MetaX 额外要求向量长度、向量步长、矩阵两维及两个物理步长均可用有符号 32 位整数表示。

| 算子 | 形状要求 |
| --- | --- |
| GEMV | `op(A).shape == (len(y), len(x))` |
| GER | `A.shape == (len(x), len(y))` |
| SGEMM | `op(A)`、`op(B)`、C 分别为 `(M, K)`、`(K, N)`、`(M, N)` |

例如，`a` 的形状为 `(3, 5)`，步长为 `(8, 1)`，每行有 3 个填充位置。调用 `blas_gemv(a, x, True, 1.0, 0.0, y)` 时，逻辑矩阵为 `(5, 3)`，读取长度 3 的 `x`，写回长度 5 的 `y`。

### 3.2 地址重叠与实例缓存

[公共校验](../src/common/op_utils/blas.h)检查非空视图的首地址、元素对齐及最大偏移能否安全换算为字节区间。空视图不占访问区间。两个只读参数可共享存储，例如 DOT 可传入同一个向量两次，SGEMM 的 A 和 B 也可以共享存储。不同参数只要有一方可写，其地址区间就必须分离。C 因此不能与 A 或 B 重叠。

区间包含跨步访问留下的空隙，同一缓冲区中交错的奇偶视图也可能被拒绝。缓存中的 `Layout` 保留张量几何信息，清除数据地址。执行时重新核对本次布局和地址，即使命中缓存也会拒绝新增的重叠。[AXPY 测试](../tests/test_blas_axpy.py)覆盖了相同形状和步长、仅改变输出地址的情形。

### 3.3 ROTM 系数

`param` 是同设备上长度为 5、步长为 1 的 FP32 向量，顺序为 `[flag, h11, h21, h12, h22]`，不得与 x 或 y 重叠。调用方保证 flag 合法。主机校验元数据，设备按 flag 选择系数，未使用的项不参与运算。两项输出都用原始 x、y 计算。

| flag | 新 x | 新 y |
| --- | --- | --- |
| -2 | x | y |
| -1 | `h11·x + h12·y` | `h21·x + h22·y` |
| 0 | `x + h12·y` | `h21·x + y` |
| 1 | `h11·x + y` | `−x + h22·y` |

### 3.4 空输入、零系数与特殊值

以下规则适用于已通过参数校验的调用。

| 条件 | 行为 |
| --- | --- |
| 空向量 | 向量更新和旋转无写入，数值归约写 `0.0`，索引归约写 `0` |
| IAMAX、IAMIN | 无 NaN 时，绝对值相同取最小逻辑索引，包括正负零。含 NaN 时，Cambricon 取首个 NaN 的位置，MetaX 遵循当前 mcBLAS 版本 |
| NRM2 | 全零结果为零，NaN 优先于无穷传播。极端有限值的精度差异见第 5.3 节 |
| AXPY、GER 的 α 为 0 | 目标保持原值 |
| GEMV、GER 的任一矩阵维度为 0 | 直接返回。即使 GEMV 的 y 非空，也不乘 β |
| SGEMM 的 M 或 N 为 0 | C 保持原值 |
| 非空输出的 SGEMM 且 K 为 0 | 仅按 β 缩放 C，忽略 α |
| 非空矩阵的 GEMV、SGEMM | α 为 0 时只按 β 缩放输出。β 为 0 时旧输出不参与计算。乘积跳过且 β 为 0 时写零 |

例如，GEMV 处理 `(3, 0)` 的 A 时保留原 y。SGEMM 处理 `(3, 0)` 与 `(0, 2)` 的乘积时，若 β 为 0，则将 `(3, 2)` 的 C 清零。

## 4. Cambricon 原生实现

在 [Cambricon BLAS 目录](../src/native/cambricon/ops/blas/)中，每个算子的 `kernel.h` 定义设备特化和启动参数，`kernel.mlu` 实现启动函数和 BANG C 内核。[contract.h](../src/native/cambricon/ops/blas/common/contract.h) 将共享校验绑定到 Cambricon 设备类型，提供任务数计算、队列选择和启动错误检查。各算子在同一个注册实现内根据形状和步长选择执行路径。

### 4.1 向量更新与旋转

AXPY、SCAL、COPY、SWAP、ROT 和 ROTM 共用[向量分块逻辑](../src/native/cambricon/ops/blas/common/update.h)。任务按各自的工作量选择块长，以 1,024 个 FP32 元素为单位，最多 8,192 个。尾块只搬运有效元素。

[搬运函数](../src/native/cambricon/ops/blas/common/vector.h)对单位步长使用连续拷贝。非单位步长在字节步长和重复次数满足二维 DMA 限制时使用批量跨步拷贝，否则逐元素访问。[旋转内核](../src/native/cambricon/ops/blas/common/rotation.h)先将两组原值读入 NRAM，算出两组结果后再写回，避免先写 x 影响 y。

### 4.2 归约

五项归约均通过[一次内核启动](../src/native/cambricon/ops/blas/common/reduction_cluster.h)完成。长度小于 1,024 时使用单核。其余情况使用一个 Union1，四个计算核分别处理连续区间，将局部结果写入共享 SRAM。簇内同步后，0 号核按区间顺序合并并写回设备标量。

- **DOT 与 ASUM** 使用[补偿求和](../src/native/cambricon/ops/blas/common/reduction.h)。若并行 DOT 的合并结果为无穷或 NaN，0 号核按原顺序重算，以处理局部和溢出后本应相消的情况。
- **[NRM2](../src/native/cambricon/ops/blas/nrm2/kernel.mlu)** 维护缩放因子和归一化平方和。合并时统一到较大的缩放因子，再计算 `scale × sqrt(ssq)`。遇到无穷后仍继续检查 NaN。
- **[IAMAX 与 IAMIN](../src/native/cambricon/ops/blas/common/reduction_index.h)** 清除 FP32 符号位后按位模式比较绝对值，保留非规格化数的顺序。每个局部结果携带全局逻辑索引，按序合并时保留首个并列项或首个 NaN。

### 4.3 矩阵运算

| 算子 | 工作划分与数据复用 |
| --- | --- |
| [GEMV](../src/native/cambricon/ops/blas/gemv/kernel.mlu) | 按逻辑输出行分配任务。α 非零、x 长度不超过 1,024 且输出行数大于任务数时，每个任务加载一次 x 并跨行复用。其余非零乘积按内积分块累加。 |
| [GER](../src/native/cambricon/ops/blas/ger/kernel.mlu) | 沿 A 的连续维分块，在多个行或列之间复用同一向量片段。两种布局都先计算 `αx`，再乘 y。 |
| [SGEMM](../src/native/cambricon/ops/blas/sgemm/kernel.mlu) | 每个 4×64 输出块由一个任务独占，沿 K 维每次处理 32 项。完成 FP32 累加后只应用一次 α 和 β。 |

SGEMM 仅在有效 K 至少为 32、逻辑 B 的列步长为 1 且行字节步长不超过 `INT32_MAX` 时，使用两个 B 面板缓冲区交替预取和计算。其余布局根据实际步长加载，边缘块只访问有效行列。

## 5. MetaX 与 CUDA 兼容层

### 5.1 库调用与流

[vector.h](../src/native/cuda/ops/blas/vector.h) 和 [matrix.h](../src/native/cuda/ops/blas/matrix.h) 以 `Backend` 为模板参数，负责校验、布局转换和库调用。共享的 [mcblas.h](../src/native/cuda/metax/ops/blas/mcblas.h) 通过 `MetaxBlas` 映射 SDK 符号，复用[原有 MetaX 适配](../src/native/cuda/metax/blas.h)中的库类型和矩阵乘入口。

每个算子在独立的 `<算子名>/mcblas.h` 中注册设备特化，例如 [axpy/mcblas.h](../src/native/cuda/metax/ops/blas/axpy/mcblas.h)。因此可以按算子裁剪实现。[生成器测试](../tests/test_generate_wrappers.py)同时选入 `blas_axpy` 的实现和 `blas_copy` 的公共接口，验证即使两者在同一批次生成，设置了 `public_api_only` 的 `blas_copy` 也不会注册实现。

[common.h](../src/native/cuda/ops/blas/common.h) 按线程和设备维护独立于原有 Gemm 的句柄。每次取用句柄时重新绑定调用方的流并设置指针模式。ROTM 的参数向量和五项归约的输出位于设备上，使用设备指针模式。其他调用使用主机指针模式传递标量系数。向量和矩阵数据均留在设备上。

| 运算 | mcBLAS 入口 |
| --- | --- |
| AXPY、SCAL、COPY、SWAP | `mcblasSaxpy`、`mcblasSscal`、`mcblasScopy`、`mcblasSswap` |
| ROT、ROTM | `mcblasSrot`、`mcblasSrotm` |
| DOT、ASUM、NRM2 | `mcblasSdot`、`mcblasSasum`、`mcblasSnrm2` |
| IAMAX、IAMIN | `mcblasIsamax`、`mcblasIsamin` |
| GEMV、GER | `mcblasSgemv`、`mcblasSger` |
| SGEMM | `mcblasGemmStridedBatchedEx`，仅缩放 C 时使用 `mcblasSgeam` |

### 5.2 行主序如何映射到列主序

行主序矩阵的内存可以直接解释为其转置的列主序视图。适配层保留物理主维间距，通过调整库参数避免额外的转置拷贝。

- **GEMV** 对行主序 A 交换物理行列数并反转逻辑转置标志。列主序 A 直接使用原标志。
- **GER** 更新行主序 A 时，按 `Aᵀ ← α·y·xᵀ + Aᵀ` 交换 x、y 及各自的步长。
- **SGEMM** 写入行主序 C 时，计算 `Cᵀ ← α·op(B)ᵀ·op(A)ᵀ + β·Cᵀ`，交换两个输入和 M、N，再按各自布局折算转置标志。库调用指定 FP32 计算，批量固定为 1。若 K 或 α 为零且 C 非空，β 为 1 时直接返回，否则使用 `mcblasSgeam` 原地缩放 C。

### 5.3 数值差异

MetaX 的极端输入结果受 mcBLAS 版本和运算顺序影响。下表是 C550、MACA 3.2.1 环境中的观察，其他版本可能不同。

| 场景 | 观察结果 |
| --- | --- |
| [DOT](../tests/test_blas_dot.py) 与 [NRM2](../tests/test_blas_nrm2.py) | DOT 相消时可能丢失小项，局部和也可能溢出。即使真实范数可用 FP32 表示，NRM2 仍可能上溢或下溢。 |
| [GEMV](../tests/test_blas_gemv.py) | 用矩阵行 `[1e8, 1, -1e8]` 与全 1 向量做内积，行主序结果为 1，列主序结果为 0。 |
| [GER](../tests/test_blas_ger.py) | A 初始为零，α 为 `1e30`，x、y 的元素分别为 `1e-20`、`1e20`。行主序因中间乘积溢出得到正无穷，列主序得到约 `1e30`。 |

## 6. 构建与验证

### 6.1 定向构建

在仓库根目录运行。参考[构建说明](build.md)安装匹配的 InfiniRT 并设置 `INFINI_RT_ROOT`。以下命令使用 `--no-build-isolation --no-deps`，须在各平台的 Python 环境中预先安装 [pyproject.toml](../pyproject.toml) 所列构建依赖和开发依赖，并使用对应的 PyTorch 版本。

| 平台 | 构建选项 | 环境要求 |
| --- | --- | --- |
| Cambricon | `WITH_CAMBRICON=ON` | `NEUWARE_HOME`、`cncc`、`torch_mlu`。当前编译目标为 `mtp_592` |
| MetaX | `WITH_METAX=ON` | `MACA_PATH`、`mxcc`、MACA 版 PyTorch 和完整 SDK（含 mcruntime、mcdnn、mcBLAS） |

默认 smoke 构建不含 BLAS 绑定。用 `INFINI_OPS_OPS` 显式选入全部 14 项及原有 `copy` 和 `gemm`。Cambricon 的 `.mlu` 文件仍由 [CMake](../src/CMakeLists.txt) 递归收集。若在同一源码目录切换后端，应分开构建，避免并发写入 `generated/`。

在 MetaX 环境中，将第一行的 `cambricon` 改为 `metax`。

```bash
export BLAS_DEVICE=cambricon
case "$BLAS_DEVICE" in
  cambricon)
    backend=WITH_CAMBRICON
    export CPLUS_INCLUDE_PATH="$NEUWARE_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    ;;
  metax) backend=WITH_METAX ;;
esac
export BLAS_OPS=blas_axpy,blas_scal,blas_copy,blas_swap,blas_rot,blas_rotm,blas_dot,blas_asum,blas_nrm2,blas_iamax,blas_iamin,blas_gemv,blas_ger,blas_sgemm
python -m pip install '.[dev]' --no-build-isolation --no-deps \
  -Ccmake.define.INFINI_RT_ROOT="$INFINI_RT_ROOT" \
  -Ccmake.define.AUTO_DETECT_DEVICES=OFF -Ccmake.define.AUTO_DETECT_BACKENDS=OFF \
  -Ccmake.define.WITH_CPU=ON "-Ccmake.define.${backend}=ON" \
  -Ccmake.define.INFINI_OPS_OPS="$BLAS_OPS,copy,gemm"
```

### 6.2 确认注册和实际测试覆盖

在同一环境中执行以下检查。裁剪构建可能使整个测试模块跳过，因此先确认设备和每个 Python 入口均可用，目标平台的实现索引为 `[0]`，CPU 没有注册实现。

```bash
python - <<'PY'
import os
import torch
import infini.ops as ops

platform = os.environ["BLAS_DEVICE"]
if platform == "cambricon":
    import torch_mlu

    assert torch.mlu.is_available()
else:
    assert platform == "metax" and torch.cuda.is_available()

for name in os.environ["BLAS_OPS"].split(","):
    cls = getattr(ops, "".join(p.capitalize() for p in name.split("_")))
    assert callable(getattr(ops, name)), name
    assert cls.active_implementation_indices(platform) == [0], name
    assert not cls.active_implementation_indices("cpu"), name
PY

export INFINI_OPS_INSTALL_PREFIX="$(python -c 'import infini, pathlib; print(pathlib.Path(infini.__file__).parent)')"
python -m pytest -q -rs tests/test_generate_public_operator_header.py \
  tests/test_generate_torch_ops.py tests/test_generate_wrappers.py
python -m pytest -v -rs tests/test_blas_*.py tests/test_copy.py tests/test_gemm.py \
  --devices "$BLAS_DEVICE"
```

核对每个 BLAS 模块在目标设备上都有实际通过的用例，单独检查平台限制和缺少设备导致的跳过。[AXPY 的设备检查](../tests/test_blas_axpy.py)需要至少两张可见的加速卡。测试切换当前设备后，分别验证普通调用、零系数调用和空向量调用都会被拒绝。

[公共头文件生成测试](../tests/test_generate_public_operator_header.py)检查以标量开头的 `Make` 和 `CanMake` 重载是否转发到 `OperatorFactory`。C++ 测试从安装目录读取公共头文件和库。[Scal](../tests/test_blas_scal.py) 和 [Rot](../tests/test_blas_rot.py) 分别在首个张量前传入一个和两个标量，验证 `CanMake`、`Make` 和 `Call` 都能从后续张量选择设备。其他用例覆盖 AXPY 的显式 `Handle`、非法步长和已构造实例的布局复查，以及 GEMV 的空矩阵元数据。

14 个 `tests/test_blas_*.py` 模块按算子组织。[blas_utils.py](../tests/blas_utils.py) 集中提供向量构造、归约校验和 mcBLAS 对照函数。普通输入用独立参考值检查结果，同时验证只读输入和填充区。COPY、SWAP 逐位比较，索引结果精确比较。用例覆盖分块边界、非单位步长、混合矩阵布局、转置、零系数、地址重叠及非默认流。

在 MetaX 上，DOT、NRM2、GEMV、GER 的部分极端值用例会先根据独立参考值和已知的舍入或溢出行为检查 mcBLAS 结果，再校验算子输出。IAMAX、IAMIN 含 NaN 的用例按当前 mcBLAS 版本核对索引，只验证适配层与库的一致性。
