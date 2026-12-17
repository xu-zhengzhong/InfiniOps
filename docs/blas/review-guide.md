# InfiniOps BLAS 算子接入设计与框架影响

## 1. 评审范围与设计目标

本文对照固定的 master 基线 `a95428f` 与阶段 1 交接版本 `0ea64ab`。
**MetaX 和 Cambricon 已各接入 4 个 FP32 向量算子。** 两端使用同一套接口和
输入校验，分别调用 mcBLAS 和 BANG C 原生内核。其余 29 个算子仍在规划中。

新算子以目标 mcBLAS 基础例程为语义参考，保留向量增量、设备标量和原位更新约定。
[现有算子框架](../api/operators.md)继续负责设备选择、实例缓存、Python 绑定和 C++
调用入口。`src/`、`scripts/` 和 `tests/` 下共新增 30 个文件，对已有文件的
修改仅涉及[包装代码生成器](../../scripts/generate_wrappers.py)的一行命名空间配置。

评审时可先看[第 6 节的影响表](#6-对原有框架的影响)，再沿第 2 至 5 节的 AXPY 示例核对实现。
从仓库根目录运行以下命令，可以分别查看全部代码变更和对已有代码的修改。

```bash
git diff --stat a95428f..0ea64ab -- src scripts tests
git diff --diff-filter=M a95428f..0ea64ab -- src scripts tests
```

## 2. 从目录结构看一次 AXPY 调用

AXPY 将 `alpha * x` 累加到 `y`。四个算子各自拥有基类和设备实现，通用逻辑
放在同层的 `blas/vector.h` 中。下图只展开 AXPY 相关文件。

```text
src/
├── base/
│   ├── blas_axpy.h                         算子签名、布局、缓存键特化
│   └── blas/vector.h                       四个算子共用的向量校验
├── operator.h                              沿用现有分派与缓存机制
└── native/
    ├── cuda/metax/ops/
    │   ├── blas_axpy/mcblas.h              调用 mcblasSaxpy
    │   └── blas/vector.h                   设备模式句柄、流、负增量换址
    └── cambricon/ops/
        ├── blas_axpy/kernel.h              注册实现并传递本次调用参数
        ├── blas_axpy/kernel.mlu            启动函数与 BANG C 内核
        └── blas/vector.h                   设备保护、任务数、队列
```

构建时，[CMake](../../src/CMakeLists.txt) 把启用的设备和算子选集传给生成器。
生成器从基类文件名推导 C++ 类型，查找该类型在目标设备上的实现特化，再生成
绑定、分派入口和 C++ 显式实例化。运行时，普通函数调用经过以下路径。

```text
Python  ops.blas_axpy(...)                 C++  blas::Axpy::Call(...)
              ↓                                          ↓
generated_dispatch::CallBlasAxpy       detail::OperatorFactory<blas::Axpy>::Call
              └─────────────────────┬────────────────────┘
                                    ↓
                       Operator<blas::Axpy>::Call
                                    ↓
                       构造缓存键，查询线程内缓存
                       ├─ 未命中 → Make 选择并构造实现
                       └─ 已命中 → 复用已有实例
                                    ↓
                       传入本次调用的流和张量，复核参数
                       ├─ MetaX     → mcblasSaxpy
                       └─ Cambricon → LaunchAxpy → AxpyKernel
```

两个入口在库内共用 [`Operator::Call`](../../src/operator.h)。图中的 C++ 路径
对应[安装后的公共头](../../include/infini/ops.h)，由[公共头生成脚本](../../scripts/generate_public_operator_header.py)
将调用转给库中的工厂。调用方只需包含 `<infini/ops.h>`。

## 3. 公共接口与写入语义

为什么单独增加 `blas_copy`？已有的 [`copy(src, non_blocking, out)`](../../src/base/copy.h)
支持将输入广播到输出形状。例如长度为 1 的输入可以广播到长度为 4 的输出。
[`blas_copy(x, y)`](../../src/base/blas_copy.h) 要求两者都是等长的 FP32 向量，
该例会被拒绝。独立入口让调用方明确选择语义，也保留了旧接口的参数和行为。

| Python 函数 | C++ 类（位于 `infini::ops::blas`） | 写入结果 | MetaX 例程 |
| --- | --- | --- | --- |
| `blas_copy(x, y)` | `Copy` | 将 `x` 逐位复制到 `y` | `mcblasScopy` |
| `blas_swap(x, y)` | [`Swap`](../../src/base/blas_swap.h) | 交换 `x` 和 `y` 的原值 | `mcblasSswap` |
| `blas_scal(alpha, x)` | [`Scal`](../../src/base/blas_scal.h) | `x ← alpha * x` | `mcblasSscal` |
| `blas_axpy(alpha, x, y)` | [`Axpy`](../../src/base/blas_axpy.h) | `y ← alpha * x + y` | `mcblasSaxpy` |

所有张量都必须位于同一设备，类型为 FP32。向量为一维，`x` 和 `y` 同时出现时必须等长。
向量长度和增量取自 `size(0)` 和 `stride(0)`，增量以元素为单位。
`alpha` 是形状为 `()` 的 FP32 设备张量，不能用 Python 数值或形状为 `(1,)` 的向量替代。
调用方提供可写张量并保证操作完成前缓冲区有效。Python 函数返回 `None`，
可选关键字参数为 `stream=0` 和 `implementation_index=None`。

下面的例子使用[阶段 1 的复测输入](stage-1-handoff.md)和仓库的
[`get_stream`](../../tests/utils.py)。在已安装专项构建的环境中从仓库根目录运行，
MetaX 使用 `"cuda"`，Cambricon 将 `device` 改为 `"mlu"`。

```python
import infini.ops as ops
import torch
from tests.utils import get_stream

device = "cuda"
alpha = torch.tensor(-2.0, dtype=torch.float32, device=device)
x = torch.tensor([1, -2, 4], dtype=torch.float32, device=device)
y = torch.tensor([-3, 5, 7], dtype=torch.float32, device=device)
result = ops.blas_axpy(alpha, x, y, stream=get_stream(device), implementation_index=0)
assert result is None
assert y.cpu().tolist() == [-5.0, 9.0, -1.0]
```

对相同的设备张量，C++ 默认调用可写成下面的形式。构造带步长视图和回读的完整
示例见 [`tests/blas_vectors.cc`](../../tests/blas_vectors.cc)。

```cpp
#include <infini/ops.h>

using infini::ops::Tensor;

void Accumulate(const Tensor alpha, const Tensor x, Tensor y) {
  infini::ops::blas::Axpy::Call(alpha, x, y);
}
```

## 4. 框架接入与缓存安全

### 从文件名生成独立入口

[生成器改动](../../scripts/generate_wrappers.py)沿用 `special`、`linalg` 和 `fft`
的命名规则，只扩展前缀表。

```diff
-_OP_NAMESPACE_PREFIXES = ("special", "linalg", "fft")
+_OP_NAMESPACE_PREFIXES = ("special", "linalg", "fft", "blas")
```

按旧规则，`blas_axpy.h` 会被解析为 `BlasAxpy`，无法匹配实现声明中的
`blas::Axpy`。加入前缀后，C++ 使用嵌套命名空间，Python 仍保留完整名称。

| 基类文件 | C++ 类型（相对 `infini::ops`） | Python 类 | Python 函数 |
| --- | --- | --- | --- |
| `copy.h` | `Copy` | `Copy` | `copy` |
| `blas_copy.h` | `blas::Copy` | `BlasCopy` | `blas_copy` |
| `blas_axpy.h` | `blas::Axpy` | `BlasAxpy` | `blas_axpy` |

[`Axpy`](../../src/base/blas_axpy.h) 继承 `Operator<Axpy>`，构造时记录向量的设备、
长度和增量。设备实现分别特化 `Operator<blas::Axpy, Device::Type::kMetax, 0>`
和 `Operator<blas::Axpy, Device::Type::kCambricon, 0>`。槽位按算子和设备划分，
两个实现都使用原生槽位 0，不参与旧 `Copy` 或 `Gemm` 的实现选择。

### 相同布局换了地址，为什么需要再次校验

通用缓存键按张量元数据匹配，不包含数据地址。假设先用两块独立缓冲区执行
AXPY，再传入同样长度和步长的 `x = buf[:-1]`、`y = buf[1:]`。若只在首次
构造时判重，缓存命中就可能绕过校验。此时写入 `y[0]` 可能覆盖尚未读取的 `x[1]`。

四个算子各自特化 `CacheKeyBuilder`，共用
[`VectorCacheKey`](../../src/base/blas/vector.h)。它把**本次操作数是否合法**加入缓存键。

```cpp
return ops::detail::CacheKey::Build(config.implementation_index(),
                                    Key::ValidOperands(args...), args...);
```

合法换址仍可复用实例。每次执行使用本次传入的地址和流，设备端读取当前的
`alpha` 值。非法换址无法命中合法实例，普通调用在选择实现时由
`supports()` 拒绝。直接调用预构造对象时，后端也会检查 `supports()` 和
`VectorLayout::Matches`，Release 下参数不合法会输出诊断并返回，避免写入。

[公共校验](../../src/base/blas/vector.h)还限定了以下边界。

- 长度和非零增量必须能用有符号 32 位整数表示。非空向量检查地址对齐和
  字节跨度计算是否溢出。空向量通过校验后直接返回。
- 不同参数间只要涉及写入，就按包含步长间隙的完整字节跨度判重。对长度为 8 的连续
  缓冲区，`buf[::2]` 和 `buf[1::2]` 虽然没有共同元素，跨度仍相交，因此会被拒绝。
  AXPY 中只读的 `alpha = x[0]` 允许与 `x` 共享地址。
- C++ 的 `blas::Copy`、`blas::Swap`、`blas::Axpy` 支持负增量。
  `blas::Scal` 只接受正增量。

## 5. 同一份契约如何在两个后端执行

### MetaX 用独立句柄隔离标量指针模式

[原有 GEMM](../../src/native/cuda/ops/gemm/blas.h) 将主机上的系数地址传给库。
AXPY 则直接传入设备张量 `alpha` 的地址。指针模式是 mcBLAS 句柄的状态，
复用并修改 GEMM 的句柄会影响后续调用对系数地址的解释。

[MetaX 向量实现](../../src/native/cuda/metax/ops/blas/vector.h)按线程和设备分别
持有句柄，首次创建时设置 `MCBLAS_POINTER_MODE_DEVICE`，每次提交都绑定调用方的流。
[`blas_axpy/mcblas.h`](../../src/native/cuda/metax/ops/blas_axpy/mcblas.h)
将本次传入的地址与已核对的布局交给库。

```cpp
return mcblasSaxpy(
    handle, n, static_cast<const float*>(alpha.data()),
    blas::metax::LowAddress(x), static_cast<int>(x_.inc),
    blas::metax::LowAddress(y), static_cast<int>(y_.inc));
```

负增量是两端寻址方式的主要区别。以长度 3、增量 −2 的视图为例，若
`data()` 指向底层数组下标 5，则逻辑访问顺序为 5、3、1。mcBLAS 接收低地址，
所以 `LowAddress` 将起点移到下标 `5 + (3 - 1) * (-2) = 1`，仍传入增量 −2。

### Cambricon 从逻辑首地址直接寻址

在同一例子中，[启动器](../../src/native/cambricon/ops/blas_axpy/kernel.h)保留下标 5 对应的逻辑首地址。
[公共提交逻辑](../../src/native/cambricon/ops/blas/vector.h)在目标设备上确定任务数，
将调用方的流作为 CNRT 队列传给 `LaunchAxpy`。
[BANG C 内核](../../src/native/cambricon/ops/blas_axpy/kernel.mlu)按任务划分逻辑区间，
用有符号 64 位偏移量访问每个元素。

```cpp
const float scale = *alpha;
if (scale == 0.0F) return;
const auto range = ops::cambricon::kernel_utils::GetTaskRange(n);
for (std::int64_t i = range.begin, end = range.end; i < end; ++i) {
  y[i * incy] += scale * x[i * incx];
}
```

这里的零系数分支只适用于 AXPY。阶段 1 在目标 mcBLAS 上实测，`alpha = 0`、
`x = [NaN, +Inf]` 时 AXPY 保留原 `y`。同样的系数用于
[`scal`](../../src/native/cambricon/ops/blas_scal/kernel.mlu) 时仍执行乘法，
直接把输出清零会改变非有限值和有符号零的结果。

## 6. 对原有框架的影响

| 评审点 | 本次新增或修改 | 对已有行为的影响 |
| --- | --- | --- |
| 对外接口 | 四个独立的 `blas_*` 函数和对应的类 | 原 `copy`、`gemm` 的签名、实现和选择顺序保留。现有调用方无需迁移 |
| 共享生成器 | 增加 `blas` 命名空间前缀 | 所有使用该生成器的构建都会读取新规则。后续 `blas_*` 基类须采用 `blas::` 命名空间 |
| 分派与缓存 | 特化四个算子的缓存键和两端的原生实现 | 公共 `Operator`、分派器和其他算子的缓存键均未改动。BLAS 每次调用需校验当前地址 |
| 设备与运行时 | 新增 MetaX 专用句柄和 Cambricon 内核 | 沿用 InfiniRT 的张量、设备保护和流。未为 CPU 或其他后端注册这四项，也未增加 CPU 回退 |
| 构建与安装 | 新增头文件和 4 个 `.mlu` 源文件，复用现有 CMake 规则 | 标准 smoke 选集保持不变。只裁剪生成入口并不能消除所有编译、链接和安装成本 |
| 测试与探测 | 新增算子测试、生成器测试、外部 C++ 用例及 [mcBLAS 探针](../../scripts/blas/probe_mcblas.py) | 探针独立运行，不参与库的运行时分派。标准 smoke 不覆盖四个新入口 |

**如何判断裁剪是否生效？** 以 `-DINFINI_OPS_OPS=blas_copy` 为例，生成的
调用实例化和 Python 绑定只应包含所选算子。检查安装目录里是否还有
`blas_axpy.h` 会得出错误结论。[现有构建规则](../../src/CMakeLists.txt)仍会
安装 `base/` 下的头文件。启用 Cambricon 时，构建还会递归收集 `.mlu` 源文件，
将目标文件链接到库和启用的 Python 扩展中。评审时应核对生成入口和可用实现槽位。

## 7. 回归证据与验证缺口

下表摘自 [2026-12-16 阶段 1 交接记录](stage-1-handoff.md)第 3 至 5 节。
MetaX 实测提交为 `612fccd`，Cambricon 为 `a7b541f`。同平台、对应构建配置下，
按用例和失败环节与固定基线比较。专项基线只选 `copy,gemm`，候选追加四个
`blas_*` 算子。“新增失败 0”表示候选的失败项在基线中均可复现。
本阶段验证正确性和兼容性，未评估性能变化。

| 验证项 | MetaX | Cambricon |
| --- | --- | --- |
| 新增专项 | 49/49 通过 | 49/49 通过 |
| 原 `copy`、`gemm` 与四项共存 | 旧用例结果不变，绑定头与基线一致 | 旧用例结果不变，绑定头与基线一致 |
| 单独选 `blas_copy` | 仅暴露 `BlasCopy`，6 项通过 | 仅暴露 `BlasCopy`，6 项通过 |
| 标准 smoke | 新增失败 0，基线与候选各有 11 项失败 | 新增失败及收集错误均为 0，基线与候选各有 1 项失败和 4 项收集错误 |
| 无裁剪全量 | 新增失败 0，基线与候选各有 40 项失败 | 基线与候选均缺 CNNL Extra v3 工作区查询接口，构建失败，未运行全量 pytest |

每端的 49 项由以下三组组成，单项裁剪复测不重复计数。

- **42 项算子测试**覆盖复制和交换的逐位一致性、非单位步长、空向量、零系数、
  换址后的重叠拒绝以及非默认流。重点可看 [AXPY 用例](../../tests/test_blas_axpy.py)
  和[复用缓存及保护区检查](../../tests/blas_utils.py)。
- **1 项外部 C++ 测试**使用[已安装的头文件和库](../../tests/test_blas_cpp.py)编译并运行，
  核对公共头、链接、正负增量、整数范围及非法换址后的存储内容。
- **6 项生成器测试**用[最小声明](../../tests/test_blas_codegen.py)验证只选旧两项、
  六项共存和四个新算子逐个单选。两端实际构建的单选样本均为 `blas_copy`。

需要复核设备路径时，可按交接记录构建包含上述 6 个算子的专项配置，检查
`ops.BlasAxpy.active_implementation_indices(device)` 是否为 `[0]`，再用
`INFINI_OPS_TRACE_CALLS=1` 核对实际设备与槽位，并同步回读输出。
Cambricon 全量回归需待 CNNL Extra 接口齐备后重建基线与候选，当前没有全量用例差集。

## 8. 从 4 个向量算子扩展到 33 个

后续沿用独立基类、按设备注册和自动生成入口的方式，两端共用一组测试。每增加一个
算子，先明确读写关系与存储布局，再决定哪些校验能复用。下表为[实施计划](implementation-plan.md)
中的后续工作，完整签名和存储约定见 [FP32 接口设计](api.md)。

| 范围 | 待增数量 | 需要补充的契约和校验 |
| --- | ---: | --- |
| Level 1 向量 | 7 | 旋转的双输出、归约的零维结果、极值并列时取第一个逻辑索引（从 1 开始） |
| Level 2 矩阵与向量 | 16 | 列主序主维间距、带宽与压缩布局、三角区读写及原位求解 |
| Level 3 矩阵与矩阵 | 6 | 转置与左右乘、设备标量 `beta`、零内维下对旧结果的处理 |

例如规划中的 `blas_gemm` 将按 `C ← alpha * op(A) * op(B) + beta * C` 更新
调用方的矩阵。即使内维为零，只要输出非空，仍需处理 `beta * C`。
当前向量实现的空向量快速返回不能直接套用到这一场景。已有 `gemm` 仍按原接口使用。

[阶段 0 探针](stage-0-handoff.md)验证了目标 mcBLAS 的 33 个例程，并记录了
`nrm2` 的两项极值限制。InfiniOps 中每个新入口仍需完成注册和双端验证。
