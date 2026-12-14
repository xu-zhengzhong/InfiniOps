# InfiniOps FP32 BLAS 实现评审

`feat/blas` 为 Cambricon 和 MetaX 各提供 **14 个稠密 FP32 BLAS 算子**。相对 `master` 共变更 75 个文件，新增 71 个，修改 4 个。原有 `copy`、`gemm` 的接口和实现保持不变，调用方无需迁移。

## 1. 新增能力与接口边界

| 类别 | 算子 | 写入目标 |
| --- | --- | --- |
| 向量更新与旋转 | AXPY、SCAL、COPY、SWAP、ROT、ROTM | 原地更新一个或两个向量 |
| 向量归约 | DOT、ASUM、NRM2、IAMAX、IAMIN | 零维设备张量，非空输入的索引从 1 开始，类型为 INT32 |
| 矩阵与向量运算 | GEMV、GER | 分别更新向量 y 和矩阵 A |
| 矩阵乘法 | SGEMM | 将乘积与原 C 的加权和写回 C |

[BLAS 接口](blas-design.md)要求输入和输出位于同一设备，向量步长为正。矩阵支持行主序、列主序及填充。

## 2. 一次 AXPY 调用如何到达后端

设 `x = [1, 2]`、`y = [3, 4]`，`stream` 为当前流。AXPY 将 `αx + y` 写回 `y`，返回 `None`。

```python
infini.ops.blas_axpy(x, 2.0, y, stream=stream)
assert y.cpu().tolist() == [5.0, 8.0]
```

| 环节 | 源码入口 | 调用过程 |
| --- | --- | --- |
| 接口定义 | [blas_axpy.h](../src/base/blas_axpy.h) | `infini::ops::blas::Axpy` 声明参数 x、α 和可写向量 y。 |
| 生成绑定 | [绑定生成器](../scripts/generate_wrappers.py) | 生成 Python 函数 `blas_axpy` 和类 `BlasAxpy`。函数经 `CallBlasAxpy` 进入 C++ 分发。 |
| 分发与缓存 | [operator.h](../src/operator.h) | 查询线程内缓存，未命中时按设备创建实例。 |
| 参数校验 | [op_utils/blas.h](../src/common/op_utils/blas.h) | 校验设备、长度和步长，拒绝读写地址区间重叠。 |
| Cambricon | [kernel.h](../src/native/cambricon/ops/blas/axpy/kernel.h)、[kernel.mlu](../src/native/cambricon/ops/blas/axpy/kernel.mlu) | 在指定的 CNRT 队列上启动内核，分块读取 x 和 y，先乘再加，写回 y。 |
| MetaX | [vector.h](../src/native/cuda/ops/blas/vector.h)、[mcblas.h](../src/native/cuda/metax/ops/blas/mcblas.h) | 从张量取得长度和步长，[绑定当前流](../src/native/cuda/ops/blas/common.h)，以主机指针传入 α，调用 `mcblasSaxpy`。 |

**缓存命中后为何还要检查地址？** 在 [AXPY 测试](../tests/test_blas_axpy.py)中，输入固定为 `s[:8]`，先写入 `s[16:24]`，再将输出换成 `s[1:9]`。两次输出的形状和步长相同，后者却与输入共享 7 个元素。后端在写入前拒绝第二次调用，Python 收到 `ValueError`，缓冲区保持不变。

## 3. 对原有项目的影响

### 3.1 哪些文件发生了变化

| 范围 | 新增 | 修改 | 主要内容 |
| --- | ---: | ---: | --- |
| 算子接口 | 14 | 0 | [src/base](../src/base/) 下每个算子一个 `blas_*.h` |
| 公共校验 | 1 | 0 | [blas.h](../src/common/op_utils/blas.h) 提供布局、步长和地址区间检查 |
| Cambricon | 37 | 0 | [14 组内核](../src/native/cambricon/ops/blas/)及分块、归约等公共代码 |
| CUDA 兼容层与 MetaX | 4 | 0 | [向量、矩阵和句柄管理](../src/native/cuda/ops/blas/)共 3 个文件，另有 [mcblas.h](../src/native/cuda/metax/ops/blas/mcblas.h) 注册 MetaX 实现 |
| 测试 | 15 | 2 | 14 个独立测试脚本和 1 个共享模块 [blas_utils.py](../tests/blas_utils.py) |
| 生成脚本 | 0 | 2 | 识别 `blas` 命名空间前缀 |
| **合计** | **71** | **4** | |

**4 个已有文件的改动**不涉及核心分发器、缓存、构建脚本或公共测试框架。

- [generate_wrappers.py](../scripts/generate_wrappers.py) 和 [generate_torch_ops.py](../scripts/generate_torch_ops.py) 各改一行，在命名空间前缀表中加入 `blas`。`blas_copy` 对应 `blas::Copy`，`copy` 仍对应 `Copy`。
- [test_generate_torch_ops.py](../tests/test_generate_torch_ops.py) 检查 C++ 类型名。[test_generate_wrappers.py](../tests/test_generate_wrappers.py) 验证 `BlasCopy` 与 `Copy` 的 Python 绑定、C 描述符及 C++ 分发相互独立，并检查 MetaX 归约算子注册。

### 3.2 现有调用是否受影响

**复制与广播。** 原有 [copy](../src/base/copy.h) 可将 `(1, 64)` 的输入[广播到 `(15, 64)`](../tests/test_copy.py)。新增 [blas_copy](../src/base/blas_copy.h) 只复制等长的一维 FP32 向量，源和目标的步长可以不同。例如，[将 1 个元素复制到长度为 8 的向量](../tests/test_blas_copy.py)时，`blas_copy` 会报错，目标保持不变。

**矩阵乘法与累加。** 原有 [Gemm](../src/base/gemm.h) 写入独立输出 `y`，目前不支持输入 C，有效 β 固定为 0。新增 [blas_sgemm](../src/base/blas_sgemm.h) 执行 `C ← α·op(A)·op(B) + β·C`。设 A、B、C 是值分别为 2、3、4 的 1×1 矩阵。取 α = β = 1，C 更新为 `2 × 3 + 4 = 10`。改用 β = 0 后，[即使原 C 为 NaN](../tests/test_blas_sgemm.py)，结果仍为 6。

### 3.3 构建与依赖

沿用 `WITH_CAMBRICON` 和 `WITH_METAX`，MetaX 复用[已有的 mcBLAS 依赖](../CMakeLists.txt)。只有这两个后端注册了 BLAS 实现，没有 CPU 或 ATen 回退。

[默认 smoke 构建](../src/CMakeLists.txt)不选入 BLAS 绑定。若启用 Cambricon 且找到 `cncc`，CMake 仍会递归收集并编译新增的 14 个 `.mlu` 文件。

## 4. 维护者需要关注的取舍

- **原地写入。** 重叠检查包含步长间隙，可能拒绝同一缓冲区的奇偶交错视图。两端目前每个算子各有一个实现。若将来引入多实现调优，试跑前须保护原始数据，避免重复累加。
- **后端差异。** MetaX 按线程和设备复用 BLAS 句柄，每次调用重设流和指针模式，不影响原有 Gemm 的句柄。索引归约遇到 NaN 时，Cambricon 取首个 NaN 的位置，MetaX 遵循所用 mcBLAS 版本的行为。
- **异常处理。** 两端用 C++ 异常报告部分非法输入和运行时错误，与[贡献规范](../CONTRIBUTING.md)中禁用异常的要求冲突。调整错误处理时，需在 Release 构建中保留地址和重叠检查。

## 5. 验证结果与待确认事项

| 验证项 | 结果与覆盖范围 |
| --- | --- |
| Cambricon BLAS | 14 个内核均编译通过。368 项测试通过，跳过 2 项 MetaX 专属用例。 |
| 生成器 | 两个生成器测试模块共 73 项通过。 |
| Cambricon 原有 Copy、Gemm | 292 项通过。Gemm 跳过 1,251 项，其中转置 1,125 项、BF16 125 项、需要加速器 ATen 实现 1 项。 |
| MetaX BLAS | 此前在 C550、MACA 3.2.1 上有 370 项通过记录，当前版本尚未真机复验。 |

**合入前优先补齐 MetaX 回归。** 用 [`INFINI_OPS_OPS`](build.md) 选入 14 个 BLAS 算子及 `copy`、`gemm`，逐模块核对跳过原因。部分极端值用例[以同版本 mcBLAS 为参考](../tests/blas_utils.py)，只能验证与该库的一致性。
