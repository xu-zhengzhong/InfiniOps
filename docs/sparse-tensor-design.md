# InfiniRT 与 InfiniOps 稀疏张量实施方案

本稿供两个仓库的 reviewer 在实施前评审。首期交付二维 COO、CSR 的非拥有型视图，以及由 C++ 和 Python 调用的原生 CPU、NVIDIA FP32 `to_dense`。设计参考 [PyTorch 2.11 稀疏张量](https://docs.pytorch.org/docs/2.11/sparse.html) 和 [Tensor.to_dense](https://docs.pytorch.org/docs/2.11/generated/torch.Tensor.to_dense.html)。

## 1. 评审边界

目前 `infini::ops::Tensor` 是 `infini::rt::TensorView` 的别名。普通张量通过一个数据指针、形状和步长描述。稀疏张量有多个独立的存储分量，给现有视图增加布局分支会影响普通算子的构造、绑定和缓存。

新增独立的 `SparseTensorView`，按值保存各分量的 `TensorView` 和逻辑形状。InfiniOps 只在新算子的入口解析稀疏对象。保持原有 `TensorView` 的布局、构造函数、哈希、相等性以及普通张量的绑定和分发逻辑。

首期只接受二维、无批次、每项为标量的矩阵。暂缓其他压缩布局、高维与混合稀疏布局、自动求导、显式合并、格式互转和稀疏矩阵乘法。

## 2. InfiniRT 负责表示

通过 `<infini/rt.h>` 导出 `SparseLayout` 和 `SparseTensorView`。工厂显式接收逻辑形状 `[M, N]`，返回 `std::optional<SparseTensorView>`，非法元数据返回空值。无需为推断形状读取设备数据。

| 工厂 | 索引 | values | 内容约束 |
| --- | --- | --- | --- |
| `Coo(indices, values, shape, is_coalesced=false)` | INT64，形状 `[2, K]` | `[K]` | 坐标在界内。允许未排序和重复坐标。合并标志为真表示按字典序排列且唯一 |
| `Csr(crow_indices, col_indices, values, shape)` | 同为 INT32 或 INT64，形状分别为 `[M+1]`、`[K]` | `[K]` | 行指针从 0 到 K 非递减，每行列号在界内且严格递增 |

- 用 `std::variant` 保存两种索引元数据。`coo()` 或 `csr()` 在布局不符时返回空指针。提供 `layout()`、`shape()`、`ndim()`、`nnz()`、`dtype()`、`device()` 和 `values()`。不提供整体的 `data()`、`strides()` 或向普通张量的隐式转换。
- K 是存储项数，包含显式零和重复项。dtype 和设备取自 values。视图可描述已有的其他值类型，算子单独限制计算类型。
- 检查分量形状、索引类型、设备及编号、非空指针、步长和寻址溢出。保留非负步长，包含合并后仍不连续的 COO 索引。允许空矩阵和零尺寸。
- 视图不分配或释放张量数据，调用方在操作完成前保持底层存储有效。构造只检查元数据，索引内容由调用方保证。

## 3. InfiniOps 负责转换

`SparseTensor` 引用新增的 RT 类型。C++ 提供 `ToDense::Call(input, out)` 和 `ToDense::Call(handle, config, input, out)`。Python 提供 `infini.ops.to_dense(input, out, *, stream=0, implementation_index=None)`，写入调用方提供的输出并返回 `None`。只实现同类型前向转换。

1. Python 专用绑定按 layout 读取 COO 的 indices 和 values，未合并时使用 `_indices()` 和 `_values()`，CSR 读取 crow、col 和 values。仅对各个分量调用已有的稠密转换函数。保留实现查询和缓存清理能力。
2. C++ 与 Python 入口验证输出形状、设备、FP32 类型及连续性。每次执行前根据实际字节范围拒绝输出与任一输入重叠，缓存命中也要检查。
3. COO 解包为 `(indices, values, out)`，CSR 解包为 `(crow, col, values, out)`。两组参数复用现有 Operator 分发、实现槽 0、缓存和调优。描述符不依赖地址或索引内容，逻辑形状由校验后的 out 提供。
4. CPU 先校验索引内容，再清零输出。COO 顺序累加，CSR 按行写入。CUDA 在目标设备和调用方 stream 异步清零，COO 按项并行用 FP32 原子加法，CSR 按行并行。使用 64 位偏移。空输出不启动内核，K 为零时仍清零非空输出。
5. CUDA 在设备端保护索引边界，禁止隐式同步或回读。非法内容不保证即时抛错或数值结果。重复项的浮点加法顺序可能不同。通用 CUDA 逻辑与 NVIDIA 适配分开，无需新增第三方依赖或 workspace。

例如形状 `[2, 3]` 的 COO 坐标为 `[[0, 1, 1], [1, 2, 2]]`，值为 `[4, 2, 3]`。预期输出为 `[[0, 4, 0], [0, 0, 5]]`，与行指针 `[0, 1, 2]`、列号 `[1, 2]`、值 `[4, 5]` 的 CSR 相同。

## 4. 合入顺序与验收

先安装包含新类型的 InfiniRT，再构建配套的 InfiniOps。以下各步分别提交，评审时可独立检查。

| 阶段 | 改动 | 主要验收项 |
| --- | --- | --- |
| 0 | 本设计稿 | 范围、分层、兼容性 |
| 1 | InfiniRT 视图与公共头文件 | 构造、访问、拷贝、空矩阵、非法元数据、安装消费者和原 TensorView 回归 |
| 2 | InfiniOps C++ 入口与 CPU | 两种布局、重复坐标、空行、缓存复用、错误输入和安装后的 C++ 调用 |
| 3 | Python 适配 | 真实 PyTorch 输入、非连续分量、绑定生成、算子白名单和普通张量回归 |
| 4 | NVIDIA 后端 | 真机对照、非默认流、设备切换、并发累加和越界保护 |

在 Release 下测试非法元数据和存储重叠。用 PyTorch 的 `to_dense()` 作有效输入的数值参考。验证原生构建、启用 ATen 的构建和 smoke 测试，记录未运行的平台项及原因。CUDA 编译验证与真机验证分别记录。
