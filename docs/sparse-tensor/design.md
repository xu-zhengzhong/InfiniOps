# InfiniRT 与 InfiniOps 稀疏算子框架设计评审

**InfiniRT 用独立视图描述稀疏数据，InfiniOps 扩展现有的接口生成、分派和缓存机制来执行稀疏算子。** 当前支持一维 COO 向量、二维 CSR 矩阵的构造与校验。MetaX 和 Cambricon 已实现 `spblas_gather` 和 `spblas_scatter`，两者都只对 COO 向量和等长的稠密向量做计算。

本文对照两仓的代码变更，分别为 [InfiniRT 1960d2c → 073f3d3](https://github.com/xu-zhengzhong/InfiniRT/compare/1960d2c69ccd6d6c8f18742d734d8333a2cdc422...073f3d3b49edc6d314222cb017247e55ed593ce9) 和 [InfiniOps a95428fa → 668220ab](https://github.com/xu-zhengzhong/InfiniOps/compare/a95428fa225de5862c51b382ffca1eb687b4bc68...668220ab44338f14020bc73df03c1911717ca6a1)。

## 1. 框架改动总览

一个稠密向量只需要一个数据地址。COO 向量的坐标和值各有自己的地址和类型，两个分量的形状只能说明存了多少项，无法推出向量有多长。把逻辑形状和分量组合成一个视图后，算子签名只需一个参数表示稀疏向量，框架可以统一检查分量间的约束，后端仍能直接访问各个缓冲区。

```mermaid
flowchart TB
    subgraph RT["InfiniRT"]
        parts["索引、值等 TensorView 分量"] --> view["SparseTensorView"]
    end
    subgraph Ops["InfiniOps"]
        x["SparseTensor x"]
        x -->|COO 或 CSR| check["显式索引校验"]
        x -->|仅 COO| op["Operator · Gather / Scatter"]
        y["Tensor y · 稠密向量"] --> op
        op --> mx["MetaX · mcSPARSE"]
        op --> mlu["Cambricon · BANG C"]
    end
    view -->|类型别名| x
```

| 评审位置 | 原有机制 | 本次新增及对原路径的影响 |
| --- | --- | --- |
| InfiniRT 数据表示 | `TensorView` 描述一块存储 | 新类型组合已有视图，保留稠密视图的布局、构造和哈希规则 |
| InfiniOps 公共类型 | `Tensor` 是运行时类型的别名 | 增加 `SparseTensor`、`SparseLayout` 别名和显式校验函数，复用分量存储 |
| 接口生成与绑定 | 从算子基类签名生成 C++ 和 Python 接口 | 精确区分两种视图，覆盖稀疏输入和可写输出。新算子不生成旧版 C 包装 |
| 设备分派 | 按设备和实现编号创建 `Operator` 特化 | 支持稀疏首参，稠密与稀疏的 `Make` 共用实现选择逻辑 |
| 缓存、调优与跟踪 | 按张量元数据和属性识别调用 | 补充布局、逻辑形状和分量归属。启用稀疏支持时，纯稠密调用的缓存键也多一个空容器 |
| 后端 | 各设备注册自己的实现 | 两个新算子在各自支持的设备上使用原生实现编号 `0`，既有 `gather`、`scatter` 仍走原入口 |
| 构建与安装 | 按目标设备和算子清单生成产物 | 增加依赖探测，只为实际选中的稀疏算子编译和导出接口 |

## 2. InfiniRT 如何表示一个稀疏张量

`<infini/rt.h>` 导出的 [`SparseTensorView`](https://github.com/xu-zhengzhong/InfiniRT/blob/073f3d3b49edc6d314222cb017247e55ed593ce9/include/infini/rt/sparse_tensor_view.h#L10-L88) 保存逻辑形状和各分量的 `TensorView`。每个分量都必须连续且位于同一设备，索引为零基 int32，值为 FP32。`nnz` 取自 `values` 的长度，显式存储的零也占一个位置。

| 工厂与逻辑形状 | 分量形状 | 一组实际数据 |
| --- | --- | --- |
| `Coo` 向量 `[N]` | `indices [1, nnz]`、`values [nnz]` | `N=6`，坐标 `[[0, 2, 5]]`，值 `[3, 0, -2]`，`nnz=3` |
| `Csr` 矩阵 `[M, N]` | `crow_indices [M+1]`、`col_indices [nnz]`、`values [nnz]` | 形状 `[2, 2]`，行偏移 `[0, 1, 3]`，列号 `[0, 0, 1]`，值 `[1, 2, 3]` |

CSR 示例的第二行取存储区间 `[1, 3)`，对应列 0、1，值为 2、3。行偏移相邻两项相等就能表示空行。COO 示例中，位置 2 存了一个零，位置 1 没有存储项。这一区别决定了 Scatter 会改写哪些位置。

**视图只持有元数据，底层存储由调用者管理。** 各分量可以独立分配，顶层没有统一的 `data()` 和 `strides()`。InfiniOps 的 [`IsTensorLike`](../../src/operator.h#L188-L211) 要求同时提供这两个接口，因此 `AsCallArg` 会保留稀疏参数的原类型。InfiniRT 沿用原有分配和流接口，无需引入 mcSPARSE 或 BANG C 算子代码。

### 视图构造与索引校验的边界

[`Coo` 和 `Csr` 工厂](https://github.com/xu-zhengzhong/InfiniRT/blob/073f3d3b49edc6d314222cb017247e55ed593ce9/src/sparse_tensor_view.cc#L13-L94)检查秩、分量长度、类型、设备、连续性和地址范围，失败返回 `std::nullopt`。工厂不读取设备上的数据，因此可以先用已分配的缓冲区构造视图，再填入索引。空 COO 的 `[1, 0]` 坐标允许步长 `[0, 1]` 或 `[1, 1]`，这个特例只在稀疏工厂内处理。

例如，长度为 6 的向量可以用形状为 `[1, 2]` 的坐标分量构造。若实际坐标是 `[[0, 6]]`，构造仍能成功，但[显式校验会返回失败](../../tests/test_sparse_tensor.py#L56-L63)。InfiniOps 的 [`CheckSparseTensorInvariants`](../../src/sparse_tensor.cc#L39-L74) 同步指定流后只回读索引，检查以下约束。

- COO 坐标在范围内且严格递增。
- CSR 行偏移从 0 开始、单调不减、终止于 `nnz`。每行列号在范围内且严格递增。

普通计算不做这次主机扫描。调用者在设备写入或修改索引后须保证上述条件，无法保证时应先调用显式校验。这也意味着框架不会替调用者排序或合并重复坐标。

## 3. InfiniOps 如何接入现有算子框架

### 3.1 同一个稀疏类型可以是输入，也可以是输出

原有的 [`gather`](../../src/base/gather.h#L25-L27) 和 [`scatter`](../../src/base/scatter.h#L10-L13) 单独接收索引张量和维度。新算子直接使用 COO 向量自带的坐标，按 mcSPARSE Generic API 的约定读写向量。使用 `spblas_` 前缀可以独立注册这组接口，保留原有调用方式。

[`SpblasGather`](../../src/base/spblas_gather.h#L10-L29) 和 [`SpblasScatter`](../../src/base/spblas_scatter.h#L10-L29) 都继承 `Operator<Op>`，用 [`SparseTensor` 别名](../../src/tensor.h#L8-L32)直接接收 InfiniRT 的视图。两种签名都遵循输入在前、可写输出在后的约定。

```cpp
// SpblasGather 读取 y，沿用 x 的坐标，只写 x.values
virtual void operator()(const Tensor y, SparseTensor x) const = 0;

// SpblasScatter 读取 x，覆盖 y 中坐标命中的位置
virtual void operator()(const SparseTensor x, Tensor y) const = 0;
```

**生成器需要识别参数的完整类型。** 旧的字符串判断会在 `SparseTensor` 中也找到 `Tensor`。现在[生成器](../../scripts/generate_wrappers.py#L456-L485)规范化限定名和引用后精确匹配，保留 C++ 实例化及分派签名中的稀疏类型，为 Python 选择相应的转换函数。[生成测试](../../tests/test_generate_wrappers.py#L57-L109)同时检查两种参数顺序、旧版 C 包装的排除和容易误判的类型名。

Python 工厂 `sparse_coo_tensor`、`sparse_csr_tensor` 接收分量张量，返回 `infini.ops.SparseTensor`。算子不直接接收 PyTorch 原生稀疏张量。Python 对象[持有各分量的强引用](../../src/sparse_pybind.h#L25-L61)，绑定每次调用都从分量重建 C++ 视图，因此能取得新地址，也能发现形状变化导致的不匹配。

**异步提交后，调用者须等所有使用原存储的流完成工作，才能释放或替换这块存储。** Python 强引用的寿命取决于对象本身，不能保证设备执行已经结束。

### 3.2 分派和实例复用

Gather 可以从首参 `y` 取得设备。Scatter 的首参是 `x`，因此需要为 [`Make`](../../src/operator.h#L447-L473)、[`CanMake`](../../src/operator.h#L510-L525) 和 [`Call`](../../src/operator.h#L632-L642) 补上稀疏重载，调优时的[设备查找](../../src/operator.h#L169-L186)也要识别它。`x.device()` 取自值分量，工厂已检查其余分量与它同设备。

| 入口 | 何时使用 | 框架做什么 |
| --- | --- | --- |
| `CanMake(config, x, y)` | 查询 Scatter 是否支持这组元数据 | [要求](../../src/common/op_utils/spblas_vector.h#L17-L25) `x` 为 COO，`y` 为同设备、等长、连续的一维 FP32 张量。可以在填入坐标前查询 |
| `Make(config, x, y)` | 调用者准备并持有实例 | 稠密和稀疏重载共用 [`MakeWithTensor`](../../src/operator.h#L743-L782)，按设备和实现编号创建特化实例 |
| `Call(handle, config, x, y)` | 直接发起一次调用 | 查[线程内实例缓存](../../src/operator.h#L537-L608)，未命中才创建实例，随后传入本次的句柄和参数 |
| `(*op)(handle, x, y)` | 已持有 `Make` 返回的实例 | 直接执行该实例，重新检查本次参数与实例是否匹配 |

这一区分也适用于 Python。[生成的分派代码](../../scripts/generate_wrappers.py#L1492-L1516)让函数入口走 `Call`，已创建的算子对象走 `Invoke`。两条路径都传递本次的 `Handle`。[绑定](../../scripts/generate_wrappers.py#L871-L899)默认使用张量所在设备的当前 PyTorch 流，也允许通过 `stream=` 显式指定。

### 3.3 缓存要识别哪些差异

两个 COO 向量分别长 6 和 60，只要都存 3 个位置，坐标和值的形状就都是 `[1, 3]` 和 `[3]`。仅看这两个分量无法还原逻辑长度。通用缓存也不应依赖另一个参数恰好能提供这个长度。

[`CacheKey::Absorb`](../../src/operator.h#L106-L121) 先记下稀疏参数在分量列表中的起点、布局、逻辑形状和 `nnz`，再按固定顺序遍历分量。每个分量继续使用 [`TensorView` 的哈希和相等比较](https://github.com/xu-zhengzhong/InfiniRT/blob/073f3d3b49edc6d314222cb017247e55ed593ce9/src/tensor_view.h#L272-L300)，比较形状、步长、类型和设备。实现编号与算子属性仍然[参与匹配](../../src/operator.h#L357-L381)。

[调优签名](../../src/tuning.h#L77-L91)也通过 `VisitSparseComponents` 遍历分量，记录逻辑形状、布局、`nnz`、设备编号和分量的形状、类型及步长。[详细调用跟踪](../../src/operator.h#L322-L341)保留原有的 `tensors` 列表，有稀疏参数时才附加 `sparse_tensors`。其中的 [`first_component`](../../tests/test_sparse_tensor.py#L145-L159) 指明稀疏张量的第一个分量在列表中的下标。

| 调用 | `tensors` 中的顺序 | `first_component` | 其余稀疏元数据 |
| --- | --- | --- | --- |
| `spblas_gather(y, x)` | `y, x.indices, x.values` | 1 | `coo`、`[6]`、`nnz=3` |
| `spblas_scatter(x, y)` | `x.indices, x.values, y` | 0 | `coo`、`[6]`、`nnz=3` |

**地址、坐标内容和流不参与缓存匹配。** 两个算子的构造函数只记录设备、逻辑长度和 `nnz`，每次执行都重新传入缓冲区和流。缓存命中后仍有两种情况需要区分。

- 把坐标从 `[[0, 2, 5]]` 改为 `[[1, 3, 4]]`，实例仍可复用，计算必须访问新位置。[切换执行流和复用实例的测试](../../tests/spblas_vector.py#L70-L122)还覆盖了更换地址和清空缓存。
- 把 `y[2:5]` 当作 `x.values`，形状和类型都能匹配，但输出会与输入重叠。[重叠测试](../../tests/spblas_vector.py#L124-L148)要求在写入前拒绝这次调用。

两个后端都在[执行时检查](../../src/common/op_utils/spblas_vector.h#L48-L78)地址、对齐和读写区间。Python 绑定发现读写重叠会抛出 `ValueError`。直接调用 C++ 原生实现触发这项保护时，即使是 Release 构建也会[输出诊断并终止进程](../../tests/test_sparse_tensor.py#L161-L169)。

### 3.4 什么时候会改变构建产物

[`INFINI_OPS_ENABLE_SPARSE`](../../cmake/Sparse.cmake#L64-L81) 控制依赖探测。MetaX 与 Cambricon 需选中其一，同时开启算子调用实例化或 Python 绑定。[探测代码](../../cmake/Sparse.cmake#L1-L62)检查对应后端的 InfiniRT 是否提供两个工厂，MetaX 还要能链接 mcSPARSE 的 Gather、Scatter，Cambricon 需要 `cncc`。

| 配置 | 对已有构建的影响 |
| --- | --- |
| `AUTO`（默认） | 缺依赖或仅选 CPU 时跳过稀疏算子，旧版 InfiniRT 仍可用于常规构建 |
| `ON` | 缺必要条件时配置失败。满足条件后仍按算子清单选择 |
| `OFF` | 关闭稀疏探测，排除新增算子和绑定 |

[显式选择](../../scripts/generate_wrappers.py#L2461-L2473)未启用的稀疏算子，或只要求导出其公共接口而不提供实现，都会报错。只有[实际选中至少一个稀疏算子](../../src/CMakeLists.txt#L1524-L1549)时，构建才定义 `INFINI_OPS_HAS_SPARSE` 并编译索引校验代码。只选 Gather 时不会额外导出 Scatter。

[安装头生成器](../../scripts/generate_public_operator_header.py#L242-L288)把启用状态写入安装的 `tensor.h`，并将公开入口转发到 `OperatorFactory`。外部 C++ 程序包含 `<infini/ops.h>` 即可使用已选接口，无需自己定义宏。[配置测试](../../tests/build_config/test_sparse.py)和[实际构建对照](stage-2-handoff.md#开关与兼容性)覆盖关闭、单选、双选和旧版运行时。

## 4. 用同一组数据看两条执行路径

### 从构造到提交

以下 C++ 片段改编自[安装后的外部调用测试](../../tests/sparse_consumer.cc#L21-L107)。三个数据指针分别指向同一设备上已初始化、互不重叠的坐标、值和稠密向量。示例先校验索引，再通过 `Handle` 指定同一条流。返回 `true` 表示已提交，读取结果前还要等待该流完成。

```cpp
#include <infini/ops.h>

using namespace infini::ops;

bool SubmitScatter(Device device, void* indices, void* values, void* dense,
                   void* stream) {
  Tensor coordinates{indices, {1, 3}, DataType::kInt32, device};
  Tensor data{values, {3}, DataType::kFloat32, device};
  Tensor y{dense, {6}, DataType::kFloat32, device};
  auto x = SparseTensor::Coo(coordinates, data, {6});
  Config config;
  config.set_implementation_index(0);
  if (!x || !SpblasScatter::CanMake(config, *x, y)) return false;
  if (!CheckSparseTensorInvariants(*x, stream)) return false;

  Handle handle;
  handle.set_stream(stream);
  SpblasScatter::Call(handle, config, *x, y);
  return true;
}
```

下面的 Python 示例在启用两个算子的 Cambricon 环境中运行。用同一个 `x` 先做 Gather，再恢复 `values` 的初值做 Scatter。这样能直接看出两次调用各自改写了哪个缓冲区。

```python
import torch
import torch_mlu
import infini.ops as ops

indices = torch.tensor([[0, 2, 5]], dtype=torch.int32, device="mlu")
initial = torch.tensor([3, 0, -2], dtype=torch.float32, device="mlu")
values = initial.clone()
y = torch.tensor([2, -3, 4, 5, -6, 7], dtype=torch.float32, device="mlu")
x = ops.sparse_coo_tensor(indices, values, size=(6,))
assert ops.check_sparse_tensor_invariants(x)

ops.spblas_gather(y, x)
assert values.tolist() == [2, 4, 7]
assert y.tolist() == [2, -3, 4, 5, -6, 7]

values.copy_(initial)
ops.spblas_scatter(x, y)
assert y.tolist() == [3, -3, 0, 5, -6, -2]
assert values.tolist() == [3, 0, -2]
assert indices.tolist() == [[0, 2, 5]]
```

Gather 按坐标读取 `y[0]`、`y[2]` 和 `y[5]`，结果直接写回构造 `x` 时传入的 `values`。Scatter 做覆盖写，`y[0]` 从 2 变成 3，`y[2]` 被显式零覆盖，未命中的 `y[1]` 仍是 −3。两者都保留原坐标，`nnz=0` 时均不写入。

### 从公共分派到设备执行

以 Scatter 为例，自动生成的 Python 绑定和 [C++ 安装接口的工厂函数](../../scripts/generate_wrappers.py#L1831-L1837)最终都进入 `Operator<SpblasScatter>::Call`。下图展示参数合法且 `nnz > 0` 时的执行路径。

```mermaid
flowchart TB
    py["Python · ops.spblas_scatter(x, y)"] --> dispatch["generated_dispatch::CallSpblasScatter"]
    cpp["C++ · SpblasScatter::Call"] --> factory["OperatorFactory&lt;SpblasScatter&gt;::Call"]
    dispatch --> cache{"线程内缓存命中？"}
    factory --> cache
    cache -->|否| make["Make 创建实例"]
    cache -->|是| invoke["传入本次 Handle、x 和 y"]
    make --> invoke
    invoke --> validate["检查实例匹配、地址和读写区间"]
    validate -->|MetaX| mx["mcsparseScatter"]
    validate -->|Cambricon| mlu["SpblasScatterKernel"]
```

两个后端都沿用 `Operator<算子, 设备, 实现编号>` 特化，直接操作分量，不做稠密化，也没有 CPU 或 ATen 计算回退。两项计算都不要求调用者提供工作区，当前不支持图捕获。

- **MetaX** 的[设备特化](../../src/native/cuda/metax/ops/spblas_scatter/mcsparse.h#L11-L16)复用 CUDA 兼容层的[向量实现](../../src/native/cuda/ops/spblas_scatter/sparse.h#L9-L31)。[厂商适配层](../../src/native/cuda/metax/sparse.h#L10-L44)映射到 `mcsparseGather` 和 `mcsparseScatter`。[提交队列](../../src/native/cuda/sparse_vector.h#L16-L87)为每次非空调用创建绑定当前流的句柄和当前地址的描述符，通过事件跟踪完成状态，回收时可能等待。实例复用不会把上次调用的描述符交给下一次计算。
- **Cambricon** 的[设备特化](../../src/native/cambricon/ops/spblas_scatter/kernel.h#L15-L38)把当前流对应的队列和分量地址传给 BANG C 内核。[Gather](../../src/native/cambricon/ops/spblas_gather/kernel.mlu#L9-L26) 和 [Scatter](../../src/native/cambricon/ops/spblas_scatter/kernel.mlu#L9-L28) 按 `nnz` 分块，按位搬运 FP32 数据。坐标严格递增保证不同任务不会同时写同一个稠密位置。

## 5. 兼容性证据和后续扩展

### 已验证的范围

以下结果来自上述固定版本的测试记录。两个加速后端各通过 37 项稀疏专项，其中 Gather、Scatter 各 9 项，工厂、校验和安装后调用共 19 项。既有回归以同环境的基线作对照。

| 对照范围 | 评审结论与限制 |
| --- | --- |
| [InfiniRT 稠密视图与安装接口](stage-1-handoff.md#验收证据) | CPU 和 MetaX 构建覆盖原有构造、哈希、转换和分配测试。两套 Release 对照中，`TensorView` 的大小、对齐及 19 个去重后的成员符号签名保持一致 |
| [MetaX 专项](stage-2-handoff.md#真机与安装)与 [CPU + MetaX 全量对照](stage-2-handoff.md#固定主分支对照) | 573 组原有公开签名、Python 绑定和旧 C 包装一致。33,513 条既有测试记录状态一致，两版各有 250 项失败 |
| [Cambricon 专项复验](https://github.com/xu-zhengzhong/InfiniOps/blob/c35c34177680193421be072dd4c2774d7d412c8a/docs/sparse-tensor/stage-2-cambricon.md#双算子专项与安装消费)与[兼容构建对照](https://github.com/xu-zhengzhong/InfiniOps/blob/c35c34177680193421be072dd4c2774d7d412c8a/docs/sparse-tensor/stage-2-cambricon.md#经确认的兼容构建) | 兼容构建中 536 组原有接口一致，32,952 条既有测试记录状态一致，两版各有 328 项失败。[默认完整构建](https://github.com/xu-zhengzhong/InfiniOps/blob/c35c34177680193421be072dd4c2774d7d412c8a/docs/sparse-tensor/stage-2-cambricon.md#默认完整构建受阻)均因既有 FlashAttention 依赖的 CNNL Extra v3 接口缺失而失败 |

**在已对照的既有用例中未发现新增失败。** Cambricon 的兼容构建排除了 `flash_attn_varlen_func`，回归对照也排除了因缺少 `torch.uint32` 而无法收集的 `test_topk_softmax.py`。上述接口与测试对照只覆盖所列版本和配置，不能推断任意外部二进制均兼容。

既有 [`onnx_gather`](../../src/base/onnx_gather.h#L33-L40) 和 [`sparse_sampled_addmm`](../../src/base/sparse_sampled_addmm.h#L28-L30) 仍接收原来的 `Tensor` 参数。尤其是后者，名称里虽然有 `sparse`，这次没有为它增加 `SparseTensor` 重载。

### 后续五项仍处于规划阶段

[实施方案](implementation-plan.md#23-七个算子的输入输出契约)中的五项计算将复用视图、分派和流传递机制，当前构建尚未提供这些接口。

| 规划算子 | 可复用的部分 | 仍需解决的问题 |
| --- | --- | --- |
| SpVV | COO 向量与稠密向量的检查 | 点积归约、临时工作区和设备标量输出 |
| SpMV、SpMM | CSR 分量访问和稠密输出 | 转置与缩放、工作区，以及依赖实际索引内容的分析结果何时失效 |
| SDDMM | 像 Gather 一样保留索引、只写值 | 按 CSR 指定的位置计算稠密矩阵乘积并更新值 |
| SpGEMM | CSR 视图和元数据检查 | 输出 `nnz` 取决于输入索引。计划先确定精确规模，再由调用者分配并写回。一次性计算状态与工作区须独立于算子实例缓存 |
