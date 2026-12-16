# InfiniRT 与 InfiniOps 稀疏张量及算子设计

## 整体设计

调用 `spblas_scatter(x, y)` 时，算子把稀疏向量 `x` 中存储的值写入稠密向量 `y` 的对应位置。算子需要知道 `x` 的逻辑长度、坐标和数值。框架还要能从 `x` 识别设备、选择实现，并在下一次调用时判断能否复用算子实例。

**InfiniRT 负责表示稀疏数据，InfiniOps 负责识别稀疏参数并执行计算。** 两仓共用同一个 C++ 视图类型。下图展示一次 Scatter 调用涉及的类型和执行路径。

```text
InfiniRT     TensorView ── 组成 COO / CSR ──► SparseTensorView
                 │                                  │
InfiniOps     Tensor y                        SparseTensor x
                 └────────────────┬─────────────────┘
                     Operator<SpblasScatter>::Call
                                  │
                       缓存命中复用，未命中创建
                         ┌────────┴────────┐
                       MetaX           Cambricon
                     mcSPARSE            BANG C
```

## InfiniRT 如何表示稀疏张量

### 用多个 TensorView 描述一个逻辑张量

一个长度为 6 的向量可以只存 3 个位置。坐标用整数表示，数值用浮点数表示，两者各有自己的地址和形状。InfiniRT 新增独立的 [`SparseTensorView`](https://github.com/xu-zhengzhong/InfiniRT/blob/073f3d3b49edc6d314222cb017247e55ed593ce9/include/infini/rt/sparse_tensor_view.h#L82-L88)，把逻辑形状和各分量的视图放在一起。

```cpp
const Shape shape_;
const TensorView indices_;
const TensorView values_;
const std::optional<TensorView> crow_indices_;
```

`shape_` 表示整个张量的形状。`layout()` 根据是否提供行偏移 `crow_indices_` 返回对应的 `SparseLayout`。对于 COO 向量，`indices_` 存放坐标。对于 CSR 矩阵，`indices_` 存放列号，行偏移标明每行从哪里开始。两种布局都用 `values_` 的长度表示存储位置数 `nnz`。

| 布局 | 逻辑形状 | 索引分量 | 数值分量 |
| --- | --- | --- | --- |
| COO 向量 | `[6]` | 坐标 `[[0, 2, 5]]` | `[3, 0, -2]` |
| CSR 矩阵 | `[2, 2]` | 行偏移 `[0, 1, 3]`，列号 `[0, 0, 1]` | `[1, 2, 3]` |

COO 示例在位置 2 显式存了零，仍计入 `nnz`。CSR 示例中，第二行对应存储区间 `[1, 3)`，取出列号 `[0, 1]` 和值 `[2, 3]`，整张矩阵为 `[[1, 0], [2, 3]]`。

每个分量沿用 `TensorView` 描述自己的地址、形状、步长和类型。原有 `TensorView` 的布局和构造接口保持不变。由于各分量可以分开存放，稀疏视图不提供统一的 `data()` 和 `strides()`。调用者拥有底层存储，须保证它在相关执行流完成工作前一直有效。

### 构造视图与检查索引

InfiniOps 在 [`tensor.h`](../../src/tensor.h#L8-L16) 中将 `TensorView` 和 `SparseTensorView` 分别命名为 `Tensor` 和 `SparseTensor`。这两个 C++ 别名直接复用 InfiniRT 类型，无需转换或复制数据。下面的 [C++ 接口测试](../../tests/sparse_consumer.cc#L21-L35)用同一设备上已分配的 `indices`、`values` 和 `dense` 三段存储构造 Scatter 的两个参数。

```cpp
const Tensor coordinates{indices, {1, 3}, DataType::kInt32, device};
const Tensor data{values, {3}, DataType::kFloat32, device};
const Tensor y{dense, {6}, DataType::kFloat32, device};
const auto view = SparseTensor::Coo(coordinates, data, {6});
if (!view) return false;
const auto& x = *view;
```

这里的 `{1, 3}` 是坐标分量的形状，传给 `Coo` 的 `{6}` 才是 `x` 的逻辑形状。[`Coo` 和 `Csr` 工厂](https://github.com/xu-zhengzhong/InfiniRT/blob/073f3d3b49edc6d314222cb017247e55ed593ce9/src/sparse_tensor_view.cc#L64-L94)检查形状、类型、设备、连续性等元数据，失败时返回 `std::nullopt`。构造过程不读取设备上的索引内容，因此可以在填入索引前创建视图。

例如，长度为 6 的向量若有两个值，坐标 `[[0, 6]]` 的形状符合要求，但下标 6 越界。[索引校验测试](../../tests/test_sparse_tensor.py#L56-L63)中，`check_sparse_tensor_invariants(x)` 对这组坐标返回 `False`，改成 `[[0, 5]]` 后返回 `True`。显式检查可能同步执行流。普通调用省去逐次在主机上扫描索引的开销，调用者须在计算前保证索引合法。

## InfiniOps 新增哪些接口

当前分支支持 COO 和 CSR 的构造与校验。七个 `spblas_*` 算子中，Gather 和 Scatter 已可通过 `infini.ops` 调用，其余五个是规划中的接口。

| 算子 | 输入与结果 | 状态 |
| --- | --- | --- |
| `spblas_gather` | 按 COO 坐标读取稠密向量，更新 COO 的值 | 已实现 |
| `spblas_scatter` | 将 COO 的值覆盖到稠密向量的对应位置 | 已实现 |
| `spblas_spvv` | COO 向量与稠密向量点积，写入设备上的标量张量 | 规划中 |
| `spblas_spmv` | CSR 矩阵乘稠密向量，更新稠密向量 | 规划中 |
| `spblas_spmm` | CSR 矩阵乘稠密矩阵，更新稠密矩阵 | 规划中 |
| `spblas_spgemm` | 两个 CSR 矩阵相乘，生成新的 CSR 矩阵 | 规划中 |
| `spblas_sddmm` | 两个稠密矩阵相乘，只在输出 CSR 已存储的位置计算并更新值 | 规划中 |

[`SpblasScatter` 的定义](../../src/base/spblas_scatter.h#L11-L30)沿用项目的 `Operator<Op>` 模式。下面节选构造函数和执行签名。

```cpp
class SpblasScatter : public Operator<SpblasScatter> {
 public:
  SpblasScatter(const SparseTensor x, Tensor y)
      : device_{y.device()}, size_{x.shape()[0]}, nnz_{x.nnz()} {}

  // ...
  virtual void operator()(const SparseTensor x, Tensor y) const = 0;
  // ...
};
```

构造函数记录设备、逻辑长度和 `nnz`。执行时再传入 `x` 和 `y`，因此同一个实例可以处理存储地址或坐标内容不同的向量。签名中的 `const SparseTensor x` 是输入，`Tensor y` 是可写输出。前面 C++ 示例中的 `const Tensor y` 固定了视图本身，算子仍可写入它指向的缓冲区。

Python 通过 `sparse_coo_tensor` 和 `sparse_csr_tensor` 组装分量。下面在已启用稀疏支持的 Cambricon 环境中运行前面的 COO 示例。

```python
import torch
import torch_mlu
import infini.ops as ops

device = "mlu"
indices = torch.tensor([[0, 2, 5]], dtype=torch.int32, device=device)
values = torch.tensor([3, 0, -2], dtype=torch.float32, device=device)
y = torch.tensor([2, -3, 4, 5, -6, 7], dtype=torch.float32, device=device)
x = ops.sparse_coo_tensor(indices, values, size=(6,))
assert ops.check_sparse_tensor_invariants(x)
ops.spblas_scatter(x, y)
assert y.tolist() == [3, -3, 0, 5, -6, -2]
```

Scatter 仅覆盖坐标指定的位置，不做累加。`y[1]` 保留原值 `-3`，`y[2]` 则被显式零覆盖。

## 稀疏参数对现有框架的影响

### 接口生成与 Python 绑定

[接口生成器](../../scripts/generate_wrappers.py#L456-L485)按 C++ 参数类型识别稀疏张量，为公开接口和分派函数保留 `SparseTensor` 类型。这样，Scatter 的稀疏首参和 Gather 的稀疏输出都可以从各自的函数签名识别，无需为每个算子编写一套绑定。

[Python 稀疏对象](../../src/sparse_pybind.h#L25-L61)保留各分量的强引用。每次调用时，绑定从当前分量重新构造 `x` 的视图，即使分量更换了底层存储，也能取得这次调用的地址。

对示例中的 `ops.spblas_scatter(x, y)`，[生成的绑定](../../scripts/generate_wrappers.py#L871-L899)会检查参数和读写重叠，并把 `x` 所在设备的当前 PyTorch 流交给 `Handle`。调用者也可用 `stream=` 指定执行流。随后 [`generated_dispatch::CallSpblasScatter`](../../scripts/generate_wrappers.py#L1510-L1516) 将参数传给公共的 `Operator`。

### 从稀疏首参识别设备

C++ 用户可以直接调用 `SpblasScatter::Call(x, y)`。为让第一个参数为稀疏视图的算子也能取得默认配置，[`Operator` 增加了以下重载](../../src/operator.h#L637-L642)。

```cpp
template <typename... Args>
static void Call(const SparseTensor tensor, const Args&... args) {
  return Call({}, ImplicitConfig(tensor.device().type()), tensor, args...);
}
```

`x.device()` 来自值分量，构造视图时已经确认索引与值在同一设备。C++ 和 Python 两条路径最终都进入 `Operator<SpblasScatter>::Call(handle, config, x, y)`，共用实例缓存和后端选择逻辑。

### 缓存复用的边界

[`Call`](../../src/operator.h#L590-L609) 先查当前线程的算子缓存。长度为 6 和 60 的两个向量如果都存 3 个位置，坐标和值的形状就完全一样。只看分量形状会丢失逻辑长度。因此 [`CacheKey::Absorb`](../../src/operator.h#L112-L121) 先记录稀疏张量的布局、逻辑形状、`nnz` 和首个分量在张量列表中的下标，再沿用已有逻辑处理各分量的元数据。

```cpp
void Absorb(const SparseTensor& t) {
  const auto shape = t.shape();
  sparse_tensors.push_back(
      {tensors.size(), t.layout(), {shape.begin(), shape.end()}, t.nnz()});
  HashCombine(hash, tensors.size());
  HashCombine(hash, t.layout());
  HashCombine(hash, sparse_tensors.back().shape);
  HashCombine(hash, t.nnz());
  VisitSparseComponents(t, [this](const Tensor& part) { Absorb(part); });
}
```

**缓存命中后，框架仍把本次的 `Handle`、`x` 和 `y` 传给算子实例。** 实现编号和张量元数据参与缓存匹配，地址、坐标内容和执行流不参与。

沿用上面的 Python 示例，在同一流上把坐标从 `[0, 2, 5]` 改成 `[1, 3, 4]`，保留第一次写入后的 `y`，再执行一次 Scatter。第二次调用可以复用实例，但会按新坐标写入 `[3, 0, -2]`，得到 `[3, 3, 0, 0, -2, -2]`。

[缓存与执行流测试](../../tests/spblas_vector.py#L70-L101)覆盖了这类坐标变化。[重叠检查测试](../../tests/spblas_vector.py#L124-L134)还验证了另一条边界。如果把 `y[2:5]` 当作输入值分量，即使元数据匹配，也会因读写重叠被拒绝。

[调优签名](../../src/tuning.h#L77-L91)同样通过 `VisitSparseComponents` 遍历各分量。[详细调用跟踪](../../src/operator.h#L323-L340)则在原有 `tensors` 列表之外增加 `sparse_tensors`。示例中 `tensors` 依次列出坐标、值和 `y`，`sparse_tensors` 记录从下标 0 开始的两个分量组成一个形状为 `[6]`、`nnz = 3` 的 COO 向量。

### 缓存未命中时如何选择后端

缓存未命中时，`Make` 根据设备类型和实现编号[创建对应的 `Operator` 特化实例](../../src/operator.h#L743-L780)。`CanMake` 可单独查询元数据是否满足实现要求，例如长度为 6 的 `x` 不能匹配长度为 5 的 `y`。查询不会执行计算，普通调用也无需先调用它。

| 后端 | Scatter 对应的 C++ 特化 | 实际执行 |
| --- | --- | --- |
| MetaX | [`Operator<SpblasScatter, Device::Type::kMetax, 0>`](../../src/native/cuda/metax/ops/spblas_scatter/mcsparse.h#L11-L16) | 通过共享的稀疏向量实现把本次调用的分量和流交给 [`mcsparseScatter`](../../src/native/cuda/metax/sparse.h#L41-L43) |
| Cambricon | [`Operator<SpblasScatter, Device::Type::kCambricon, 0>`](../../src/native/cambricon/ops/spblas_scatter/kernel.h#L15-L38) | 将坐标、值和输出地址传给 BANG C 内核，在本次调用的队列上执行 |

两个后端都使用实现编号 0，沿用现有的设备分派机制。计算直接使用稀疏分量，不将整个稀疏张量展开为稠密张量，也不回退到 CPU 或 ATen。

## 构建与支持范围

[构建选项](../build.md) `INFINI_OPS_ENABLE_SPARSE` 默认取 `AUTO`。[CMake](../../cmake/Sparse.cmake) 检测目标后端、支持 `SparseTensorView` 的 InfiniRT 和后端依赖。缺少依赖时仍可常规构建。设为 `ON` 时缺少依赖会报错，设为 `OFF` 时排除新增算子和绑定。

只有实际选中稀疏算子时，[构建系统](../../src/CMakeLists.txt#L1524-L1548)才定义 `INFINI_OPS_HAS_SPARSE`，同时启用类型别名、分派重载和索引校验。这样，使用旧版 InfiniRT 的常规构建无需引用新类型，已有算子的接口及实现选择也保持不变。

首版要求各分量连续且位于同一设备，数值为 FP32，索引为零基 int32。COO 坐标和 CSR 每行的列号须在范围内且严格递增。CSR 行偏移从 0 开始，单调不减，终止于 `nnz`。首版不提供自动格式转换、重复坐标合并或批处理。

完整接口约定见[实施方案](implementation-plan.md)，其他调用示例见[稀疏向量算子](vector-ops.md)。
