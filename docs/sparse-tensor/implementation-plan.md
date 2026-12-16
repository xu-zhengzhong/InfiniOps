# InfiniRT 与 InfiniOps 稀疏张量及 SPBLAS 算子实施方案

**当前进度** 2026-12-16 需求方批准[阶段 2](stage-2-handoff.md)准入，允许[阶段 1 Cambricon 补验](stage-1-cambricon.md)并行。阶段 2 已完成本机开发，等待[Cambricon 编译与真机回填](stage-2-cambricon.md)，未进入阶段 3。按[阶段 1 复核](stage-1-handoff.md)使用固定基线。InfiniRT 后续统一合入。[阶段 0](stage-0-handoff.md)的 SpMM 异常留至阶段 6 收尾，数学及内存安全契约保持不变。

InfiniRT 提供独立的稀疏张量视图。InfiniOps 在现有分派框架中增加七个统一使用 `spblas_` 前缀的算子。MetaX 调用 mcSPARSE，Cambricon 使用自研 BANG C 内核。每个阶段允许在多台机器并行开发、验证和补验，由阶段负责人汇总可单独评审的变更和各平台证据。换机接手与回填流程见第 6 节。

## 1. 设计依据与首版边界

数据组织参考 [PyTorch 稀疏张量](https://docs.pytorch.org/docs/stable/sparse.html)。算子行为以仓库 MetaX CI 对应的 MACA 3.2.1 系列 mcSPARSE Generic API 为基准。以 SDK 中的 `mcsparse/interface/mcsp_generic.h`、`mcsp_helper.h` 和 `10_mcSPARSE_Libraries/mcsparse_examples` 为核对入口，阶段 0 记录实测版本和结果。

| 项目 | 首版约定 |
| --- | --- |
| 稀疏布局 | 一维 COO 向量、二维 CSR 矩阵，无批次，每个存储位置对应一个标量 |
| 数据类型 | 数值、累加和计算结果均为 FP32。索引与行指针统一为零基 int32 |
| 存储约束 | 分量连续，索引有序且唯一，允许显式零。所有计算分量位于同一设备及设备编号 |
| 稠密布局 | 连续向量，行连续或列连续矩阵。按阶段 0 的支持表开放 N/T 组合 |
| SpGEMM | CSR × CSR → CSR，固定 N/N、`alpha=1`、`beta=0`，分两阶段精确分配 |
| 调用入口 | InfiniRT C++，InfiniOps C++ 和 Python。Python 从设备上的索引与值张量构造稀疏对象 |
| 验收重点 | 正确性、可维护性、兼容性和异步资源安全。记录耗时与临时空间，首版不设吞吐阈值 |

首版不包含二维及更高维 COO、CSC、块稀疏格式、混合维度、格式转换、自动合并重复索引、批处理、低精度、自动求导或直接接收 PyTorch 原生稀疏张量。七个算子的生产路径禁止整矩阵稠密化、CPU 回退计算和 ATen 回退。

## 2. 公共接口与命名

### 2.1 统一算子前缀

七个算子的 Python 函数、基类文件名、后端算子目录、构建选择名和测试名统一采用 `spblas_<原算子小写名>`。C++ 和 Python 类名沿用仓库的 PascalCase 转换。保留 `spvv`、`spmv`、`spmm`、`spgemm`、`sddmm` 的完整拼写。

| 上游算子 | Python 函数及算子标识 | C++ 类名 | 测试文件 |
| --- | --- | --- | --- |
| Gather | `spblas_gather` | `SpblasGather` | `test_spblas_gather.py` |
| Scatter | `spblas_scatter` | `SpblasScatter` | `test_spblas_scatter.py` |
| SpVV | `spblas_spvv` | `SpblasSpvv` | `test_spblas_spvv.py` |
| SpMV | `spblas_spmv` | `SpblasSpmv` | `test_spblas_spmv.py` |
| SpMM | `spblas_spmm` | `SpblasSpmm` | `test_spblas_spmm.py` |
| SpGEMM | `spblas_spgemm` | `SpblasSpgemm` | `test_spblas_spgemm.py` |
| SDDMM | `spblas_sddmm` | `SpblasSddmm` | `test_spblas_sddmm.py` |

保持扁平入口，例如 `infini.ops.spblas_spmv` 和 `infini::ops::SpblasSpmv::Call`。不增加生成器命名空间前缀，不为早期草案中的名称注册别名。现有 `gather`、`scatter`、`onnx_gather`、`sparse_sampled_addmm` 的接口、实现选择和测试保持不变。

前缀仅用于这组算子及其专用计算状态。通用张量类型、构造工厂和索引校验与算子解耦，厂商 SDK 符号保留原名。

### 2.2 InfiniRT 稀疏张量视图

在独立公共头中定义 `infini::rt::SparseLayout` 和 `infini::rt::SparseTensorView`，通过 `<infini/rt.h>` 导出。视图持有逻辑形状和各分量的 `TensorView` 元数据，底层数据内存归调用者所有。保持原有 `TensorView` 的布局、构造、哈希及隐式转换规则。

| 布局 | 构造工厂 | 逻辑形状 | 索引分量 | 数值分量 |
| --- | --- | --- | --- | --- |
| `kCoo` | `SparseTensorView::Coo(indices, values, size)` | `[N]` | `indices [1, nnz]` | `values [nnz]` |
| `kCsr` | `SparseTensorView::Csr(crow_indices, col_indices, values, size)` | `[M, N]` | `crow_indices [M+1]`、`col_indices [nnz]` | `values [nnz]` |

提供 `layout()`、`shape()`、`ndim()`、`nnz()`、`dtype()`、`device()` 和对应布局的分量访问器。`nnz` 统计存储位置，包括显式零。顶层不提供统一的 `data()` 或 `strides()`，避免触发稠密张量转换。InfiniRT 不依赖 mcSPARSE 或 BANG C 算子代码。

InfiniOps 通过 `<infini/ops.h>` 提供 `SparseTensor` 和 `SparseLayout` 别名。Python 提供 `infini.ops.sparse_coo_tensor`、`infini.ops.sparse_csr_tensor`，参数顺序与上表一致。Python 稀疏对象保留分量的强引用。调用者须保证底层存储在相关流上的工作完成前有效。

### 2.3 七个算子的输入输出契约

沿用仓库的输入、属性、可写输出顺序。下表省略通用的 `Handle`、`Config` 和 Python 关键字参数。转置属性为布尔值，N 表示原矩阵，T 表示转置。缩放系数由调用者传入，按 FP32 计算。

| 调用形式 | 输入、输出与写入范围 |
| --- | --- |
| `spblas_gather(y, x)` | 稠密向量 y 和已有坐标的 COO 向量 x。按 `x.indices[0, i]` 读取 y，覆盖 `x.values[i]`，坐标不变 |
| `spblas_scatter(x, y)` | 将 COO 向量 x 的各值写到 y 的对应位置，保留未命中位置，不进行累加 |
| `spblas_spvv(x, y, result)` | COO 向量 x 与等长稠密向量 y 点积，写入同设备的零维 FP32 张量 |
| `spblas_spmv(A, x, trans_a, alpha, beta, y)` | A 为 CSR，x、y 为稠密向量。计算 `y ← α·op(A)·x + β·y` |
| `spblas_spmm(A, B, trans_a, trans_b, alpha, beta, C)` | A 为 CSR，B、C 为稠密矩阵。计算 `C ← α·op(A)·op(B) + β·C` |
| `spblas_spgemm(A, B, plan)` | A、B 为 CSR。准备一次性乘积状态，获取输出形状和 nnz，由调用者分配 CSR 后写回 |
| `spblas_sddmm(A, B, trans_a, trans_b, alpha, beta, C)` | A、B 为稠密矩阵。仅对 CSR 矩阵 C 的每个已存储位置 `(i, j)` 更新 `Cᵢⱼ ← α·[op(A)·op(B)]ᵢⱼ + β·Cᵢⱼ`，保留全部索引 |

#### SpGEMM 两阶段写回

提供一次性计算句柄 `SpblasSpgemmPlan`。C++ 使用 `SpblasSpgemm::Call(A, B, plan)`、`plan.shape()`、`plan.nnz()` 和 `plan.CopyTo(C)`。为适配现有分派和绑定的参数传递方式，句柄的副本共享同一份状态，独立创建的句柄互相隔离。`Make` 和 `CanMake` 不执行计算或消费句柄。

以下示例假设 a、b 已在同一设备上构造，`device` 为它们所在的设备，`torch` 只负责分配输出分量。

```python
plan = infini.ops.SpblasSpgemmPlan()
infini.ops.spblas_spgemm(a, b, plan)

rows, cols = plan.shape
nnz = plan.nnz
crow = torch.empty(rows + 1, dtype=torch.int32, device=device)
col = torch.empty(nnz, dtype=torch.int32, device=device)
values = torch.empty(nnz, dtype=torch.float32, device=device)
c = infini.ops.sparse_csr_tensor(crow, col, values, size=(rows, cols))
plan.copy_to(c)
```

1. 第一次调用绑定输入、设备与执行流，持有本次所需的描述符和临时区，确定精确的 `nnz`。获取规模允许同步当前流。
2. 调用者按查询结果分配输出。此时 CSR 的索引缓冲区尚未写入，构造时只检查元数据。两阶段之间保持输入不变，Python 状态保留输入引用。
3. 写回前检查输出布局、类型、设备、形状、容量和内存重叠。写回沿用绑定的流，成功后禁止重复消费。失败或主动放弃时安全释放资源，异步提交后保活至最后一次使用完成。

## 3. 框架与后端接入

### 3.1 增量扩展范围

- **分派与生成**　沿用 `Operator<Op>`，补齐稀疏首参的 `Make`、`CanMake`、`Call`、设备识别、调优签名和跟踪。生成器精确识别稀疏类型，同步更新安装用公开头、显式实例化、分派和 Python 绑定。禁止通过算子名前缀或 `Tensor` 子串判断张量类型。新接口不生成旧版 C 包装。
- **元数据与执行检查**　构造时检查秩、分量长度、设备、类型及连续性。`CanMake` 只判断元数据能力。执行时复查非空存储、整数转换、工作区容量和实际字节区间，除契约中的原位更新外拒绝读写重叠。Release 构建也须阻止不安全访问。
- **索引内容**　普通调用要求输入已经规范化。提供 C++ 和 Python 显式校验入口，Python 名为 `check_sparse_tensor_invariants`。检查 COO 坐标范围和严格递增，CSR 行指针起点为 0、单调不减、终点为 nnz，每行列索引合法且严格递增。显式检查允许同步当前流，普通调用不扫描全部索引做主机校验。
- **缓存**　复用既有元数据缓存。键包含布局、逻辑形状、nnz、分量元数据、属性和实现索引。每次调用重新绑定地址与执行流，重新处理依赖索引内容的分析。一次性的 `SpblasSpgemmPlan` 及其工作区不进入算子缓存。
- **构建**　新增 `INFINI_OPS_ENABLE_SPARSE=AUTO|ON|OFF`。默认 `AUTO` 按目标后端检测新版 InfiniRT 和 SDK 依赖，缺失时提示并保留常规构建。`ON` 缺少目标后端或必要依赖时在配置阶段报错。`OFF` 排除新增稀疏算子的编译、注册及绑定。所有模式保持构建目标、生成器和算子选择列表一致。

### 3.2 双后端实现

两个后端均注册 native slot `0`。Cambricon 使用独立的 `kernel.h` 与 `kernel.mlu`，通过 InfiniRT 和 CNRT 管理设备、队列和临时空间。MetaX 沿用现有 CUDA-compatible 共享层与厂商适配层的分工，将 mcSPARSE 的类型、枚举及接口映射限制在 MetaX 内部。

| 算子 | Cambricon BANG C | MetaX mcSPARSE |
| --- | --- | --- |
| Gather | 按 nnz 分块索引读取 | `mcsparseGather` |
| Scatter | 按唯一坐标并行写入 | `mcsparseScatter` |
| SpVV | 分块乘积与跨任务归约 | `mcsparseSpVV_bufferSize`、`mcsparseSpVV` |
| SpMV | CSR 行归约，转置路径分块归约各行贡献 | `mcsparseSpMV_bufferSize`、`mcsparseSpMV` |
| SpMM | 按 CSR 行及输出列分块，复用稠密数据。转置 A 时按输出块归约后统一写回 | `mcsparseSpMM` 及其 `bufferSize`、`preprocess` |
| SpGEMM | 对 B 的有序行做多路归并，统计各输出行长度，前缀和定位后归并累加写回 | `mcsparseSpGEMM_workEstimation`、`mcsparseSpGEMM_compute`、`mcsparseSpMatGetSize`、`mcsparseCsrSetPointers`、`mcsparseSpGEMM_copy` |
| SDDMM | 按 C 的已存储坐标计算分块点积 | `mcsparseSDDMM` 及其 `bufferSize`、`preprocess` |

MetaX 在启用时发现并链接 `libmcsparse`，使用默认算法，按调用流设置 handle。通过 RAII 管理描述符和资源，检查每次 SDK 返回状态。SpGEMM 的工作量估计和计算各自完成工作区大小查询及实际执行。

### 3.3 工作区和执行流

依次使用调用者显式工作区、`Handle` 提供的临时工作区租约和后端自管空间。显式空间不足时给出诊断。默认 `Handle` 可能返回空租约，直接调用 `Make` 取得的实例也须覆盖这一情形。跨阶段状态自行持有资源，不借用会在本次调用结束后失效的临时区。

Cambricon 当前的 InfiniRT 运行时不支持异步分配、异步释放和 Event。自管空间按设备和流隔离，同一流按序复用，扩容或释放时保证相关队列已完成。禁止以全设备同步作为常规执行路径。首版保持 `capture_safe=false`。

## 4. 分阶段实施与验收

按阶段 0 至 6 顺序推进。开工前核对前序交接、依赖合入情况、冻结的接口及未决项。同一阶段可以先交接未完成的工作，缺少某平台的机器不妨碍其他平台继续本阶段的任务。阶段负责人在 InfiniOps 的 `docs/sparse-tensor/` 维护一份阶段汇总，阶段 1 的跨仓变更也在此交接。

| 阶段 | 公共工作 | 按平台分工 |
| --- | --- | --- |
| 0 | 维护统一输入、数学参考和支持表 | 仅 MetaX 真机核对 mcSPARSE。Cambricon 后续复用已确认的语义 |
| 1 | InfiniRT 接口、CPU 构建与兼容性、安装消费者 | CPU + MetaX 和 CPU + Cambricon 分机验证，分别记录 InfiniRT 结果及既有 InfiniOps smoke |
| 2–5 | 按本阶段范围对齐接口、构建、公共测试和参考结果 | 两端可并行实现、修复和验证本阶段算子。各自提供真机 slot `0` 证据 |
| 6 | 兼容性、安装产物、文档与集成回归 | 各端交付七项实际执行记录及性能数据，汇总为 14 项 |

**准入规则** 分工不改变下文任何验收项。前序阶段整体验收通过、依赖按要求合入且交接完成后，才能启动下一阶段。例外须事先由需求方明确批准，在阶段汇总中记录日期、范围、遗留风险及终止条件。例外不核销失败或待验项，不能顺延。2026-12-16 需求方决定 InfiniRT 后续统一合入，使用已复核的固定依赖，不列为未决事项。SpMM 异常不阻塞框架工作，保留全部失败并在最终收尾处理。此次并行补验批准仅适用于阶段 2。

### 阶段 0 · 核对 mcSPARSE，冻结共同语义

**工作**　在 MetaX 真机使用独立的小规模用例直接调用七个 Generic API，与独立数学参考结果比较。记录 SDK 及库版本、描述符、算法、指针模式和流设置。区分头文件声明、示例约束和实测支持范围。

**验收**

- 七个接口均在目标 SDK 上实际执行。逐算子列出行主序、列主序、N/T、空输入及缩放系数的有效组合和不支持组合。
- 使用预填非零背景值验证 Scatter 的未命中位置，确认 SpVV 设备端标量、SDDMM 显式零坐标和 SpGEMM 抵消为零时的结构语义。
- 确认零字节工作区、查询与执行的区别及必要同步点。若基础契约与 SDK 冲突，记录最小复现并先确认范围调整。

**交接**　`stage-0-handoff.md` 交付双端共用的支持表、七组可复现输入及预期结果、已知限制和需拒绝的参数组合。后续算子实现和测试引用同一份基线。

### 阶段 1 · InfiniRT 稀疏视图

**工作**　在 InfiniRT 独立提交稀疏视图、公共头、元数据检查、CTest 和类型文档，后续统一合入运行时依赖。

**验收**

- COO、CSR 的正常、空张量、空行、显式零、复制及移动用例通过，非法形状、类型、设备和分量长度被拒绝。
- 安装后的外部消费者仅通过 `<infini/rt.h>` 即可构造和读取视图。运行完整 CTest，包括安装消费者和原有 `TensorView` 分配回归。
- 现有稠密视图的对象布局、公开签名和转换行为保持不变。分别验证 CPU、CPU + MetaX、CPU + Cambricon 构建。

**交接**　`stage-1-handoff.md` 记录 InfiniRT PR 和提交、各平台构建参数、安装前缀及验证命令、构造示例、内存所有权和阶段 2 应使用的头库版本。

### 阶段 2 · InfiniOps 接入与 Gather、Scatter

**工作**　按独立提交拆分框架适配、构建与绑定、`spblas_gather` 和 `spblas_scatter` 双后端实现。加入 Python 工厂及显式索引校验，形成首条可端到端测试的稀疏调用路径。

**验收**

- 安装后 C++ 消费者验证 `Make`、`CanMake` 和 `Call`，Python 验证工厂、分量保活及两个算子。覆盖稠密首参、稀疏首参和稀疏输出。
- 两个后端的两个算子均实际运行于 slot `0`。Gather 只改数值，Scatter 保留未选中位置，空向量和边界坐标符合基线。
- 覆盖缓存命中时更换地址、原地修改合法索引、切换流，以及显式检查拒绝越界、重复、乱序和非法行指针。验证 Release 版本的元数据及重叠检查。
- 通过生成器、安装公开头和原有同名稠密算子回归。验证 CPU-only、旧版 InfiniRT、缺少 mcSPARSE 及三种构建模式。未交付的算子不注册占位实现。

**交接**　`stage-2-handoff.md` 记录命名映射、类型转换入口、构建开关、分派及缓存规则、两个算子的调用示例、可复用测试数据和双端运行记录。

### 阶段 3 · SpVV 与 SpMV

**工作**　分别交付 `spblas_spvv` 和 `spblas_spmv`。完成设备端归约、转置路径、工作区管理和非默认流测试。

**验收**

- SpVV 写入同设备的零维结果，覆盖空向量、长向量、正负抵消及尾块。
- SpMV 覆盖矩形矩阵、空行、空列、长行、行长分布不均、零 nnz 以及阶段 0 的转置组合。用非零初始 y 验证 `alpha=0`、`beta=0` 和负缩放。转置路径验证多行贡献同一输出时只计入一次 `β·y`。
- 双端验证显式工作区、空间不足、租约、默认分配、直接实例调用及多流交叉执行。确认调用结束后仍在执行的任务不会读到已复用的空间。

**交接**　`stage-3-handoff.md` 记录归约误差、工作区大小与生命周期、流切换验证、CSR 行遍历边界和矩阵算子可以复用的辅助接口。

### 阶段 4 · SpMM 与 SDDMM

**工作**　分别提交 `spblas_spmm` 和 `spblas_sddmm`，复用 CSR 校验和工作区管理，统一稠密矩阵的行列主序、转置和 leading dimension 映射。

**验收**

- 覆盖支持表内所有布局与转置组合、矩形及非对齐尺寸、空行、尾块、非零初始输出和不同缩放系数。对不支持的布局及内存重叠进行负例测试。
- SpMM 逐元素核对稠密结果。若支持转置 A，覆盖多行贡献同一输出块和空列，检查写入无竞争且只计入一次 `β·C`。SDDMM 对显式零坐标也计算点积，逐项核对 `values`，行指针和列索引保持原值。
- 两端通过独立参考结果对比。同一形状和 nnz 更换索引后，预处理结果与本次结构一致。

**交接**　`stage-4-handoff.md` 记录已验证的布局与转置矩阵、描述符映射、预处理条件、结构保持测试结果和阶段 5 可复用的 CSR 工具。

### 阶段 5 · SpGEMM 两阶段计算

**工作**　先单独评审 `SpblasSpgemmPlan` 的输出契约及资源生命周期，再分别交付 `spblas_spgemm` 的 MetaX 多阶段调用和 Cambricon 行级归并实现。

**验收**

- 查询出的形状和 nnz 与最终写回一致。行指针和列索引逐项精确匹配，数值通过误差检查，结果满足规范 CSR 约束。
- 覆盖空乘积、多个乘积贡献同一坐标、数值抵消、极长行及同形不同结构。用阶段 0 的实测结果判定显式零是否保留。
- 验证未准备即写回、容量不足、设备不一致、输入输出重叠和 int32 溢出。同一句柄的副本不能二次写回。两个同形状、不同索引的独立句柄交错写回应各自正确。
- 验证中途放弃、SDK 错误及异步写回后的资源释放。
- 报告临时空间规模，确认两个后端均没有整矩阵稠密化或跨调用复用分析状态。

**交接**　`stage-5-handoff.md` 交付两阶段 C++ 和 Python 示例、状态转换与释放时机、同步点、输出容量及溢出规则、结构对比与资源检查证据。

### 阶段 6 · 集成回归与最终交付

**工作**　汇总阶段 0–5 的交接记录，补齐正式 API 文档、构建说明、示例和持续集成覆盖。分别在两套匹配的 InfiniRT 与 InfiniOps 环境中验证安装产物。

**验收**

- 形成七个算子 × 两个后端的 14 项实际执行记录。每项标明设备、实现索引、用例数、结果及证据位置，跳过或回退不得计入通过。
- 两端通过 smoke 构建与测试、稀疏专项和完整回归。共享构建、分派和生成器的影响覆盖其他受影响平台。安装后的 C++ 消费者及 Python wheel 均可调用。
- 验证旧接口、旧版运行时下的常规构建和关闭稀疏功能的行为。公开文档包含支持表、索引前提、内存所有权和 SpGEMM 使用流程。
- 每个后端记录代表性规模、稀疏分布、预热及重复次数、同步方式、耗时与峰值临时空间。列明已知限制，逐项核销前序遗留问题。

**交接**　`stage-6-handoff.md` 面向维护者汇总两仓兼容版本、七个入口、14 项验收矩阵、复现步骤、性能记录、剩余限制及后续扩展建议。

## 5. 验证与评审规则

### 5.1 一致性判定

| 对象 | 判定方法 |
| --- | --- |
| Gather、Scatter | 精确比较目标值，同时检查所有未授权写入区域 |
| 稀疏结构 | 精确比较形状、nnz、坐标、行指针和列索引。结构固定的算子保留显式零坐标，SpGEMM 遵循阶段 0 的实测规则 |
| FP32 计算 | 采用独立的 CPU 数学参考，基础容差为 `rtol=1e-4`、`atol=1e-5`。长归约若需不同容差，在对应测试和交接文档中说明误差依据 |
| 语义对齐 | 两端共用阶段 0 的输入及预期结果。小规模参考测试可稠密化，SpGEMM 还须独立核对结构 |
| 资源与兼容性 | 覆盖默认流、非默认流、跨流复用、更换地址和索引、清理缓存、提前释放及不支持参数 |

既有回归按需求方确认的任务开始时主分支固定基线对照。InfiniRT 用 `1960d2c69ccd6d6c8f18742d734d8333a2cdc422`，InfiniOps 用 `a95428fa225de5862c51b382ffca1eb687b4bc68`。在同环境、同配置下核对每项参数、失败原因和覆盖变化。相对基线无新增失败即满足已执行范围的回归要求，主分支原有问题不由本项目修复。原始失败、跳过及未执行分列。两版 Cambricon smoke 都在同一文件同因中断时，均临时忽略该文件，再比较其余旧测试。新增能力仍须正向实测。

### 5.2 构建和测试证据

1. InfiniRT 单次构建只选一个加速后端。两端使用隔离的源码树，或串行完成生成、构建和测试，防止源目录中的生成头与绑定相互覆盖。每个平台使用独立安装前缀，InfiniOps 指向该平台匹配的 `INFINI_RT_ROOT`。
2. 每阶段按影响范围做 smoke 构建和测试。InfiniRT 启用 `INFINI_RT_BUILD_TESTING=ON` 并执行 `ctest --test-dir <build> --output-on-failure`。InfiniOps 执行 `python -m pytest tests -m smoke -q`。
3. 从阶段 2 开始，现有 smoke 白名单不自动包含新增算子。另用完整构建或通过 `INFINI_OPS_OPS` 显式选中已交付的算子，专项构建设置 `INFINI_OPS_ENABLE_SPARSE=ON`。使用现有 `(device, implementation_index)` 参数化，检查目标平台及 slot `0` 的实际执行数。
4. 以下为全部算子交付后的专项测试命令，两行分别在对应平台运行。若按阶段验证，仅选择已交付的测试文件。完整回归使用完整构建并执行 `python -m pytest`。

```bash
python -m pytest tests/test_spblas_*.py --devices metax -q -rs
python -m pytest tests/test_spblas_*.py --devices cambricon -q -rs
```

各机分别记录配置、构建、安装、测试的结果和退出码。核对 CMake 实际启用的后端、所加载的库、目标设备可见性、CTest 内外层日志及 pytest 用例参数。当前 InfiniOps 在指定设备不可用时可能改用其他可用设备。仅有 `--devices` 参数、退出码 0 或 CPU 用例通过，均不足以证明真机执行。分别统计通过、失败、跳过和未选中，注明未执行的步骤。专项复跑与全量结果分列，避免重复计数。

### 5.3 评审拆分

- 遵守 [InfiniOps 贡献规范](../../CONTRIBUTING.md)、[评审规范](../../REVIEW.md)、[算子 API 对齐规范](../operator-api-alignment.md)、[兼容性约定](../compatibility.md) 和 [InfiniRT 贡献规范](https://github.com/InfiniTensor/InfiniRT/blob/master/CONTRIBUTING.md)。
- 使用 Conventional Commits。跨仓库依赖标出具体 PR 与提交。共享框架修改、后端适配和单算子计算逻辑分别组织为可独立阅读的提交，每个算子随附测试与文档。
- 使用仓库 C++17 和格式化规范，注释及诊断使用英文。只改生成器或其输入，禁止手改 `generated/`。不夹带无关重构或格式化。
- 每份 PR 列出受影响平台、测试命令、通过与跳过情况。共享构建、公开头、分派或生成逻辑变更执行相应的全量或跨平台回归。

## 6. 跨平台开发与交接

### 6.1 拆分任务

1. **阶段负责人** 在开工时建立 `stage-<n>-handoff.md`，按第 4 节列出公共工作、各平台任务、负责人、依赖和验收项。标明哪些可以并行、哪些须等待公共接口或测试数据。共用代码和测试基线由指定负责人协调，避免两端各自修改契约。
2. **平台负责人** 在独立分支上开发或补验，只回填自己负责的 `stage-<n>-<platform>.md`，其中 `<platform>` 取 `cpu`、`metax` 或 `cambricon`。接手单先写明范围、输入版本、环境、第一条命令、预期结果和停止条件。每次换机或重跑追加一轮，记录最后完成的步骤、未决问题和下一步。单机任务可直接记在汇总中。
3. **阶段负责人** 收回各平台的提交和记录，在阶段汇总逐项引用有效轮次并作出整体验收结论。同一人可在不同机器承担上述角色。平台交回结果时无需等待另一端，也不自行开启下一阶段。

**阶段 1 示例** [Cambricon 接手单](stage-1-cambricon.md) 只补 CPU + Cambricon。原 CPU、MetaX 结果和首次 Cambricon 配置失败保留在[阶段 1 汇总](stage-1-handoff.md)，直接引用原记录。

### 6.2 用 Git 交接与回传

自阶段 2 起，跨机交接和平台回填统一使用 GitHub 远端分支。两仓的 `xuzz` 分别对应 [InfiniRT](https://github.com/xu-zhengzhong/InfiniRT) 和 [InfiniOps](https://github.com/xu-zhengzhong/InfiniOps)。发出方在授权范围内推送指定分支，已有可获取的依赖分支只需核验。用 `git ls-remote --heads` 核对远端引用，再从远端全新克隆，检查固定提交、依赖和接手材料。交接本身不创建 PR、不合入 `master`，也不改变阶段准入。

交付时列出仓库地址、远端分支、下表中的完整提交号、阶段、接手文件路径、接手命令和简要 Codex 提示词。分支用于获取，完整提交号用于复现。交接文档的提交号在提交后随 Git 引用告知接手方，由接手方记入回填，避免要求文档引用自身提交。

| 变量 | 对应内容 |
| --- | --- |
| `RT_REV` | InfiniRT 待验源码，需对照时同时保留父提交。阶段 0 无此依赖 |
| `OPS_REV` | InfiniOps 待验源码，包含该轮实际使用的代码与测试 |
| `DOC_REV` | InfiniOps 中的方案、前序交接、当前汇总、接手单及所需验证程序，可与 `OPS_REV` 不同 |

本地分支、工作区未提交文件和安装包版本号均不足以完成跨机交接。材料尚未提交或另一端无法获取时，注明缺少的引用，由发出方补齐。不得自行换用分支最新提交、其他机器的生成目录、安装前缀或二进制库。

以下为两仓接收示例。在 Bash 中设置该轮的代码分支名 `RT_BRANCH`、`OPS_BRANCH` 及上表的完整提交号。若文档或回填在独立分支，另设 `DOC_BRANCH`，否则使用 `OPS_BRANCH`。示例克隆完整分支历史，分别检查提交在对应分支上可达。任一校验失败时停止该任务并回报。

```bash
set -eo pipefail
ROOT=$(mktemp -d)
RT_REPO="$ROOT/InfiniRT"
OPS_REPO="$ROOT/InfiniOps"
RT_URL=https://github.com/xu-zhengzhong/InfiniRT.git
OPS_URL=https://github.com/xu-zhengzhong/InfiniOps.git
git clone --no-checkout -o xuzz -b "${RT_BRANCH:?}" "$RT_URL" "$RT_REPO"
git clone --no-checkout -o xuzz -b "${OPS_BRANCH:?}" "$OPS_URL" "$OPS_REPO"
DOC_BRANCH=${DOC_BRANCH:-$OPS_BRANCH}
git -C "$RT_REPO" merge-base --is-ancestor "${RT_REV:?}" "refs/remotes/xuzz/$RT_BRANCH"
test "$(git -C "$RT_REPO" rev-parse --verify "$RT_REV^{commit}")" = "$RT_REV"
for rev in "${OPS_REV:?}" "${DOC_REV:?}"; do
  test "$(git -C "$OPS_REPO" rev-parse --verify "$rev^{commit}")" = "$rev"
done
git -C "$OPS_REPO" merge-base --is-ancestor "$OPS_REV" "refs/remotes/xuzz/$OPS_BRANCH"
git -C "$OPS_REPO" merge-base --is-ancestor "$DOC_REV" "refs/remotes/xuzz/$DOC_BRANCH"
git -C "$RT_REPO" switch --detach "$RT_REV"
git -C "$OPS_REPO" switch --detach "$DOC_REV"
cd "$OPS_REPO"
git ls-tree -r --name-only HEAD -- docs/sparse-tensor/
test -s docs/sparse-tensor/implementation-plan.md
```

对照清单确认文件齐全。阅读和回填使用 `DOC_REV`，构建使用 `RT_REV` 和 `OPS_REV` 独立导出的源码。需要开发时从对应代码提交新建分支或 worktree，提交后再按实际提交复验。回填从 `DOC_REV` 新建独立文档分支，仅提交本平台记录。交回可访问的引用、实际两仓提交号、回填提交号与文件路径、失败复现及待办。没有代码变更时沿用原代码提交号。涉及其他平台或公共接口的修复单独提交评审，不在平台记录中直接改写共同约定。

### 6.3 汇总与复验

- **按版本汇总** 核对每份记录的输入和实际提交、测试数据、环境及输出。并行开发产生不同版本时，先集成代码，确定最终两仓提交，再对照各自实测版本检查差异。不能直接拼接不同分支的通过结果。
- **按影响复验** 后端独有改动在该端重跑受影响项目。公共头、运行时、构建、生成器、分派、共享测试或预期结果变化时，重跑受影响的公共及各端验证。仅文档变化或确证不受影响的项目可引用原轮次，注明对比的提交和依据。影响不清的项目保持待验。冻结契约如需调整，先确认，再更新方案、关联原记录并列出受影响阶段与补测结果。
- **按项判定** 已执行且满足要求记通过，执行出错记失败，未执行、仅跳过或缺真机证据记待验，不适用须说明范围依据。例如缺少 SDK 导致配置报错，配置记失败，未执行的构建和测试记待验。既有失败保留原始结果，回归结论另按第 5.1 节判定。必需项有新增失败或待验时，阶段结论为待补验。各端证据齐全、必需项通过后由阶段负责人按第 4 节核对准入。
- **保留历史** 保留旧轮次、修复提交和复验结果，注明哪个新结果覆盖哪个旧问题。`docs/` 会被文档站点收录，只写可公开的摘要、可复现命令和证据位置，用变量表示本机路径，不写入敏感配置或原始环境日志。

### 6.4 阶段汇总模板

```markdown
# 阶段 <编号> · <阶段名> 交接

| 项目 | 实际记录 |
| --- | --- |
| 结论与日期 | <已通过或待补验，日期> |
| 前序交接 | <相对链接，阶段 0 记录需求基线> |
| 准入依据 | <前序验收、合入情况，例外批准的日期、适用范围、风险和终止条件> |
| 交付版本 | <两仓的 PR、待验及最终提交、依赖顺序，材料见对应 Git 引用> |
| 运行环境 | <设备型号、驱动、SDK、编译器、Python 与 PyTorch 版本> |

## 分工与进展

| 工作范围 | 负责人及依赖 | 进展与下一步 | 平台记录及有效轮次 |
| --- | --- | --- | --- |
| <公共或平台任务> | <负责人、先决条件> | <待接手、进行中、受阻或已回填，后续动作> | <相对链接或本页小节> |

## 交付内容与决定

<接口及行为变化、关键文件、设计取舍、对既有调用的影响>
<逐项填写主方案第 4 节要求的本阶段专属交接材料>

## 复现步骤

<依赖版本、构建选项、安装方法、最小调用、测试命令和预期结果>

## 验收证据

| 验收项 | 平台和实现索引 | 实际结果与用例数 | 结论 | 证据链接或复现命令 |
| --- | --- | --- | --- | --- |
| <逐项列出> | <设备及 slot> | <通过、失败、跳过数量与原因> | <状态> | <证据> |

## 遗留事项与下一步

<风险、阻塞原因、需要的补验环境、处理责任方>
<最终版本差异、复验结果与沿用证据的依据，是否允许下一阶段准入>
<下一阶段先读取的文件、可复用接口、第一条验证命令及预期结果>
<阶段 6 改为维护说明、已知限制和后续建议>
```

### 6.5 平台接手与回填模板

```markdown
# 阶段 <编号> · <平台> 接手与回填

## 接手任务

- <阶段汇总、前序交接、公共契约与参考数据的相对链接>
- <负责人、进展、可并行范围、须等待的依赖、不得改动的内容>
- <两仓输入提交、应取得的文件、目标设备、SDK 及工具要求>
- <第一条检查命令、构建和测试步骤、预期标记、停止条件与回传位置>

## 第 <轮次> 轮 · <日期、执行人>

- <实际 RT_REV、OPS_REV、收到的 DOC_REV、分支及修复提交>
- <设备及编号、驱动、SDK、工具链、构建选项、安装路径变量>

| 验收项与命令 | 设备及实现索引 | 退出码、通过 / 失败 / 跳过、未选中 | 结论与证据 |
| --- | --- | --- | --- |
| <逐项填写> | <实测或不适用原因> | <未执行单列，列出跳过原因> | <状态、实际标记或复现步骤> |

<关联的旧问题、对照结果、受影响平台和复验建议>
<最后完成的步骤、阻塞原因、下一位负责人及可直接执行的下一条命令>
```
