# BLAS 单精度实数接口设计

本文沿用[阶段 0](stage-0-handoff.md)的接口约定。MetaX 已注册 `blas_copy`、
`blas_swap`、`blas_scal` 和 `blas_axpy`，验收范围见[阶段 1 交接](stage-1-handoff.md)。

本期定义 33 个 `blas_` 算子，覆盖 Level 1 的 11 个、Level 2 的 16 个和
Level 3 的 6 个实数例程。以下是接口契约，实际可用范围以[实施方案](implementation-plan.md)
中各阶段的交接记录为准。现有 `gemm`、`dot` 等算子保持原有语义。

## 对齐目标与调用方式

对齐目标是 [MetaX CI 镜像](../../.github/ci_config.yml) 中
`maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64` 的
`<mcblas/mcblas.h>` 及对应动态库。选择 mcBLAS 是为了保留其列主序、带状与
压缩存储、原地更新和索引约定。MetaX 调用表中的同名入口，Cambricon 在设备上
原生计算。普通单次调用以外的 `Ex`、批处理及扩展接口不在本期范围内。

按照[算子接口规范](../operator-api-alignment.md)，签名依次列出只读张量、
属性和可写张量，各组内保留 mcBLAS 参数的相对顺序。所有位置参数均必填。
调用方分配并传入输出，函数直接写入，不另行返回结果张量。C++ 算子类使用
`infini::ops::blas` 命名空间，如 `infini::ops::blas::Gemm`。Python 调用形如
`infini.ops.blas_axpy(alpha, x, y, stream=stream, implementation_index=0)`。
表中省略通用关键字参数 `stream=0` 和 `implementation_index=None`。

- 所有张量必须在同一设备上。除索引输出外均为 `float32`。
  `alpha`、`beta`、旋转参数 `c` 和 `s` 均为形状 `()` 的只读设备张量。
  归约结果 `out` 也是形状 `()` 的设备张量，`iamax`、`iamin` 的结果类型为
  `int32`。形状 `(1,)` 的向量不能代替标量。
- 调用方指定执行流并保证缓冲区在执行完成前有效。MetaX 后端管理 mcBLAS
  句柄，绑定调用流，采用 `MCBLAS_POINTER_MODE_DEVICE`。命中算子缓存后仍须读取
  本次调用的地址和设备标量值。
- 尺寸、向量增量和矩阵主维度由张量元数据推导。显式属性均为 `int64_t`，
  取值见下表。传给 mcBLAS 的整数必须能用带符号 32 位整数表示。

| 属性 | 取值及含义 |
| --- | --- |
| `trans`、`trans_a`、`trans_b` | `0` 原矩阵，`1` 转置，`2` 共轭转置。实数下 `2` 与 `1` 数值相同，仅适用于接受该值的例程 |
| `uplo` | `0` 下三角，`1` 上三角，指转置前的存储区域 |
| `diag` | `0` 使用存储的对角元，`1` 假定对角元为 1 且忽略其存储值 |
| `side` | `0` 从左侧乘或求解，`1` 从右侧乘或求解 |
| `kl`、`ku`、`k` | 非负整数，分别表示下带宽、上带宽和单侧带宽，均不计主对角线 |

## Level 1 · 向量

`x`、`y` 同时出现时长度相同。右侧表达式均使用操作前的值。

| InfiniOps 签名 | mcBLAS 入口 | 写入内容 |
| --- | --- | --- |
| `blas_nrm2(x, out)` | `mcblasSnrm2` | `out = sqrt(Σ xᵢ²)` |
| `blas_dot(x, y, out)` | `mcblasSdot` | `out = Σ xᵢ yᵢ` |
| `blas_scal(alpha, x)` | `mcblasSscal` | `x = αx` |
| `blas_axpy(alpha, x, y)` | `mcblasSaxpy` | `y = αx + y` |
| `blas_copy(x, y)` | `mcblasScopy` | `y = x` |
| `blas_swap(x, y)` | `mcblasSswap` | 同时交换 `x` 和 `y` |
| `blas_iamax(x, out)` | `mcblasIsamax` | 首个绝对值最大元素的逻辑位置，从 1 开始 |
| `blas_iamin(x, out)` | `mcblasIsamin` | 首个绝对值最小元素的逻辑位置，从 1 开始 |
| `blas_asum(x, out)` | `mcblasSasum` | `out = Σ abs(xᵢ)` |
| `blas_rot(c, s, x, y)` | `mcblasSrot` | `(x, y) = (cx + sy, cy − sx)` |
| `blas_rotm(param, x, y)` | `mcblasSrotm` | 逐对计算 `(xᵢ, yᵢ)ᵀ = H (xᵢ, yᵢ)ᵀ` |

`param` 是连续的五元素设备向量，顺序为 `[flag, h11, h21, h12, h22]`。
下表给出 `H` 的两行，未使用的参数槽不参与运算。

| `flag` | 第一行 | 第二行 |
| --- | --- | --- |
| `-2` | `[1, 0]` | `[0, 1]` |
| `-1` | `[h11, h12]` | `[h21, h22]` |
| `0` | `[1, h12]` | `[h21, 1]` |
| `1` | `[h11, 1]` | `[-1, h22]` |

## Level 2 · 矩阵与向量

`A` 表示由 `a` 或 `ap` 按指定布局构成的逻辑矩阵。`op(A)` 由 `trans` 指定。
对称例程只读或更新 `uplo` 指定的三角区。三角求解将输入的右端项替换为解。

| InfiniOps 签名 | mcBLAS 入口 | 语义 |
| --- | --- | --- |
| `blas_gemv(alpha, a, x, beta, trans, y)` | `mcblasSgemv` | `y = α op(A)x + βy` |
| `blas_gbmv(alpha, a, x, beta, trans, kl, ku, y)` | `mcblasSgbmv` | 一般带状矩阵，`y = α op(A)x + βy` |
| `blas_trmv(a, uplo, trans, diag, x)` | `mcblasStrmv` | 三角矩阵，`x = op(A)x` |
| `blas_tbmv(a, uplo, trans, diag, k, x)` | `mcblasStbmv` | 三角带状矩阵，`x = op(A)x` |
| `blas_tpmv(ap, uplo, trans, diag, x)` | `mcblasStpmv` | 压缩三角矩阵，`x = op(A)x` |
| `blas_trsv(a, uplo, trans, diag, x)` | `mcblasStrsv` | 求解 `op(A)z = x`，将 `z` 写回 `x` |
| `blas_tbsv(a, uplo, trans, diag, k, x)` | `mcblasStbsv` | 三角带状求解，解写回 `x` |
| `blas_tpsv(ap, uplo, trans, diag, x)` | `mcblasStpsv` | 压缩三角求解，解写回 `x` |
| `blas_symv(alpha, a, x, beta, uplo, y)` | `mcblasSsymv` | 对称矩阵，`y = αAx + βy` |
| `blas_sbmv(alpha, a, x, beta, uplo, k, y)` | `mcblasSsbmv` | 对称带状矩阵，`y = αAx + βy` |
| `blas_spmv(alpha, ap, x, beta, uplo, y)` | `mcblasSspmv` | 压缩对称矩阵，`y = αAx + βy` |
| `blas_ger(alpha, x, y, a)` | `mcblasSger` | `A = αxyᵀ + A` |
| `blas_syr(alpha, x, uplo, a)` | `mcblasSsyr` | `A = αxxᵀ + A` |
| `blas_spr(alpha, x, uplo, ap)` | `mcblasSspr` | 压缩存储，`A = αxxᵀ + A` |
| `blas_syr2(alpha, x, y, uplo, a)` | `mcblasSsyr2` | `A = α(xyᵀ + yxᵀ) + A` |
| `blas_spr2(alpha, x, y, uplo, ap)` | `mcblasSspr2` | 压缩存储，`A = α(xyᵀ + yxᵀ) + A` |

对于 `gemv` 和 `gbmv`，`A` 为 `m × n`，未转置时 `(len(x), len(y)) = (n, m)`，
转置时为 `(m, n)`。对于 `ger`，`A` 的形状为 `(len(x), len(y))`。
其余例程的逻辑矩阵均为 `n × n`，向量长度均为 `n`。

## Level 3 · 矩阵与矩阵

| InfiniOps 签名 | mcBLAS 入口 | 语义 |
| --- | --- | --- |
| `blas_gemm(alpha, a, b, beta, trans_a, trans_b, c)` | `mcblasSgemm` | `C = α op(A)op(B) + βC` |
| `blas_syrk(alpha, a, beta, uplo, trans, c)` | `mcblasSsyrk` | `C = α op(A)op(A)ᵀ + βC` |
| `blas_syr2k(alpha, a, b, beta, uplo, trans, c)` | `mcblasSsyr2k` | `C = α(op(A)op(B)ᵀ + op(B)op(A)ᵀ) + βC` |
| `blas_symm(alpha, a, b, beta, side, uplo, c)` | `mcblasSsymm` | `C = αAB + βC` 或 `αBA + βC` |
| `blas_trmm(alpha, a, b, side, uplo, trans, diag, c)` | `mcblasStrmm` | `C = α op(A)B` 或 `αB op(A)` |
| `blas_trsm(alpha, a, side, uplo, trans, diag, b)` | `mcblasStrsm` | 求解 `op(A)X = αB` 或 `X op(A) = αB`，将 `X` 写回 `b` |

- `gemm` 的 `op(A)`、`op(B)` 和 `C` 分别为 `m × k`、`k × n`、`m × n`。
  `syrk` 和 `syr2k` 的 `op(A)`、`op(B)`（如有）为 `n × k`，只更新
  `n × n` 矩阵 `C` 的指定三角区。这里的 `k` 从形状推导。
- 带 `side` 的例程中，`B` 和 `C`（如有）为 `m × n`。表中第一个表达式是
  左侧操作，`A` 为 `m × m`。第二个是右侧操作，`A` 为 `n × n`。
  `symm` 的 `A` 为对称矩阵，`trmm`、`trsm` 的 `A` 为三角矩阵。

## 存储布局

以下下标从 0 开始，偏移、步长和主维度均以元素为单位。写入仅限逻辑输出，
向量间隙、列间填充和未选中的三角区必须保持原值。

| 存储方式 | 视图要求与元素位置 |
| --- | --- |
| 向量 | 一维，`inc = stride(0)`，`x[i]` 的偏移为 `i * inc`。普通正步长可大于 1 |
| 列主序 | 二维，形状为 `(rows, cols)`，步长为 `(1, ld)`，`ld >= max(1, rows)`。元素 `(i, j)` 的偏移为 `i + j * ld` |
| 一般带状 | 列主序 `(kl + ku + 1, n)`。若 `-ku <= i - j <= kl`，`A[i,j] = a[ku + i - j, j]`。逻辑行数 `m` 从转置前对应行方向的向量长度推导 |
| 对称或三角带状 | 列主序 `(k + 1, n)`。上三角用 `a[k + i - j, j]`，下三角用 `a[i - j, j]`，仅存储指定三角区内距主对角线至多 `k` 的元素 |
| 上三角压缩 | `ap` 为长度 `n(n+1)/2` 的连续一维张量，`i <= j` 时偏移为 `j(j+1)/2 + i` |
| 下三角压缩 | 同长度、同布局，`i >= j` 时偏移为 `j(2n-j+1)/2 + (i-j)` |

对称矩阵由存储的三角区镜像补全，三角矩阵另一侧为零，带外元素为零。
例如形状 `(3, 4)`、步长 `(1, 5)` 的矩阵对应 `ld = 5`，元素 `(2, 1)`
位于偏移 7。设置转置属性只改变运算，不改变实际存储布局。

## 边界与验证

- 对仅支持正增量的例程拒绝负步长。允许负增量的例程可从 C++ 传入负步长
  视图。`data()` 指向逻辑首元素，非空向量传给 mcBLAS 的低地址为
  `data + (n - 1) * inc`。Python 测试覆盖框架可构造的正步长视图。
  拒绝零增量、越界属性、错误类型、设备不一致、形状或布局不匹配和整数溢出。
- 表中原地更新只传一次相应可写张量。不同参数间涉及写入的缓冲区不得重叠，
  包括部分重叠的外部视图。调用方保证非单位对角三角求解的系数矩阵非奇异。
- 阶段 1 的四个向量算子按包含步长间隙的完整字节跨度检查重叠，即使奇偶交错
  视图也拒绝。只读的 `alpha` 和 `x` 可共享地址。`copy`、`swap`、`axpy` 支持
  C++ 负增量，`scal` 只接受正增量。
- 空向量归约的预期结果为零，索引结果也为零。空输出不产生写入。
  对非空输出，`gemm`、`syrk`、`syr2k` 的内维为零时仍需在相应区域计算
  `βC`。`β = 0` 时输出不依赖目标区域的旧值。

目标机需逐项核对 33 个入口的编译、链接和设备指针模式，记录转置值 `2`、
负增量适用范围、零维快速返回、索引并列与非有限值、`rotm` 各标志以及
`α = 0`、`β = 0` 时的实际读写行为。先在 MetaX 记录输入、预期结果和实测差异，
再用同一组用例验证 Cambricon。其他 SDK 版本的头文件和导出符号只能辅助检查。

后续复数阶段计划用末维为 2 的 `float32` 张量表示交错实部和虚部，在 BLAS
内部解释为 `complex64`，保留 `dot` 和 `ger` 各自的共轭变体。当前不注册
`hemv`、`hbmv`、`hpmv`、`her`、`hpr`、`her2`、`hpr2`、`herk`、`her2k`
和 `hemm`。另排除 `rotg`、`rotmg`、`syrkx`、`herkx`。
