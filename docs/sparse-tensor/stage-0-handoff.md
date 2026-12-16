# 阶段 0 · 核对 mcSPARSE，冻结共同语义 交接

| 项目 | 实际记录 |
| --- | --- |
| 结论与日期 | **待补验，2026-12-15**。七个接口均已在真机执行。核心矩阵两轮结果一致，每轮 1,135 例，799 通过、336 失败、0 跳过。失败全部来自 `spblas_spmm`。 |
| 前序交接 | [实施方案](implementation-plan.md) 第 1、2.3、4、5、6 节。阶段 0 无前序交接。需求文件来自工作区，未修改。 |
| 交付版本 | InfiniOps 基线 `a95428fa225de5862c51b382ffca1eb687b4bc68`。本阶段新增本文及 [独立验证程序](spblas_stage0.cpp)，尚无交付提交或 PR。InfiniRT 无变更、无构建或合入依赖。 |
| 运行环境 | 单张 MetaX MXC550（运行时名称 `MetaX C550`），KMD 3.3.12，mx-smi 2.2.9。MACA、mcruntime、mcSPARSE 安装包均为 3.2.1.10。实际编译使用 GCC 11.4.0、C++17。环境另有 mxcc 1.0.0、Python 3.10.10、PyTorch 2.4.0+metax3.2.1.3，验证程序不依赖三者。 |

**阻塞结论**　经需求方确认，保留原数学契约。SpMM 涉及 72 例执行返回不支持、224 例输出保护区被改写、40 例数值错误。先保留最小复现，不把异常结果作为另一后端的预期，不缩减首版范围。阶段 0 尚未通过，未进入阶段 1。

## 交付内容与决定

### 证据来源及适用范围

- **版本实测**　`mcRuntimeGetVersion` 和 `mcDriverGetVersion` 均返回 `3020`，`mcsparseGetVersion` 返回 `1000000`。保留 API 原始整数，安装包版本另取自 `$MACA_PATH/Version.txt`、`.version.txt`。动态链接使用 `$MACA_PATH/lib` 中的 `libmcsparse.so` 和 `libmcruntime.so`。前者 SHA-256 为 `882f6a2071824733e940751cc1fdf5b336cd933c0b32be393012fa9a2608675f`。
- **版本界限**　[MetaX CI 配置](../../.github/ci_config.yml) 的基础镜像标签为 `3.2.1.4-torch2.4-py310-ubuntu22.04-amd64`。按确认以本机 3.2.1.10 验收。没有在该 CI 镜像或其他设备型号上复测。
- **头文件声明**　以 `$MACA_PATH/include/mcsparse/` 为根。`interface/mcsp_generic.h` 第 19–22、47–99、127–149 行给出七个接口及调用参数。`interface/mcsp_helper.h` 第 16–33、50–70、85–117 行给出版本、流、指针模式、描述符及 CSR 指针和规模接口。`common/mcsp_types.h` 定义操作、状态、索引、布局和算法枚举。枚举存在不能证明某个组合可执行。头文件没有给出这些用例的工作区字节数、零值保留或同步保证。
- **示例约束**　下表指 `$MACA_PATH/samples/10_mcSPARSE_Libraries/mcsparse_examples` 中的 FP32 目标示例。以执行语句为准。示例结果与独立测试分开统计。

| 算子 | SDK 示例及实际设置 | 本次原样运行结果 |
| --- | --- | --- |
| `spblas_gather` | 在随附样例中未找到 `mcsparseGather` 调用 | 不适用，使用自写用例 |
| `spblas_scatter` | `example_scatter.cpp`，y 初值全零，无法凭此判定非命中位置是否保留 | 相对误差 0 |
| `spblas_spvv` | `example_spvv.cpp`，N，设备结果指针，未显式设置指针模式 | 相对误差 0 |
| `spblas_spmv` | `example_csr_spmv.cpp`，实际 CSR 为 4×4、N，注释画作 4×5。α=0.5，β=2 | 相对误差 0 |
| `spblas_spmm` | `example_spmm.cpp`，NT、B/C 均列主序，调用 preprocess，α=0.5，β=2 | 相对误差 0 |
| `spblas_spgemm` | `example_spgemm.cpp`，NN，注释限定 α=1、β=0，两个工作区分别查询并执行 | `PASSED` |
| `spblas_sddmm` | `example_sddmm.cpp`，调用实参 NT、A/B 均列主序，调用 preprocess，α=0.5，β=2 | 相对误差 0 |

`example_utils.hpp` 定义 `MIN_BUFFER_SIZE=8`。SpMV、SpMM、SpGEMM 示例取查询值与 8 的较大者，SpVV、SDDMM 直接使用查询值。SpMV、SpMM、SDDMM 示例显式调用 `mcDeviceSynchronize`。这些都是示例写法，不能推导出 SDK 的最小空间或必要同步点。

### 双后端共用能力表

下表采用实施方案的算子名和参数语义。MetaX 列为本机直接调用 Generic API 的结果。Cambricon 列为后续测试目标，全部**未经 Cambricon 真机验证**。本阶段未新增公开 API、稀疏张量类型、绑定、分派或正式测试，已有同名稠密接口不变。

- 数值、适用的计算类型及结果均为 `MACA_R_32F`，索引和行指针为 `MCSPARSE_INDEX_32I`、`MCSPARSE_INDEX_BASE_ZERO`。只测同设备、连续、规范有序、无重复的分量。SDK 用 `int64_t` 接收维数和 nnz，未实测大规模整数边界或内部累加实现。
- 一维 COO 的 `[1,nnz]` 坐标作为连续索引传给 `mcsparseCreateSpVec`，二维矩阵使用 `mcsparseCreateCsr`。稠密向量用 `mcsparseCreateDnVec`。矩阵用 `mcsparseCreateDnMat`，R/C 表示行/列主序。先按转置位还原物理形状，再按该形状排布，R 的 `ld=max(1,cols)`，C 的 `ld=max(1,rows)`。未测试带填充的步幅。
- `S` 为六组 `(α,β)`，依次为 `(0.5,2)`、`(1,0)`、`(0,1)`、`(0,0)`、`(-2,-1)`、`(0,2)`。除 SpVV 核心用例使用 DEVICE 模式外，其他接口均设 HOST 模式，缩放系数用主机 FP32。每次调用前设置并回读流和指针模式。
- `empty` 表示正维度、稀疏输入或采样掩码 nnz=0。`zero_size`、`zero_m`、`zero_n`、`zero_k` 分别将向量长度、输出行数、输出列数、归约长度置零。零长度数据分量传有保护区的非空地址。初始 SpGEMM 输出描述符另见下文。

| 算子 | MetaX 实测组合与边界 | Cambricon 共用目标 |
| --- | --- | --- |
| `spblas_gather` | 一维，无矩阵主序、转置或缩放。普通、empty、zero_size 均通过 | 只覆盖 COO values，坐标和输入 y 不变 |
| `spblas_scatter` | 一维，无矩阵主序、转置或缩放。普通、empty、zero_size 均通过 | 覆盖命中位置，显式零也写入，保留非命中背景 |
| `spblas_spvv` | 一维，SDK op=N，接口无转置或缩放。DEVICE 模式普通、抵消、empty、zero_size 均通过 | 写入同设备单个 FP32，空点积为 0。框架零维张量包装待后续验证 |
| `spblas_spmv` | CSR × 连续向量，N/T × S × {base, stored_zero, empty, zero_m, zero_k} 全通过。稠密矩阵主序不适用 | `y ← α·op(A)·x + β·y`，空行和零内维也应用 β |
| `spblas_spmm` | CSR × 稠密，B/C 顺序 RR、RC、CR、CC 均实测，NN、NT、TN、TT × S 的结果见下表 | `C ← α·op(A)·op(B) + β·C`，只写 C 逻辑范围。冲突组合待补验 |
| `spblas_spgemm` | 全 CSR，无稠密主序，仅 NN、(1,0)。普通、多贡献、抵消、显式零、任一输入空和零维均通过 | 结构按有贡献路径的坐标并集生成，保留值为零的存储位置 |
| `spblas_sddmm` | A/B 顺序 RR、RC、CR、CC × NN、NT、TN、TT × S × {base, empty, zero_m, zero_n, zero_k} 全通过 | 在全部已存储坐标应用缩放点积，包含显式零，索引不变 |

### SpMM 冲突矩阵

对每种场景、每个 op(A) 和每组系数，均覆盖 `op(B)=N/T` 与 B/C 四种主序配对，共 8 例。表中结果相同的场景或转置位合并展示。`stored_zero` 在逻辑 A 的 (0,2) 额外存储一个零。以下为 SDK 实测，不变更数学要求。

| 场景 | op(A) | (0.5,2) | (1,0) | (0,1) | (0,0) | (-2,-1) | (0,2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base、stored_zero | N | 通过 | 通过 | 通过 | 越界写 | 通过 | 越界写 |
| base、stored_zero | T | 拒绝 | 拒绝 | 通过 | 越界写 | 拒绝 | 越界写 |
| empty | N、T | 越界写 | 越界写 | 通过 | 越界写 | 越界写 | 越界写 |
| zero_m | N | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| zero_m | T | 越界写 | 越界写 | 通过 | 越界写 | 越界写 | 越界写 |
| zero_n | N | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| zero_n | T | 拒绝 | 拒绝 | 通过 | 通过 | 拒绝 | 通过 |
| zero_k | N | 越界写 | 越界写 | 通过 | 越界写 | 越界写 | 越界写 |
| zero_k | T | 数值错 | 数值错 | 通过 | 数值错 | 数值错 | 数值错 |

- **拒绝**　描述符、工作区查询、预处理均成功，执行返回 `MCSPARSE_STATUS_NOT_SUPPORTED`（10）。不能从 `(0,1)` 恒等操作或个别零元素输出通过推断常规 A 转置乘法可用。
- **越界写**　执行返回成功且逻辑值符合参考，C 的尾部保护区发生变化。独立程序每个张量前后各保留 4,096 字节并填充 `0xa5`。SpMM 的第 5 个分配为 C，`allocation=5 side=after` 表示逻辑末尾以外有写入。`guard_offset` 是首个不同字节相对保护区起点的偏移，不代表写入总量。
- **数值错**　执行返回成功，但 `zero_k` 且 A 转置时 C 保持初值，β≠1 未生效。原始返回码、数值和保护区分别判定。
- **后续拒绝与待定项**　按首版契约，数值类型必须是 FP32，索引与行指针必须是零基 int32。拒绝非约定布局、批次、契约外读写重叠及 SpGEMM 非 NN 或非 (1,0)。普通输入须满足规范索引前提，显式校验拒绝越界、重复、乱序和非法行指针。这些范围外配置的 SDK 行为未验证。SpMM 表中的拒绝、越界写和数值错组合均不可当作已支持的直接调用路径，处理策略待确认和补验。

### 七组可复现输入与预期结果

以下数组均按逻辑顺序列出，坐标从 0 开始。下列 `base` 代表用例选择 N 或 NN，稠密矩阵选择 RR。其余转置和布局通过重排同一逻辑输入构造。SpMV、SpMM、SDDMM 三组基线使用 `α=0.5, β=2`。

向量共用 `y=[2,-3,4,5,-6,7]`，COO 长度 6，`indices=[[0,2,5]]`，`values=[3,0,-2]`。每例重新初始化。

| 算子 | 输入及预期写入 |
| --- | --- |
| `spblas_gather` | `y, x` → `x.values=[2,4,7]` |
| `spblas_scatter` | `x, y` → `y=[3,-3,0,5,-6,-2]` |
| `spblas_spvv` | `x, y`，设备结果先填 -99 → `-8`。`cancel` 改用 `values=[7,0,-2]` → 0 |

矩阵共用 `m=3, k=4, n=2`。用 `(crow, col, values)` 表示 CSR。稠密形式仅用于解释输入、打包测试数据和计算 CPU 参考。

- `A=[[1,2,0,0],[0,0,0,0],[0,-1,0,3]]`，CSR 为 `([0,2,2,4],[0,1,1,3],[1,2,-1,3])`。
- `B=[[2,1],[-1,3],[0,0],[2,0]]`，CSR 为 `([0,2,4,4,5],[0,1,0,1,0],[2,1,-1,3,2])`。
- `A·B=[[0,7],[0,0],[7,-3]]`。SpMV 和 SpMM 的 `stored_zero` 保持逻辑 A 不变，额外坐标按物理行序插入，nnz 从 4 增至 5。

| 算子 | 输入及预期写入 |
| --- | --- |
| `spblas_spmv` | CSR A，`x=[1,2,3,-2]`，`y₀=[1,-2,3]` → `y=[4.5,-4,2]` |
| `spblas_spmm` | CSR A、稠密 B，`C₀=[[1,-2],[3,-4],[5,-6]]` → `C=[[2,-0.5],[6,-8],[13.5,-13.5]]` |
| `spblas_spgemm` | CSR A、CSR B，`α=1, β=0` → 3×2、nnz=4、`([0,2,2,4],[0,1,0,1],[0,7,7,-3])` |
| `spblas_sddmm` | 稠密 A、B，CSR C 初值 `([0,2,2,3],[0,1,0],[3,0,-2])` → `values=[6,3.5,-0.5]`，(0,1) 从显式零更新为 3.5 |

参考计算直接遍历逻辑矩阵或坐标，SpGEMM 分别计算可达坐标与贡献和。逐元素 FP32 比较使用 `abs(actual-expected) ≤ 1e-5 + 1e-4·abs(expected)`。Gather、Scatter 使用精确比较，结构、只读分量和保护区逐项核对。工作区和设备分配保留到关联流完成。

### 工作区、指针模式与同步

| 实际调用的 SDK 计算入口 | SDK 算法 | 核心矩阵查询值，单位为字节 |
| --- | --- | --- |
| `mcsparseGather`、`mcsparseScatter` | 无算法参数 | 接口不接收外部工作区，无查询 |
| `mcsparseSpVV` | 无算法参数，op=N | 128，含两种空输入 |
| `mcsparseSpMV` | `MCSPARSE_SPMV_ALG_DEFAULT` | N 为 128。T 的 base 为 384，stored_zero 为 512，其余为 256 |
| `mcsparseSpMM` | `MCSPARSE_SPMM_ALG_DEFAULT` | 128，包括执行不支持的组合 |
| `mcsparseSpGEMM_compute` 等 | `MCSPARSE_SPGEMM_DEFAULT` | 估计与计算分开查询，见下节 |
| `mcsparseSDDMM` | `MCSPARSE_SDDMM_ALG_DEFAULT` | 128 |

- **预处理**　核心用例按 `bufferSize → preprocess → execute` 调用 SpMM 和 SDDMM。`skip` 对照仅省略 preprocess，普通输入、(0.5,2) 下各测 16 种布局转置。SpMM 8 通过、8 返回 10，SDDMM 16 通过，与有预处理时一致。未证明其他规模、结构或算法可省略预处理。
- **SpVV**　初始指针模式读回 HOST（0）。DEVICE（1）配合设备结果指针的四例全部正确。按官方非空示例再用 HOST 配合设备结果指针，普通和抵消通过，`empty`、`zero_size` 均在执行调用中收到 SIGSEGV（进程退出 139），此前查询成功。后端须显式设 DEVICE，复用 handle 时恢复所需模式。未测 HOST 配合主机结果。
- **流切换**　复用同一 handle，依次绑定默认流和两条 `mcStreamNonBlocking` 流。每例显式等待当前流后读回和释放。七组各三次结果一致，未验证并发共享 handle。没有在独立程序中调用全设备同步。
- **同步观测方法**　`trace` 对每个基线先无延迟运行一次，再分别在绑定流或另一条非阻塞流上加入 20 ms 有界主机任务，后跟事件。确认事件未完成再调用待测接口，返回后立即查询事件，随后等待事件。两轮观测一致。仅表示这些调用返回时先前任务的状态，无法凭此判定内核已结束或内部使用了哪种同步原语。

| 观测调用 | 绑定流前置事件 | 另一条流前置事件 |
| --- | --- | --- |
| 所有基线的工作区查询，SpMM/SDDMM preprocess，SpGEMM 规模读取及指针绑定 | 未完成 | 未完成 |
| Gather、Scatter、SpMV N 执行 | 未完成 | 未完成 |
| SpVV 执行，SpGEMM 实际估计、实际计算和 copy | 已完成 | 未完成 |
| SpMM、SDDMM 执行 | 已完成 | 已完成 |

在后两行观测到的等待约为 20 ms。对于 SpMM 和 SDDMM，独立流上的前置工作也可能影响主机返回。执行方不得依赖这些观测提前释放资源。设备结果交给同一流的后继任务使用，主机取数前等待绑定流，跨流消费需要建立依赖。仅观察基线，其他转置和边界输入的内部同步行为未逐项测定。

`streams` 每组取第 3 次调用（`stream=2`，第二条非默认流）的单次主机耗时。单位为微秒，Gather 5、Scatter 4、SpVV 29、SpMV 5、SpMM 66、SDDMM 57，SpGEMM 的实际估计、计算、copy 分别为 151、154、60。计时用 `steady_clock` 包围单次 SDK 调用，排除外部同步、分配和读回，仅作本轮复现参考，不能解释为设备耗时或吞吐承诺。

### SpGEMM 两阶段实测契约

1. **确定规模**　以同设备的 CSR A/B 和初始 `(m,n,0)`、三个空指针的 CSR C 创建描述符，建立 `mcsparseSpGEMMDescr_t`。固定 NN、(1,0)。`mcsparseSpGEMM_workEstimation` 先用空指针查询，再传入第一块工作区执行。`mcsparseSpGEMM_compute` 同样查询和执行。紧接着调用 `mcsparseSpMatGetSize` 读取规模。本次核心路径在 compute 与取规模之间未插入显式同步，九组均与最终输出一致。主方案允许在需要时同步绑定流。
2. **精确写回**　分配 `rows+1` 个行指针、`nnz` 个列索引和 `nnz` 个值的逻辑空间。`mcsparseCsrSetPointers` 重新绑定三个分量，再调用 `mcsparseSpGEMM_copy`。同一流等待完成后复读形状和 nnz，精确比对 CSR 索引，并核对值。两块工作区、输入及所有描述符一直保留到写回完成。未验证中途释放或重复消费，后续一次性计划句柄仍按主方案约束。

| 场景 | 与基线的差别 | 估计 / 计算查询字节 | 真机结果 |
| --- | --- | --- | --- |
| base、normal | normal 将 `B[1,0]` 改为 1 | 200 / 128 | nnz 均为 4。base 保留抵消零，normal 的值为 `[4,7,5,-3]` |
| cancel | `[1,1] × [[2],[-2]]` | 136 / 128 | `([0,1],[0],[0])` |
| stored_zero | 显式存储的 `[0] × [3]` | 132 / 128 | `([0,1],[0],[0])` |
| empty_a、empty_b、zero_m、zero_n、zero_k | 清空对应输入或对应维度 | 128 / 0 | nnz=0，行指针长度为 m+1 且全零，列和值为空 |

`audit` 在 compute 查询后、实际计算前额外读取 C 的 nnz，九组均为 0，前四组实际计算后分别为 4、4、1、1。不得以查询返回成功代替实际计算。

五个空乘积的第二块工作区查询为 0。核心组按示例传 8 字节非空缓冲并将大小设为 8，`null` 对照第二次传 0 和空指针，两组最终结构均正确。空指针调用和查询的参数相同，无法证明该次调用独立完成计算，也未证明 8 是最小值。共用复现流程保留两个步骤，按示例采用非空占位。

## 复现步骤

在仓库根目录运行。需要可直通 MetaX 设备的 MACA 3.2.1.10 环境和可用的 G++。本次沙箱内 `mcGetDeviceCount` 返回 3（初始化失败），在能访问设备的环境枚举成功后仅选一张空闲卡。先确认 `MACA_PATH` 指向目标 SDK，并将 `GPU_ID` 设为分配到的卡号。无需安装 InfiniOps 或 InfiniRT。

```bash
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export LD_LIBRARY_PATH="$MACA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out=$(mktemp -d)
samples="$MACA_PATH/samples/10_mcSPARSE_Libraries/mcsparse_examples"
cat "$MACA_PATH/Version.txt"
grep -E '^(mcsparse|mcruntime):' "$MACA_PATH/.version.txt"
mx-smi --show-version
g++ --version
sha256sum "$MACA_PATH/lib/libmcsparse.so"
flags=(-std=c++17 -O2 -isystem "$MACA_PATH/include/mcr"
       -isystem "$MACA_PATH/include" -isystem "$MACA_PATH/include/mcsparse")
libs=(-L"$MACA_PATH/lib" -Wl,-rpath,"$MACA_PATH/lib" -lmcsparse -lmcruntime)
for op in scatter spvv csr_spmv spmm spgemm sddmm
do
  g++ "${flags[@]}" "$samples/example_$op.cpp" "${libs[@]}" -o "$out/example_$op" || exit 2
  "$out/example_$op" || exit 2
done
probe="$out/spblas_stage0"
g++ "${flags[@]}" -Wall -Wextra -Werror docs/sparse-tensor/spblas_stage0.cpp \
  "${libs[@]}" -pthread -o "$probe" || exit 2
ldd "$probe" | grep -E 'mcsparse|mcruntime'
"$probe" list | wc -l
"$probe" core spblas_spgemm/base
```

最后两条命令应分别得到 1,135 个唯一用例 ID 和 `shape=3x2 nnz=4`、`values=[0,7,7,-3]`、`PASS`。以下命令复现总表。不要开启 `set -e`，已知失败组会返回 1。

```bash
for suite in core streams trace skip null audit
do
  "$probe" "$suite" > "$out/$suite.log" 2>&1
  printf '%s exit=%s\n' "$suite" "$?"
  tail -n 1 "$out/$suite.log"
done
"$probe" core > "$out/core-repeat.log" 2>&1
"$probe" trace > "$out/trace-repeat.log" 2>&1
grep -c 'execute=10/' "$out/core.log"
grep -c 'integrity=failed' "$out/core.log"
grep -c ' expected=' "$out/core.log"
```

`case` 是算子、场景、适用的转置、主序和系数。第二个命令行参数按 ID 前缀筛选。`stream=0/1/2` 分别代表默认流和两条非阻塞流。`gate=0/1/2` 分别表示无延迟、绑定流延迟、另一条流延迟。各调用记录 `状态码/主机微秒数`，观测时追加事件状态。`workspace` 为查询值/分配值。退出 0 表示全部通过，1 表示至少一例不符，2 表示运行时错误、参数错误或没有匹配用例。

### 最小复现与对照

`audit` 在预处理完成后额外同步并检查所有保护区、只读分量及 C 初值。下列 SpMM 用例都应先打印 `pre_execute=intact`。每条命令只运行一个用例，当前版本均返回 1。

```bash
"$probe" audit spblas_spmm/base/TN/RR/0.5,2
"$probe" audit spblas_spmm/base/NN/RR/0,0
"$probe" audit spblas_spmm/base/NN/RR/0,2
"$probe" audit spblas_spmm/empty/NN/RR/0.5,2
"$probe" audit spblas_spmm/zero_k/TN/RR/0.5,2
```

1. 普通 A 转置执行返回 10，读取到的工作区大小为 128。
2. 非空 A、α=β=0 时 C 的六个逻辑元素均为零，24 字节 C 的尾部保护区发生变化。
3. 非空 A、α=0、β=2 时 C 的逻辑值为 `[2,-4,6,-8,10,-12]`，尾部保护区发生变化。
4. 空 A、α=0.5、β=2 时 C 的逻辑值同第 3 条，尾部保护区同样发生变化。
5. 零内维转置用例预期 `[2,-4,6,-8,10,-12]`，实际仍为 `[1,-2,3,-4,5,-6]`。

**SpVV 指针模式负对照**　下面两种空输入在本机触发进程崩溃，仅在隔离的测试进程中复现。`host` 必须提供完整 ID。普通 `core` 不会走这条路径。

```bash
(
  ulimit -c 0
  for scenario in base cancel empty zero_size
  do
    timeout 30 "$probe" host "spblas_spvv/$scenario"
    printf '%s exit=%s\n' "$scenario" "$?"
  done
)
```

## 验收证据

下表数量均按单轮的“通过 / 失败 / 跳过”记录。核心组与补充对照有重叠，分别统计。所有 SDK 直调的实现索引均为不适用，未经过 InfiniOps 分派。

| 验收项 | 平台和实现索引 | 实际结果与用例数 | 结论 | 证据链接或复现命令 |
| --- | --- | --- | --- | --- |
| SDK 示例、独立程序编译及动态链接 | MXC550，直调 | 6 个示例与 1 个独立程序编译成功，六个示例运行 6 / 0 / 0 | 通过 | 复现步骤首段及示例表 |
| `spblas_gather`，坐标、写入范围、空输入 | MXC550，直调 | 3 / 0 / 0 | 通过 | `"$probe" core spblas_gather` |
| `spblas_scatter`，未命中、零覆盖、空输入 | MXC550，直调 | 3 / 0 / 0 | 通过 | `"$probe" core spblas_scatter` |
| `spblas_spvv`，设备标量和抵消 | MXC550，直调 | 4 / 0 / 0 | 通过 | `"$probe" core spblas_spvv` |
| `spblas_spmv`，5 场景 × 2 转置 × 6 系数 | MXC550，直调 | 60 / 0 / 0 | 通过 | `"$probe" core spblas_spmv` |
| `spblas_spmm`，6 场景 × 16 布局转置 × 6 系数 | MXC550，直调 | 240 / 336 / 0，详见冲突矩阵 | **失败** | `"$probe" core spblas_spmm` |
| `spblas_spgemm`，精确规模、结构、写回 | MXC550，直调 | 9 / 0 / 0 | 通过 | `"$probe" core spblas_spgemm` |
| `spblas_sddmm`，5 场景 × 16 布局转置 × 6 系数 | MXC550，直调 | 480 / 0 / 0 | 通过 | `"$probe" core spblas_sddmm` |
| 默认流及切换非默认流 | MXC550，直调 | 21 / 0 / 0 | 通过 | `"$probe" streams` |
| 前置事件与同步观测 | MXC550，直调 | 21 / 0 / 0，两轮事件状态一致 | 通过 | `"$probe" trace` |
| SpGEMM 零字节空指针对照 | MXC550，直调 | 5 / 0 / 0 | 通过 | `"$probe" null` |
| 查询和执行分段复核 | MXC550，直调 | SpGEMM 9 / 0 / 0。SpMM 30 / 42 / 0，72 例执行前全部完整 | **失败** | `"$probe" audit` |
| 省略预处理对照 | MXC550，直调 | 24 / 8 / 0，失败均为 SpMM 转置 A | **失败** | `"$probe" skip` |
| SpVV HOST 模式配设备结果对照 | MXC550，直调 | 2 / 2 / 0，空输入进程退出 139 | **失败** | SpVV 指针模式负对照 |
| 非基线形状的阻塞行为、零长度分量空指针及其他 SDK 版本 | 未实测 | 本轮证据不能外推 | 待验 | 对应目标环境重新测定 |
| InfiniRT CTest、InfiniOps smoke、slot 0 及 Cambricon 运行 | 不适用 | 仅新增独立 SDK 验证与文档，无正式代码或构建目标变更 | 不适用 | [实施方案](implementation-plan.md) 第 4 节的后续阶段 |

## 遗留事项与下一步

- **MetaX 验证负责人**　在可复现的 C550 环境先运行 `"$probe" audit spblas_spmm/base/NN/RR/0,0`。本版预期执行前完整、执行后保护区失败。请在 SDK 修复或另行批准处理方案后复跑最小用例和完整矩阵，核对每个写入范围、β 缩放和返回状态。若变更共同契约，须经需求方确认并按主方案第 6 节记录依据及补测结果。
- **双后端接手者**　优先读[实施方案](implementation-plan.md)第 2.3 节、本文能力表及冲突矩阵。复用七组逻辑输入、结构参考和容差。可先用 `"$probe" core spblas_spgemm/cancel` 核对基线，应得到 `nnz=1`、`values=[0]`。SpVV 的设备结果必须与 DEVICE 模式配套。未验证大规模、并发资源复用、其他类型或其他算法。
- **准入**　必要的 SpMM 补验和处理决定仍未完成。保持阶段 0 待补验，未修改主方案或正式实现，未启动阶段 1。
