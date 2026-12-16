# InfiniOps BLAS 分阶段实施与验收

本期交付 MetaX 和 Cambricon 上的 **33 个 FP32 算子**，分为 Level 1 的 11 个、Level 2 的 16 个和 Level 3 的 6 个。各阶段按同一顺序推进，先验收 MetaX，再交给 Cambricon，双方完成回填后再进入下一阶段。进度与实测结论从[阶段 0 交接](stage-0-handoff.md)开始记录。

## 已确认的范围

- 以 mcBLAS 基础例程为语义依据，共 43 个算子族。排除 `rotg`、`rotmg`、`syrkx`、`herkx`，不扩展到批处理、`Ex` 等接口。复数的共轭变体归入 `dot` 和 `ger`。
- 余下 10 个复数专属算子本期不注册。Level 2 包括 `hemv`、`hbmv`、`hpmv`、`her`、`hpr`、`her2`、`hpr2`，Level 3 包括 `hemm`、`herk`、`her2k`。后续 complex64 采用 BLAS 内部约定的末维长度 2 表示实部、虚部，保持 InfiniRT 不变。
- C++ 使用 `infini::ops::blas` 命名空间，Python 使用 `infini.ops.blas_` 前缀。按[接口约定](api.md)从张量推导逻辑尺寸、向量增量和列主序矩阵的主维间距，带状存储另传带宽。`alpha`、`beta`、`c`、`s` 和归约结果均用零维设备张量。
- MetaX 以[仓库 CI 配置](../../.github/ci_config.yml)指定的 `cr.metax-tech.com/public-library/maca-pytorch:3.2.1.4-torch2.4-py310-ubuntu22.04-amd64` 为准。每项运算直接调用对应 mcBLAS 例程。缺少符号、设备指针模式不可用或行为不一致时，保留最小复现并向需求方确认处理方式。其他 SDK 的预检结果单列。
- Cambricon 仅用 BANG C 原生内核，在调用方队列上执行。两端以正确性和回归为验收依据，本期不设性能门槛。

## 开发与评审边界

以 `master` 的 `a95428fa225de5862c51b382ffca1eb687b4bc68` 为开发和回归基线。仅在 Cambricon 实现阶段参考已有分支的 BANG C 内核。公共接口、注册、绑定、MetaX 实现、测试与文档均从主分支独立设计。

遵循[贡献指南](../../CONTRIBUTING.md)、[接口对齐规范](../operator-api-alignment.md)和[评审指南](../../REVIEW.md)。按只读输入、属性、可写结果分组，组内保持上游顺序。每个算子独立声明、注册、测试，平台实现使用原生槽位 0。公共校验限定在 BLAS 内，Cambricon 的启动器和内核分别放在 `.h` 和 `.mlu` 中。生成物由现有工具产生。

按阶段拆小变更。必要的共享生成器改动单独说明原因并附回归测试。保留已有 `copy`、`gemm` 等算子的接口、实现与选择顺序，保持标准 smoke 选集不变。提交及 PR 使用 Conventional Commits，按仓库规定检查格式。主分支已有问题只登记和复现。

## 阶段与验收

阶段 0 从固定基线开始。其余阶段以**上一阶段双平台通过的交接记录和对应代码版本**为输入。下表列出每阶段新增范围及专有验收项，算子名省略 `blas_`。每一行还须满足下文的共同验收和交接要求。

| 阶段 | 新增范围 | 累计 | 专有验收项 |
| --- | --- | --- | --- |
| 0 | 冻结接口、两端基线、MetaX 例程探测 | 0 | 记录 43 族与本期 33 项的映射。目标 CI 镜像真机逐项检查 33 个例程的实际调用及结果，确认支持缺口的处理决定。再在 Cambricon 核对工具链、设备和主分支结果 |
| 1 | `copy`、`swap`、`scal`、`axpy`，最小生成器适配 | 4 | 验证公共头、Python 绑定、实现选择和按算子裁剪，核对原有同名算子。覆盖非单位步长、原位更新、地址重叠、空向量、零系数和非默认流。复制和交换逐位一致 |
| 2 | `rot`、`rotm` | 6 | 用更新前的两个向量核对双输出。覆盖旋转系数、五元素参数、四种有效标志及未使用项 |
| 3 | `dot`、`asum`、`nrm2`、`iamax`、`iamin` | 11 | 验证零维结果的类型、空输入、并列时的首个 1 基逻辑索引、极值和非有限值。记录数值行为并完成 Level 1 回归 |
| 4 | `gemv`、`gbmv`、`symv`、`sbmv`、`spmv` | 16 | 覆盖非方阵转置、上下三角、非对称上下带宽、窄带、压缩存储、带填充的主维间距和零系数 |
| 5 | `ger`、`syr`、`spr`、`syr2`、`spr2` | 21 | 对照独立秩一、秩二更新，核对原矩阵累加、压缩顺序和三角写入边界。未选择的三角区及填充不变 |
| 6 | `trmv`、`tbmv`、`tpmv` | 24 | 稠密、带状、压缩三种存储均验证原位乘向量。上下三角、转置和单位对角组合用原始输入核对，检查未引用区域 |
| 7 | `trsv`、`tbsv`、`tpsv` | 27 | 用良态三角矩阵覆盖三种存储、正反向求解和单位对角，分别核对解和代回残差，完成 Level 2 回归 |
| 8 | `gemm`、`symm` | 29 | 覆盖矩形矩阵、两输入转置组合、左右乘、上下三角、零内维和不同主维间距，验证 `beta` 对原结果的作用 |
| 9 | `syrk`、`syr2k` | 31 | 验证转置前后的维度、单项与双项更新、上下三角及零系数。对另一半矩阵按原始存储检查 |
| 10 | `trmm`、`trsm` | 33 | 核对左右乘、上下三角、单位对角、转置和零系数。分别验证 `trmm` 输出、`trsm` 原位解与残差，完成 Level 3 回归 |
| 11 | 全量交付 | 33 | 复核 33 个入口在两平台均实际执行，核对裁剪构建、安装后 C++ 与 Python 调用、全量差集、文档和历史交接。列明 10 项延期范围及所有已知限制 |

## 共同验收与基线差集

**建立对照。** 每个平台用独立源码、构建目录和安装前缀保存主分支与候选版本。固定同一平台的设备、驱动、SDK、InfiniRT 提交、编译选项、依赖、测试选择和并发度。记录真实加载的库。环境变化时用同一主分支提交重跑受影响的基线，保留原始记录。

**阶段 0。** 在目标 MetaX 环境运行 `python scripts/blas/probe_mcblas.py --report /tmp/probe.json`，交接前归档报告。核对每项的调用、同步和数值结果，区分“有声明”“能链接”和“真机可执行”。阶段 0 尚无 BLAS 注册，专项证据为探针和平台环境核验。

**每阶段按平台分别执行以下检查。**

1. 按[构建说明](../build.md)启用 CPU 和当次唯一加速后端，配置匹配的 `INFINI_RT_ROOT`，安装后设置 `INFINI_OPS_INSTALL_PREFIX` 供外部 C++ 用例使用。标准 smoke 构建启用 `INFINI_OPS_SMOKE_BUILD=ON`，运行 `python -m pytest tests -m smoke`。
2. 标准 smoke 不含 BLAS。阶段 1 起另建专项配置，基线以 `INFINI_OPS_OPS=copy,gemm` 运行 `python -m pytest tests/test_copy.py tests/test_gemm.py --devices "$PLATFORM"`。候选版在名单中显式追加累计实现的全部 `blas_*` 名称，运行 `python -m pytest tests/test_blas_*.py tests/test_copy.py tests/test_gemm.py --devices "$PLATFORM"`，其中 `PLATFORM` 为 `metax` 或 `cambricon`。
3. 阶段 **0、1、3、7、10、11** 和任一涉及共享构建、生成、绑定或分发逻辑的阶段，再执行无裁剪的完整构建与 `python -m pytest tests`。不得复用前一次配置中的算子白名单。
4. 每套 pytest 命令追加 `-rs --report "$REPORT.json" --junitxml="$REPORT.xml"`，为每个平台、版本和配置选择不同的 `REPORT` 路径。保存退出码、日志、收集结果及 `.details.jsonl`。检查目标设备可见、各算子 `active_implementation_indices`、实际设备和执行数量，防止无目标设备时回退到其他设备或整组跳过。

**专项正确性。** 按算子使用 `tests/test_blas_<op>.py` 和现有 pytest 参数化。两平台复用固定输入、独立数学参考及同一组边界用例。原位和多输出保留输入快照，检查只读区域、间隔与填充。索引逐值精确比较，浮点结果记录容差与依据。用 mcBLAS 真机结果核对特殊语义。覆盖非法元数据、缓存命中后更换缓冲区与设备标量、同一流上的先写后读，检查失败路径不会误写。用 C++ 验证负步长的支持范围和拒绝行为。每个承诺支持的算子在目标设备都必须有实际通过记录。

**判定。** 在同一平台和配置内，按 `nodeid` 与失败环节计算“候选失败集合减基线失败集合”。同一用例失败原因改变时，单独复核能否在基线复现。构建、导入、收集、崩溃和超时另列。逐项解释消失的用例和新增跳过，不能用跳过或其他用例恢复抵消新增失败。新增失败差集为空、累计专项通过且覆盖可核实才通过。缺失实测证据时记为待补验。

## GitHub 跨平台交接

两端共用 [xu-zhengzhong/InfiniOps](https://github.com/xu-zhengzhong/InfiniOps) 的 `feat/blas-fp32` 分支。每阶段按[交接模板](handoff-template.md)维护一份 `docs/blas/stage-N-handoff.md`。代码、用例、脱敏后的结果摘要和阻塞记录均从该分支获取。交接时不改 `master`，无需开 PR。按现有[工作流](../../.github/workflows/ci_test.yml)，推送此分支不会自动触发硬件 CI，格式检查通过不能替代真机验收。

### 发出与回填

同一时间只由交接记录中指定的平台更新分支。每轮先提交代码和测试，使用干净的实测提交运行验收，再单独提交交接文档及证据摘要。文档写入接收和实测的完整 SHA。本轮交接 SHA 由推送后核对的文档提交确定，下一轮接收时回填。

| 交接状态 | 接手方 | 允许的工作 |
| --- | --- | --- |
| 待验证 / 待补验 | 文档指定的平台 | 只继续本阶段待办，写明阻塞原因、复现命令和缺少的证据 |
| 待 Cambricon 接手 | Cambricon | MetaX 通过后，按同一接口、输入和期望实现 BANG C 并回填实测结果。阶段 0 只核验环境和基线 |
| 通过 | 下一阶段的 MetaX | 双端验收均通过后，引用上一阶段交接提交启动下一阶段。阶段 11 改为汇总最终支持矩阵 |

Cambricon 如需修改共享实现、用例或预期，记录原因并转回 MetaX 补验，再由 Cambricon 复验修订版。不得自行削减样例或放宽容差。保留每轮结果和遗留决定。报告优先提供仓库内相对链接，已有 GitHub Actions 运行可附运行链接、文件名和校验值。原始日志、构建产物和凭据不提交。接收方无法取得必要证据时，按文档复跑并保持待补验。

从仓库根目录执行，`N` 取本阶段编号。使用已登录的 HTTPS 或 SSH 连接。若 `origin` 使用 HTTPS 且仅 SSH 有写权限，可将下面的 `git push` 替换为 `git -c remote.origin.pushurl=git@github.com:xu-zhengzhong/InfiniOps.git push`，其余参数不变。

```bash
set -euo pipefail
N=0
branch=feat/blas-fp32
doc="docs/blas/stage-$N-handoff.md"
repo=xu-zhengzhong/InfiniOps.git
case "$(git remote get-url --push --all origin)" in
  "https://github.com/$repo"|"git@github.com:$repo") ;;
  *) echo "Check the origin push URL" >&2; exit 1 ;;
esac
test "$(git branch --show-current)" = "$branch"
test -z "$(git status --porcelain)"
handoff=$(git rev-parse HEAD)
test "$(git log -1 --format=%H -- "$doc")" = "$handoff"
git push --no-follow-tags --set-upstream origin "HEAD:refs/heads/$branch"
test "$(git ls-remote --exit-code origin "refs/heads/$branch" | cut -f1)" = "$handoff"
printf 'https://github.com/xu-zhengzhong/InfiniOps/blob/%s/%s\n' "$handoff" "$doc"
```

以上命令输出本轮固定链接。推送被拒或远端 SHA 不一致时先停止交接，重新获取远端记录，核对最新接手方和差异。禁止强推和改写已发出的历史。

### 换机接收

首次在新机器上克隆完整分支。已有专用工作目录时，从下一段的版本核对开始。

```bash
git clone --branch feat/blas-fp32 --single-branch \
  https://github.com/xu-zhengzhong/InfiniOps.git InfiniOps-blas
cd InfiniOps-blas
```

按固定链接设置 `HANDOFF` 为其中的完整提交 SHA，并设置阶段号。在干净工作区核对远端、固定基线和交接文档，拒绝过期交接。仅允许快进更新。

```bash
set -euo pipefail
N=0
branch=feat/blas-fp32
doc="docs/blas/stage-$N-handoff.md"
base=a95428fa225de5862c51b382ffca1eb687b4bc68
git fetch origin "refs/heads/$branch:refs/remotes/origin/$branch"
test "$(git rev-parse "origin/$branch")" = "${HANDOFF:?Set HANDOFF to the full SHA}"
git merge-base --is-ancestor "$base" "$HANDOFF"
test "$(git log -1 --format=%H "$HANDOFF" -- "$doc")" = "$HANDOFF"
test -z "$(git status --porcelain)"
git switch "$branch"
git merge --ff-only "$HANDOFF"
test "$(git rev-parse HEAD)" = "$HANDOFF"
git show "$HANDOFF:$doc"
```

核对本轮状态及接手方。将本轮最后一次实测的代码 SHA 赋给 `TESTED`，执行 `git merge-base --is-ancestor "$TESTED" HEAD` 和 `git diff --name-only "$TESTED" HEAD`，确认实测后只有文档和证据变更。若存在未验证的代码差异，先退回补验。完成后在同一文件追加记录，按“发出与回填”步骤推送。
