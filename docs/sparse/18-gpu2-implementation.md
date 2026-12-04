# GPU2 NVIDIA 稀疏算子的异步执行

NVIDIA 原生 implementation 0 提供显式异步入口。固定输出可以在结构稳定期内复用已校验的 plan。动态输出在消费 stream 上校验、计算并异步回读诊断和实际条目数。2026-12-04 在 A100 上验证了跨 stream 数值、设备资源回收和固定图重放。默认和实验捕获两套 Release 构建各通过 82 项专项测试，Compute Sanitizer memcheck 均报告 0 个错误。

## 入口与支持范围

| 操作 | C++ 安装入口 | Python 入口 |
| --- | --- | --- |
| ToDense、SparseMm、ToSparseCoo、SparseSampledAddmm | `Op::Prepare(handle, config, 原算子参数…, plan)` 准备 `SparseFixedPlan`。`plan.Execute(handle, event)` 返回提交状态 | `prepare_to_dense`、`prepare_sparse_mm`、`prepare_to_sparse_coo`、`prepare_sparse_sampled_addmm` 使用原有输入和 out。`plan.execute()` 返回 `SparseSubmission` |
| Coalesce、ToSparseCsr | `SparseOutputPlan::ExecuteAsync(handle, out, workspace, &slot)`。`Query()`、`Wait()` 或 `Finalize(view)` 观察完成状态 | `prepare_coalesce`、`prepare_to_sparse_csr` 返回的 builder 增加 `execute(asynchronous=True)`、`query()`、`wait_stream()`。`finalize()` 等待并构造结果 |
| 外层 CUDA graph | 在活动 capture 上调用 `SparseFixedPlan::Capture(handle)` | `plan.can_capture` 查询当前 plan，`plan.capture()` 记录到当前捕获流 |

数值和布局沿用 GPU1 的二维 COO/CSR、float32/64、COO int64 和 CSR int32/64 契约。常规 `CheckedCall`、动态 `Execute` 及对应 Python 算子同步返回。CPU 原生 slot 0 和可选 ATen slot 8 走同步入口。NVIDIA 异步执行使用已有的 `Handle::stream()` 和 CUDA 事件，本阶段复用已安装的 InfiniRT 接口。[GPU1 算子矩阵](17-gpu1-implementation.md)

## 所有权与流依赖

在 Python 中选择输入设备的 PyTorch 当前 stream 作为消费流。生产者在写入后记录事件，每个消费流先等待该事件。固定输出提交的 `query()` 在未完成时返回 `False`，`wait()` 等待事件并报告执行错误。`wait_stream()` 在调用处的当前流上排入依赖。C++ 使用 `SparseEvent::Query()`、`Wait()`、`WaitOn(handle)`。多个消费者分别向回收流登记完成事件，再在该流复用或释放共享缓冲。

```python
with torch.cuda.stream(producer):
    plan = ops.prepare_sparse_mm(x, rhs, "sum", out)
    rhs.copy_(new_rhs)
    ready = producer.record_event()

with torch.cuda.stream(consumer):
    consumer.wait_event(ready)
    done = plan.execute()

with torch.cuda.stream(reader):
    done.wait_stream()
    out.record_stream(reader)
    result = out.clone()
done.wait()
```

Python plan 强引用输入、各索引、values、稠密操作数和输出。每次提交持有 plan 和独立事件。提前删除最后一个提交引用会等待该事件，再释放 owner。动态 builder 持有输入、输出、workspace 和主机结果槽，等待完成后可释放 scratch，返回的稀疏张量继续持有结果存储。裸 C++ 调用者负责所有借用缓冲的稳定期。CUDA 资源按创建时的设备析构，并恢复析构线程的设备选择。外部框架在后续 stream 上发起的新读取也须纳入其自身的所有权和依赖管理。

## 固定结构 plan

Prepare 经过原有 checked dispatcher，检查显式 slot、操作数、输出别名和输入索引内容。在私有 stream 上捕获一次固定资源的 kernel、memset 和设备复制，再实例化 CUDA graph。Prepare 保留调用方 out 中原有的数据。Execute 在所选 stream 上提交该图，使用绑定地址上的最新 values、稠密操作数和固定属性。结构分析由调用方持有的 plan 管理。

修改索引、布局、形状、规范化标记或任一绑定地址前，先结束所有消费者，调用 `Invalidate()` 并重新 Prepare。Python 对每次提交检查元数据和地址。有版本号的稀疏输入在准备时另存一份同设备索引快照并等待复制完成。父张量版本变化时，普通提交通过索引比较区分 values 更新和结构修改。后者报告 `StaleStructure`。在 capture 中遇到版本变化会直接拒绝，可先在捕获外重新检查。独立存储别名、裸指针写入和 inference tensor 的内容变化可能没有可观察的版本变化，调用者须显式结束稳定期。外层图的所有者须持有 plan 及其绑定存储，直到最后一次重放完成。

外层 capture 的构建选项 `INFINI_OPS_EXPERIMENTAL_SPARSE_CAPTURE` 默认为 `OFF`。启用后，已准备的原生固定 plan 可以将子图接到当前捕获依赖，并把后续工作接到该子图。A100 上已验证四个固定输出算子的捕获和重放，覆盖 float32/64、CSR int32/64，以及 ToDense 和 SparseMm 的 COO int64 重复坐标。普通 checked 调用、动态输出准备与提交、Python 动态结果读取在活动 capture 上返回 `UnsupportedCapability`。

## 动态结果发布

Prepare 报告各组件、workspace 和结果槽的容量与对齐。ExecuteAsync 每次在设备上重验 COO。需要合并时，CUB 对坐标键和条目位置作稳定排序。分组选取重用排序输入的位置数组，计数保存在设备诊断槽中。最终写入 kernel 先检查诊断和计数，再读取 values 并按实际 nnz 紧凑写出 COO 或 CSR。非法输入只经过有界临时数组处理，调用方的输出组件保持原值。

每次提交创建一个禁用计时的完成事件，非空动态输入另用一个固定大小的页锁定主机诊断槽。D2H 在全部写入后排入同一 stream。主机 `Query`、`Wait` 或 `Finalize` 观察事件并将成功或错误发布到 caller-owned 槽。未观察完成时槽可以保持 Pending。复用尚在执行的 plan 或结果槽返回 `InvalidState`，原提交仍可等待和发布。C++ 的 `Finalize(view)` 在 Pending 时清空 view 并立即返回。Python 的 `finalize()` 等待成功后才构造张量。

## 验收

InfiniOps 修改基线为 `b126cdd06d1636bd6181a978fb7e9cbc96524102`，InfiniRT 为 `6ffd4e671fce8c591b3b188e30b6dcbb8cd4892e`。NVIDIA 构建使用 GCC 13.3、CUDA 12.8.93、sm_80 和 PyTorch 2.11.0+cu128。CPU 对照环境使用 PyTorch 2.9.0+cpu。

驱动 580.105.08 枚举 8 张 NVIDIA A100-SXM4-80GB。默认构建使用物理设备 0、1，实验捕获构建使用设备 2、3。每套配置均通过已安装的 Python 包运行完整 NVIDIA 专项，其中的 C++ 消费者通过 `find_package(InfiniOps)` 构建并在子进程中执行。

| Release 安装配置 | NVIDIA 专项 | Compute Sanitizer memcheck（含子进程） |
| --- | --- | --- |
| NVIDIA，外层 capture 默认关闭 | 82 通过，0 跳过 | 82 通过，0 错误 |
| CPU + NVIDIA，外层 capture 开启 | 82 通过，0 跳过 | 82 通过，0 错误 |

| 范围 | 验证内容与结果 |
| --- | --- |
| 安装和生成 | CPU+NVIDIA 构建启用实验 capture，NVIDIA 独立构建使用默认设置，两者均通过 Release 安装端检查。CPU 原生、CPU+ATen 和仅生成 Python 绑定的配置通过。另在 CPU+NVIDIA+Torch 配置下为 sm_52 编译了四个稀疏 CUDA 翻译单元。三类生成器 83 项通过。 |
| O03、O04、失败重试 | 安装后 C++ 消费者用可控制的完成事件验证 Pending、拒绝覆盖、等待、失败、重新提交和析构发布。动态输出消费者通过 ASan 和 UBSan，包含泄漏检查。CPU slot 0/8、Python 桥接和安装消费者专项 193 项通过。 |
| C02–C04、R01–R03、R05–R06 | A100 上通过同地址重建、仅更新 values、双消费流汇合、GC 和分配压力、共享 workspace、异线程切换设备后析构、动态失败重试及 capture 拒绝用例。四个固定算子分别验证外层 capture 默认拒绝和实验构建按最新 values 重放。 |
| 原生 CPU 全套回归 | 2534 项通过，7446 项跳过，21 项失败。逐项比较 JUnit 失败 ID，与 GPU1 基线一致。 |

复验时构建与设备架构匹配的 InfiniRT 和 InfiniOps，启用 `WITH_NVIDIA`、`GENERATE_OPERATOR_CALL_INSTANTIATIONS` 和 `GENERATE_PYTHON_BINDINGS`。设置 `INFINI_RT_ROOT`、`INFINI_OPS_INSTALL_PREFIX` 和指向安装包父目录的 `PYTHONPATH`。对每套安装分别导出 `INFINI_TEST_SPARSE_CAPTURE`（默认构建为 0，实验捕获构建为 1）。保留两张可见 GPU 可验证析构时恢复原设备的路径。[NVIDIA 专项](../../tests/test_sparse_nvidia.py)、[C++ 设备消费者](../../tests/cpp/sparse_nvidia.cc)、[结果槽协议测试](../../tests/cpp/sparse_output.cc)

```sh
python -c 'import torch; assert torch.cuda.device_count() >= 2; print(torch.ones(1, device="cuda").item())'
python -m pytest tests/test_sparse_nvidia.py --devices nvidia -q -ra
compute-sanitizer --tool memcheck --target-processes all --error-exitcode 1 \
  python -m pytest tests/test_sparse_nvidia.py --devices nvidia -q
```

### 固定结构复用耗时样例

在同一张 A100 的非默认 stream 上，对一个 1024 × 1024 的带状 CSR 测量 SparseMm。每行有 8 个升序列索引（行号加 0 至 7 后对 1024 取模），索引为 int32，values 和 32 列稠密输入均为 float32 的 1。每项预热 10 轮，报告后续 31 轮的中位数。

| 操作 | 计时范围 | 耗时 |
| --- | --- | ---: |
| `prepare_sparse_mm` | Python 调用至 plan 返回 | 374.30 μs |
| `sparse_mm` | 同步 checked 调用至输出就绪 | 275.45 μs |
| `plan.execute().wait()` | 已准备 plan 的 Python 提交及主机等待 | 45.63 μs |
| 外层图重放 | stream 上两个 CUDA event 间连续重放 32 次，每轮取单次均值 | 4.48 μs |
| 动态 Coalesce | 将上述坐标反序存为 COO，对已准备的 builder 提交并调用 `finalize()`，含输出分配及 nnz 回读 | 232.48 μs |

动态输入和结果均含 8192 个条目，此次 builder 报告的 workspace 为 306943 字节。主机耗时使用单调时钟，设备重放单列 CUDA event 耗时。该样例仅覆盖这一尺寸、分布和复用方式。
