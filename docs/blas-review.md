# FP32 BLAS 接口迁移与验证

[接口设计](blas-design.md)列出了全部 14 项运算、布局限制和数值约定。本页说明如何从早期的 BLAS 接口迁移，以及如何检查安装包中的实现。

## 迁移调用

如果使用过开发分支中的旧接口，请更新以下五个调用。Python 函数、类构造、实例调用，以及 C++ 的 `CanMake`、`Make`、`Call` 和实例调用都使用相同的业务参数顺序。原有 `Copy` 和 `Gemm` 的调用方式保持不变。

| 旧的 Python 调用 | 当前 Python 调用 | 当前 C++ 调用 |
| --- | --- | --- |
| `blas_scal(x, alpha)` | `blas_scal(alpha, x)` | `blas::Scal::Call(alpha, x)` |
| `blas_rot(x, y, c, s)` | `blas_rot(c, s, x, y)` | `blas::Rot::Call(c, s, x, y)` |
| `blas_rotm(x, y, param)` | `blas_rotm(param, x, y)` | `blas::Rotm::Call(param, x, y)` |
| `blas_gemv(a, x, alpha, beta, trans, y)` | `blas_gemv(a, x, trans, alpha, beta, y)` | `blas::Gemv::Call(a, x, trans, alpha, beta, y)` |
| `blas_sgemm(a, b, alpha, beta, ta, tb, c)` | `blas_sgemm(a, b, ta, tb, alpha, beta, c)` | `blas::Sgemm::Call(a, b, ta, tb, alpha, beta, c)` |

GEMV 和 SGEMM 的转置标志先于系数。表中的 `ta`、`tb` 分别代表 `trans_a`、`trans_b`。旧的 C++ 调用可能因布尔值和浮点数之间的隐式转换而继续编译，请核对实参顺序。

**特别检查 ROTM 的位置参数。** 三个参数都是张量。当向量长度恰好为 5 时，旧顺序也可能通过形状检查，导致系数被覆盖。Python 函数可以写成 `blas_rotm(param=coefficients, x=x, y=y, stream=stream)`。C++ 调用方应使用同一次构建安装的头文件和动态库，并重新编译。

## 验证安装包

按[构建与测试说明](blas-design.md#6-构建与验证)选择目标设备，显式选入全部 BLAS 算子及 `copy`、`gemm`。另外使用仓库的[标准 smoke 构建](../CONTRIBUTING.md#development-guide)验证已有接口。默认 smoke 构建未选入 BLAS，不能单独证明 BLAS 测试已经运行。

| 场景 | 验收条件 |
| --- | --- |
| 公共头与绑定 | 安装后编译并运行 [Scal](../tests/test_blas_scal.py) 和 [Rot](../tests/test_blas_rot.py) 用例。默认配置和指定实现都应从首个张量确定设备。 |
| 读写保护 | [Copy](../tests/test_blas_copy.py) 和 [Axpy](../tests/test_blas_axpy.py) 对 `is_neg()` 视图在写入前报错。缓存命中或复用实例时，新出现的地址重叠也要被拒绝。 |
| 当前设备 | 在双卡进程中分别以 0、1 为初始设备。将当前设备切换至另一张卡后，普通调用、空向量和零系数调用都应失败且输出不变。 |
| 后端调用 | 在 Debug 和 Release 下核对设备查询、句柄创建、设置流和提交失败的诊断。检查失败后不得继续提交计算。 |
| 数值边界 | 对照独立参考计算。涉及库版本差异时，记录设备、SDK 版本、输入与实际结果，见 [MetaX 数值说明](blas-design.md#53-数值差异)。 |

## 检查 MetaX 实现裁剪

在单独的构建目录使用以下 `ops.json`。按[构建说明](build.md)将 `INFINI_OPS_OPS` 指向该文件，分别设置环境变量 `INFINI_OPS_DISPATCH_BATCH_SIZE=1` 和 `INFINI_OPS_DISPATCH_BATCH_SIZE=8` 后重新生成并构建。交换两项次序后应得到相同结果。

```json
{
  "blas_axpy": {"implementations": [0]},
  "blas_copy": {"public_api_only": true}
}
```

```python
import infini.ops as ops

assert ops.BlasAxpy.active_implementation_indices("metax") == [0]
assert ops.BlasCopy.active_implementation_indices("metax") == []
```

对同一设备上互不重叠的等长 FP32 向量，在 C++ 中使用 `Config::Automatic()` 查询。预期 `blas::Axpy::CanMake(config, x, 2.0f, y)` 为真，`blas::Copy::CanMake(config, x, y)` 为假。仅生成公共接口的算子必须可以链接，执行时应在写入前被分发器拒绝。
