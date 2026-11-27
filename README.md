# GEMM

CUDA GEMM 学习、优化与基准测试，包含自写 FP32 kernel、Tensor Core 实验，以及 CUTLASS 与 cuBLAS 的比较。

## 内容

| 目录 | 内容 |
|---|---|
| `kernel_4_changed`、`kernel_7_changed` | 原始分块 GEMM、预取和双缓冲实验 |
| `kernel_8_optimized`、`kernel_9_research`、`kernel_10_research` | 布局、向量加载、形状选型与 Split-K 优化 |
| `kernel_11_tensorcore` | FP16 WMMA 实验，精度限制见报告 |
| `kernel12` | cp.async 直接搬运与 kernel9 对照 |
| `kernel13` | CUTLASS FP32 SIMT GEMM 与 cuBLAS 对照 |
| `gemm_methods_study` | 异步搬运、寄存器流水线、缓存及 Tensor Core 组合实验 |
| `cublas_tile_benchmark` | cuBLAS 分块配置实验 |
| `benchmark_data` | DeepBench 测试尺寸与原许可证 |

各目录的 Markdown 报告解释实现、数值校验、测试口径和性能限制；CSV 保存原始性能结果与冻结配置。性能依赖设备、精度模式、形状和运行条件，不保证每个尺寸都超过 cuBLAS。

## 构建

主要测试环境：Windows、MSVC、CUDA Toolkit 13.5、RTX 5060 Laptop GPU（`sm_120`）。其他 GPU 需调整架构并重新选型。具体命令见各目录脚本和报告；编译产物、分析工具二进制输出与下载的网页不提交。

### CUTLASS

第三方 CUTLASS 源码不直接提交。首次构建 `kernel13` 前，在仓库根目录执行：

```powershell
git clone https://github.com/NVIDIA/cutlass.git kernel13/cutlass
$cutlassCommit = (Get-Content kernel13/cutlass_commit.txt).Trim()
git -C kernel13/cutlass checkout $cutlassCommit
cd kernel13
.\build_and_run.ps1 -Run
```

此命令运行完整测试并覆盖该目录的结果文件；仅编译时省略 `-Run`。

## 数据与官方资料

测试以 DeepBench NN training 尺寸和补充边界尺寸为基础。第三方数据及库遵循各自许可证；DeepBench 许可证随尺寸文件保留，CUTLASS 从官方仓库恢复。

- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
- [DeepBench](https://github.com/baidu-research/DeepBench)
- [官方方法调查](GEMM_OFFICIAL_OPTIMIZATION_SURVEY.md)
- [组合实验报告](gemm_methods_study/EXPERIMENT_REPORT.md)
