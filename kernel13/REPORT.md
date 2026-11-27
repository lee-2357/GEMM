---
title: kernel13 CUTLASS FP32 GEMM与cuBLAS对比
date: 2026-11-27
tags: [CUDA, CUTLASS, GEMM, cuBLAS]
---

# kernel13：使用 CUTLASS 库实现 GEMM

## 库与实现范围

本目录直接使用NVIDIA官方CUTLASS库，不再自行编写主要矩阵乘加或归约kernel。版本头为4.9.0，固定提交 `5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee`，源码位于cutlass/，提交记录为cutlass_commit.txt。保留官方许可证，未修改CUTLASS源码。

本轮是完整FP32 SIMT：输入/输出/累加均为float，OpClassSimt、OpMultiplyAdd，无FP16或TF32转换、无Tensor Core。对照为CUBLAS_PEDANTIC_MATH的cuBLAS SGEMM。Sm80是库模板的架构标签，而二进制编译目标为本机RTX5060 Laptop的sm_120；没有将B200/SM100专用功能用于本机。

## 对 Efficient GEMM 文档的落实

| 文档思路 | 本次使用方式 |
|---|---|
| block/warp/thread多级分块 | device::Gemm，显式选择block和warp GemmShape，指令形状1×1×1 |
| 共享内存和寄存器复用 | 使用CUTLASS内置迭代器、SIMT主循环与warp计算组织 |
| 软件流水线 | SIMT主循环Stages=2，具体加载与计算调度交给库 |
| epilogue | LinearCombination<float,1,float,float>，统一应用alpha/beta，兼容不对齐尺寸 |
| 并行K归约 | device::GemmSplitKParallel，分片计算与最终归约均由CUTLASS完成 |
| 按形状选择 | 8种block/warp配置，结合分片数实测选择，冻结到cutlass_plan.csv |

使用库不代表自动选择了所有架构中最快的kernel。本轮是有限的SIMT配置搜索，不是CUTLASS profiler完整搜索，也不是cuBLAS内部实现的复刻。

## 候选分块

所有候选BK=8，warp K=8，A/B/C行主序，A/B访问对齐粒度为1，epilogue每次处理1个元素以覆盖非整除尺寸。

| id | block M×N | warp M×N |
|---:|---|---|
|0|128×128|32×64|
|1|128×64|32×32|
|2|64×128|32×32|
|3|64×64|32×32|
|4|32×64|16×32|
|5|64×32|32×16|
|6|32×32|16×16|
|7|128×256|32×64|

常规形状分片数为1；K≥512且N≤128或M≤256时搜索1/4/16；K≥16384搜索64/128/256。N≤16仅测试id3、5、6。最后一个K分片的边界由CUTLASS处理。

## 初始化、选型与计时

每个候选初始化、分配工作区，然后测量并与cuBLAS完整输出比较。最多复测初测最快的3个数值合格候选，保存配置；随后用冻结配置独立正式运行全部数据集。原始候选记录为tuning_candidates.csv，选型轮结果为tuning_results.csv，正式结果为benchmark_results.csv。

工作区和initialize在计时外。改变alpha/beta时重新initialize，重复相同alpha/beta时直接运行已初始化算子。稳态计时包含CUTLASS运行接口及Split-K计算/归约，排除数据分配传输、选型和初始化；不能称为首次调用端到端速度。

当前下载版本的Split-K update()模板在实例化时出现编译错误，所以使用initialize而没有修改库源码。MSVC编译需要/Zc:preprocessor；复现脚本记录完整参数。

## 同一数据集与验证范围

118个尺寸及生成顺序、随机种子20261125与之前相同，包含DeepBench去重NN training尺寸和补充边界/长宽悬殊矩阵。全部输出对照cuBLAS，容差仍为0.002+0.0002*abs(reference)，另按原程序进行CPU双精度检查；三组alpha/beta为(1,0)、(-0.75,0.5)、(0,1)。

5次预热、自适应约20ms重复、5批CUDA event中位数，GFLOPS=2MNK/time。115个正FLOP用例参与比值几何平均，零输出和K=0不参与。未锁频，温度、功耗、后台程序均可能影响结果，微小差异不应视为确定的算法收益。

另外5个小测试覆盖K=0、不整除、长K，Compute Sanitizer memcheck和synccheck均0 errors，仅这些小测试运行了sanitizer。无Nsight Compute硬件计数器剖析。

## 正式测试结果

- 正确性：118 / 118 通过。
- CUTLASS/cuBLAS性能比值几何平均：**128.09%**。
- 达到cuBLAS 90%的正FLOP用例：**112 / 115**。

| M×N×K | CUTLASS GFLOPS | cuBLAS GFLOPS | 比值 | 校验 |
|---|---:|---:|---:|---|
|512×512×512|6604.86|6845.34|96.49%|PASS|
|1024×1024×1024|8700.41|8614.32|101.00%|PASS|
|1025×1025×1025|7244.10|6745.22|107.40%|PASS|
|2048×2048×2048|11624.16|9616.72|120.87%|PASS|
|4096×4096×4096|11227.28|9959.61|112.73%|PASS|
|512×8×500000|1210.80|923.48|131.11%|PASS|
|1024×8×500000|1068.95|916.70|116.61%|PASS|
|512×16×500000|2346.20|1809.35|129.67%|PASS|
|1024×16×500000|2106.95|1794.83|117.39%|PASS|

几何平均不代表每个尺寸都更快。逐项结果见benchmark_results.csv（custom列即CUTLASS），below90.csv列出未达90%的正FLOP用例。配置只为本数据集和本机选型，未知形状需要重新调优。

## 编译与复现

```powershell
.\build_and_run.ps1 -Run
# 重新选型（会追加计划记录，先备份）
.\build_and_run.ps1 -Tune
```

需要CUDA与MSVC在PATH，无需CMake。脚本仅编译时不带-Run或-Tune。默认读取当前目录cutlass_plan.csv。新机器更改sm_120架构参数并重新调优。库本身可从官方仓库恢复到cutlass_commit.txt中的提交。

## NVIDIA 官方参考

- [Efficient GEMM（用户指定文档）](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
- [CUTLASS官方源码仓库](https://github.com/NVIDIA/cutlass)
- [本次固定版本](https://github.com/NVIDIA/cutlass/tree/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee)
- [官方基础GEMM示例](https://github.com/NVIDIA/cutlass/tree/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/00_basic_gemm)
- [官方Split-K示例](https://github.com/NVIDIA/cutlass/tree/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/06_splitK_gemm)
- [cuBLAS精度与接口文档](https://docs.nvidia.com/cuda/cublas/index.html)
