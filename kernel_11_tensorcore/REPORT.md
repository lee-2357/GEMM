# Tensor Core GEMM 实验报告

## 结果与精度范围

本实现使用 WMMA：FP32 输入在 kernel 中转换为 FP16，Tensor Core 乘法、FP32 累加，输出 FP32。对照为原来的完整 FP32 cuBLAS SGEMM（CUBLAS_PEDANTIC_MATH）。这是跨精度比较，不是相同计算精度下的库性能比较。

118 个尺寸中，按原阈值 0.002+0.0002*abs(reference)：16 PASS、102 FAIL，未放宽容差。失败不能解释为已实现完整 FP32 的等精度加速。

115 个正 FLOP 用例的原始性能比值几何平均为 53.60%；此统计包含精度失败用例，仅描述执行速度。

## 实现

每个 block 128 线程、4 个 warp，计算 32×32 输出 tile。每次加载 32×16 的 A 和 16×32 的 B，边界补零，在共享内存中转换成 FP16；每个 warp 用 WMMA 计算一个 16×16 输出片段，最后写回并应用 alpha、beta。K=0 也安全处理。转换和写回均包含在计时中。

这是一版基础实现，没有共享内存双缓冲、向量化流水线、跨 warp 大 tile 复用调优或极窄 N 专用分派。长 K 窄 N 会浪费大量输出计算，普通大矩阵也受加载与同步开销限制，因此换用 Tensor Core 不自动带来比 cuBLAS 更快的结果。FP16 输入舍入和归约导致原精度阈值大量失败；不能仅靠改阈值掩盖。

## 复现

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler /utf-8 benchmark_gemm.cu -lcublas -o benchmark_gemm.exe
.\benchmark_gemm.exe --deepbench-all --csv benchmark_results.csv
```

与上次同一118个尺寸、随机种子与三组alpha/beta；5次预热、自适应重复、5批CUDA event时间中位数；2MNK计数。分配与传输不计时。未执行本版本Compute Sanitizer或Nsight Compute。未另外测量cuBLAS同精度FP16 Tensor Core路径，不能据此比较双方Tensor Core实现的优劣。

## NVIDIA 官方参考

- [CUDA C++ Programming Guide：WMMA](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#warp-matrix-functions)：fragment、load_matrix_sync、mma_sync、store_matrix_sync及warp一致执行要求。
- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：分层分块、数据复用、流水线与Tensor Core计算。
- [cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html)：精度模式与矩阵乘法接口。

## 代表性结果

| M | N | K | WMMA GFLOPS | FP32 cuBLAS GFLOPS | 比值 | 原阈值校验 |
|---:|---:|---:|---:|---:|---:|---|
|512|512|512|4950.88|6876.35|72.00%|FAIL|
|1024|1024|1024|5316.03|8495.47|62.57%|FAIL|
|2048|2048|2048|4257.81|9847.86|43.24%|FAIL|
|4096|4096|4096|3601.00|9905.89|36.35%|FAIL|
|512|8|500000|43.92|875.43|5.02%|FAIL|
|1024|8|500000|101.52|894.48|11.35%|FAIL|
|512|16|500000|87.94|1782.80|4.93%|FAIL|
|1024|16|500000|202.20|1787.98|11.31%|FAIL|
