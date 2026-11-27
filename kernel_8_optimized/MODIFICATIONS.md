---
title: kernel8 优化实现与官方来源
date: 2026-11-26
tags: [CUDA, GEMM, cuBLAS, CUTLASS, 优化]
---

# kernel8：基于 kernel7 的优化实现

## 文件与使用方式

本目录为 `F:\workplaces\cuda_workplace\gemm\kernel_8_optimized`。原始 kernel7 未修改。`kernel_8_optimized.cuh` 是修改后的实现；`benchmark_gemm.cu` 为测试驱动；`benchmark_data` 保留上次使用的 DeepBench 原始尺寸与许可证。

对外启动接口：

```cpp
size_t elements = mysgemm_v8_workspace_elements(M, N, K);
// elements 的单位是 float 元素，不是字节。
// 若 elements > 0，在计时前 cudaMalloc(&workspace, elements * sizeof(float))。
launch_mysgemm_v8(M, N, K, alpha, A, B, beta, C,
                 workspace, elements);
```

无 Split-K 时可传 `nullptr, 0`。工作区由调用者管理，启动函数不分配内存。并行调用不能共用正在使用的工作区。当前接口沿用 kernel7 的默认 CUDA stream；输入为连续存储的行主序 FP32 矩阵，无转置或自定义 leading dimension 支持。

编译与运行（本机 CUDA 13.5、MSVC、RTX 5060 Laptop GPU）：

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler /utf-8 benchmark_gemm.cu -lcublas -o benchmark_gemm.exe
.\benchmark_gemm.exe --deepbench-all --csv benchmark_results.csv
```

其他 GPU 需更换架构参数。

## 1. 保留 kernel7 的计算骨架

继续使用 shared-memory 双缓冲、下一 tile 的寄存器预取，以及线程内外积式 FP32 FMA 累加。没有改用 TF32 或 Tensor Core，也没有调用 cuBLAS 来计算自定义路径。

官方来源：[CUTLASS Efficient GEMM — Pipelining](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#pipelining)。文档介绍共享内存 tile 和寄存器 fragment 双缓冲；本版本保留共享内存双缓冲，没有另外实现完整的 fragment 双缓冲。

## 2. 按矩阵形状选择分块

| 条件（按顺序判断） | BM | BN | BK | TM | TN | 线程数 |
|---|---:|---:|---:|---:|---:|---:|
| N ≤ 32 | 64 | 32 | 16 | 4 | 2 | 256 |
| 否则，M < 128 或 N < 128 | 32 | 64 | 16 | 4 | 4 | 128 |
| 其他 | 128 | 128 | 16 | 8 | 8 | 256 |

kernel7 固定 128×128 tile，在 N=8 时多数列无效。本版本缩小窄矩阵的 BN，并为较小输出选择小 tile。BK 从 8 改为 16，减少主循环和同步次数，但增加每个 tile 的资源需求。

这些配置是本次手工设计的有限分派规则，没有完成穷举调优，不声称对所有形状最优。

官方来源：

- [Matrix Multiplication Background User’s Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)：tile 大小、并行度、tile/wave quantization。
- [cuBLASLt Heuristics Cache](https://docs.nvidia.com/cuda/cublas/index.html#heuristics-cache)：根据问题尺寸和 GPU 配置选择 kernel。本版本采用简单规则，不是复刻 cuBLASLt 的内部启发式。

## 3. 修改线程列映射

kernel7 的每线程输出列为连续的一段：

```cpp
thread_x = (tid % THREADS_X) * TN;
column = thread_x + x;
```

kernel8 改为沿线程方向连续、沿寄存器片段方向跨步：

```cpp
thread_x = tid % THREADS_X;
column = thread_x + x * THREADS_X;
```

同时修改 B 共享内存读取、输出写回和边界条件。这样固定 x 时，相邻逻辑列线程访问相邻列，改善 B 读取的 bank 分布与输出合并访问。没有加入 float4 写回或单独 shared-memory epilogue，不能把收益归因于未实现的向量化。

官方来源：[CUTLASS Efficient GEMM — Warp-level GEMM / Epilogue](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：避免共享内存 bank conflict，并将输出映射成高效的合并访问。本版本通过改变线程映射实现其中一部分目标，没有照搬 CUTLASS epilogue。

## 4. A 共享内存增加 padding

A 的共享内存物理布局从 `BM × BK` 改为 `BM × (BK+1)`：

```cpp
As[buffer][row * (BK + 1) + k]
```

协同发布与计算读取均使用相同映射，显存布局不变。改变行跨度是为了缓解不同逻辑线程行访问相同 bank 的问题；B 保持原布局，配合新的连续列线程映射。

官方来源：[CUTLASS Efficient GEMM — Warp-level GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#warp-level-gemm)。具体 padding 与线程映射是针对本代码设计的，不是官方为本机提供的参数。未进行 Nsight Compute bank-conflict 指标测量，因此不声称消除了所有冲突，也不将整体性能变化拆解为某一项修改的独立收益。

## 5. 长 K 窄矩阵使用两阶段 Split-K

启用条件：`N ≤ 32 && K ≥ 16384`。每段最多 4096 个 K 元素，分片数为 `ceil(K/4096)`。

第一阶段通过 `grid.z` 分片，向独立工作区写入未缩放的部分积：

```text
W[partition, M, N] = A[:, K段] × B[K段, :]
```

第二阶段按分片顺序做 FP32 归约：

```text
C = alpha × sum(W[partition]) + beta × C_initial
```

beta 只在归约阶段应用一次；beta=0 时不读取原 C。不使用浮点 atomicAdd。末段使用独立的 begin/end 边界，非整除 K 会安全补零。

以 `512×8×500000` 为例，kernel7 只有 4 个 block；kernel8 采用 64×32 输出 tile 和 123 个 K 分片，第一阶段共 `8×1×123=984` 个 block，增加并行任务。每个累加器的连续累加长度也从 500000 降为最多 4096，再归约 123 个部分和，有助于改善长序列舍入误差，但不是任意输入下的精度保证。

工作区为 `M×N×分片数` 个 float；测试在计时前分配，计时包含分片计算和归约两个 kernel 的完整执行。

官方来源：

- [cuBLAS GEMM Algorithms Numerical Behavior](https://docs.nvidia.com/cuda/cublas/index.html#gemm-algorithms-numerical-behavior)：部分 GEMM 算法沿 K 拆分以提高占用率，并合并分片结果。
- [CUTLASS Efficient GEMM — Parallelized Reductions](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#parallelized-reductions)：介绍分片 GEMM、额外归约 kernel 及工作区。

## 6. 未采用的建议

本次没有实现 cp.async/TMA、Tensor Core、完整寄存器 fragment 双缓冲、共享内存 epilogue 重排或全面自动调优。原因是先验证形状分派、内存映射和 Split-K 这组修改的实际效果，避免将多个尚未验证的复杂机制混入实现。

异步搬运的后续参考：[NVIDIA — Controlling Data Movement to Boost Performance on Ampere Architecture](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)。

## 7. 测试方法与结论范围

沿用上次 118 个尺寸（包括 77 个去重的 DeepBench NN training 尺寸）、输入生成顺序、随机种子 20261125、三组 alpha/beta 与误差阈值。cuBLAS 使用 CUBLAS_PEDANTIC_MATH。全部输出与 cuBLAS 比较；小矩阵全部输出、其他矩阵 32 个样本另用 CPU 双精度参考验证。

误差阈值：`0.002 + 0.0002 * abs(reference)`，不因优化而放宽。

性能采用 `2MNK / time`，5 次预热、按约 20 ms 自适应重复，5 批中位数；分配、传输、随机生成和校验不计时。重复使用缓冲区；不同实现按用例交替测试顺序。零输出尺寸仅校验，K=0 的计数 FLOPs 为零。

详尽实测结果见 `BENCHMARK_REPORT.md`、`benchmark_results.csv` 和 `benchmark_run.log`。与上次 kernel7 的对比是不同轮次结果，未锁频，不能代替严格受控的独立消融实验。

### 附加安全检查的复现

在本目录编译并运行：

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler /utf-8 validation_smoke.cu -lcublas -o validation_smoke.exe
compute-sanitizer --tool memcheck --error-exitcode 3 .\validation_smoke.exe --csv smoke_memcheck.csv
compute-sanitizer --tool synccheck --error-exitcode 3 .\validation_smoke.exe --csv smoke_synccheck.csv
```

小测试不进行性能计时，日志中的 GFLOPS=0 是刻意关闭计时的结果。不要与正式性能测试同时运行。正式 118 个尺寸结果全部通过，不代表任意输入都满足相同精度阈值。普通大方阵相对上次基本持平，主要收益集中在窄矩阵、部分小矩阵和长 K 用例。
