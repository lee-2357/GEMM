---
title: kernel9 与 kernel7 的区别及性能提升分析
date: 2026-11-26
tags: [CUDA, GEMM, kernel7, kernel9, 性能优化]
---

# kernel9 与 kernel7 的区别及性能提升分析

## 1. 核心结论

kernel7 的基础是共享内存分块、线程内寄存器外积累加、下一块预取和双缓冲。kernel9 保留这些思路，进一步引入按矩阵形状离线选型、内存布局调整、向量化加载，以及窄矩阵专用 kernel 和 Split-K。

**主要收益来自减少形状不匹配造成的无效计算、增加长 K 用例的并行任务，并改善数据访问效率。双缓冲是 kernel7 已有机制，不能算作 kernel9 新增的贡献。**

kernel9 正式运行的 118 个尺寸全部通过，115 个正 FLOP 用例相对当轮 cuBLAS 的性能比值几何平均为 90.9344%。kernel7 上次对应指标约为 48.18%，114 个通过、4 个超长 K 用例失败。这两个百分比使用各自当轮 cuBLAS 作分母，不能直接相除作为自定义 kernel 的精确加速倍数。

## 2. 主要实现差异

| 项目 | kernel7 | kernel9 | 提升效率的原因 |
|---|---|---|---|
| 分块配置 | 此前固定 BM=128、BN=128、BK=8、TM=8、TN=8 | 多种模板候选，按 M/N/K 实测选择 | 平衡数据复用、资源占用、边界浪费和并行度 |
| A 共享内存布局 | `row*BK+k` | tiled9 使用 `k*(BM+1)+row` | 转置并 padding，改变 bank 分布 |
| 线程列映射 | 每线程负责连续 TN 列 | tiled9 的列为 `thread_x+x*THREADS_X` | 固定 x 时相邻列线程访问相邻元素，改善 B 读取与输出写回 |
| 显存加载 | 标量协作加载 | 对齐时 float4，非对齐时标量回退 | 减少加载指令和地址计算开销，不是将数据量减少四倍 |
| K 维分工 | 每个 block 完整遍历 K | 部分形状 Split-K，之后独立归约 | 增加可运行 block 数，缩短各分片工作链 |
| 极窄 N | 通用宽 tile | 窄 tile 及 warp 专用候选 | 减少无效输出计算 |
| 配置选择 | 一套模板启动 | 冻结的 kernel9_plan.csv | 不同形状采用不同取舍 |
| 双缓冲与预取 | 已具备 | 继承 | 共同基础，不是新增收益 |

候选 0 为 kernel8，因此并非每个尺寸都走 tiled9，也不是每个尺寸都应用以上全部变化。

## 3. 普通矩阵为什么更快

### 3.1 共享内存布局与线程映射

kernel7 按 `As[row*BK+k]` 读取，固定 k 时不同行的地址间隔由 BK 决定，可能使不同线程的不同地址集中到同一 bank。tiled9 将 A 发布与读取统一改为 `As[k*(BM+1)+row]`，固定 k 时行方向连续，并通过 padding 改变相邻切片的映射。

B 的读取和 C 的写回也随线程列映射调整：kernel7 固定 x 时相邻列线程的地址间隔为 TN；tiled9 则使这些线程访问相邻列，更适合合并访存。

这些是源码层面的优化机制。本次没有 Nsight Compute 冲突指标，不能声称消除了全部 bank conflict，也不能量化某一项修改的独立贡献。

### 3.2 向量加载与分块调优

满足对齐条件时 float4 一次读取四个 float，减少加载指令和地址计算；不满足条件时仍使用带边界判断的标量路径。数值精度不变。

大 tile 提高复用，也可能减少并行 block、增大寄存器压力；小 tile 更适合某些小矩阵和窄矩阵。因此 kernel9 依靠实测选型，而不是简单把参数全部增大。

例如 2048³ 和 4096³ 正式选择候选 30：`BM=128、BN=256、BK=16、TM=16、TN=8`。相对 kernel7，输出块更宽、K 步长更大、线程小块也更大。它能增加复用并减少循环次数，但有更高的资源需求，最终是否获益由实测决定。

## 4. 极端长 K、窄 N 为什么提升更明显

### 4.1 kernel7 的瓶颈

对于 512×8×500000，kernel7 仅启动 4 个 block。128×128 输出 tile 只有 6.25% 的输出面积有效，内层仍为无效列执行乘加。与此同时，block 太少，无法充分利用 GPU。单靠双缓冲无法解决这两个问题。

### 4.2 N=8：warp 沿 K 分工

候选 25 每个 warp 负责一个输出行，lane 沿 K 分工，每个线程保存各列部分和，再用 shuffle 归约。正式配置中两个 N=8、K=500000 用例均选择它，分片长度为 4096。

以 512×8×500000 为例，每个 block 有 4 个 warp，处理 4 行；行方向有 128 个 block，K 方向有 123 个分片，共 15744 个第一阶段 block。它只计算实际存在的 8 列，并提供更多可调度任务。任务数量的增加不等于加速倍数，过多分片也会增加归约开销。

### 4.3 N=16：窄 tile + Split-K

候选 25 也支持 N=16，但两个超长 K 的 N=16 用例实际选择候选 17：`BM=64、BN=16、BK=32、TM=4、TN=1`。512 行用例采用 chunk=1024，1024 行用例采用 chunk=8192。

BN 精确匹配 16 列，消除宽 tile 的列浪费；沿 K 拆分增加并行度。不同 chunk 体现了并行度与归约开销的权衡。

### 4.4 数值误差为什么改善

kernel7 同一个 float 累加器连续处理 500000 项。Split-K 缩短分片内累加链，warp 专用实现进一步将 K 分给 lane，再归约部分和。累加顺序改变后，原先 4 个失败用例在相同阈值下全部通过。

这不是使用 FP64，也不是扩大误差容限；它不保证任意输入的误差都更小，但本次输入上的改善已有正确性检查支持。beta 仅在最终归约时应用一次，两个计算阶段都计入计时。

## 5. kernel7 与 kernel9 的实际性能对比

以下使用 kernel7 上次结果与 kernel9 冻结配置后的正式结果。两轮未锁频，运行时间不同，因此存在温度、频率等影响，不能视为完全受控的同轮消融实验。

| M×N×K | kernel7 GFLOPS | kernel9 GFLOPS | 加速比 | 校验变化 |
|---|---:|---:|---:|---|
| 512×512×512 | 2950.87 | 4139.93 | 1.40x | PASS → PASS |
| 1024×1024×1024 | 4826.90 | 5648.09 | 1.17x | PASS → PASS |
| 2048×2048×2048 | 6014.67 | 8037.56 | 1.34x | PASS → PASS |
| 4096×4096×4096 | 4818.20 | 7865.65 | 1.63x | PASS → PASS |
| 512×8×500000 | 45.35 | 1286.54 | 28.37x | FAIL → PASS |
| 1024×8×500000 | 91.64 | 1035.31 | 11.30x | FAIL → PASS |
| 512×16×500000 | 90.19 | 1509.96 | 16.74x | FAIL → PASS |
| 1024×16×500000 | 183.79 | 1614.15 | 8.78x | FAIL → PASS |

普通大矩阵与极窄长 K 的提升程度不同，后者收益尤其明显。由于没有逐项消融实验，不能将整体提升精确分配给 padding、转置、向量化或某个模板参数。

## 6. 离线选型的代价与适用范围

选型先计时并检查各候选，再复测较快配置，按 M/N/K 保存计划。正式运行冻结配置，不按输入内容硬编码结果。cuBLAS 只用于校验和对照，不参与自定义路径计算。

最终 GFLOPS 不含选型、分配、传输和校验，适合重复执行相同形状的场景；未知形状需要重新选型，不能将这个成绩理解为首次调用端到端速度。原有复现、测试范围与 cuBLAS 结果保留如下，作为补充记录。
## 官方来源

- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：分层分块、寄存器外积、无冲突共享内存、软件流水线及并行 K 归约。
- [cuBLAS GEMM Algorithms Numerical Behavior](https://docs.nvidia.com/cuda/cublas/index.html#gemm-algorithms-numerical-behavior)：沿 K 拆分以改善小输出、长 K 情况的并行度。
- [cuBLASLt Heuristics Cache](https://docs.nvidia.com/cuda/cublas/index.html#heuristics-cache)：按问题尺寸与 GPU 参数选择 kernel。这里使用自写实测选型，不是调用 cuBLASLt 的实现。
- [NVIDIA Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)：tile 选择、无效边界计算和并行度的权衡。

具体布局、warp 窄矩阵代码及候选参数为此次自行实现，不能认为是 cuBLAS 内部源码。仍使用完整 FP32 SIMT，无 TF32、Tensor Core、CUTLASS 库调用或 cuBLAS 自定义路径回退。

## 复现

需 CUDA 13.5 与 MSVC，命令在本文件夹执行；其他 GPU 更换 sm_120。

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler /utf-8 benchmark_gemm.cu -lcublas -o benchmark_gemm.exe
Remove-Item Env:K9_TUNE -ErrorAction SilentlyContinue
.\benchmark_gemm.exe --deepbench-all --csv benchmark_results.csv
```

默认读取当前目录 kernel9_plan.csv；未知形状会明确报错，不悄悄回退 cuBLAS。自行使用 launch9 时，id 与 chunk 对应配置表；workspace9 返回所需 float 元素数，调用者分配和释放，不能让并发调用共用工作区。默认 stream，不支持转置或非连续 leading dimension。输入输出应使用独立不重叠缓冲区。

重新调优（会追加配置记录，需保留备份）：

```powershell
$env:K9_TUNE='1'
.\benchmark_gemm.exe --deepbench-all --csv retune_results.csv
Remove-Item Env:K9_TUNE
```

## 测试范围

与上次相同的 118 个尺寸、顺序、随机种子 20261125；cuBLAS 为 CUBLAS_PEDANTIC_MATH。误差阈值仍为 0.002+0.0002*abs(reference)，未放宽。三组 alpha/beta 为 (1,0)、(-0.75,0.5)、(0,1)。全部输出与 cuBLAS 比较，另按原程序进行 CPU 双精度抽查。

5 次预热，自适应约 20 ms 批次，5 批时间中位数；GFLOPS=2MNK/time。未运行本版本 Compute Sanitizer 或 Nsight Compute，数值通过不等于完整内存安全证明。候选中拒绝数值不合格的配置，正式冻结配置全部通过。

## 代表性正式结果

| M | N | K | 自写 GFLOPS | cuBLAS GFLOPS | 比值 |
|---:|---:|---:|---:|---:|---:|
|512|512|512|4139.93|6620.89|62.53%|
|1024|1024|1024|5648.09|8752.45|64.53%|
|2048|2048|2048|8037.56|9256.16|86.83%|
|4096|4096|4096|7865.65|9699.32|81.09%|
|512|8|500000|1286.54|932.82|137.92%|
|1024|8|500000|1035.31|888.99|116.46%|
|512|16|500000|1509.96|1738.97|86.83%|
|1024|16|500000|1614.15|1777.61|90.80%|

