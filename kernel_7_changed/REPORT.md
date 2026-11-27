# kernel10、kernel9 与 kernel7 对比

## 当前结论：未达到逐尺寸目标

本次扩展了 kernel9 的 Split-K 搜索，使 M、N≤4096、K≥256 的普通矩阵也参与分片长度选择，最小分片从 1024 降到 256；相应扩大工作区。并非新实现完整架构流水线：核心仍为 kernel9 的多分块候选、向量加载、共享内存转置、窄矩阵 warp kernel，以及 kernel8 备用候选。

冻结配置后的正式测试：118 个尺寸数值全部通过，115 个正 FLOP 用例中仅 **48 个达到 cuBLAS 的 90%**，其余 **67 个未达标**。性能比值几何平均为 **91.9485%**，不能替代逐项目标。原始结果为 benchmark_results.csv，未达标清单为 below90.csv。

## 三代实现区别

| 项目 | kernel7 | kernel9 | kernel10 本轮 |
|---|---|---|---|
| 分块 | 测试固定128×128 | 按尺寸实测选型 | 保留候选并重新选型 |
| 共享内存 | 行主序A、双缓冲 | A转置加padding，连续列线程映射 | 沿用kernel9 |
| 加载 | 标量 | 对齐时float4 | 沿用kernel9 |
| K并行 | 无Split-K | 主要为窄N搜索Split-K | 扩展到部分普通矩阵，最小chunk=256 |
| 极窄N | 通用宽tile | 窄tile与warp专用kernel | 保留并重新选择 |
| 正确性 | 上次数值114通过、4失败 | 上次118通过 | 本次118通过 |

扩展Split-K意在使小输出、长K产生更多block，缓解低并行度；代价是中间结果存储、第二次启动和归约。实测表明这种扩展不足以让所有普通矩阵达到90%，更大的搜索空间也不保证各尺寸更快。没有逐项消融实验，不能将收益全部归因于Split-K。普通大矩阵还需要更深入的warp布局、指令调度和资源占用优化。

comparison_7_9_10.csv 列出三代吞吐及当轮cuBLAS。不同轮次未锁频，存在温度、功耗等影响，不能将微小差异作为确定的优化收益。

## 五个方面的具体改进方法

以下说明对应本目录的 `kernel9.cuh`、`autotune9.h` 和 `baseline_kernel8.cuh`。kernel10 保留了这些文件名；“沿用 kernel9”表示代码机制已经存在，并非此次重新实现。候选 0 使用 kernel8 路径，其他候选也不一定同时使用下述所有机制。

### 1. 分块：从固定配置到按尺寸实测选择

**kernel7 的做法。** 一个 block 负责 BM×BN 输出，每次沿 K 处理 BK；每个线程维护 TM×TN 个累加值。此前测试固定 `(BM,BN,BK,TM,TN)=(128,128,8,8,8)`，即 256 个线程计算一个 128×128 输出块。源码本身允许其他模板参数，固定的是此前的测试配置。

**kernel9 的改进。** 编译多种模板实例，再针对每个 M/N/K 选择候选编号和 K 分片长度。例如大矩阵可以尝试更宽的输出块，窄矩阵可以尝试更小的 BN。配置最终写入 `kernel9_plan.csv`，正式运行读取配置，不再重复调优。

**kernel10 的改进。** 保留 kernel9 的候选集合，扩大部分形状可尝试的 K 分片范围，再重新实测选择“模板配置 + chunk”的组合，而不是重新设计所有 tile。

选型流程为：

```text
生成候选模板和 chunk 组合
  → 单次计时并检查全部输出
  → 对初测最快的最多 4 个候选进行多轮复测
  → 选择复测表现较好的组合
  → 保存 M,N,K,id,chunk
```

**提效原因与代价。** 大 tile 增加 A、B 复用，但可能增加寄存器和共享内存占用、减少可驻留 block；小 tile 增加并行任务并减少边界浪费，却降低复用。按形状选择是为了平衡这些因素。选型成本不包含在正式 GFLOPS 中，因此适合重复运行相同形状，不能视为首次调用端到端性能。

### 2. 共享内存：A 转置、padding 与线程列映射

**kernel7 的布局。** A 在共享内存中按 BM×BK 行主序存放，计算时访问：

```cpp
As[current][(thread_y + y) * BK + k]
```

不同线程行在固定 k 时的地址跨度与 BK 有关，部分配置可能使不同地址落入同一个 bank。

**kernel9 的布局。** tiled9 将 A 改为 BK×(BM+1) 的物理布局。显存中的 A 仍然是原来的行主序，只有发布到共享内存时发生重排：

```cpp
// row = p / BK, k = p % BK
As[buffer][k * (BM + 1) + row] = ar[q];
// 对应计算读取
As[current][k * (BM + 1) + thread_y + y];
```

转置让固定 k 时的行方向连续；`BM+1` 是 padding，用来改变相邻 k 切片的 bank 映射。它增加少量共享内存用量，不改变数学结果。

同时，线程输出列由连续小段改为交错分布：

```cpp
// kernel7
thread_x = (tid % THREADS_X) * TN;
col = thread_x + x;

// tiled9
thread_x = tid % THREADS_X;
col = thread_x + x * THREADS_X;
```

这样固定 x 时，相邻逻辑列线程读取相邻的 B 元素，并写回相邻输出列，有利于共享内存访问和合并写回。B 本身仍采用 BK×BN 行主序布局。

**kernel10 沿用以上实现。** 双缓冲也是 kernel7 已有的：计算读取 current，下一块发布到 current^1，block 同步后切换。转置和 padding 不替代同步，也不代表使用了 cp.async。

**限制。** 转置、padding 和线程映射共同影响 bank 分布，不能仅凭源码就认定所有配置均无冲突。本轮没有 Nsight Compute 指标，未量化它们各自的收益。

### 3. 加载：从标量任务到对齐 float4 加载

**kernel7 的做法。** 按 `p=q*NT+tid` 分配加载元素，各线程逐个读取 float 到 ar、br，再发布到共享内存。

**kernel9 的改进。** 以四元素为一组分配任务：

```cpp
p = (q * NT + tid) * 4;
float4 v = *reinterpret_cast<const float4*>(address);
```

A 路径检查 K 和 k0 是否为 4 的倍数，并检查行、分片尾部边界；B 路径检查 N 是否为 4 的倍数，并检查输入边界。满足要求才进行 float4 读取，否则使用逐元素加载。这里依赖测试中 cudaMalloc 基址对齐；自行传入偏移指针时也必须保证向量地址的对齐要求。

读取后四个分量仍进入 ar/br，并按各自布局发布到共享内存。所有输入维持 FP32，没有转换为 FP16 或 TF32。

**kernel10 沿用此加载路径。** 改进目标是减少加载指令和地址计算开销，并组织连续访问；同样的矩阵元素仍需读取，不是把传输字节数减少为四分之一，也不意味着所有非整除尺寸都能向量化。寄存器暂存和发布开销依然存在。

### 4. K 并行：扩大 Split-K 的可搜索范围

**kernel7 的做法。** 只沿 M、N 分配 block，每个 block 从头到尾遍历整个 K，没有跨 block 的 K 归约。小输出、长 K 时可运行 block 太少。

**kernel9 的改进。** 主要对 N≤128、K≥512 的形状尝试 K 分片，常规候选分片长度至少 1024；超长 K 的窄矩阵搜索 1024、2048、4096、8192。不同分片通过 grid.z 并行执行。

**kernel10 的具体变化。** 在 `M≤4096 && N≤4096 && K≥256` 时，除不拆分的候选外，还按目标约 4 段和 16 段生成 chunk，向上对齐到 32，最低为 256：

```cpp
chunk = max(256, ceil(ceil(K / parts) / 32) * 32);
// parts 取 4 或 16；只有 chunk < K 才加入候选。
```

这里的 parts 是生成分片长度的目标值，最终实际分片数为 `ceil(K/chunk)`，不保证恰好为 4 或 16。对满足上述外层条件、N≤128、K≥16384 的形状，仍改用 1024、2048、4096、8192 这组长 K 候选。较大 M 或 N 的形状并没有因此全部启用 Split-K。

两阶段计算保持不变：

```text
第一阶段：W[part,:,:] = A[:,begin:end] × B[begin:end,:]
第二阶段：C = alpha × sum_part(W[part,:,:]) + beta × C_original
```

第一阶段写独立工作区，beta 在第二阶段只应用一次。最后一个分片使用实际 begin/end，输入越界补零。工作区按最短可搜索 chunk 扩大容量，在计时前分配；分片计算与归约的执行时间均计入 GFLOPS。

**为什么可能提速。** 增加并行 block，缩短单个任务的 K 循环，缓解小输出并行不足；分段也改变浮点累加顺序，可能减轻长链舍入误差。

**为什么不一定提速。** 需要额外启动归约 kernel、写读中间结果，并增加工作区占用。原本并行度已足够的矩阵可能得不偿失。更短 chunk 只是新增候选，最终仍可能选择完整 K；本轮结果不能证明扩大 Split-K 已解决普通矩阵的全部瓶颈。

### 5. 极窄 N：窄 tile 与 warp 沿 K 归约

**kernel7 的问题。** 对 512×8×500000，128×128 输出 tile 只启动 4 个 block，输出 tile 有效面积只有 6.25%。加载时补零保证边界安全，但内层仍对大量无效列执行乘加。

**kernel9 的两类专用路径。**

- 窄 tile：例如候选 17 使用 `(BM,BN,BK,TM,TN)=(64,16,32,4,1)`，适合 N=16；BN 与真实列数匹配，减少无效列。仍通过共享内存和线程内累加计算，可配合 Split-K。
- warp 专用候选 25：支持 N=8/16，每个 warp 负责一个输出行，lane 沿 K 分工。每个线程维护 NN 列部分和，最后通过 shuffle 合并 warp 内部分和。

warp 路径大致为：

```cpp
row = blockIdx.x * 4 + threadIdx.x / 32;
lane = threadIdx.x & 31;
for (k = begin + lane; k < end; k += 32)
    // 一次读取 A[row,k]，复用于 NN 个输出列的乘加。
// 使用 __shfl_down_sync 合并各 lane 的部分和。
// lane 0 写回这一行；若有多个 K 分片，再执行最终归约。
```

每个 block 有 4 个 warp，负责 4 行，不计算 128 列的虚拟输出。代价是 warp 归约指令和不同的数据复用方式，不能保证始终比窄 tile 快。

**kernel10 的处理。** 保留两类路径，重新选择候选及 chunk。warp 候选只对 N=8/16 且 K≥512 参与选型，其他窄 N 尺寸仍由通用候选处理。因此“提供窄矩阵专用 kernel”不代表全部窄矩阵实际选择它，更不能推断所有小 N 都达到 90%。具体选择以本目录冻结配置表为准。

### 改进效果的解释边界

这五方面构成一套配合使用的策略，不能把总体加速简单相加。kernel10 本轮主要新增的是 Split-K 搜索范围与工作区容量变化，其余大多来自 kernel9。数值检查全部通过，说明本次输入满足原误差阈值；逐尺寸性能仍有 67 个未达目标，说明这些修改尚不足以实现全部尺寸的 90% 要求。


## 复现与公平性

在本目录按kernel9方式编译benchmark_gemm.cu，目标sm_120，链接cublas。默认从kernel9_plan.csv读取冻结配置（文件名保留以兼容驱动）。设置K9_TUNE=1可重新选型，正式测试应移除此环境变量。

同一118个尺寸、随机种子20261125、三组alpha/beta及原误差阈值；cuBLAS为CUBLAS_PEDANTIC_MATH。预热后五批CUDA event中位数，2MNK计数。分配、传输和选型不计时，Split-K计算及归约计时。零输出与K=0没有正FLOP吞吐门槛。尚未对本轮执行Compute Sanitizer或Nsight Compute。

## 官方参考

- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html — 分层分块、软件流水线、共享内存和并行K归约。
- https://docs.nvidia.com/cuda/cublas/index.html#gemm-algorithms-numerical-behavior — Split-K及数值行为。
- https://docs.nvidia.com/cuda/cublas/index.html#heuristics-cache — 按形状选择实现的思路。

本报告记录未完成的优化实验，不宣称逐尺寸目标已达成；未通过调用cuBLAS充当自定义kernel来制造达标结果。

