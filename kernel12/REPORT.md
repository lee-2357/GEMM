---
title: kernel12直接异步搬运与kernel9、cuBLAS对比
date: 2026-11-27
tags: [CUDA, GEMM, cp.async, 性能分析]
---

# kernel12：将 prefetch/publish 改为直接异步搬运

## 改了什么

kernel9 的 tiled 路径是“显存 → ar/br 数据暂存寄存器 → 共享内存”。kernel12 删除这条路径中的 ar/br 数组及 prefetch/publish lambda，改为“显存 → cp.async → 共享内存”。保留同样的分块、A转置padding布局、线程映射、累加顺序和Split-K计划，便于对照。

这不是整个kernel不使用寄存器：地址、循环变量、af/bf计算片段和acc累加值仍需寄存器。cp.async省去的是显存搬运负载的中转寄存器。

### A：4字节异步复制，维持转置布局

```cpp
// 显存A是行主序；共享内存A按[k][row]存放。
dst = &As[buffer][k * (BM + 1) + row];
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
             :: "r"(shared_address), "l"(global_address), "r"(valid_bytes)
             : "memory");
```

一个连续float4在转置后的共享内存中对应四个不连续位置，不能直接用一次16字节copy完成原来的转置。本版本选择4字节直接拷贝，避免先复制再转置的额外阶段。代价是指令数量多，不保证更快。

### B：对齐时16字节，否则4字节

当N和BN均为4的倍数，且行和4元素边界有效时，B源和目标都连续，采用16字节cp.async；其他行跨度使用4字节路径。源来自cudaMalloc对齐缓冲区，调用者若改用偏移指针也须满足对齐。越界位置用src-size=0触发零填充，并使用合法基址，避免构造无效源指针。

### 时序和同步

```text
初始块：copy_async(0,current) → commit → wait_group 0 → block同步
循环：发起下一块到current^1 → 计算current
      → wait_group 0 → block同步 → 切换缓冲区
```

wait_group只保证当前线程自己的异步组完成，仍须__syncthreads使其他线程发布的数据可读。双缓冲使下一块写入另一块共享内存，不覆盖当前计算输入。本版没有使用TMA或额外共享内存转置kernel。

### 保留的路径

沿用kernel9冻结计划。候选0仍走原kernel8，候选25仍走窄N warp归约kernel，因此这些尺寸没有替换成新的tiled12。它们用于处理已有形状，报告不将其运行波动称为异步搬运收益。其他模板实例实际调用tiled12。未重新选型，故比较的是同分块下的搬运方式变化，不是异步方法的全面最优调参结果。

## 指令与资源证据

kernel12_sample.sass实际包含LDGSTS.E.ZFILL、LDGSTS.E.128.ZFILL、LDGDEPBAR和DEPBAR.LE，确认生成了硬件异步搬运及等待指令。

候选30（BM=128,BN=256,BK=16,TM=16,TN=8）的编译资源：kernel9每线程250寄存器，kernel12为168，栈帧均为0。动态共享内存容量相同，使用约49280字节；resource文件显示的SHARED:1024不是完整动态共享内存申请量，须结合启动参数阅读。寄存器减少不自动等于运行更快，仍受拷贝粒度、访存布局、指令调度等影响。

## 测试方法

同一118个尺寸及顺序、随机种子20261125，三组alpha/beta、原容差0.002+0.0002*abs(reference)不变。全部输出与cuBLAS比较，并按原程序做CPU双精度抽查。cuBLAS为CUBLAS_PEDANTIC_MATH，无TF32或Tensor Core。

本轮重新编译并先后运行kernel9和kernel12，各轮都重新测cuBLAS；结果不是直接引用历史跑分。5次预热、自适应约20ms重复、5批CUDA event中位数，GFLOPS=2MNK/time。分配、传输和配置读取不计时，Split-K归约计时。未锁频，热状态会变化；需要同时查看自定义耗时之比和各轮cuBLAS比值。零输出和K=0不参与正FLOP统计。

五个小测试覆盖K=0、非整除边界、超长K和较长K的输出：Compute Sanitizer memcheck、synccheck均0 errors。仅这些小测试执行了sanitizer，不宣称全数据集都做过内存/同步检查。没有Nsight Compute硬件计数器数据，静态SASS不能证明延迟隐藏的实际比例。

## 实测结果

| 统计 | 结果 |
|---|---:|
| kernel9数值通过 | 118 / 118 |
| kernel12数值通过 | 118 / 118 |
| kernel9 / cuBLAS 几何平均 | 90.60% |
| kernel12 / cuBLAS 几何平均 | 85.21% |
| kernel12 / kernel9 自定义吞吐几何平均 | 0.8919x |

| M×N×K | kernel9 GFLOPS | kernel12 GFLOPS | cuBLAS（kernel12轮）GFLOPS | kernel12/kernel9 | 校验 |
|---|---:|---:|---:|---:|---|
|512×512×512|4356.90|4176.35|6789.11|0.959x|PASS|
|1024×1024×1024|6076.30|5759.23|7925.42|0.948x|PASS|
|2048×2048×2048|8489.33|6658.32|9118.97|0.784x|PASS|
|4096×4096×4096|8350.48|6383.45|9579.02|0.764x|PASS|
|512×8×500000|1067.46|1260.07|906.69|1.180x|PASS|
|1024×8×500000|1309.81|1087.38|911.34|0.830x|PASS|
|512×16×500000|1593.13|1410.43|1798.15|0.885x|PASS|
|1024×16×500000|1686.69|1408.48|1814.92|0.835x|PASS|

本轮整体吞吐下降：虽然省去搬运寄存器并降低候选30的总寄存器数量，当前布局与复制粒度下的额外指令/等待等成本仍可能抵消收益。缺少性能计数器，不能将某一原因认定为唯一瓶颈。

逐尺寸结果见 comparison_kernel9_kernel12_cublas.csv。原始CSV分别为results_kernel9.csv、results_kernel12.csv。

## 复现

```powershell
.\build_and_run.ps1 -Run
```

需要CUDA与MSVC在PATH，本机编译目标sm_120，O3、C++17、lineinfo，无-G。默认build脚本只编译，-Run运行两版完整测试并覆盖结果。METHOD_SMOKE=1只运行5个小测试并关闭计时，正式运行脚本会移除此环境变量。

## NVIDIA官方参考

- [PTX ISA cp.async](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)：4/8/16字节异步复制、零填充、提交和等待组。
- [NVIDIA异步数据搬运介绍](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)：显存直接进入共享内存，减少中转寄存器的机制。
- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#pipelining)：共享内存/寄存器流水线及资源权衡。
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)：访存对齐、合并访问和occupancy。
