# Kernel7：仅 Pipelining 优化实验

测试日期：2026-11-30；RTX 5060 Laptop GPU，CUDA 13.5，cuBLAS 131000，Windows WDDM。

## 文档与改动范围

CUTLASS Pipelining 描述两层双缓冲：线程块共享内存 tile，以及寄存器中的计算 fragment。现有 kernel7 已有共享内存双缓冲和下一 tile 的 global→register 预取，因此本实验只增加缺少的 register fragment 双缓冲：af/bf 改为两个槽，在当前 K 步 FMA 前发出下一 K 步 shared-memory 读取。保持逐项 K 累加次序、矩阵布局、block/grid 映射、128×128×8 tile、8×8 每线程输出、256 线程、全局预取、共享内存及 epilogue 不变。没有合入上次 rasterization 修改。

本次是将文档的软件流水线思想适配至原 SIMT FP32 kernel，未直接实例化 CUTLASS MmaMultistage，也未增加 cp.async 或 3/4 级共享内存流水线。原头文件 mma_multistage.upstream.h 已保存供参考，其中可见 cp_async 多 stage 主循环及两槽 warp fragment。不能将本实现称为完整 CUTLASS 多级流水线移植。

## 交错复测结果

8 个代表尺寸上，修改版相对原版几何平均速度为 **1.0304×**。各尺寸收益不同；均未超过严格 FP32 cuBLAS。源代码表达了预取与计算重叠的机会，实际指令调度由编译器决定，未用 profiler 验证访存延迟隐藏率。

|M×N×K|原版 GFLOP/s|修改版 GFLOP/s|cuBLAS GFLOP/s|修改版/原版速度|
|---|---:|---:|---:|---:|
|1024×1024×1024|5111.6|5123.5|8764.7|1.002×|
|2048×2048×2048|6115.0|6258.1|9009.2|1.023×|
|4096×4096×4096|5750.9|5962.7|9727.9|1.037×|
|1760×7000×1760|5535.7|5317.2|9971.7|0.961×|
|5124×9124×1760|5533.7|5791.2|9369.9|1.047×|
|35×8457×1760|1428.4|1569.1|4255.8|1.099×|
|256×256×4096|912.9|944.3|7068.0|1.034×|
|2048×128×512|3046.9|3187.1|6853.7|1.046×|

## 全测试集与正确性

原版和修改版均运行现有全部去重 NN training shapes 加方阵和边界用例，共 118 项。各版本 114 PASS、4 FAIL；4 个失败均为原有 K=500000 用例，保持原容差不变。有效吞吐量汇总排除这 4 项及 3 个零 FLOP/无输出用例，剩余 111 项，分阶段运行的几何平均速度为 1.0308×；分阶段结果可能受温度和频率变化影响，应优先看交错复测。完整结果见 comparison.csv。

44 个附加检查组合与原版逐位一致，包括四个长 K 失败形状。测试程序沿用了之前四宽度脚手架，因此这些组合包含重复检查，不能解释为 44 个唯一形状。24 个边界组合通过 memcheck/synccheck，各 0 errors（亦含重复）。交错复测 8 个尺寸也全部逐位一致。

误差容限沿用 0.002+0.0002*abs(reference)，全部输出与严格 FP32 cuBLAS 比较，并用 CPU double 抽样；3 组 alpha/beta=(1,0),(-0.75,0.5),(0,1)。长 K 的原有顺序 FP32 累加误差未在此实验修复。

## 计时与复现

全量计时：5 次预热，CUDA event，自适应 3..2000 次调用约 20ms 一批，5 批中位数。交错复测在同一进程、同一输入上，随机顺序运行 original/pipeline/cuBLAS 五轮，每轮内部使用相同计时方法，再取五轮中位；min/max 见 confirmation.csv。只测 GPU 重复调用，不含分配、拷贝和校验。未锁频；小幅差异不代表统计显著性。

所有文件在 F:\workplaces\cuda_workplace\gemm\kernel_7_changed\pipelining。kernel_7_changed.cuh 原文件未修改；original_snapshot.cuh 为快照，kernel_7_pipeline.cuh 为修改版，pipeline.diff 为差异。

配置好 CUDA 和 x64 MSVC 的 PowerShell 中运行 build.ps1、run.ps1；目标 sm_120。CUDA 13.5 配合本机较新 MSVC 使用 allow-unsupported-compiler。run.ps1 对已记录数值失败的返回码 2 保留结果并继续；其他运行错误中止。

```cpp
#include "pipelining/kernel_7_pipeline.cuh"
launch_mysgemm_v7_pipeline<128,128,8,8,8>(M,N,K,alpha,A,B,beta,C);
```

[CUTLASS Efficient GEMM — Pipelining](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#pipelining)

上游参考头固定 commit：5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee。保留其 BSD-3-Clause 声明；该头不参与本实验编译。