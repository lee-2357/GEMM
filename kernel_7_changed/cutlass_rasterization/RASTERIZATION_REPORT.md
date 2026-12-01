# Kernel7：仅 Threadblock Rasterization 的优化结果

测试日期：2026-11-30。GPU：NVIDIA GeForce RTX 5060 Laptop GPU；CUDA 13.5；cuBLAS 131000；Windows WDDM。

## 结论

已在原 kernel7 上仅加入 CUTLASS threadblock rasterization 映射，保留原始文件。8 个代表尺寸同一进程随机交错复测中，固定 W=8 的相对原版几何平均速度为 1.064×（约提升 6.4%），但不同形状的最快宽度不同。8 个代表尺寸上各宽度均未超过严格 FP32 cuBLAS。建议将 W=8 作为本组代表尺寸的优先候选，而不是对所有输入保证最快。新 kernel 的默认模板参数仍为 W=4；如需使用 W=8，请显式指定第六模板参数。

## 代表尺寸交错复测

各列为 GFLOP/s；最快宽度按该行四种映射的中位耗时选择，是实测后选择，不能当作固定策略的普适收益。

|M×N×K|原版 kernel7|修改版最快|cuBLAS|最快 W|相对原版|
|---|---:|---:|---:|---:|---:|
|1024×1024×1024|5093.5|5206.7|8677.6|8|1.022×|
|2048×2048×2048|6223.2|6399.4|9104.3|4|1.028×|
|4096×4096×4096|5836.3|6329.1|9429.6|8|1.084×|
|1760×7000×1760|5543.7|6290.1|9437.4|2|1.135×|
|5124×9124×1760|5331.6|5929.9|9259.7|8|1.112×|
|35×8457×1760|1406.1|1576.3|4131.4|1|1.121×|
|256×256×4096|912.5|953.4|7071.7|4|1.045×|
|2048×128×512|3048.7|3194.0|6752.0|2|1.048×|

固定宽度的 8 形状几何平均加速比：

|宽度 W|相对原版|
|---|---:|
|1|1.0507×|
|2|1.0560×|
|4|1.0599×|
|8|1.0637×|

复测每个尺寸在同一输入上运行原版、W=1/2/4/8 和 cuBLAS，5 轮随机交错；每轮每个方法沿用原 benchmark 的 5 批中位 CUDA event 计时，最终再取 5 轮中位数。min/max 见 confirmation.csv。没有锁频，不能将几个百分点的差异解释为统计显著性结论；未测 L2 命中率，不能断言收益完全来自缓存。

## 全测试集结果

每个版本均覆盖 118 个形状：原测试集全部去重 NN training dimensions 加方阵和边界用例。5 个版本共 590 项形状测试，每项含 3 组 alpha/beta 校验。

|版本|通过/总数|有效吞吐量用例数|相对原版几何平均速度|
|---|---:|---:|---:|
|原版|114/118|111|1.0000×|
|W=1|114/118|111|1.0545×|
|W=2|114/118|111|1.0363×|
|W=4|114/118|111|1.0418×|
|W=8|114/118|111|1.0553×|

全量版本按原版、W=1、2、4、8 分阶段执行，温度/调度波动会影响跨阶段比较；上表只作全量记录，优化结论优先依据交错复测。无输出或 K=0 共 3 项不计入有效吞吐量汇总；4 个数值校验失败也排除，剩余 111 项。完整比较见 comparison_all.csv，原始 CSV 同时保留各阶段 cuBLAS 时间。

## 正确性与原有问题

- 原版和四个修改版均为 114 项 PASS、4 项 FAIL；失败集合相同，全部是 K=500000 的长点积。维度为 512×8×500000、1024×8×500000、512×16×500000、1024×16×500000。原有目录 numerical_diagnosis.log 也记录了顺序 FP32 累加误差。没有改变计算顺序或放宽容差来掩盖问题。
- 校验沿用全输出与 cuBLAS 的容差 0.002+0.0002*abs(reference)，并做 CPU double 抽样；3 组 (alpha,beta) 为 (1,0)、(-0.75,0.5)、(0,1)。
- 44 个附加组合（包括全部四个长 K 用例、四种宽度和边界用例）中，修改版与原版输出逐位一致；见 equivalence.log。8 个交错复测尺寸也逐位一致。
- 24 个边界/宽度组合通过 Compute Sanitizer memcheck 与 synccheck，各 0 errors。该工具检查不等于对全部 118 形状做过内存检查。
- CPU 上枚举 Tm/Tn=1..64、4 种宽度，共 16384 组 tile grid，逻辑 tile 覆盖无遗漏、无重复。

## 实现与文件

目录：F:\workplaces\cuda_workplace\gemm\kernel_7_changed。原 kernel_7_changed.cuh 保留，实验前快照为 kernel_7_original_snapshot.cuh；修改版为 kernel_7_rasterized.cuh。其他文件位于子目录 cutlass_rasterization。

唯一计算内核改动是 blockIdx 到 tile_m/tile_n 的映射、对应 grid 形状和 padding CTA 统一提前退出。BM/BN/BK/TM/TN=128/128/8/8/8、共享内存、双缓冲、寄存器、FMA、预取、同步和 epilogue 不变。详见 kernel7_rasterization.diff。

CUTLASS 固定 commit：5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee。threadblock_swizzle.upstream.h 为原始完整头；threadblock_swizzle.h 为保留 BSD-3-Clause 声明的 GEMM-only 提取适配，删除 Conv/Stream-K 无关依赖并最小化基础类型。映射公式与选择阈值保持原样。详见 SOURCE_MANIFEST.json。

普通调用示例（在 kernel7 文件夹中，目标架构为本机 sm_120）：

```cpp
#include "kernel_7_rasterized.cuh"
// Row-major FP32; explicitly use width 8.
launch_mysgemm_v7_rasterized<128,128,8,8,8,8>(
    M,N,K,alpha,A,B,beta,C);
```

复现：在配置好 CUDA 和 x64 MSVC 的 PowerShell 中，进入 cutlass_rasterization，运行 build.ps1、run.ps1。附加交错复测为 confirmation.exe，逐位检查为 validate_equivalence.exe。README.md 记录详细方法。结果汇总脚本 summarize.py 和 make_report.py 可重新生成统计与报告。

## 文档理解

Threadblock Rasterization 通过将相邻启动的线程块映射到紧凑二维逻辑区域，提高它们大致同时访问共享 A/B 数据的概率，目标是改善末级缓存复用。它不改变每个线程块负责的矩阵大小，也不改变 GEMM 的算术量；CUDA 不保证 CTA 实际执行次序，收益与形状、缓存容量、调度相关。

[CUTLASS Efficient GEMM — Threadblock Rasterization](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#threadblock-rasterization)
