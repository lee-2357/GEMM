---
title: kernel8 优化版 GEMM 实测报告
date: 2026-11-26
tags: [CUDA, GEMM, 性能测试]
---

# kernel8 优化版 GEMM 实测报告

GPU：RTX 5060 Laptop GPU 8 GB；CUDA 13.5；cuBLAS 13.1。原始 kernel7 保持不变。

共 118 个尺寸，沿用上次的输入顺序、随机种子、三组 alpha/beta、FP32 精度和容差。
正确性：118 个 PASS，0 个 FAIL。

全部正 FLOP 用例的 kernel8/cuBLAS 比值几何平均：70.17%；与上次 kernel7 的自定义吞吐比几何平均为 1.43 倍。后者为跨轮次比较，不能排除温度、频率等影响。

| 类别 | 正 FLOP 用例数 | kernel8/cuBLAS 几何平均 |
|---|---:|---:|
| deepbench_nn | 77 | 62.56% |
| edge_rect | 16 | 90.08% |
| square | 22 | 87.48% |

## 代表性结果

| M | N | K | kernel7（上次）GFLOPS | kernel8 GFLOPS | cuBLAS（本次）GFLOPS | kernel8/kernel7 | 校验 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 128 | 128 | 149.30 | 191.86 | 239.53 | 1.29x | PASS |
| 512 | 512 | 512 | 2950.87 | 3438.01 | 6233.54 | 1.17x | PASS |
| 1024 | 1024 | 1024 | 4826.90 | 4719.12 | 7464.41 | 0.98x | PASS |
| 1025 | 1025 | 1025 | 3883.18 | 3845.69 | 6218.09 | 0.99x | PASS |
| 2048 | 2048 | 2048 | 6014.67 | 5986.34 | 9078.93 | 1.00x | PASS |
| 2049 | 2049 | 2049 | 5463.95 | 5424.04 | 7398.86 | 0.99x | PASS |
| 4096 | 4096 | 4096 | 4818.20 | 4854.19 | 9289.62 | 1.01x | PASS |
| 512 | 8 | 500000 | 45.35 | 606.30 | 869.60 | 13.37x | PASS |
| 1024 | 8 | 500000 | 91.64 | 629.65 | 882.79 | 6.87x | PASS |
| 512 | 16 | 500000 | 90.19 | 1171.18 | 1710.10 | 12.99x | PASS |
| 1024 | 16 | 500000 | 183.79 | 1226.29 | 1736.85 | 6.67x | PASS |

跨轮次对比中 5 个正 FLOP 尺寸出现吞吐下降；修改不是所有尺寸都更快。逐项对照见 comparison_kernel7_kernel8.csv。

## 验证与计时范围

- 五轮预热、按约 20 ms 自适应重复、五批中位数，CUDA event 测量。GFLOPS 按 2MNK 计数。
- Split-K 的第一阶段和归约阶段全部计入时间；工作区分配不计时。
- cuBLAS 使用 CUBLAS_PEDANTIC_MATH；自定义路径为 FP32 FMA，无 TF32/Tensor Core。
- 全输出与 cuBLAS 比较，容差为 0.002+0.0002*abs(reference)，另做 CPU 双精度抽查。
- 五个额外小测试覆盖 K=0、非整除 Split-K 尾块和大小 tile 边界。Compute Sanitizer memcheck 和 synccheck 各报告 0 errors；这些检查只覆盖这五个测试，不代表完整数据集均执行了 sanitizer。
- 首轮验证期间运行过安全检查，故重新独立运行完整正式计时。最终 benchmark_results.csv 来自第二轮，安全检查未与正式轮次重叠。
- 未锁频，未做 Nsight Compute 性能剖析或独立消融实验。

## 修改说明与来源

见 [MODIFICATIONS.md](MODIFICATIONS.md)，包含线程列映射、A padding、按形状分块、两阶段 Split-K 的实现解释、接口使用方法和 NVIDIA 官方网址。
