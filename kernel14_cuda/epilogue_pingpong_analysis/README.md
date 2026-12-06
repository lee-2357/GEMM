# Epilogue & WS Ping-Pong 机制验证微基准目录

本目录为针对 `../epilogue_and_pingpong/comparison.csv` 性能分象限现象的独立微基准对照实验，**仅以只读方式引用上级目录头文件，未修改仓库中任何已有文件**。

## 文件说明

- `verify_hypotheses.cu`：包含实验 1A（SM 12.0 硬件驻留占用率查询）、实验 1B（`gemm_epilogue` 非 256 线程 `__launch_bounds__` 占用率修复与窄/非对齐 `N` 旁路对照）、实验 2（`ws_pingpong` 的 `M=35` 边界解耦与 `GroupM=8` 512 行 L2 Swizzle 对照）、实验 3（73.6KB vs 91.7KB 动态 SMEM 挤压 L1 Cache 隔离实验）、实验 4（`N=1536` 对齐条件下 Tile 0 波次扫描）、实验 5（Split-K 协同效应拆解）。
- `verify_n1500_straggler.cu`：包含实验 6（直接验证 `N = 700, 1500, 3000, 6000` 即 `N % 128 != 0` 在持久化 `ws_pingpong` 中触发 `#pragma unroll 1` 边界慢块木桶效应及修复后 `+10.2% ~ +27.7%` 提速）。
- `verification_results.txt`：`verify_hypotheses.exe` 在 RTX 5060 Laptop GPU 上的实测输出。
- `straggler_results.txt`：`verify_n1500_straggler.exe` 在 RTX 5060 Laptop GPU 上的实测输出。

## 复现编译与运行命令（Windows PowerShell）

```powershell
Set-Location "F:\workplaces\cuda_workplace\gemm\kernel14_cuda\epilogue_pingpong_analysis"

nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a --ptxas-options=-v -Xcompiler /utf-8 verify_hypotheses.cu -lcublas -o verify_hypotheses.exe
.\verify_hypotheses.exe

nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a --ptxas-options=-v -Xcompiler /utf-8 verify_n1500_straggler.cu -o verify_n1500_straggler.exe
.\verify_n1500_straggler.exe
```
