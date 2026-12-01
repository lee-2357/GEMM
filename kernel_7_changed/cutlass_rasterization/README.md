# Kernel7 Threadblock Rasterization 实验

原始 `../kernel_7_changed.cuh` 完整保留；`../kernel_7_original_snapshot.cuh` 是本次实验前快照。修改版为 `../kernel_7_rasterized.cuh`。本目录的 `kernel7_rasterization.diff` 记录全部 kernel 改动。

## 修改范围
仅接入 CUTLASS `GemmIdentityThreadblockSwizzle<W>` 的 grid 形状和 block 到逻辑 tile 的映射，增加 padded CTA 的统一边界返回。保持 BM=BN=128、BK=8、TM=TN=8、256 线程、FP32 FMA、共享内存双缓冲、prefetch、同步和写回计算不变。没有 Tensor Core、向量化、split-K 或算术改动。

`threadblock_swizzle.h` 是固定 CUTLASS commit 的 GEMM-only 提取适配版，保留 BSD-3-Clause 版权声明；`threadblock_swizzle.upstream.h` 是未经修改的上游原文件。移除了无关 Conv 重载/Stream-K 依赖，用最小 GemmCoord 访问器和 CUDA 注解替换库基础类型，RematerializeBlockIdx 包装以直接 blockIdx 读取替换。映射公式、阈值、grid padding 规则保持一致。来源与哈希见 `SOURCE_MANIFEST.json`。`third_party/` 保留下载的原始头文件作为参考，不参与编译，不能当作完整 CUTLASS 安装。

映射：设逻辑 tile 数 Tm=ceil(M/128)、Tn=ceil(N/128)，根据 W 和 Tn 选择 log_tile，S=2^log_tile。
- grid=(Tm*S, ceil(Tn/S), 1)
- tile_m=blockIdx.x >> log_tile
- tile_n=(blockIdx.y << log_tile) + (blockIdx.x & (S-1))
- 逻辑 tile 超出 Tm/Tn 时，整个 CTA 在任何同步前返回。

W=1 使 M 方向先遍历，并不等于原版 N 方向先遍历；因此它也是一种新的 rasterization。W=2/4/8 将相邻 CTA 聚集到较小二维区域。CUDA 不保证实际 CTA 执行顺序，只能提高缓存复用机会。

## 运行
在 CUDA 与 x64 MSVC 已配置的 PowerShell 中运行：

```powershell
.\build.ps1
.\run.ps1
```

全量集合为现有 `../benchmark_data/gemm_problems.h` 的所有去重 NN training shapes，加方阵/边界/零维用例，共 118 个。每个宽度单独执行同一数据生成种子、3 组 alpha/beta 校验、cuBLAS 严格 FP32 参考和 CPU double 抽样。默认 Tensor Core/TF32 不参与。

五个完整版本按 original、W=1、2、4、8 顺序运行；全量 CSV 是各自阶段的结果，可能受温度、WDDM 和频率变化影响。为降低此偏差，`confirmation.cu` 在 8 个代表尺寸上随机交错原版、4 个宽度和 cuBLAS，用同一输入做 5 轮复测；最终优化建议优先看 `confirmation.csv`。

性能计时沿用原测试程序：5 次预热、CUDA event、自适应 3～2000 次调用约 20ms 一批，5 批中位数；不含生成、分配、拷贝和校验。confirmation 再对 5 个随机交错轮次取中位数（每轮内部同样测 5 批）。GFLOP/s=2*M*N*K/(ms*1e6)，重复使用相同输入；未做硬件峰值利用率或缓存命中率采样。

原版 4 个 K=500000 用例会超过原来的 0.002+0.0002*abs(reference) 容差，因此程序返回 2。run.ps1 会保留并标记这些校验失败后继续测试其他宽度；其他运行错误仍中止。不会放宽容差来掩盖失败。零维或 K=0 用例不进入吞吐量综合统计。

## 附加检查
- `validate_edges.cu`：24 个边界/宽度组合；`memcheck.log`、`synccheck.log` 为 Compute Sanitizer 结果。
- `validate_equivalence.cu`：44 个组合，包含全部 4 个长 K 问题，与原版逐位比较。
- `confirmation.cu`：代表用例同一进程内交错对比，swizzle 与原版逐位比较。

编译附加程序可仿照 build.ps1，confirmation 需链接 cuBLAS。目标 sm_120，对应本机 RTX 5060 Laptop；更换 GPU 需调整架构。CUDA 13.5 与安装的 MSVC 14.52 搭配使用 `-allow-unsupported-compiler`，本机已实测编译。

来源：https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#threadblock-rasterization
