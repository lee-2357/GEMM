# 四种 SM120 Warp Specialization 调优版

这里保留四个 .cuh 公共入口，名字和 Plan API 与第一版相同。共享实现为 ws_core_v2.h，参数选择见 tuned_plans.h。原 kernel7 不变，测试原件为上级目录 original_snapshot.h。

## 实现修复

- 专用 producer 由32线程调至64/128候选，用 cp.async 16B 将 global 直接拷贝到 shared；A与B分别检查行起点对齐，不能16B时用4B异步拷贝，越界显式零填充。
- Shared A 布局增加4元素行padding，consumer按间隔行取片段，改善共享内存 bank 映射；B用分段列映射和float4读取。异步拷贝不经过原始的大批搬运寄存器。
- cuda::barrier参与/等待开销改为硬件命名barrier，独立 lane、slot 使用ID 1..8。filled=producer bar.arrive / consumer bar.sync；empty=consumer bar.arrive / producer bar.sync；重用前等待empty。cp.async完成后才发布filled。
- 使用更长BK减少同步频率；双槽shared与双fragment流水线均保留，K按原顺序逐项累加。
- tile和微分块按矩阵形状选择，窄矩阵不会继续统一用128x128。M=35的形状使用40行tile减少padding，允许非2次幂BM。
- 使用动态共享内存，初始化时查询/设置opt-in；persistent grid允许最多2 CTA/SM，仍受实际资源限制。不同配置可能只有1 CTA/SM。
- 第四版采用无空分块的CUTLASS式swizzle：只选择整除N tile数的宽度1/2/4，保持raster语义并避免no-op CTA。

## 四个方法的区别

Cooperative：一个输出lane，consumer pool分成两个软件子组协作同一输出tile的不同M行（交错行划分，不声称与Hopper的连续半tile布局逐字相同）。调优后consumer数可128或256，对应每子组64或128线程。

Ping-Pong：两个独立输出lane，每lane固定128消费者，顺序producer向两lane供数；每lane独立epilogue，允许与另一lane计算重叠。大tile使用8x16微分块以保持每lane128消费者。

Hybrid：两个输出lane，每lane256消费者分为两个128线程协作组；一个producer pool顺序服务两lane。第四版仅再改变tile任务遍历顺序。

这是同精度SIMT自定义适配，不是native Hopper WGMMA/TMA移植。没有使用Tensor Core、TF32、split-K、cuBLAS实现或kernel7回退。四个方法的pure kernel执行结果单独报告，不通过改名或回退凑速度。

## API与构建

在CUDA/x64 MSVC已配置的PowerShell中运行 build.ps1、run.ps1。全量重跑会覆盖final*.csv，先备份既有记录；run.ps1 -Smoke使用独立前缀。

```cpp
#include "kernel7_cooperative_pingpong_raster.cuh"
Kernel7CooperativePingPongRaster plan;
cudaError_t e=plan.initialize(); // 每次选定GPU后初始化一次，检查e
// 所有矩阵为行主序FP32，A[M,K]、B[K,N]、C[M,N]
e=plan.run(M,N,K,alpha,A,B,beta,C); // 异步；可选最后一个stream参数
```

initialize()在计时外设置各候选kernel的共享内存及资源信息；run只做形状分派并启动所选方法的kernel。没有每次运行的搜索或设备同步。

## 测试与范围

benchmark_final.cu同进程交错运行kernel7、四方法及严格FP32 cuBLAS。全部77个去重DeepBench NN training形状，加41个原有边界/方阵，共118个形状、708个方法结果。每个形状三组alpha/beta，全输出与cuBLAS比较，并与原kernel7逐位比较，CPU double抽样校验。seed和容差与上一轮一致。原有K=500000数值问题保留。

5轮随机交错，CUDA event计时，3次预热+1次pilot，自适应1..256次重复、目标5ms/轮。汇总只含共同PASS且M/N/K均正的形状；失败和零FLOP用例在原CSV中保留。Windows WDDM未锁频，不将微小差异当作统计显著性。

final_results.csv/rounds.csv/policies.csv分别记录逐项结果、每轮时间与实际策略。REPORT.md明确列出最低速度和退化尺寸，不能将平均值超过kernel7解释为每个尺寸都不慢，更不能将有限搜索称为全局性能极限。

Nsight Compute计数器不可访问（ERR_NVGPUCTRPERM）；诊断依据代码地址映射、编译器资源输出和消融测试，不含虚构的硬件stall/命中率数字。调优中有失败候选和作废pilot，详见TUNING_NOTES.md，不纳入成功结果。

CUTLASS文档：https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#optimizations 。本地cutlass_threadblock_swizzle.h沿用前次固定commit的BSD-3-Clause提取版。无padding宽度策略在本实现中直接按整除规则适配，并非调用未提供的上游类型。
