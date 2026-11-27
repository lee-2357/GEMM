---
title: NVIDIA官方GEMM优化方法调查与本机实验范围
date: 2026-11-26
tags: [CUDA, GEMM, NVIDIA, 性能优化]
---

# NVIDIA 官方 GEMM 优化方法调查

这是一份按机制组织的官方资料调查，不声称穷尽所有论文、全部架构专用指令或全部参数组合。实验平台为 RTX 5060 Laptop GPU、SM120、CUDA 13.5。资料下载副本位于 gemm_methods_study/sources，网址为持续更新文档，查询日期为2026-11-26。

## 官方方法目录

| 方法 | 提效机制 | 适用条件与代价 | 本次处理 |
|---|---|---|---|
| block/warp/thread多级分块 | 显存、共享内存、寄存器多级复用 | 大tile提升复用却增加资源占用 | 沿用kernel9已选型分块 |
| 合并访存、对齐、向量化 | 降低事务浪费和指令开销 | 指针/行跨度对齐，尾块回退 | 保留float4基线，与异步4字节拷贝比较 |
| 共享内存转置、padding、swizzle | 改善bank分布 | 布局需与线程映射共同设计，额外存储/地址计算 | 保留转置padding |
| 寄存器分块、ILP、循环展开 | 多条独立累加链和操作数复用 | 寄存器压力、spill、指令体积 | 新增双寄存器fragment流水线 |
| 显存到共享内存cp.async | 跳过搬运寄存器，计算期间搬运下一tile | 对齐、等待组和跨线程同步必须正确；小粒度可能变慢 | 新增4字节cp.async与双缓冲组合 |
| 多阶段流水线、warp specialization | 搬运与计算分工重叠 | 资源、barrier与调度复杂 | 本次仅2-stage，不声称实现多stage/warp specialization |
| Split-K、sliced-K | 小输出长K增加并行度 | 工作区、归约、启动开销，舍入顺序改变 | 保留kernel9冻结Split-K和窄N warp实现 |
| Tensor Core：FP16/BF16/TF32等 | 矩阵乘加专用硬件吞吐 | 输入精度、形状布局限制，需单独校验 | 尝试TF32高低分解3项乘积，独立近似组 |
| L1/L2缓存策略与持久化窗口 | 提高跨block复用、减少DRAM流量 | 容量竞争，重复热缓存不等于冷启动；查询设备支持 | 文档记录，未单独调优 |
| tile调度、swizzle、persistent/Stream-K | 改善L2局部性与wave负载均衡 | 架构和形状依赖，复杂归约 | 未实现，不宣称穷举 |
| 寄存器/共享内存carveout、launch bounds | 平衡驻留率与线程内ILP | 限寄存器可能spill，高占用不总更快 | 动态共享内存opt-in沿用，不额外强制限寄存器 |
| 内核融合/epilogue | 避免中间结果读写和启动 | 改变算子范围；需与融合cuBLASLt公平比较 | alpha/beta已融合，未增加额外算子 |
| CUDA Graph | 降低重复小kernel提交开销 | 不提升乘加指令本身；图构建成本；两侧都应使用graph对照 | 本轮不改变原提交方式 |
| streams、批处理、pinned memory | 多任务和传输计算重叠 | 面向端到端工作负载，不保证单次GEMM更快 | 不计入本轮kernel-only比较 |
| TMA、cluster/DSM、架构专用MMA | 特定架构的大块搬运与协同矩阵计算 | 必须核对PTX目标架构及device属性，不能凭Blackwell名称假定 | 未实现，不将SM100a功能默认用于SM120 |
| 2:4结构化稀疏 | 跳过符合结构约束的零元素 | 本数据为随机稠密矩阵，不能随意置零 | 不适用 |
| 减精度/量化/近似算法 | 更少数据字节或更高硬件吞吐 | 改变数值语义，不与完整FP32混为一谈 | Tensor实验单独统计，未放宽原阈值 |
| cuBLASLt算法/工作区实测选型 | 选择库中适合形状的算法 | 是库优化，不是自写kernel | 当前对照仍为原cuBLAS SGEMM，未借库充当自定义实现 |

## 本轮实验组合

位于 gemm_methods_study：

1. 01_baseline：kernel9固定计划，普通寄存器搬运、转置共享内存、线程内外积。
2. 02_async_copy：相同分块计划，只为tiled路径替换为cp.async搬运。
3. 03_register_pipeline：普通搬运，加当前/下一k片段寄存器双缓冲。
4. 04_async_and_register：异步搬运与片段流水线组合。
5. 05_tf32x3_tensor：64×64 block、8个warp，以AhBh+AhBl+AlBh近似FP32乘积，忽略AlBl；TF32舍入与FP32累加误差仍可能不合格。
6. 06_selected_best：根据完整探索结果选择方法后冻结，独立正式复测；结果不能解释为理论全局最优。

异步实现对A使用4字节cp.async，以维持转置布局；这不一定优于基线float4。每线程commit_group与wait_group保证自身拷贝完成，再用block barrier保证所有线程可读。候选0及窄矩阵warp路径仍沿用原实现，因此不同方法对这些尺寸未必产生代码差异。

## 统一比较范围

原118个尺寸、77个DeepBench NN training形状、随机种子20261125、同一生成顺序。cuBLAS为CUBLAS_PEDANTIC_MATH；三组alpha/beta；全部输出容差0.002+0.0002*abs(reference)，并做原有CPU双精度抽查。5次预热，自适应约20ms重复，5批中位数，GFLOPS=2MNK/time。分配、传输、选型不计时，Split-K归约计时。115个正FLOP用例参与性能几何平均，零输出与K=0不适用吞吐比例门槛。未锁频，串行运行防止实验彼此竞争。不同阶段热状态仍可能影响结果。

必须同时看正确性和时间；含FAIL的Tensor结果不能称为相同精度的性能胜出。冻结分块是控制变量，不代表新机制已重新充分调优。性能剖析计数器上次返回ERR_NVGPUCTRPERM，本轮不假称拥有Scoreboard或bank冲突实测指标。

## NVIDIA 官方参考链接

- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)：合并访存、共享内存、寄存器压力、occupancy、异步拷贝、streams。
- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：多级tile、流水线、epilogue、Split-K和现代GEMM调度。
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)：cp.async、cache operator、warp shuffle、MMA及目标架构要求。
- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)：不同计算能力资源限制、共享内存carveout与cluster注意事项。文档中B200专属描述不能自动套用SM120。
- [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/index.html)：精度模式、Split-K数值行为、cuBLASLt算法选择及融合。
- [Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)：算术强度、tile/wave量化与尺寸效应。
- [Controlling Data Movement](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)：异步显存到共享内存拷贝。
- [CUDA Graph Launch Improvements](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)：重复提交优化，不能与单次kernel计算优化混淆。
- [WMMA Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#warp-matrix-functions)：fragment、TF32转换和warp一致执行。
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：以SASS、调度、内存和资源指标结合分析。

TF32高低分解是本实验的近似组合设计；上述官方文档说明TF32/WMMA接口，不代表NVIDIA保证该三项公式在原容差下准确，也不代表它等同于cuBLAS内部实现。

## 新增编译策略实验

07_cache_cg 在同一基线源码上设置 `-Xptxas=-dlcm=cg`，比较默认global load策略与偏向L2的策略；没有实现持久化L2窗口。08_register_cap96 设置 `-maxrregcount=96`，测试寄存器数量与驻留率的取舍。二者均完整运行相同数据集，编译参数见 build_and_run.ps1。最终混合06只在01至04间选择，07、08是独立对照，不能声称06已穷举所有编译策略组合。
