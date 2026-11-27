---
title: GEMM官方方法组合实验报告
date: 2026-11-26
tags: [CUDA, GEMM, 性能实验]
---

# GEMM 官方方法组合实验报告

## 范围与结论口径

本次查询并保存8份NVIDIA官方资料，汇总文档在上一级 GEMM_OFFICIAL_OPTIMIZATION_SURVEY.md。不是所有可能的GEMM方法或参数组合的穷举；结论为本次实际实现和测试范围内的结果。GPU为RTX5060 Laptop、SM120、CUDA13.5。

每个方案使用相同118个矩阵尺寸、相同种子20261125和生成顺序；115个正FLOP用例统计性能比值几何平均。cuBLAS为完整FP32 CUBLAS_PEDANTIC_MATH。每个尺寸完整比较三组alpha/beta输出，并做原程序CPU双精度抽查，容差0.002+0.0002*abs(reference)未放宽。

## 所有组合的完整实测

| 方案 | PASS | FAIL | 相对当轮cuBLAS几何平均 | ≥90%的正FLOP尺寸 |
|---|---:|---:|---:|---:|
| 01_baseline | 118 | 0 | 89.92% | 46/115 |
| 02_async_copy | 118 | 0 | 77.66% | 29/115 |
| 03_register_pipeline | 118 | 0 | 88.50% | 42/115 |
| 04_async_and_register | 118 | 0 | 76.55% | 28/115 |
| 05_tf32x3_tensor | 103 | 15 | 32.95% | 14/115 |
| 07_cache_cg | 118 | 0 | 89.67% | 47/115 |
| 08_register_cap96 | 118 | 0 | 34.27% | 33/115 |
| 06_selected_best | 118 | 0 | 90.53% | 45/115 |

各方案均独立串行运行，cuBLAS也在各轮重新测量。比值变化可能来自双方速度和GPU热状态变化，不能只比较百分比就断言某一微小修改有确定收益。Tensor近似方案的比值包含FAIL用例，不能与严格FP32方案作为同精度排名。

## 实际尝试了什么

### 01 基线

继承kernel9已冻结的分块与Split-K计划：A共享内存转置padding、对齐float4加载、两块共享内存、寄存器预取、独立输出累加、极窄N的warp路径。与历史版本的细小差异可能来自本轮重新编译与温度。

### 02 异步显存到共享内存

为tiled路径使用4字节cp.async.ca，A直接写入转置后的共享内存位置，B直接写入行主序位置；commit后在当前tile计算期间搬运下一tile，再wait与block barrier。候选0和窄N专用路径未变。SASS抽样确有LDGSTS.E.ZFILL、LDGDEPBAR和DEPBAR。

全量数值通过但整体变慢。本实现为了兼容A转置采用细粒度拷贝，不是16字节批量搬运，也没有生产者warp分工；新增指令、提交等待及布局代价可能抵消收益。没有硬件计数器，不能将这一解释当成精确瓶颈测量，更不能得出cp.async普遍无效。

### 03 寄存器片段流水线

每个K步计算前加载下一步的A/B片段到另一组fa/fb寄存器；当前片段用于外积，下一步切换。期望重叠LDS与FFMA，但寄存器压力和编译器原有重排会影响效果。本次没有重新为每种机制全面调参，因此测的是固定分块条件下的组合效果。

### 04 两种流水线组合

同时使用02和03。五个额外小测试覆盖非整除、K=0和长K，Compute Sanitizer memcheck与synccheck分别0 errors。只代表这些小测试被检查，不表示118个尺寸全跑了sanitizer。整体没有胜过基线，复杂机制叠加并不保证收益相加。

### 05 TF32三项分解Tensor Core

对输入v分成h=roundTF32(v)与l=roundTF32(v-h)，计算AhBh+AhBl+AlBh，省略AlBl。64×64 block、8warp，WMMA形状16×16×8，FP32累加；转换、三次乘加和写回计入时间。SASS抽样确认HMMA.1684.F32.TF32。

比上一版FP16转换保留更多输入信息，但不是严格FP32等价：省略项和累加顺序仍产生误差。完整数据集有FAIL，不能将它作为符合原容差的最佳算法。本实现无多stage大块搬运与专用窄N路径，三项计算还会增加成本，Tensor Core本身不能补偿全部低效组织。

### 07 L2缓存策略

在01基础上用-Xptxas=-dlcm=cg指定默认global load缓存策略。目标是减少L1污染，依靠L2复用；未配置持久化L2窗口。结果接近基线，不能据单轮微小差异判断确定收益；保留为独立实验而未并入最终混合kernel。

### 08 寄存器上限96

在01基础上-maxrregcount=96，试图提高驻留率。资源报告出现非零栈帧，候选30的SASS出现STL局部栈访问。数值通过但性能大幅下降，表明此限制对当前大累加tile不合适；没有只凭occupancy推断收益。

## 06 逐形状选择组合与独立复测

从01至04完整探索结果按实际custom_ms选择：默认基线，候选需要至少比当前选择快5%且PASS才切换。method_plan.csv中106个尺寸保留基线，4个选择异步，7个选择寄存器流水线，1个选择组合。这不是精确穷举最优，不包含缓存/限寄存器编译变体，后两者整体未表现出可靠优势；也没有把数值失败的Tensor近似路径并入。

将选择固化后，独立执行06的完整118尺寸测试，没有将探索时的最好数字拼接为最终结果。若独立复测不优于基线，应诚实将基线视为此次整体最快方案；逐项计划容易受到噪声和温度影响。

## 最佳结论及不足

以本次各轮相对cuBLAS的几何平均排序，数值全部通过的最高者为 **06_selected_best，90.53%**。这不是全局最优证明，也不是每个尺寸都达到90%。

独立06相对本轮01的自定义吞吐几何平均倍数为 **1.0439x**（跨轮次）。应结合这个直接耗时对比和各轮cuBLAS比值阅读，不把分母变化当成加速。

未实现和未验证的方法包括：16字节异步布局重设计、三阶段以上流水线、TMA、架构专用MMA、warp specialization、persistent/Stream-K、图提交、L2持久化窗口、稀疏和量化。官方调查文档说明了其机制与限制，但不声称已跑过这些方法。

## 数据与复现

每个文件夹包含源码、冻结计划、原始CSV与日志。summary.csv为概要，comparison_all.csv为逐尺寸横向对照。编译目标sm_120、O3、C++17、lineinfo，链接cublas；未使用-G。所有方案的计时排除分配、传输、校验和计划读取，包含Split-K计算与归约。五次预热、自适应约20ms重复、五批中位数。METHOD_SMOKE=1会只运行安全小测试并关闭计时，正式运行必须移除。

build_and_run.ps1记录编译参数与顺序。原始CPU/GPU无锁频，历史kernel7/9/10不能代替同轮受控消融。本次无Nsight Compute计数器，不能给出精确Scoreboard、bank conflict或SM利用率证据。

## 官方资料

- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [PTX ISA：cp.async、cache operator与MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- [异步搬运官方介绍](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)
- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
- [cuBLAS文档](https://docs.nvidia.com/cuda/cublas/index.html)
- [WMMA参考](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#warp-matrix-functions)
