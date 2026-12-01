# RTX 5060：四种 Warp Specialization 再优化报告

日期：2026-12-01。RTX 5060 Laptop SM120 / 26 SM，CUDA 13.5，严格 FP32，原始 kernel7 未改。

## 结果与目标达成范围

**四种方法的 DeepBench 几何平均速度均已超过 kernel7，但逐尺寸严格不退化的目标仍未全部达成。** 下表同时给出最差值与逐项达标数，不能用平均值代替所有尺寸。没有通过改精度、回退 kernel7 或调用 cuBLAS 作为实现来达标。

|方法|上一版/ kernel7|本版/ kernel7|本版/ cuBLAS|不慢于 kernel7 的形状|最差/ kernel7|
|---|---:|---:|---:|---:|---:|
|cooperative|0.252×|2.080×|0.960×|73/73|1.209×|
|pingpong|0.203×|1.687×|0.778×|72/73|0.997×|
|cooperative_pingpong|0.196×|1.600×|0.738×|73/73|1.007×|
|cooperative_pingpong_raster|0.210×|1.576×|0.727×|69/73|0.984×|

DeepBench 全部77个去重 NN training形状均运行；汇总排除4个原 kernel7 长K数值校验失败，剩余73个。上一版为历史记录中相对当次 kernel7 的比值，本版为新同进程交错复测，不能将两次绝对时间当作锁频下的对照实验。

## 分别发现的问题与处理

|版本|主要问题|本次处理|
|---|---|---|
|Cooperative|只有32个生产线程，标量global→register→shared串行搬运；BK=8每8步一次昂贵同步；单一128×128浪费窄矩阵|筛选64/128生产线程；16B或4B cp.async直接搬运；BK16/32/64；调shared bank布局和双fragment；按形状用窄tile|
|Ping-Pong|每个消费者处理两份8×8累加，254寄存器需求导致spill；两个lane增加shared和同步；固定1CTA/SM|减少部分形状的每线程输出，分阶段评估寄存器/共享内存；大tile再选择8×16以增加复用，接受实测有利的spill权衡；允许资源范围内2CTA/SM|
|Cooperative + Ping-Pong|544线程共享寄存器预算，较大的累加/双lane footprint与同步开销；固定tile/分工浪费|重配producer/consumer、tile和微分块；硬件命名barrier按lane/slot独立握手；缩短小形状tile，保留同tile协作和不同tile重叠|
|Hybrid + Raster|前述问题外，原swizzle造成padding空CTA，固定遍历宽度未必合适|使用宽度1/2/4且整除N tile数的无padding映射；固定规则记录在代码；与无raster混合版单独计时|

共用修复包括：A/B独立检查向量对齐（某一矩阵无法16B时，不牵连另一矩阵）；不能16B的输入用4B异步拷贝，而非退回同步标量搬运；shared A行padding与消费者交错行映射；共享B的float4片段读取；计算片段双缓冲。M=35的DeepBench形状使用40行tile，避免32行tile重复两次只为最后3行计算。

filled/empty协议改用命名barrier：producer完成cp.async后bar.arrive发布filled；consumer bar.sync等待，完成shared读取及计算后bar.arrive释放empty；producer bar.sync后才能覆盖slot。所有参与线程数为32倍数，lane/slot使用不同ID，末尾drain。附加说明见README.md。

这些是从CUTLASS文档的分层分块、流水线、资源权衡、持久化调度及rasterization思想出发的SM120 SIMT适配；没有声称移植了native Hopper TMA/WGMMA性能。Cooperative在调优版中为两个软件子组协作M方向的交错行，子组可为64或128线程；Ping-Pong每lane128消费者；Hybrid每lane两个128线程组。

## 参数搜索与性能极限的证据

保留的有效筛选记录共 2446 项（配置×形状，含多个实现阶段），所有记录的输出均与kernel7逐位一致；这些是有限候选搜索，不构成全局最优证明。

|记录|配置×形状记录数|
|---|---:|
|tuning_async.csv|330|
|tuning_dynamic.csv|260|
|tuning_fragment.csv|330|
|tuning_named.csv|330|
|tuning_final.csv|340|
|tuning_boundary.csv|440|
|tuning_regressions.csv|184|
|tuning_short.csv|112|
|tuning_ping_large.csv|120|

搜索覆盖：不同BM/BN/BK、2×2到8×16微分块、32/64/128生产线程、不同CTA/SM上限、cuda::barrier与硬件named barrier、对齐与非对齐拷贝、流水线片段、raster宽度。候选并非每个尺寸都穷举；先代表形状筛选，再完整DeepBench复测，并针对退化形状增加候选。

有两轮早期pilot意外同时写同一CSV，其时间与损坏数据已明确作废，不纳入选型/汇总。实验性TN=16候选曾暴露列映射不一致，被逐位校验拦截；修正generic fragment列映射后重测通过，最终版本重新完整运行。失败不被当作有效性能结果。详见TUNING_NOTES.md。

编译器输出 build_final.log 保留真实寄存器、shared和spill。不能简单认为寄存器越少越快：大tile的复用可能抵消部分spill；最终按正确性通过后的实测取舍，报告不把仍有spill的配置写成零spill。环境文件中的CTA residency兼容字段为各Plan的资源检查下限，不代表每个形状相同的实际占用；每个kernel的实际blocks_per_sm由初始化独立查询并最多使用2 CTA/SM。Nsight Compute性能计数器不可访问（ERR_NVGPUCTRPERM），故没有虚构的stall百分比、缓存命中率或“达到峰值”结论。

## 代表形状结果

单位GFLOP/s。所有列来自本次相同输入、相同精度、同进程五轮交错测量。

|M×N×K|kernel7|Cooperative|Ping-Pong|Hybrid|Hybrid+raster|cuBLAS|
|---|---:|---:|---:|---:|---:|---:|
|1760×16×1760|391.0|1860.0|1935.5|1560.2|1558.9|1293.9|
|2048×32×2048|922.4|3491.6|3117.4|2727.3|2673.8|3191.0|
|35×8457×1760|1441.7|2379.9|1895.3|1839.4|1891.5|4390.9|
|1760×7000×1760|5346.1|7291.2|6305.7|6606.2|6183.9|10464.9|
|5124×9124×1760|5339.2|7139.5|5818.8|5901.9|5859.6|9301.2|
|7680×24000×2560|5211.9|7114.7|5822.3|5842.1|5724.5|9496.5|
|4096×4096×4096|5651.4|7497.6|6273.9|6242.5|6138.2|9224.9|

## 全套正确性与测试方法

|方法|通过/118|改版对原kernel7最大bit差异数|
|---|---:|---:|
|kernel7|114/118|0|
|cooperative|114/118|0|
|pingpong|114/118|0|
|cooperative_pingpong|114/118|0|
|cooperative_pingpong_raster|114/118|0|
|cublas|118/118|不适用：独立累加实现|

118个形状包括77个去重DeepBench NN training维度及原41个方阵/边界形状，每种形状6个方法，共708项，3480条有效非零输出计时轮记录。三组alpha/beta=(1,0),(-0.75,0.5),(0,1)，全部输出与严格FP32 cuBLAS比较（0.002+0.0002*abs(reference)），32点CPU double抽样；改版全部输出另外与kernel7逐位比较。

每个自定义版本均保留4个K=500000原有顺序FP32累加误差失败，未放宽容差、未改K累加顺序。cuBLAS独立累加可能不同但在容差内；其bit差异不能解释为错误。

最终memcheck、synccheck及racecheck覆盖9个smoke形状：前两项各0 errors，racecheck为0 hazards、0 errors、0 warnings（含K=0、K=1、odd尺寸、persistent多tile和零输出）。这不等于全部DeepBench都跑了sanitizer；全部DeepBench额外进行全输出数值和逐位检查。

计时：初始化与资源查询在计时外，3次预热、1次pilot、自适应1..256次重复目标5ms、5轮随机交错，CUDA event单次平均时间再取轮中位数。min/max及原始轮数据保留；不含分配、拷贝、校验及CPU参考。Windows WDDM笔记本未锁频，几个百分点差异需复测，不宣称统计显著性。

## 尚未达标的尺寸

下面列出DeepBench严格速度比小于1的形状；轻微差异仍如实列出，没有把小于1改写为等于1。完整方阵/边界的退化也保存在 regressions_final.csv。

|方法|M×N×K|相对kernel7|
|---|---|---:|
|cooperative_pingpong_raster|3072×48000×1024|0.9965×|
|pingpong|1024×24000×2048|0.9968×|
|cooperative_pingpong_raster|512×48000×2048|0.9899×|
|cooperative_pingpong_raster|1024×48000×2816|0.9838×|
|cooperative_pingpong_raster|1024×48000×2048|0.9959×|

## 复现与文件

项目：F:\workplaces\cuda_workplace\gemm\kernel_7_changed\warp_specialization_sm120\tuning_v2。四个入口保持原名，公共实现 ws_core_v2.h，分派规则 tuned_plans.h。

- build.ps1、run.ps1：构建及完整重跑；run.ps1 -Smoke为独立smoke前缀。
- benchmark_final.cu / exe：最终复测程序；final_results.csv、final_rounds.csv、final_policies.csv：逐项结果、轮数据与真实策略。
- summary_final.csv、regressions_final.csv：汇总和全部退化记录；make_report_final.py：报告生成脚本。
- build_final.log、final_memcheck.log、final_synccheck.log：编译资源及检查证据。
- TUNING_NOTES.md、README.md：阶段记录、同步协议、使用接口及限制。

原 kernel_7_changed.cuh 不变，第一版及其结果仍保留，四个公共入口更新指向最终调优版。初始化一次后调用 plan.run()，用法见README.md。没有运行时搜索，不将搜索耗时藏在run里。

[CUTLASS Efficient GEMM — Optimizations](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#optimizations)
