# 组合优化为何变慢：独立验证

日期：2026-12-02。结论：既有真实资源权衡，也有上一版参数选择不足，不能把方法数量视为可叠加的加速倍数。

## 控制变量证据

消融测试统一输出tile=128×128、BK=16、每线程8×8、128生产线程，对比单lane与双lane；同一进程5轮随机交错。

|配置|线程数/CTA|shared字节|寄存器/线程|local字节/线程|
|---|---:|---:|---:|---:|
|单lane|384|36864|167|0|
|双lane|640|73728|96|160|
|双lane compact 128×64，4×8|640|57344|96|0|

local字节是cudaFuncAttributes.localSizeBytes，不能等同于实际每次执行的访存字节；build.log另外提供ptxas spill指令静态信息。

同一warp-specialized算法增加第二个lane后，shared翻倍、CTA从384增至640线程，寄存器预算迫使编译器spill。这会抵消epilogue与另一lane计算重叠的收益。原实现producer按lane顺序cp.async后立即wait，再发布filled，两个lane并非零成本并行DMA；增加lane未增加producer带宽。

还有一个此前表格无法证明的混杂：Cooperative的大tile BK=32，Hybrid BK=16；microtile/线程数也不同，因此原表格并非只添加一个开关的单变量实验。Cooperative/Ping-Pong在CUTLASS中也是不同调度，组合版是自定义四consumer组设计，不是文档保证更快的标准叠加。

|M×N×K|单lane ms|双lane ms|compact ms|
|---|---:|---:|---:|
|1024×1024×1024|0.3069|0.4838|0.3655|
|4096×4096×4096|19.1940|21.4991|24.3738|
|1760×7000×1760|6.8388|6.8091|8.2166|

compact在1024尺寸消除spill后明显改善，但4096上减少tile复用反而变慢，说明“消除spill”也不是无条件性能胜利。Rasterization只改变任务遍历，可能改善或破坏L2复用；不减少FLOP，不保证更快。

## 修改与完整复测

新增 improved_hybrid.cuh：仅M=64..1024且N=64..1024选无spill compact参数；其余尺寸沿用原Hybrid或Hybrid+raster。保留双lane、同tile合作和raster，不回退kernel7。experiment_core.h为实验副本（实际文件名experimental_core.h），原tuning_v2只读引用。

完整复测118个形状×6个方法（原kernel7、旧Hybrid、旧Hybrid+raster、新Hybrid、新Hybrid+raster、cuBLAS）；同进程随机交错5轮。下表只汇总73个数值通过DeepBench NN形状。

|方法|相对kernel7几何平均|相对同次旧版|
|---|---:|---:|
|old_hybrid|1.5998×|1.0000×|
|old_hybrid_raster|1.5758×|1.0000×|
|new_hybrid|1.5981×|0.9990×|
|new_hybrid_raster|1.5767×|1.0005×|

改动范围仅影响中小矩阵；DeepBench多数形状未改变实际kernel，因此全DeepBench平均收益可能很小，不能将计时噪声称为全局优化。

|验证形状|旧Hybrid ms|新Hybrid ms|旧Raster ms|新Raster ms|
|---|---:|---:|---:|---:|
|512×512×512|0.07171|0.07021|0.06411|0.06477|
|1024×1024×1024|0.36850|0.36961|0.36919|0.36975|
|1025×1025×1025|0.71151|0.68276|0.71042|0.68220|

全部4个自定义方法对kernel7逐位一致，各114/118通过cuBLAS容差，4个K=500000是原有累加误差。新旧都不改精度/累加顺序。memcheck及racecheck在9个smoke形状通过；全套数值检查不等于全套sanitizer。

本助手未向tuning_v2写入任何文件；前后SHA256检查发现运行期间ws_core_v2.h由外部发生变更（其余文件一致，无增删）。因此不能声称整个目录哈希未变。实验副本在变更前已固定，编译依赖及时间记录保留；校验见protected_verified.json。

计时排除初始化、分配、拷贝与校验：3次预热、1次pilot、1..256重复目标5ms，5轮中位数；未锁频，微小差异无统计显著性保证。ablation.csv保留80行控制变量结果与资源属性；validation_results.csv保留708行完整结果。

## 复现

在本目录编译ablation.cu及validate_full.cu，均使用nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor，并链接-lcublas。运行ablation.exe；运行validate_full.exe --prefix validation。源码依赖父目录kernel7与只读tuning_v2头。

本次没有硬件计数器证据，不声称已测得L2命中率/具体stall；依据是编译资源、资源属性、代码结构和同进程消融计时。第一次候选shared超过SM120可用上限被初始化拒绝，改为可运行BK16后重编译；文件中的hybrid_compact_bk32名称是早期标签，实际模板BK16，以源码为准。
