# tuning_v2 与 cuBLAS 重新测试

RTX 5060 Laptop GPU，CUDA 13.5，cuBLAS 131000。重新编译 benchmark_final.cu，未修改计算源码。完整运行118个形状、6个方法，共708项。性能表使用共同通过的73个DeepBench NN形状，排除4个原有长K数值失败。

|方法|相对cuBLAS|相对kernel7|快于cuBLAS的形状|
|---|---:|---:|---:|
|kernel7|0.4635×|1.0000×|0/73|
|cooperative|0.9694×|2.0914×|25/73|
|pingpong|0.7879×|1.6997×|18/73|
|cooperative_pingpong|0.7432×|1.6034×|15/73|
|cooperative_pingpong_raster|0.7303×|1.5754×|14/73|
|cublas|1.0000×|2.1573×|0/73|

采用严格FP32 cuBLAS，不启用TF32。5轮同进程随机交错、CUDA event计时，3次预热、1次pilot、自适应1..256次重复目标5ms；以每轮单次平均耗时的中位数汇总，不含分配、拷贝和校验。未锁频，小差异不代表统计显著性。

全部4个修改版对kernel7逐位一致，各114/118通过现有cuBLAS容差；4个K=500000原有顺序FP32累加误差保留；cuBLAS118/118通过。三组alpha/beta，全输出误差检查，CPU double抽样。

|M×N×K|Cooperative|Ping-Pong|Hybrid|Hybrid+raster|cuBLAS|
|---|---:|---:|---:|---:|---:|
|512×512×512|5693.3|3968.6|3757.4|3844.1|7209.5|
|1024×1024×1024|8569.4|6338.5|5875.6|5869.4|9563.6|
|4096×4096×4096|7858.4|6442.3|6475.7|6240.6|9711.5|

上表单位GFLOP/s。原始结果：retest_tuning_results.csv；每轮数据：retest_tuning_rounds.csv。