# cuBLAS 对照重新测试

RTX 5060 Laptop，CUDA 13.5，cuBLAS 131000。重新编译现有 benchmark_confirm.cu，未改计算代码。118个形状、5种方法、590项结果；77个DeepBench NN形状中排除4个原有长K数值失败，使用共同通过的73项汇总。

|方法|相对cuBLAS几何平均速度|相对kernel7|快于cuBLAS的形状数|
|---|---:|---:|---:|
|kernel7|0.4630×|1.0000×|0/73|
|selected_global|0.7261×|1.5682×|12/73|
|selected_per_shape|0.7265×|1.5690×|12/73|
|tuning_v2|0.7306×|1.5780×|13/73|
|cublas|1.0000×|2.1597×|0/73|

selected_global为固定W=4；selected_per_shape为此前搜索生成的逐形状宽度表，本轮没有再次选型。cuBLAS使用CUBLAS_PEDANTIC_MATH，严格FP32；没有TF32/Tensor Core精度切换。

|M×N×K|固定W4 GFLOP/s|逐形状选择 GFLOP/s|cuBLAS GFLOP/s|
|---|---:|---:|---:|
|512×512×512|3636.2|3635.4|7219.9|
|1024×1024×1024|5424.1|5407.6|9569.7|
|4096×4096×4096|6566.3|6509.2|9520.8|
|1760×7000×1760|6806.7|6467.6|10031.8|

所有自定义方法114/118通过数值容差；4个K=500000是已有顺序FP32累加误差。自定义输出与kernel7逐位一致；cuBLAS118/118通过。三组alpha/beta、全输出比较、CPU double抽样检查。

同进程随机交错5轮，3次预热、1次pilot、自适应1..256次重复目标5ms，CUDA event单次时间中位数；不含分配、拷贝和校验。Windows WDDM未锁频，小差异不代表统计显著性。结果保存在retest_cublas_results.csv，逐轮记录retest_cublas_rounds.csv。