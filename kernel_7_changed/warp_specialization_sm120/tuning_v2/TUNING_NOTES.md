# 调优记录

第一轮两个筛选进程意外短暂重叠并写入同一 tuning.csv，导致计时干扰和 CSV 空洞。tuning.csv、tuning_padded.csv、tuning_unpadded.csv 全部作废，不用于结论、选择或报告。后续独立命名的 async、dynamic、fragment、named、final、boundary 测试串行执行，逐项与 kernel7 全输出逐位比较。

各轮独立源文件引用对应版本头，保留中间实现用于复现。tuning_async.csv: 向量 cp.async/填零，修正共享内存布局和 warp leader barrier；tuning_dynamic.csv: 大工作 tile、动态共享内存、生产线程数筛选；tuning_fragment.csv: 显式双 fragment 和 float4 共享内存读取；tuning_named.csv: 硬件 named barrier 替代 cuda::barrier；tuning_final.csv: 非对齐输入也用 4-byte cp.async，以及 residency/raster 筛选；tuning_boundary.csv: 小 tile 和 hybrid 微分块筛选。最后完整测试使用 full_v2 前缀，六种方法在同一进程随机交错。筛选每项三轮、完整复测五轮，不能混作相同测试。

Named barrier使用 count=Producer+Consumers，生产者 bar.arrive 发布 filled，消费者 bar.sync 等待；消费者 bar.arrive 释放 empty，生产者 bar.sync 等待重用。每个输出 lane/slot 使用独立 barrier ID（1..8），所有参与组线程数为32倍数。cp.async 先 commit/wait，完成后才发布 filled；每轮消费者最后 shared load/FMA 后才释放 empty。保留 smoke 的 Compute Sanitizer 结果。

所有版本保持 FP32、FMA 和逐项 K 累加顺序；不改变输入精度、不调用 cuBLAS 作为实现、不回退到 kernel7。按形状选择的只是同一方法的 tile/线程参数，选型规则明确写在 tuned_plans.h。

无法访问 NVIDIA 硬件性能计数器：Nsight Compute 返回 ERR_NVGPUCTRPERM。没有因此修改系统或驱动权限。bank冲突/同步瓶颈归因来自访存地址/指令与编译器资源分析及消融实测，不能声称是 profiler 测得的 stall 百分比。
