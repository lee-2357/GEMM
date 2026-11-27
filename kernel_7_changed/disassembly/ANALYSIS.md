# kernel7 反汇编与 cuBLAS 运行分析

## 实际环境与完成情况

本机具备 CUDA 13.5 的 nvcc、cuobjdump、nvdisasm，以及 Nsight Compute 2026.4 和 Nsight Systems 2026.5。GPU 为 RTX 5060 Laptop GPU，计算能力 12.0，因此使用 sm_120，不是示例中的 sm_86。

已完成：

- 实例化并编译 `mysgemm_v7<128,128,8,8,8>`，开启 O3、lineinfo、ptxas资源报告，没有使用 -G。
- 导出 SASS、带源码行号的 SASS、cubin 和资源统计。
- 实际运行 1024×1024×1024 的 kernel7 与完整 FP32 cuBLAS，并用 Nsight Systems 记录调用轨迹。
- 尝试 Nsight Compute，但系统拒绝访问性能计数器。
- 尝试从 cuBLAS 和 cuBLASLt DLL 提取运行内核，未成功匹配到该符号，不能提供其具体指令分析。

原 kernel_7_changed.cuh 未修改。分析入口为 inspect_gemm.cu，只用于观察执行，不是完整正确性或稳定性能基准。

## kernel7 编译资源

build.log 显示：128 个寄存器/线程、16384 字节共享内存/block、1 个 barrier、0 字节栈帧、0 spill store、0 spill load。256 个线程的寄存器需求较高，但仅凭这些数字不能确定实际占用率或瓶颈。

kernel7_lines.sass 带源码路径和行号，kernel7_only.sass 只导出目标函数。注意带行号文件还含初始化函数和元数据，不应将其他函数指令混入 kernel7 的分析。

## 实际 SASS 中看到的行为

### 初始化：显存读取、共享内存发布与同步

目标函数相对地址可见：

```text
/*0210*/ LDG.E R86, desc[UR18][R4.64]
... 其他 LDG ...
/*0880*/ STS [R0], R86
... 其他 STS ...
/*0900*/ BAR.SYNC.DEFER_BLOCKING 0x0
```

对应初始 prefetch、publish 和 __syncthreads。LDG、STS 均实际生成，并非仅根据源码推测。

### 共享内存片段加载与计算穿插

```text
/*1500*/ LDS.128 R40, [R95+UR5+0x210]
/*1510*/ HFMA2 R9, -RZ, RZ, 0, 0
/*1520*/ FFMA R8, R111, R35.reuse, R8
/*1530*/ FFMA R30, R115.reuse, R35, R30
/*1540*/ LDS.128 R36, [R95+UR5+0x200]
... 后续 FFMA ...
```

LDS.128 说明编译器对部分共享内存读取形成了128位指令，尽管源码写的是标量访问。此处 HFMA2 的操作数用于形成零值，不能看到 HFMA2 就断言矩阵乘法采用了低精度；主要乘加为 FFMA。

### 多条累加链

```text
/*18e0*/ FFMA R85, R36, R121, R85
/*1900*/ FFMA R82, R121.reuse, R37, R82
/*1910*/ FFMA R55, R121.reuse, R38, R55
/*1920*/ FFMA R44, R121.reuse, R39, R44
```

不同输出由不同累加寄存器维护，存在指令级并行机会。`.reuse` 是指令操作数复用标记，不表示一次指令会同时算多个输出。

### 主循环预取、计算与发布

```text
/*3940*/ @!P2 LDG.E R93, desc[UR18][R86.64]
... 地址计算与其他 LDG ...
/*3d10*/ @!P1 LDG.E R86, desc[UR18][R38.64]
/*3d20*/ @!P4 LDG.E R88, desc[UR18][R36.64]
/*3d30*/ @!P0 LDG.E R89, desc[UR18][R32.64]
/*3d40*/ FFMA R29, R30.reuse, R34, R100
/*3d50*/ FFMA R30, R30, R35, R102
... 分支和地址计算 ...
/*3e10*/ STS [R32], R86
/*3e20*/ @!P0 STS [R32+0x400], R87
... 其他 STS、同步及循环控制 ...
```

说明编译器没有机械地保持全部C++语句顺序，下一块加载与计算指令有重排。此处仅列局部片段，须结合分支目标与寄存器依赖阅读，不能把地址线性顺序当作所有线程每次都执行的路径，也不能据此量化隐藏了多少延迟。没有证据支持“所有 STS 都与 FFMA 充分重叠”。

## cuBLAS 实际调用了什么

Nsight Systems 的 gpu_kernels.csv 显示，在此次 1024³、CUBLAS_PEDANTIC_MATH 调用中实际执行：

```text
void cutlass::Kernel2<cutlass_80_simt_sgemm_128x64_8x5_nn_align1>(T1::Params)
```

这提供了直接运行证据：本次选择了名称标识为 SIMT SGEMM 的实现，不能把性能差距简单归因于 TF32 Tensor Core。名称中的 cutlass_80 不代表本机是计算能力8.0，也不能据名称推导所有内部参数。

本次轨迹的单次执行时间约为：kernel7 441.540微秒，cuBLAS内核233.108微秒。两者各只有一次采样，涉及首次调用和分析工具开销；不应替代之前预热、多批中位数的性能结果。

cuobjdump 对两个 DLL 的指定函数提取未匹配成功，生成文件含大量“function not found”警告，并非有效的目标函数反汇编。运行名称、DLL ELF符号与实际加载模块不一定能直接按字符串对应；此次没有进一步取得运行模块的精确cubin。因此可以确认cuBLAS调用了哪个命名内核，但尚不能比较它与kernel7的具体LDG/LDS/FFMA调度。

## 为什么没有 Long/Short Scoreboard 指标

ncu_kernel7.log 报告 ERR_NVGPUCTRPERM：当前用户无权访问 GPU 性能计数器。没有改动系统权限设置。

若要继续收集指标，可按 NVIDIA 官方说明，在 NVIDIA 控制面板的开发者 GPU 性能计数器设置中允许适当用户访问，然后重新运行 ncu。设置可能需管理员权限。官方说明：

https://developer.nvidia.com/ERR_NVGPUCTRPERM

静态 SASS 不记录逐周期执行情况，不能证明实际内存延迟被完全隐藏。Long/Short Scoreboard、发射效率和占用率仍待计数器权限开放后测量。

## 复现命令

在本目录执行，需 CUDA 与 MSVC 位于 PATH：

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler /utf-8 -Xptxas=-v inspect_gemm.cu -lcublas -o inspect_gemm.exe
cuobjdump --dump-sass inspect_gemm.exe > kernel7.sass
cuobjdump --dump-resource-usage inspect_gemm.exe > resources.txt
cuobjdump --extract-elf all inspect_gemm.exe
nvdisasm -g inspect_gemm.sm_120.cubin > kernel7_lines.sass
ncu --set basic --kernel-name regex:mysgemm_v7 --launch-count 1 -o kernel7_profile -f .\inspect_gemm.exe
```

Nsight Systems 命令（本机安装路径）：

```powershell
& 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe' profile --trace=cuda --sample=none --force-overwrite=true -o gemm_trace .\inspect_gemm.exe
& 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe' stats --report cuda_gpu_kern_sum --format csv gemm_trace.nsys-rep
```

入口程序支持 M N K 三个参数；其他尺寸可能让 cuBLAS 选择不同实现，本结论仅针对本次1024³调用。
