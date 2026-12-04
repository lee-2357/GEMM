# Kernel14 · 原生 CUDA FP32 GEMM

面向 RTX 5060（`sm_120`）。`gemm.cuh` 的输入、累加和输出均为 FP32，采用 SIMT FMA。A、B、C 均为连续行主序设备缓冲区，C 原地更新为 `alpha * A * B + beta * C`。GEMM 和 Split-K 归约仅依赖 CUDA Runtime。基准程序另外链接 cuBLAS，作为数值及性能对照。

## 实现

| kernel13 的方法 | 本实现 |
| --- | --- |
| CTA、warp、线程分块 | 复用 8 组 CTA/warp 几何形状。每线程寄存器保存多个累加器，沿 K 做外积。warp 内交错分配输出行列。 |
| `MmaPipelined` 双缓冲 | 自写两个共享内存 stage。通过 CUDA C++ 的 `__pipeline_memcpy_async` 预取下一块，计算当前块后等待复制并同步 CTA。A 和 B 分别判断是否可用 16 字节访问，否则用 4 字节访问。 |
| SIMT 共享内存布局 | A 保留行主序，给共享内存行加 4 个 float 的 padding，错开同一 warp 内不同 A 行的 bank，同时让行首保持 16 字节对齐。B 保持连续。 |
| Split-K 与 epilogue | 按 K tile 边界均分，部分结果写入独立的连续平面。最终 kernel 归约并应用 alpha/beta。分片数较大时沿分片维并行归约。 |
| 按矩阵形状选型 | 小矩阵或很浅的 K 使用直接路径。窄 N 有三组专用 tile。通用路径让相邻 CTA 优先复用 B tile。可用 CSV 覆盖默认分块和分片数。 |

对照源码是 kernel13 固定的 CUTLASS 提交 `5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee`，主要对应 `default_mma_core_simt.h`、`mma_pipelined.h`、`gemm_splitk_parallel.h` 和 `reduce_split_k.h`。[CUTLASS 源码](https://github.com/NVIDIA/cutlass/tree/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/include/cutlass) · [NVIDIA CUDA 异步复制文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)

## 2. 整体优化策略对比

| 优化方向 | Kernel13（CUTLASS） | Kernel14（手写 CUDA） |
| --- | --- | --- |
| **CTA Tile** | 8 种配置 | 11 种配置，前 8 种复用 Kernel13 |
| **Warp Tile** | 模板化分块 | 手动分块 |
| **Thread Tile** | CUTLASS SIMT Policy | 手动 Lane 映射 |
| **K Tile** | 8 | 16 / 32 |
| **Register Blocking** | 支持 | 支持 |
| **Shared Memory Double Buffer** | 支持 | 支持 |
| **Register Double Buffer** | 显式实现 | 未显式实现 |
| **Global → Shared** | 经过寄存器中转 | 异步拷贝 |
| **Shared Memory Layout** | A 转置布局、Padding | A 行主序、Padding |
| **CTA Swizzle** | 默认 Identity Swizzle | 4 个 M Tile 分组 |
| **Epilogue** | Shared Memory 重排 | 寄存器直接写回 |
| **Split-K** | CUTLASS 并行归约 | 自定义并行归约 |
| **参数选择** | Benchmark Autotuning | 默认启发式规则，也支持传入 Plan |

其中，Kernel14 并非所有优化都落后于 Kernel13。例如，它使用了异步数据拷贝、自定义 CTA Swizzle，并且增加了针对窄矩阵的分块配置。

真正需要重点分析的是这些优化之间能否很好地配合。

两者的thread tile的分块策略上基本相同，在理论上的寄存器数据复用能力相近。但是，Thread Tile 大小相同，不代表实际的寄存器排列、Lane 映射和 FMA 指令调度相同。

这些才是后续需要关注的区别。

### 重点关注
- kernel14只有显式的CTA 级别：Shared Memory Tile 双缓冲。没有Warp 级别：Register Fragment 双缓冲。
- kernel13把A在shared memory中使用了colmajor，而kernel14只采用了rowmajor，这个在读取As来计算out product的时候，kernel13的向量化指令效果更好（可能）
  - kernel13在除了转知放置A矩阵以外，还采用了向量化读取
  - 2. 通过 Array 封装 float4
    文件：mma_simt_tile_iterator.h（L210–L229）
    A 矩阵的 Iterator 中有如下代码：
    ``` C++
    Array<Element, Policy::LaneMmaShape::kM> *dst_ptr =
    reinterpret_cast<
        Array<Element, Policy::LaneMmaShape::kM> *
    >(&frag);
    ```
  - 3. 底层直接使用 PTX 实现向量化读取（最关键）
    文件：memory_sm75.h（L206–L248）

    CUTLASS 针对 16 Bytes 的读取定义了一个 Template Specialization：
    template <typename AccessType>
    struct shared_load_op<AccessType, 16>


    内部使用：
    ```C++
    uint4 v;
    asm volatile ("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" :
        "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    ```


    对于上述 FP32 配置，这个类型就是：
    Array<float, 4>


    它与 float4 保存的数据量相同，但并不意味着两者的类型和 Alignment 完全相同。

    随后调用：
    arch::shared_load(dst_ptr[m + k * Iterations::kRow], ptr);

  - lane mapping的区别
    1. CUTLASS 如何确定 Lane Mapping 参数
    源码：default_mma_core_simt.h

    首先，CUTLASS 根据 Warp Tile 的形状确定两个方向上的 Thread 数量。
    ``` C++
    template<typename WarpShape>
    constexpr int simt_get_warp_threads_m() {
        return (WarpShape::kM > WarpShape::kN) ? 8 : 4;
    }
    ```
 
    最终形成的 MmaSimtPolicy 可以简化为：
    ``` C++
    using Policy = MmaSimtPolicy<
        MatrixShape<4, 8>,
        RowMajorInterleaved<2>,
        GemmShape<4, 4, 1>
    >;
    ```
 
    其中：
    - MatrixShape<4, 8>：32 个 Lanes 的逻辑排列形状。
    - RowMajorInterleaved<2>：Lane ID 的排列顺序。
    - GemmShape<4, 4, 1>：每个 Lane 内部的基本计算子块形状。
   
    2. RowMajorInterleaved 是怎么映射 Lane ID 的？
    源码：layout/matrix.h，L273–L297

    CUTLASS 通过 inverse() 将一维 Lane ID 转换为二维 Lane Coordinate。

    根据源码中的 inverse() 和 packed()，对于 RowMajorInterleaved<2>：
    \[
    stride=8\times2=16
    \]

    因此，源码中的映射逻辑可以简化为：
    int lane_m = (lane_id / 16) * 2 + lane_id % 2;
    int lane_n = (lane_id % 16) / 2;

    3. LaneMmaShape 如何决定实际负责的矩阵元素？
    源码：mma_simt_tile_iterator.h，L1179–L1224

    CUTLASS 在 C 矩阵的 Iterator Constructor 中，通过 Lane Coordinate 与 LaneMmaShape 对应维度相乘，计算每个 Thread 的初始矩阵坐标。

    等价代码如下：
    int r0 = lane_m * LaneM;
    int c0 = lane_n * LaneN;


    对于 ID=0：
    int r0 = lane_m * 4;
    int c0 = lane_n * 4;


    因此，每个 Lane 首先负责一个连续的 4×4 Subtile。

    CUTLASS 还定义了 Iterations 和 Delta，分别表示每个方向上的 Subtile 数量和相邻 Subtile 的间隔。


    代入 ID=0：
    \[
    Iterations_M=8/4=2
    \]

    \[
    Iterations_N=8/4=2
    \]
  
    \[
    Delta_M=4\times4=16
    \]

    \[
    Delta_N=8\times4=32
    \]

    因此，每个 Thread 负责四个 4×4 Subtiles，实际输出坐标为：
    \[
    \boxed{r=4lane_m+16i+u}
    \]

    \[
    \boxed{c=4lane_n+32j+v}
    \]

    其中：
    - i, j 取 0 或 1，表示 Subtile 编号。
    - u, v 取 0、1、2、3，表示 Subtile 内部坐标。
   
      这样做可以尽可能的让数据的运算读取都是向量化的，提高instructions的发射效率。

    可参考的cuda实现代码
    ``` C++
    const int lane = threadIdx.x % 32;

// Lane Layout
const int lane_m = (lane / 16) * 2 + lane % 2;
const int lane_n = (lane % 16) / 2;

// Initial Offset
const int r0 = lane_m * 4;
const int c0 = lane_n * 4;

float accum[8][8] = {};

#pragma unroll
for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {

        int r = r0 + (i / 4) * 16 + i % 4;
        int c = c0 + (j / 4) * 32 + j % 4;

        // C[r][c] 对应 accum[i][j]
    }
}
    ```

## 调用和复测

调用 `gemm14::select_plan(M, N, K)` 获取默认计划。用 `workspace_bytes` 查询工作区大小，分配一次后调用 `launch`。可传入 CUDA stream。并发调用使用独立的 C 和工作区，或在同一 stream 中排队复用。工作区在计时之外分配，计时包含 Split-K 的两个 kernel。

在原 RTX 5060 的 Windows CUDA/MSVC 环境中，从本目录运行。脚本沿用 kernel13 的 `-O3 -std=c++17 -arch=sm_120 -lineinfo`。基准启动时记录 CUDA Runtime、CUDA Driver API 和 cuBLAS 版本。

```powershell
.\build_and_run.ps1
.\build_and_run.ps1 -Run -Baseline ..\kernel13\benchmark_results.csv
```

基准沿用 kernel13 的尺寸、随机种子、三组 alpha/beta、数值校验容差和稳态计时规则。CSV 的 `custom_over_kernel13` 为同尺寸下 kernel13 的耗时除以本实现的耗时。程序同时输出正 FLOP 匹配用例的几何平均和达 90% 的用例数。仓库中的 CSV 可用于初步对照。比较 90% 目标时，应将 `-Baseline` 指向同一台 GPU、同一套驱动和工具链下刚测出的 kernel13 CSV。

`-Plan 路径` 可读取 `M,N,K,tile,parts` 行。tile 0–7 对应 kernel13 的 CTA/warp 形状，8–10 分别是 `32×8`、`32×16`、`64×16`，-1 选择直接路径。默认分块和分片数来自静态选型，尚未在 RTX 5060 上实测调优。
