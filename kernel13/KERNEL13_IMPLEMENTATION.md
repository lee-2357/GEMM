---
title: Kernel13 实现方法与 CUTLASS 调用流程
date: 2026-11-27
tags: [CUDA, CUTLASS, GEMM, Kernel13]
---

# Kernel13 实现方法与 CUTLASS 调用流程

本文依据本目录 `cutlass_gemm13.cuh`、`benchmark_gemm.cu`、`build_and_run.ps1` 和下载的 CUTLASS 源码整理。

## 1. 实现定位

Kernel13 是一个 CUTLASS GEMM 调用与选型封装。主要矩阵乘加和 Split-K 归约由 CUTLASS 提供，本项目负责配置候选、查表选型、设备内存管理、参数设置以及正确性和性能测试。

计算目标为：

$$D=\alpha AB+\beta C$$

其中 A 为 M×K，B 为 K×N，C、D 为 M×N。本程序让 C、D 使用相同的设备地址，因此最终覆盖写回 C。

本轮输入、输出、累加类型均为 `float`，使用 `OpClassSimt`，没有使用 Tensor Core，也没有将输入转换为 FP16 或 TF32。不是通过 cuBLAS 代算自定义路径；cuBLAS 只用于参考结果和性能对照。

## 2. 文件分工

| 文件 | 作用 |
|---|---|
| `cutlass_gemm13.cuh` | 定义 CUTLASS 类型、候选、运行封装与自动调优 |
| `benchmark_gemm.cu` | 准备测试数据和设备内存，调用封装，校验与计时 |
| `cutlass_plan.csv` | 按精确 M/N/K 保存配置编号和 K 分片数 |
| `build_and_run.ps1` | 编译，选择是否调优及运行 |
| `cutlass/include/cutlass/` | 实际参与编译的 CUTLASS 头文件源码 |

## 3. 整体调用链

```text
benchmark_gemm.cu：准备 GPU 上的 A、B、C
    ↓
choose13(M,N,K,...)：查配置表或进行调优
    ↓
create13(id,parts,...)：选择预编译配置
    ↓
Runner13<...> 构造：创建 Op::Arguments
    ↓
op.can_implement(args)
    ↓
op.get_workspace_size(args) → 按需 cudaMalloc
    ↓
op.initialize(args,workspace)
    ↓
Runner13::run(alpha,beta)
    ↓
op() → CUTLASS 的 operator() → run()
    ↓
普通 GEMM：启动矩阵乘加 kernel 并完成 epilogue
Split-K：启动部分乘积 kernel → 启动归约 kernel 和最终 epilogue
```

`choose13`、`create13`、`Runner13`、`trial13`、`validate13`、`cs` 是本项目定义的函数或类型，不是 CUTLASS API。

## 4. 编译时如何接入 CUTLASS

引入：

```cpp
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>
```

主要接口分别为：

- `cutlass::Status` 等基础定义。
- `cutlass::gemm::device::Gemm`：普通 GEMM 的主机端调用类。
- `cutlass::gemm::device::GemmSplitKParallel`：并行 Split-K GEMM 的主机端调用类。

编译脚本使用：

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo --expt-relaxed-constexpr -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor -I cutlass/include benchmark_gemm.cu -lcublas -o benchmark_gemm.exe
```

`-I cutlass/include` 指定头文件搜索目录。CUTLASS 模板在编译时生成所需实现，当前调用不需要单独链接一个 CUTLASS DLL。`-lcublas` 是测试参考路径所需。

`Sm80` 是本代码使用的 CUTLASS 模板架构标签，而 `-arch=sm_120` 才是本机二进制编译目标；二者不是同一个概念。这份配置没有调用 Hopper/SM100 专用 TMA 或 Tensor Core 流水线。

## 5. 定义普通 GEMM 类型

源码 `Type13<...,false>` 使用以下类型，展开说明如下：

```cpp
using Row13 = cutlass::layout::RowMajor;
using Epi13 = cutlass::epilogue::thread::LinearCombination<
    float, 1, float, float>;

using Op = cutlass::gemm::device::Gemm<
    float, Row13,                      // A 元素类型与布局
    float, Row13,                      // B 元素类型与布局
    float, Row13,                      // C/D 元素类型与布局
    float,                             // 累加类型
    cutlass::arch::OpClassSimt,         // SIMT 运算
    cutlass::arch::Sm80,                // 架构标签
    cutlass::gemm::GemmShape<BM,BN,8>,  // block tile
    cutlass::gemm::GemmShape<WM,WN,8>,  // warp tile
    cutlass::gemm::GemmShape<1,1,1>,    // 标量指令形状
    Epi13,                             // alpha/beta 收尾处理
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2,                                 // pipeline stages
    1, 1                               // A、B 元素对齐要求
>;
```

| 类型或参数 | 意义 |
|---|---|
| `layout::RowMajor` | 按行存储矩阵，不需要交换 A、B 来适配列主序 |
| `GemmShape<BM,BN,8>` | 一个 block 负责 BM×BN 的输出 tile，K tile 深度为 8 |
| `GemmShape<WM,WN,8>` | 一个 warp 的逻辑计算 tile；WM/WN 不是每线程的 TM/TN |
| `GemmShape<1,1,1>` | 该 SIMT 配置的标量乘加指令形状 |
| `LinearCombination<float,1,float,float>` | float 输出，每次处理一个输出元素，float 累加与 epilogue 计算类型 |
| `GemmIdentityThreadblockSwizzle<>` | 负责输出 tile 与 grid 的映射，不是共享内存 bank swizzle |
| `2` | 普通 GEMM 显式指定双 stage 主循环配置 |
| `1,1` | 输入迭代器的元素对齐要求，不表示整个 block 只加载一个元素 |

普通与 Split-K 类型的后续模板默认项不应混淆：普通路径显式指定上述尾部参数；Split-K 路径只显式传到 Epi13，其余使用本地库的默认值。

## 6. 定义 Split-K 类型

`Type13<...,true>` 将主机端类替换为：

```cpp
cutlass::gemm::device::GemmSplitKParallel<
    float, Row13, float, Row13, float, Row13, float,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<BM,BN,8>,
    cutlass::gemm::GemmShape<WM,WN,8>,
    cutlass::gemm::GemmShape<1,1,1>,
    Epi13
>;
```

将 K 划分为多个分片，各任务先计算部分乘积 P_s，再合并：

$$P_s=A[:,K_s]B[K_s,:],\qquad D=\alpha\sum_s P_s+\beta C$$

部分结果需要 workspace。归约及 alpha/beta 应用由 CUTLASS 完成，本项目没有自行编写主要归约 kernel。

## 7. 预编译候选与运行时选择

`create13()` 根据 id 选择模板实例，并根据 `parts>1` 选择 Split-K，否则选择普通 GEMM。

| id | BM×BN：block tile | WM×WN：warp tile |
|---:|---:|---:|
| 0 | 128×128 | 32×64 |
| 1 | 128×64 | 32×32 |
| 2 | 64×128 | 32×32 |
| 3 | 64×64 | 32×32 |
| 4 | 32×64 | 16×32 |
| 5 | 64×32 | 32×16 |
| 6 | 32×32 | 16×16 |
| 7 | 128×256 | 32×64 |

这些实现一起编译进程序；运行时只是选择哪个版本，不会重新编译，也不会动态改变某个模板实例的 BM/BN。

## 8. 构造 Op::Arguments：矩阵地址、跨度和标量

`Runner13` 构造函数中的参数对象：

```cpp
typename Op::Arguments args(
    {M,N,K},
    {A,std::max(1,K)},
    {B,std::max(1,N)},
    {C,std::max(1,N)},   // 输入 C
    {C,std::max(1,N)},   // 输出 D，与 C 共用地址
    {1.f,0.f},          // 初始 alpha、beta
    parts
);
```

`{指针,跨度}` 创建矩阵引用。行主序跨度以元素为单位，不是字节：A 每行 K 个 float，B/C/D 每行 N 个 float。这里假定矩阵连续存放；若是带间隔的子矩阵，实际行跨度可能不同，不能直接照搬 K/N。

`std::max(1,...)` 避免零维度时使用零跨度，并不会将逻辑尺寸改为 1。

`parts` 表示 K 分片数量，不是 BK，也不是 kernel9 中的 chunk 分片长度。

## 9. 检查参数：can_implement

```cpp
cs(op.can_implement(args));
```

CUTLASS 接口：`Op::can_implement(args)`，返回 `cutlass::Status`。本项目的 `cs()` 检查是否为 `cutlass::Status::kSuccess`，否则使用 `cutlassGetStatusString()` 形成异常信息。

注意：检查严格程度取决于具体算子。当前 Split-K 通用实现中的该函数直接返回成功，行主序包装层会转发到其底层实现，因此不能依赖它验证所有错误输入，更不能把它当成数值正确性验证。

## 10. 查询和分配工作区：get_workspace_size

```cpp
size_t bytes = op.get_workspace_size(args);
if (bytes) ck(cudaMalloc(&workspace, bytes));
```

- `Op::get_workspace_size(args)`：CUTLASS 接口，返回所需字节数。
- `cudaMalloc`：CUDA Runtime 接口，不是 CUTLASS 函数。

Split-K 的工作区保存各 K 分片的部分输出。当前底层实现按 `sizeof(累加类型) × M × N × grid_shape.k()` 查询空间；应调用接口获取实际需求，而非在封装外自行假定大小。行主序包装层可能转换底层参数，但 M×N 元素总数不变。

对象析构时调用 `cudaFree(workspace)`，由本项目释放内存。

## 11. 初始化：initialize

```cpp
cs(op.initialize(args, workspace));
```

CUTLASS 接口：`Op::initialize()`。

它把用户参数组织成内部 kernel 所需的参数，例如矩阵引用、tile/grid 描述、工作区地址和 epilogue 参数。Split-K 还准备归约参数。它不是编译操作，也不是完整矩阵乘法。

当前封装初始化后固定使用原来的尺寸和指针；不能仅更换外部变量就让该对象处理新的 A/B/C。若更改矩阵地址或问题尺寸，需要重新准备参数和必要的工作区。

## 12. 执行：operator() 与 run

测试驱动调用：

```cpp
auto op = choose13(M,N,K,da.p,db.p,dc.p,dr.p,h);
auto custom = [&](float alpha,float beta) {
    if (op) op->run(alpha,beta);
};
```

这里 `op->run(alpha,beta)` 是本项目 `Runner13` 的虚函数接口；其内部执行：

```cpp
cs(op());
```

内层 `op` 是 CUTLASS 对象，`op()` 调用重载的 `operator()`，最终转入 CUTLASS `run()`，启动 GPU kernel。二者名称相似，但对象层次不同。

启动通常是异步的。返回成功不代表 GPU 计算已经全部结束；测试通过 CUDA event、同步和结果拷贝等待并检查后续执行结果。

## 13. 普通 GEMM 在 GPU 内部的计算流程

例如配置 2：block tile=64×128，warp tile=32×32，BK=8。

1. block 被分配一个输出 tile。
2. 主循环加载 A 的 64×8 与 B 的 8×128 输入 tile。
3. 利用共享内存和寄存器进行分层复用。
4. warp/线程在寄存器中累加输出。
5. 沿 K 前进并循环到该输出区域的乘积完成。
6. epilogue 应用 alpha/beta，并按库实现的写回布局存入 D。

以 M=N=K=1024 为例，逻辑输出 tile 数为 `(1024/64) × (1024/128)=128`。实际布局映射和启动细节由 CUTLASS 管理，不能据此假设 block 的执行顺序。

## 14. Split-K 内部具体调用

本地源码：`cutlass/include/cutlass/gemm/device/gemm_splitk_parallel.h`。

其行主序包装层将参数转换后转发到 `UnderlyingOperator`；底层 `run()` 依次启动：

```cpp
Kernel<GemmKernel><<<grid,block,smem_size,stream>>>(gemm_params_);
Kernel<ReductionKernel><<<grid,block,0,stream>>>(reduction_params_);
```

第一步计算各分片部分结果，第二步将 workspace 中的部分结果归约，并使用输入 C、alpha/beta 生成 D。两个启动位于同一 stream，按依赖顺序执行。库还使用 `cudaGetLastError()` 检查启动错误；必要时使用 `cudaFuncSetAttribute()` 配置较大的动态共享内存。

调用者只调用一次 `op()`，但底层可以启动多个 kernel。不能把一次库调用等同于一次 CUDA kernel 启动。

实际配置示例：

```csv
512,8,500000,5,256
```

含义为 block tile=64×32、warp tile=32×16，将 K 拆为 256 份。输出逻辑 tile 为 8 个，再沿 K 增加部分计算任务，使 GPU 获得更多并行工作。具体 K 分片边界由 CUTLASS 决定，不应直接假定每段精确等于 K/256。

## 15. 修改 alpha/beta 与 epilogue

当前实现：

```cpp
if (alpha != last_alpha || beta != last_beta) {
    args.epilogue = {alpha,beta};
    cs(op.initialize(args,workspace));
    last_alpha = alpha;
    last_beta = beta;
}
cs(op());
```

`args.epilogue` 设置 `LinearCombination` 所需标量。普通 GEMM 在收尾阶段使用它；Split-K 在最终归约输出阶段使用它，避免每个 K 分片都重复加一次 beta·C。

本封装使用 `initialize()` 更新参数，没有调用 CUTLASS 的 `update()`。相同 alpha/beta 的重复调用直接复用初始化状态。

## 16. choose13 的配置选择方法

### 16.1 正式执行：按精确尺寸查表

未设置 `CUTLASS13_TUNE` 时读取 `cutlass_plan.csv`：

```text
M,N,K,id,parts
```

例如：

```csv
1024,1024,1024,2,1
2048,2048,2048,7,1
512,8,500000,5,256
```

找不到完全匹配的尺寸会报错，不会自动预测相近尺寸的最优配置。M=0 或 N=0 时返回空算子，测试驱动跳过执行。

### 16.2 调优执行：筛选候选、实测、保存

设置 `CUTLASS13_TUNE` 后：

1. 使用 `cublasSgemm()` 计算 alpha=1、beta=0 的参考输出。此函数属于 cuBLAS，不属于 CUTLASS。
2. 默认分片数候选为 `{1}`。
3. 若 `K>=512 && (N<=128 || M<=256)`，使用 `{1,4,16}`。
4. 若 `K>=16384`，覆盖为 `{64,128,256}`，本分支没有保留 parts=1。
5. 遍历 8 个配置；若 `N<=16`，只尝试编号 3、5、6。
6. `create13()` 创建算子，`trial13()` 预热并进行初步计时。
7. 自定义 `validate13` kernel 检查与参考输出的差异，容差为 `0.002+0.0002*abs(reference)`。
8. 取初步最快的最多 3 个数值有效候选，分别重复计时 3 批，比较中位数。
9. 将选择结果追加到 `cutlass_plan.csv`，并返回对应算子。

这是本项目实现的自动调优，不是调用 CUTLASS 内置的万能最优算法选择函数。候选范围有限，也受计时噪声影响，不保证全局最优。调优筛选使用一组 alpha/beta，正式测试还检查其他标量组合和 CPU 双精度参考样本。

配置表采用追加方式，正式读取遇到首条匹配就返回；若重复调优，不能假定文件末尾的新记录自动覆盖旧记录，应核对配置表。

## 17. 接口归属速查

| 名称 | 归属 | 用途 |
|---|---|---|
| `device::Gemm` | CUTLASS 类型 | 普通 GEMM 主机接口 |
| `device::GemmSplitKParallel` | CUTLASS 类型 | Split-K 乘积和归约接口 |
| `Op::Arguments` | CUTLASS 类型 | 运算参数 |
| `layout::RowMajor` | CUTLASS 类型 | 行主序布局 |
| `GemmShape` | CUTLASS 类型 | tile/指令形状 |
| `LinearCombination` | CUTLASS 类型 | alpha/beta 收尾运算 |
| `can_implement()` | CUTLASS 方法 | 实现可执行性接口 |
| `get_workspace_size()` | CUTLASS 方法 | 查询工作区 |
| `initialize()` | CUTLASS 方法 | 准备内部参数 |
| `operator()()` / 内部 `run()` | CUTLASS 方法 | 启动计算 |
| `cutlassGetStatusString()` | CUTLASS 函数 | 状态文字 |
| `cudaMalloc/cudaFree/cudaEvent*` | CUDA Runtime | 内存和计时 |
| `cublasSgemm()` | cuBLAS | 测试参考与对照 |
| `choose13/create13/Runner13` | 本项目 | 选型、封装和调用 |
| `validate13` | 本项目 CUDA kernel | 调优数值检查 |

## 18. 性能统计范围与阅读入口

正式稳态性能排除数据分配、传输、配置搜索及初始化；包括 CUTLASS 运行接口，以及 Split-K 的乘积和归约。因此不代表首次调用的端到端耗时。修改 alpha/beta 会触发重新初始化，是否包含该成本应按具体计时区间判断。

推荐按以下顺序阅读本地源码：

1. `cutlass_gemm13.cuh`：先看 create13 和 Runner13，再看 choose13。
2. `cutlass/include/cutlass/gemm/device/gemm.h`：普通 GEMM 主机接口。
3. `cutlass/include/cutlass/gemm/device/gemm_splitk_parallel.h`：Split-K 参数、工作区及两阶段启动。
4. 顺着各设备类中的 `GemmKernel`、`ReductionKernel` 类型继续进入库内部实现。

官方参考：

- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
- [CUTLASS 源码](https://github.com/NVIDIA/cutlass)
- [基础 GEMM 示例](https://github.com/NVIDIA/cutlass/tree/main/examples/00_basic_gemm)
- [Split-K 示例](https://github.com/NVIDIA/cutlass/tree/main/examples/06_splitK_gemm)

本文描述的是当前 Kernel13 的具体配置和调用路径，不代表 CUTLASS 的全部能力，也不代表 cuBLAS 的内部源码实现。
