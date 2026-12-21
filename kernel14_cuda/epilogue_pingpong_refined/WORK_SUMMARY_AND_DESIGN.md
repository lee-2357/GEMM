# Kernel 14 SGEMM 优化与融合工作全景说明文档

> **目标硬件**：NVIDIA GeForce RTX 5060 Laptop GPU（Blackwell SM 12.0，26 SM，每 SM 65,536 个 32-bit registers / 1,536 最大 threads / 100 KB SMEM，每 CTA 99 KB opt-in SMEM，32 MB L2 Cache）  
> **工具链与基线**：CUDA 13.5（`nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a`）· 官方纯 FP32 `cuBLAS`（`CUBLAS_PEDANTIC_MATH`）  
> **实现约束**：纯 CUDA C++ + 内联 PTX 实现，**零 CUTLASS / CuTe 头文件依赖**。

---

## 一、整体工作脉络与演进全景

整个 `kernel14_cuda` 系列工作围绕 **“在纯 CUDA C++ FP32 SGEMM 上逼近并超越 cuBLAS”** 展开，经历了从基础 SIMT 内核构建、CUTLASS 两大高级架构落地、四象限微架构根因剖析、单点修复与内核融合，到自适应后端调度与方阵验证的完整工程闭环：

```mermaid
flowchart TD
    S0["0. 基础版 Kernel 14 (gemm.cuh)<br/>复用 Kernel13 8 组几何 + 3 组窄 Tile<br/>静态启发式 select_plan + cp.async 双缓冲"]
    S1["1. SIMT 主循环四项优化 (combined_optimizations)<br/>Register Double Buffer + A ColMajor ld.shared.v4<br/>+ RowMajorInterleaved<2> Lane 映射 + 2D Swizzle"]
    S2["2. 引入 CUTLASS 两大高级机制 (epilogue_and_pingpong)<br/>① SMEM 无冲突向量化 Epilogue (STG.128 + reduce_vec4)<br/>② 3-WG Warp-Specialized Persistent Ping-Pong (mbarrier + setmaxnreg)"]
    S3["3. 深度剖析与控制变量验证 (epilogue_pingpong_analysis)<br/>171 形状四象限分析 + 6 组独立微基准<br/>定位占用率崩塌、持久化慢块、32MB L2 悬崖三大根因"]
    S4["4. 针对性修复与多级融合 (epilogue_pingpong_refined)<br/>Method 1~4 独立实现 → fused_wspp / fused_epi_wspp<br/>→ fused_all (Adaptive Backend Selection)"]
    S5["5. CUTLASS Profiler 方阵评测 (cutlass_profiler_square_bench)<br/>11 维方阵验证：fused_epi_wspp 达 110.62% cuBLAS<br/>4096³ 突破 10 TFLOP/s；暴露中小方阵 Meta-Selector 盲区"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

### 本目录（`epilogue_pingpong_refined/`）代码版本清单

| 类别 | 文件名 | 核心定位 |
| --- | --- | --- |
| **原始基础组** | `gemm.cuh` | `combined_optimizations` 组合基线（标量直写 Epilogue + 同步双缓冲） |
| **原始基础组** | `gemm_epilogue.cuh` | 初版单独 Epilogue（存在非 256 线程 Tile 占用率暴跌与窄/非对齐无效中转问题） |
| **原始基础组** | `gemm_ws_pingpong.cuh` | 初版单独 WS Persistent Ping-Pong（存在右边界/M=35 慢块与 `GroupM=4` L2 悬崖） |
| **原始基础组** | `gemm_epilogue_ws_pingpong.cuh` | 初版 Epilogue + WS Ping-Pong 联合版 |
| **单方法修复 1** | `gemm_m1_epi_occ_bypass.cuh` | **Method 1**：逐 Tile 精确 `min_blocks` 恢复占用率 + 编译期 `UseEpi` 智能旁路 + 饱和 `reduce_vec4` |
| **单方法修复 2** | `gemm_m2_wspp_nostraggler.cuh` | **Method 2**：保留单分支热路径 + 边界内解耦 `a_in`/`b_in` + `#pragma unroll` 消除持久化慢块 |
| **单方法修复 3** | `gemm_m3_wspp_swizzle8.cuh` | **Method 3**：`64×128` 大 Tile 采用 `GroupM = 8`（512 行 Swizzle），消除 32 MB L2 溢出回退 |
| **单方法修复 4** | `gemm_m4_meta_orig.cuh` | **Method 4**：第一代 Meta-Selector（仅在原始 4 核间做物理规则分派，隔离纯调度收益） |
| **内核级融合 A** | `gemm_fused_wspp.cuh` | **Method 2 + Method 3 + 饱和 `reduce_vec4`**（保持 73.6 KB 低 SMEM，留更多 L1 Cache） |
| **内核级融合 B** | `gemm_fused_epi_wspp.cuh` | **Method 1 旁路 + Method 2 + Method 3**（单核全融合：异步流水线 + 重叠向量化 Epilogue） |
| **全量融合版** | `gemm_fused_all.cuh` | **Method 1 + 2 + 3 + 4**：进阶版 Adaptive Backend Selection（调度 3 大修复后端） |

---

## 二、核心架构工作拆解

### 2.1 第一阶段：纯 CUDA C++ 落地 CUTLASS Epilogue 与 WS Persistent Ping-Pong

在 `epilogue_and_pingpong/` 中完成了两大架构的纯 CUDA C++ 移植与底层调优（详见 `../epilogue_and_pingpong/DEBUGGING_AND_TUNING_LOG.md`）：

1. **SIMT 向量化 Epilogue（`gemm_epilogue.cuh`）**：
   - **零额外 SMEM 复用**：直接复用主循环的共享内存缓冲，不增加动态 SMEM 占用。
   - **无 Bank Conflict 行填充**：`epi_stride = BN + epi_pad`（`BN % 32 == 0` 时填充 `16` floats，对齐 CUTLASS `4 * kElementsPerAccess`），消除 `RowMajorInterleaved<2>` 在 128-bit `STS.128`/`LDS.128` 时的 Bank Conflict。
   - **时间分片 + `acc2smem` 编译期递归分发**：外层切片循环使用 `#pragma unroll 1` 防止指令与寄存器膨胀，内部通过 `store_accum_slice_dispatch<S, Iter, MaxIter>` 将 `accum[i_base + g][j]` 的下标还原为编译期常量，**根治动态索引把 `accum[8][8]` 赶进 256B Local Memory 栈帧的经典 CUDA 陷阱**。
   - **`SourceNeeded (beta != 0)` 模板拆分 & `reduce_vec4`**：隔离读写 `C` 路径，对齐场景合并发射 `STG.128`，Split-K 归约同步支持 `float4` 向量化。

2. **Warp-Specialized Persistent Ping-Pong（`gemm_ws_pingpong.cuh` & `gemm_epilogue_ws_pingpong.cuh`）**：
   - **3 WarpGroup 角色分离（384 threads/CTA）**：`WG0`（128 threads）专职 Producer 异步搬运，`WG1` 和 `WG2`（各 128 threads）作为两个独立 Consumer 交替计算相邻 M-tile（共享 L2 中的矩阵 B）。
   - **SM 12.0 硬件 `mbarrier` 双环形流水线**：
     - 排查并修复了 `cp.async.mbarrier.arrive`（不带 `.noinc`）的净计数为 0 语义，正确初始化 `mbar_init(bar, 128)` + `fence.mbarrier_init.release.cluster`。
     - 主循环全程 **0 次 `__syncthreads()`**，Producer 提前 `lead = Stages` 个 K-tile 启动 Consumer 0 并交替喂送 `Pipe0`/`Pipe1`，稳态保持 8 个活跃计算 warp 满载 SM 12.0 全部 4 个 Warp Scheduler。
   - **Epilogue 与 Main-loop 真正硬件并发重叠**：联合版在 SMEM 中为 Epilogue 分配独立缓冲 `epi_smem`（不与主循环 union），通过 `EpilogueOrderBarrier` 串联两 Consumer 进入 Epilogue 的顺序，并在 Epilogue 内用硬件 **Named Barrier**（`bar.sync 1, 128`）只同步当前 Consumer WG，不阻塞 Producer 与另一 Consumer。
   - **SASS 级微架构排坑（吞吐拉升 2.34×）**：
     - 通过 `cuobjdump -sass` 与 `clock64()` 周期剖析，发现早期 `producer_stage_a` 边读 `float4` 边转置导致编译器复用目标寄存器 `R24`、每条 `LDG.128` 串行死等 ~300 周期；改为先批量并行发射 `float4 vals[iters]` 的 `LDG.128` 再统一转置写 SMEM（`producer_stage_a_fast4`），微基准 `2048³` 直接从 `4,489.9` 暴涨至 `10,501.7 GFLOPS`。
     - 拆解 `vector_a` 与 `vector_b` 快路径，使 `N % 4 != 0`（如 `N = 7133, 7435`）时矩阵 A 仍能走 `fast4`、矩阵 B 走全展开无谓词 `fast1`，`2048×7133×2048` 单点提速 **+78%**。

---

### 2.2 核心微架构专题：Register Reallocation、`CtasPerSm` 与 Spill 排查

#### 1. `CtasPerSm` 的双档策略（只有 `1` 和 `2`）

在 `gemm_fused_epi_wspp.cuh`（及全部 WS Ping-Pong 变体）中，`CtasPerSm` 只有 `1` 和 `2` 两种取值，只在两处生效：`__launch_bounds__(384, S::ctas_per_sm)` 和持久化网格上限 `max_ctas = SM数 * S::ctas_per_sm`。两种取值绑定了完全不同的资源策略：

| 维度 | `CtasPerSm = 1`（大 Tile / 计算密集策略） | `CtasPerSm = 2`（小/窄/扁 Tile / 高占用隐藏延迟策略） |
| --- | --- | --- |
| **对应 Tile ID** | `0, 1, 2, 3, 7` | `4, 5, 6, 8, 9, 10` |
| **Consumer Tile 尺寸** | `64×128`、`128×64`、`64×64` | `32×64`、`64×32`、`32×32`、`32×8`、`32×16`、`64×16` |
| **每管道级数 (`StagesPerPipe`)** | **3 级**（双管道共 6 级） | **2 级**（双管道共 4 级，压缩 SMEM） |
| **Register 配额 (`Prod / Cons`)** | **`72 / 168`**（单 CTA 占 52,224 ≤ 65,536） | **`64 / 88`**（2 CTA 共占 61,440 ≤ 65,536） |
| **动态 SMEM / CTA** | `59.6 KB ~ 91.6 KB` | `22.1 KB ~ 46.1 KB`（2 CTA ≤ 92.2 KB ≤ 100 KB） |
| **每 SM 并发度** | 1 CTA = 384 threads（8 计算 warp + 4 Producer warp） | 2 CTA = 768 threads（16 计算 warp + 8 Producer warp） |
| **策略目标** | 更深流水线 + 更多寄存器 + 大 Tile 吃满计算与复用 | 牺牲流水线深度与单线程寄存器，换取 **2× 驻留并发** 隐藏访存延迟 |

> **为什么没有 `CtasPerSm >= 3`？**  
> 每 CTA 固定 384 线程，若设 `3 CTA/SM`（1,152 线程），SM 12.0 的 65,536 寄存器均分到每线程仅剩 **56 regs**，Producer 与 Consumer 均会严重 spill，且多数小 Tile 的 SMEM × 3 也会超过 100 KB/SM。

#### 2. Register Reallocation 参数 `(72, 168)` 与 `(64, 88)` 的确定过程

硬约束：**每 SM 总寄存器 = 65,536**、**每 CTA = 128 Producer + 256 Consumer（384 线程）**、`setmaxnreg` 粒度为 **8 的倍数**，目标为 **全 11 组 Tile 0 spill**。

1. **大 Tile（`CtasPerSm = 1`）→ `(72, 168)`**：
   - **Consumer = `168`**：静态均分上限 $\lfloor 65536 / 384 \rfloor = 170 \to$ 按 8 对齐为 **`168`**。大 Tile 从 v1 的 `128×128`（128 累加器爆栈）改为 v2 的 `64×128`/`128×64`（64 累加器）后，Consumer 实际仅需约 `110~130` regs，给 `168` 已完全饱和 0 spill；由于 SMEM 已达 `91.6 KB / 99 KB` 无法再放大 Tile，把 Producer 省下的寄存器继续加给 Consumer（理论上可到 `216`）不会带来收益，因此直接保持 `168`。
   - **Producer = `72`**：v2 初期照搬 CUTLASS TMA 经验写了 `setmaxnreg.dec 40`，导致纯 CUDA SIMT Producer（需用寄存器暂存多组 `float4` 并转置矩阵 A，外加双管道指针与 `WorkDesc`）爆出 `240~1,068 B` spill；先将 Producer 重写为单调用点（Single-Call-Site）交错循环（PTX 缩小 5 倍），再将配额放宽至 **`72`**，实现 0 spill 且支撑后续并行提升 `LDG.128`。
   - **预算验算**：$128 \times 72 + 256 \times 168 = 52,224 \le 65,536$。

2. **小/窄 Tile（`CtasPerSm = 2`）→ `(64, 88)`**：
   - 2 CTA 共 768 线程，静态均分基准为 $\lfloor 65536 / 768 \rfloor = 85.3 \to$ **`80`** regs/thread。
   - Producer 从 `80` 降至 **`64`**（小 Tile 搬运轻量，64 够用不 spill），省出 $128 \times 16 = 2,048$ 个寄存器平分给 256 个 Consumer，每人 `+8` 抬升至 **`88`**，满足小 Tile 0 spill。
   - **预算验算**：$2 \times (128 \times 64 + 256 \times 88) = 61,440 \le 65,536$。

#### 3. Consumer `main-loop` 驻留寄存器变量清单（大 Tile `64×128` 为例）

- **数组核心占用**：
  - 累加器 `float accum[RM][RN]`（`8×8`）：**64 regs**
  - 寄存器双缓冲 `float a_fragments[2][RM]` + `float b_fragments[2][RN]`（`2×8 + 2×8`）：**32 regs**
- **标量控制、地址与跨 `main-loop` 保留变量**（编译器会将其中 warp 一致变量放入 SM 12.0 的 Uniform Register `UR`，并将 SMEM 指针优化为 32-bit offset）：

| 类别 | 变量名 | C++ 类型 | 理论 32-bit register 数 | 说明 |
| --- | --- | --- | ---: | --- |
| main-loop 步进 | `step` | `unsigned` | 1 | 当前 K-tile iteration 步数 |
| main-loop 步进 | `k_steps` | `unsigned` | 1 | 当前 work 的 K 方向总步数 |
| main-loop 状态 | `cons_state.stage`（含 `slot`） | `int` | 1 | 当前读取的 pipeline stage slot |
| main-loop 状态 | `cons_state.phase` | `uint32_t` | 1 | `mbarrier` 的 parity phase |
| main-loop 地址 | `as_slot`、`bs_slot` | `const float*` | 各 1~2 | 当前 stage 的 A/B SMEM base address |
| main-loop 地址 | `address` | `unsigned` | 1（临时） | `ld.shared` 的 32-bit SMEM offset |
| barrier 等待 | `addr`、`ticks` | `uint32_t` | 各 1（临时） | `mbar_wait` 的临时参数 |
| pipeline 基址 | `my_pipe` | `float*` | 1~2 | 当前 Consumer 的 SMEM pipeline base address |
| pipeline barrier | `my_full`、`my_empty` | `uint64_t*` | 各 1~2 | 当前 Consumer 的 full/empty mbarrier 数组指针 |
| thread 坐标 | `r0`、`c0` | `int` | 各 1 | thread 负责 sub-tile 在 Tile 内的起始 row/col |
| 跨 main-loop 保留 | `wg_tid` | `int` | 1 | WarpGroup 内 thread ID（Epilogue 用） |
| 跨 main-loop 保留 | `epi_smem` | `float*` | 1~2 | Epilogue SMEM base address |
| 跨 main-loop 保留 | `epi_order.bars` | `uint64_t*` | 1~2 | Epilogue order barrier 指针 |
| 跨 main-loop 保留 | `epi_order.group_id` | `int` | 1 | Consumer group ID（0 或 1） |
| 跨 main-loop 保留 | `epi_order.phase` | `uint32_t` | 1 | Epilogue order barrier 的 phase |
| 跨 main-loop 保留 | `local_idx` | `unsigned` | 1 | persistent loop 本地 work 索引 |
| 跨 main-loop 保留 | `work_id`、`total_work` | `size_t` | 各 2 | 当前 work ID 与总 work 数（64-bit） |
| 跨 main-loop 保留 | `k_tiles` | `unsigned` | 1 | K 方向总 tile 数 |
| 跨 main-loop 保留 | `paired` | `bool` | 1（或 predicate） | 是否启用 paired scheduling |

> **省寄存器细节**：`decode_work()` 被刻意推迟到 `consumer_mainloop` 结束之后再调用（`gemm_fused_epi_wspp.cuh` L733），避免 `WorkDesc` 的 7 个字段在主循环内白占寄存器。

#### 4. Spill 排查三步工作流（CUDA Toolkit 原生工具）

| 步骤 | 命令 / 工具 | 排查目标 |
| --- | --- | --- |
| **1. 发现 Spill** | `nvcc --ptxas-options=-v` | 检查每个 kernel 的 `Used registers`、`stack frame`、`spill stores / loads` |
| **2. 定位归属** | `nvcc -ptx` 搜索 `.local` / `.reg` / `setmaxnreg` | 区分是数组动态下标溢栈（`.local`），还是 Producer/Consumer 某分支超配额 |
| **3. 机器码终验** | `cuobjdump -sass` | 核实热点循环为 **`0 LDL / 0 STL`**（零 Local Memory 访问指令），并确认原生 `USETMAXREG`、`SYNCS`、`LDGSTS`、`LDS.128`、`FFMA .reuse` 生成 |

---

### 2.3 第二阶段：四象限根因诊断与四项精准修复（`epilogue_pingpong_analysis` → `epilogue_pingpong_refined`）

初版全量 171 形状 DeepBench 实测后，发现单独 Epilogue 和单独 WS Ping-Pong 均未能全量单调超越基线，反而分化为四个象限（见 `../EPILOGUE_AND_PINGPONG_REGIME_ANALYSIS.md`）。通过 `../epilogue_pingpong_analysis/` 中 6 组受控微基准（硬件占用率查询、L1/SMEM 挤压隔离、L2 悬崖验证、波次扫描、Split-K 协同拆解、右边界慢块隔离），精准锁定三大代码/微架构根因并逐一实现修复与融合：

1. **Method 1 — Epilogue 占用率修复 + 编译期智能旁路（`gemm_m1_epi_occ_bypass.cuh`）**：
   - **根因**：初版 `__launch_bounds__(S::threads, S::threads == 256 ? 2 : 1)` 对所有 128 线程小 Tile（Tile 4/5/8/9/10）放开寄存器上限，导致驻留 CTA/SM 暴跌 **25%~50%**；同时 `BN < 32` 或 `N % 4 != 0` 无法发射 `STG.128` 却强行走 SMEM 往返与双屏障。
   - **修复**：逐 Tile 精确配置 `S::min_blocks`（Tile 4/8→5、Tile 5→4、Tile 9→6、Tile 10→3）100% 恢复基线占用率；引入编译期模板 `UseEpi = (S::N >= 32) && vector_c` 在窄/非对齐场景零开销直写寄存器；仅当输出向量块数足以打满 26 SM 时启用 `reduce_vec4`。
   - **效果**：DeepBench 全量几何平均从 `97.76%` 暴涨至 **`102.07%`（+4.31 pp）**，单核反超基线和 cuBLAS。

2. **Method 2 — 消除持久化边界慢块（`gemm_m2_wspp_nostraggler.cuh`）**：
   - **根因**：`N = 700, 1500, 3000, 6000`（`N % 128 != 0`）以及 `M = 35`（`M % 32 != 0`）使边界块的 `interior == false`，迫使 `producer_stage_b` 跌入 `#pragma unroll 1` 慢路径，且连累未越界的矩阵 A 无法走 `fast4`；在静态持久化调度下形成 2~3× 的长尾慢块“木桶效应”。
   - **修复**：保留 `if (a_in && b_in)` 单分支内部热路径（零额外分支开销），仅在 `else` 边界分支内将 `a_in` 与 `b_in` 解耦，并将边界 `producer_stage_b` 改为 `#pragma unroll`。
   - **效果**：DeepBench 全量从 `95.57%` 升至 **`99.23%`（+3.66 pp）**，右边界敏感区（Tile 0/2 共 49 形状）从 `95.56%` 飙升至 **`101.27%`**。

3. **Method 3 — 512 行 L2 Swizzle 修复 32 MB L2 悬崖（`gemm_m3_wspp_swizzle8.cuh`）**：
   - **根因**：WS Ping-Pong 受 99 KB SMEM 约束将大 Tile 改为 `64×128`，沿用 `GroupM = 4` 后同列仅覆盖 `256` 行（基线 `128×256` 覆盖 `512` 行），导致 `M ≥ 4608, N ≥ 24000` 且 `sizeof(A) > 32 MB` 溢出 L2 时 DRAM 重读翻倍。
   - **修复**：对 `64×128` 大 Tile（Tile 0 & Tile 7）将 `GroupM` 提升至 **`8`**（`8 × 64 = 512` 行），恢复等价的矩阵 B L2 复用高度。
   - **效果**：8 个超大 L2 溢出矩阵从 `85.25%` 升至 **`87.18%`**（全组最高），`4096³` 方阵单点暴涨 **+816.3 GFLOPS（+8.9%）**。

4. **内核级全融合（`gemm_fused_wspp.cuh` & `gemm_fused_epi_wspp.cuh`）**：
   - `gemm_fused_wspp.cuh` 融合 Method 2 + 3 + 饱和 `reduce_vec4`。
   - `gemm_fused_epi_wspp.cuh` 融合 Method 1 智能旁路（非对齐/Tile 8 自动省去 `epi_smem` 降回 73.6 KB）+ Method 2 + Method 3：DeepBench 超过 cuBLAS 形状数达 **`87/171`（全组第一）**，大型计算密集 Tile 7 达 **`93.15%`（全组第一）**，方阵测试达 **`110.62%`（全组第一）**。

---

### 2.4 第三阶段：两层自适应选择体系（Tile Selection + Backend Selection）

#### 第一层：Adaptive Tile Selection（`select_plan(m, n, k)`）

- **制定来源**：复用 Kernel 13（CUTLASS）的 8 组几何形状（Tile `0~7`）+ 针对 DeepBench 瘦长/超深 K 矩阵补充 3 组窄 N 专用 Tile（Tile `8~10`，`BK=32`），采用**静态启发式规则**（未做在线 autotuning，但保留 `-Plan` CSV 外部覆盖接口），实际分片数经 `effective_parts()` 按 `ceil(K / BK)` 上限保护。
- **规则优先级**：
  1. 极小矩阵 / `K ≤ 8` / 退化向量 → `Tile -1`（Direct kernel，`parts=1`）
  2. `N ≤ 8, K ≥ 256` → `Tile 8` (`32×8, BK=32`)，`parts = (K ≥ 16384 ? 256 : 8)`
  3. `N ≤ 16, K ≥ 256` → 超深 `K ≥ 16384` 用 `Tile 9` (`32×16, parts=128`)，否则 `Tile 10` (`64×16, parts = m<4096 ? 8 : 4`)
  4. 中小/窄/扁矩形 → `Tile 5` (`N≤32`)、`Tile 4` (`M≤64`)、`Tile 1` (`N≤64`)、`Tile 6` (`M,N≤256`)、`Tile 2` (`M≤256||N≤256`)，深 K（`≥512/1024`）拆 `parts=4`
  5. 大型计算密集 (`M,N ≥ 1536, K ≥ 512`) → `Tile 7`（基线 `128×256` / Ping-Pong `64×128`，`parts=1`）
  6. 其余常规中/宽矩阵 → `Tile 0`（基线 `128×128` / Ping-Pong `64×128`，`parts=1`）

#### 第二层：Adaptive Backend Selection（Meta-Selector 四阶段完整演进历程）

1. **阶段 1 — 四象限理论推导（`EPILOGUE_AND_PINGPONG_REGIME_ANALYSIS.md`）**：基于 171 形状实测与 6 组微基准提出零开销物理规则分派设想，测算单靠调度即可将全量效率推至 `102.84%`（Oracle 上限 `104.25%`）。
2. **阶段 2 — 初代独立验证 `m4_meta_orig`（`gemm_m4_meta_orig.cuh`）**：在未修改的原始 4 核间用 `select_kernel_kind()` 分派（含避开原版 Tile 4/8/9 掉占用、Tile 7 `sizeof(A) > 32MB` L2 悬崖的兜底规则），实测 DeepBench 全量直接从 `95.00%~98.77%` 飙升至 **`102.64%`**。
3. **阶段 3 — 融合升级版 `fused_all`（`gemm_fused_all.cuh`）**：在 Method 1/2/3 修复底层内核后，用 `select_backend()` 精简升级为调度 3 大修复后端：
   - **极扁/极窄/超深 K（Tile `-1/4/8/9`）** → `EpiOpt`（保持 `5~6 CTA/SM` 无 Producer 税）
   - **大型计算密集（Tile `7`）** → 移除旧 L2 悬崖特判；`vec_c && K ≤ 1536` 派 `FusedEpiWsPingPong`（吃重叠写回），深 `K > 1536` 或非对齐派 `FusedWsPingPong`（73.6 KB SMEM 留更大 L1）
   - **常规中/宽矩阵（Tile `0`）** → 默认 `EpiOpt`（`2 CTA/SM = 16` 计算 warp）；仅当 `vec_c && K ≤ 512 && w_work > 500` 派 `FusedEpiWsPingPong`
   - **中等/窄对齐 Split-K（Tile `1/2/5/10`）** → 按 `M, K` 规模在 `EpiOpt`、`FusedEpiWsPingPong`、`FusedWsPingPong` 间分流
   - 实测在 DeepBench 全量达到全场最高 **`102.65%`**（训练集 **`106.66%`**，击败原版基线 **`129/171`**）。
4. **阶段 4 — 方阵验证发现的新盲区（`CUTLASS_PROFILER_SQUARE_REPORT.md`）**：
   - 在 CUTLASS Profiler 方阵基准上暴露出 `Tile 0` 的 `w_work ≤ 500` 规则对中小方阵（`N = 264, 512, 520, 1024, 1032`）不友好：`128×128` 的 `EpiOpt` 仅产生 `9~81` 个 CTA 导致欠饱和，落后于 `64×128` 的 `fused_epi_wspp`（中大方阵 `82.79%` vs `97.78%`）。
   - **已明确的下一步升级方案（待合入）**：在 `select_backend` 的 `Tile 0` 规则中补充欠饱和判据——当 `ceil(M/128) * ceil(N/128) < 2 * SM_count`（无法填满 52 个双波次槽位）或为近似方阵 `M, N ∈ [256, 1536]` 时改派 `FusedEpiWsPingPong`。

---

## 三、全量实验成果总览

### 3.1 DeepBench 171 形状对比（同轮交错评测，几何平均 `% cuBLAS`）

| 规模分组 | 形状数 | `orig_base` | `orig_epi` | `orig_wspp` | `orig_both` | `m1_epi_occ` | `m2_nostrag` | `m3_swiz8` | `m4_meta` | `fused_wspp` | `fused_epi_wspp` | **`fused_all`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DeepBench 全部** | 171 | 98.77% | 97.76% | 95.57% | 95.00% | 102.07% | 99.23% | 95.35% | 102.64% | 99.52% | 99.59% | **102.65%** |
| DeepBench 训练 | 83 | 102.98% | 102.03% | 101.42% | 100.26% | 104.98% | 102.91% | 102.02% | 106.05% | 104.03% | 103.91% | **106.66%** |
| 大型计算密集 (Tile 7) | 34 | 86.44% | 87.09% | 91.64% | 90.45% | 87.46% | 92.17% | 91.91% | 90.27% | 92.37% | **93.15%** | 91.51% |
| 超大 L2 溢出 (`M≥4608, N≥24000`) | 8 | 86.63% | 84.60% | 85.25% | 84.96% | 85.79% | 85.11% | **87.18%** | 86.16% | 86.65% | 86.94% | 86.53% |
| 宽对齐 (`N>256, N%4==0`) | 90 | 91.15% | 94.11% | 92.41% | 92.52% | 95.81% | 96.27% | 91.82% | 96.54% | 96.08% | **96.68%** | 95.98% |
| 短 K (`K≤512`) | 16 | 80.95% | 83.68% | 81.05% | 81.42% | 85.78% | 83.59% | 79.86% | 84.75% | 84.35% | **86.02%** | 85.22% |
| **超越 cuBLAS 形状数** | 171 | 61 | 78 | 73 | 75 | 83 | 81 | 71 | 85 | 86 | **87** | 82 |
| **超越 `orig_base` 形状数** | 171 | — | 86 | 83 | 74 | 116 | 96 | 86 | 126 | 102 | 107 | **129** |

### 3.2 CUTLASS Profiler 11 维方阵对比（`56 ~ 8192`，含自动 L2 驱逐）

| 实现名称 | 全 11 维 GM | 中大 8 维 GM (`256~8192`) | 大尺寸 6 维 GM (`512~8192`) | 非 2 的幂 6 维 GM | `4096³` GFLOPS (`%cuBLAS`) | 超越 cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k14_original` | 96.45% | 80.78% | 73.62% | 108.91% | 8,074.4 (77.6%) | 4/11 |
| `k14_combined` | 96.88% | 79.99% | 77.68% | 107.09% | 9,083.5 (87.3%) | 4/11 |
| `k14_m1_epi_occ` | 97.44% | 82.24% | 79.47% | 110.27% | 8,846.3 (85.0%) | 4/11 |
| `k14_fused_wspp` | 110.57% | 95.06% | 89.18% | 131.61% | 9,920.8 (95.4%) | 5/11 |
| **`k14_fused_epi_wspp`** | **110.62%** | **97.78%** | **91.97%** | **131.83%** | **10,001.9 (96.2%)** | **7/11** |
| `k14_fused_all` | 100.58% | 82.79% | 81.74% | 115.30% | 9,843.1 (94.6%) | 4/11 |

### 3.3 正确性与编译质量验证
- **零 Spill 达标**：全部 WS Ping-Pong 系核函数在 11 组 Tile 上均为 **`0 bytes stack frame / 0 bytes spill stores / 0 bytes spill loads`**（大 Tile 精准 168 regs、小 Tile 精准 80 regs 静态上限 + `setmaxnreg 64/88`）。
- **100% 数值通过**：DeepBench 全量 **171 形状 × 12 实现 = 2,052 条记录 0 FAIL**；全 11 组 Tile 对齐/非对齐 + Split-K `parts∈{1,2}` + 3 组 `(alpha, beta)` 烟雾校验 **528/528 PASS**。

---

## 四、关联资料快速导航

- **底层 PTX 排坑、Register Reallocation 调参 & SASS 剖析实录**：`../epilogue_and_pingpong/DEBUGGING_AND_TUNING_LOG.md`
- **四象限机理分析报告**：`../EPILOGUE_AND_PINGPONG_REGIME_ANALYSIS.md`
- **6 组独立假设验证微基准与日志**：`../epilogue_pingpong_analysis/README.md`
- **12 实现 DeepBench 全量逐形状数据报告**：`OPTIMIZATION_COMPARISON_REPORT.md`
- **CUTLASS Profiler 11 维方阵评测报告**：`../cutlass_profiler_square_bench/CUTLASS_PROFILER_SQUARE_REPORT.md`
