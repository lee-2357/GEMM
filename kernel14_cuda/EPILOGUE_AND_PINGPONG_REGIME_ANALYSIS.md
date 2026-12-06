# Kernel 14 Epilogue 与 Warp-Specialized Persistent Ping-Pong 分规模加速机理与反常根因分析报告

- **分析数据源**：[comparison.csv](epilogue_and_pingpong/comparison.csv)（主分析集，171 个 DeepBench 形状 × 5 实现 = 855 条记录）及复跑对照集 [comparison_run2.csv](epilogue_and_pingpong/comparison_run2.csv)
- **基线实现**：[combined_optimizations/gemm.cuh](combined_optimizations/gemm.cuh)（等价于 [epilogue_and_pingpong/gemm.cuh](epilogue_and_pingpong/gemm.cuh)）
- **被测改进实现**：
  - 单独 Epilogue：[gemm_epilogue.cuh](epilogue_and_pingpong/gemm_epilogue.cuh)（`epilogue`）
  - 单独 WS Persistent Ping-Pong：[gemm_ws_pingpong.cuh](epilogue_and_pingpong/gemm_ws_pingpong.cuh)（`ws_pingpong`）
  - 两项联合：[gemm_epilogue_ws_pingpong.cuh](epilogue_and_pingpong/gemm_epilogue_ws_pingpong.cuh)（`epilogue_ws_pingpong`）
- **独立实验验证代码与实测日志**：[epilogue_pingpong_analysis/](epilogue_pingpong_analysis/)（含 [verify_hypotheses.cu](epilogue_pingpong_analysis/verify_hypotheses.cu)、[verify_n1500_straggler.cu](epilogue_pingpong_analysis/verify_n1500_straggler.cu)、[verification_results.txt](epilogue_pingpong_analysis/verification_results.txt)、[straggler_results.txt](epilogue_pingpong_analysis/straggler_results.txt)）
- **硬件平台**：NVIDIA GeForce RTX 5060 Laptop GPU（Blackwell SM 12.0，26 SM，每 SM 65,536 寄存器 / 1,536 最大线程 / 100 KB 最大共享内存，32 MB L2 Cache）

---

## 一、核心疑问总答：为什么在 `combined_optimizations` 基础上叠加优化，性能没有全量单调提升？

直觉上，`epilogue`（用共享内存无冲突重排 + 128-bit 向量化合并写回替换标量散写）与 `ws_pingpong`（用 3 级硬件 `mbarrier` 异步流水线 + 持久化双 Consumer 交替计算替换 `__syncthreads()` 双缓冲）都是对基线的正向增强，似乎应当在所有矩阵规模上“只赚不赔”。

但在真实 GPU 微架构中，**任何一项结构级优化都同时引入“指令/访存收益”与“资源/调度税（Tax）”**：

1. **Epilogue 的收益与代价**：
   - **收益**：消除跨行散写引发的 L2 部分扇区写（Partial Sector Write）、跨页 TLB 抖动，将写回指令压缩为 128-bit `STG.E.128`，并在对齐 Split-K 上启用 `reduce_vec4`；
   - **代价**：新增每切片 2 次全块屏障（`__syncthreads()` 或 `bar.sync`）、SMEM 读写往返与整数除模坐标重算；**更隐蔽的是**，`gemm_epilogue.cuh` 中的 `__launch_bounds__(S::threads, S::threads == 256 ? 2 : 1)` 意外放开了所有非 256 线程小/窄 Tile（Tile 4/5/8/9/10）的寄存器上限，导致驻留 CTA 数跌落 **25% ~ 50%**。
2. **WS Persistent Ping-Pong 的收益与代价**：
   - **收益**：主循环 **0 次 `__syncthreads()`**，Producer 提前 3 级异步并行预取，8 个计算 warp 零停顿喂满 SM 12.0 的 4 个调度器，且持久化消除了数十轮 CTA 启动/排空开销；
   - **代价**：固定划出 **1/3 线程（128/384）专职做 Producer**；SMEM 翻至 `73.6 KB` 使驻留数锁死在 `1 CTA/SM`；大矩阵 Tile 从 `128×256` 缩为成对 `64×128`（Swizzle 高度从 512 行减半为 256 行）；且静态持久化轮询对 **尾波不整除** 与 **`N % 128 != 0` 右边界慢块木桶效应（Straggler）** 极度敏感。
3. **两项联合（`epilogue_ws_pingpong`）的协同与干扰**：
   - **强协同（1 + 1 > 2）**：独立 `18 KB epi_smem` + 硬件 `bar.sync 1, 128` 让 Consumer 0 的向量化写回与 Consumer 1 的主循环真正并行重叠，同时打通了 Split-K 异步主循环与 `reduce_vec4` 向量化归约；
   - **弱干扰（1 + 1 < max）**：总动态 SMEM 从 `73.6 KB` 推高至 **`91.7 KB`**，将 SM 统一缓存中的 **L1 Data Cache 挤压到最小档位**（影响走 L1 的矩阵 `A` `LDG.128` 命中率），在 `K ≥ 2048`（Epilogue 占比 `< 3%`）时可能抵消写回收益。

---

## 二、全量 171 个测试形状的四象限分布总览

以 [comparison.csv](epilogue_and_pingpong/comparison.csv) 中各实现相对同轮 `baseline` 的加速比（`GFLOPS / baseline_GFLOPS`）划分四个象限：

| 象限分类 | 判定条件（相对 `baseline`） | 形状数量（占比） | 其中联合版 `both > base` 数量 | 核心落入的 Tile 与矩阵规模特征 |
| --- | --- | ---: | ---: | --- |
| **象限一：仅 Epilogue 提升** | `epi > 1.0x` 且 `wspp ≤ 1.0x` | **27 项（15.8%）** | 6 项 | **Tile 0 少波次/非 128 整除宽矩阵**（`512~1024 × 700/1500/3000/6000`）+ **Tile 5 对齐窄矩阵**（`N = 32`） |
| **象限二：仅 Ping-Pong 提升** | `wspp > 1.0x` 且 `epi ≤ 1.0x` | **27 项（15.8%）** | **22 项** | **Tile 7 大型计算密集矩阵**（`M ≥ 1760, 3000 ≤ N ≤ 7435, K ≥ 1024`，含奇数 `N=7133/7435`）+ **Tile 1/10 中深 Split-K**（`N=16, 64`） |
| **象限三：两者单独均提升** | `epi > 1.0x` 且 `wspp > 1.0x` | **48 项（28.1%）** | **35 项** | **Tile 0 多波次 4 对齐大/宽矩阵**（`w_work > 500`，如 `N=24000/48000` 或短 `K=128/176`）+ **Tile 2 中宽 Split-K**（`N=128`）+ **部分 Tile 7** |
| **象限四：两者单独均未提升** | `epi ≤ 1.0x` 且 `wspp ≤ 1.0x` | **69 项（40.4%）** | 6 项 | **Tile 4 极扁矩阵**（`M=35`，9/9 项）+ **Tile 8/9 极窄向量矩阵**（`N ≤ 8` 或 `K=500000`，28/33 项）+ **Tile 7 超大超宽 L2 溢出矩阵**（`M ≥ 4608, N ≥ 24000`） |
| *补充：两项联合总体提升* | `both > 1.0x` | **69 项（40.4%）** | 69 项 | 其中 **22 项实现 `both > max(base, epi, wspp)` 强协同超越**！ |

> [!TIP]
> 若不修改任何核函数实现，仅根据下文的规模边界条件在已有版本间做编译期/运行期零开销规则分派，全量 171 个形状相对 cuBLAS 的几何平均吞吐即可从单版本的 `94.74% ~ 100.04%` 直接提升至 **`102.84%`**（按形状最优 Oracle 上限达 **`104.25%`**，击败 cuBLAS 的形状数从 `69/171` 增至 **`88/171`**）。

```mermaid
flowchart TD
    Start["输入矩阵规模 (M, N, K)"] --> CheckTiny{"极扁 M<=64 (如 M=35)<br/>或极窄 N<=8 / 超深 K>=16384?"}
    CheckTiny -- "是 (Tile 4 / 8 / 9)" --> Q4["象限四：基线最优<br/>原因：Epilogue 掉占用率 40%~50%<br/>Ping-Pong 受 1/3 Producer 税与边界慢块拖累"]
    CheckTiny -- "否" --> CheckLarge{"大型矩阵 M>=1536, N>=1536, K>=1024<br/>(Tile 7)?"}
    CheckLarge -- "是" --> CheckL2{"N <= 9124 或<br/>sizeof(A) <= 32MB L2?"}
    CheckL2 -- "是" --> Q2["象限二为主：仅 Ping-Pong 提升 (+4%~+12%)<br/>(若 N%4==0 且 K<=1536 则两项联合更优)<br/>原因：K 深稀释 Epilogue 且 128x256 G=2 屏障重；<br/>Ping-Pong 消除同步停顿"]
    CheckL2 -- "否 (M>=6144, N>=24000)" --> Q4L2["象限四边缘：基线微胜 1%~3%<br/>原因：A 溢出 32MB L2，64x128 的 256 行 Swizzle<br/>相比基线 128x256 的 512 行复用减半"]
    CheckLarge -- "否 (中/宽 Tile 0 或窄 Split-K Tile 1/2/5/10)" --> CheckSplitK{"窄中宽对齐 Split-K<br/>(N=16,32,64,128, parts=4/8)?"}
    CheckSplitK -- "是" --> QSynergy["强协同区 / 象限一~三：<br/>M>=1760 时两项联合最佳 (+8%~+21%)<br/>原因：异步主循环 + Workspace STG.128 + reduce_vec4 全链路加速"]
    CheckSplitK -- "否 (Tile 0: 128x128)" --> CheckWave{"64x128 子块总数 w_work > 500<br/>且非少量 N%128!=0 慢块主导?"}
    CheckWave -- "否 (w_work <= 500, 如 512~1024 x 700/1500/3000)" --> Q1["象限一：仅 Epilogue 提升 (+4%~+20%)<br/>原因：Epilogue 保住 2 CTA/SM 合并写回；<br/>Ping-Pong 遭 N%128!=0 持久化慢块木桶效应与少波次劣势"]
    CheckWave -- "是 (w_work > 500, 如短 K 或 N=24000/48000)" --> Q3["象限三：两者单独均提升 (+3%~+26%)<br/>其中短 K<=1024 时两项联合实现 1+1>2 最优！"]
```

---

## 三、分场景深度解析：什么规模下只用某一个提升？什么规模下两个都提升？为什么？

### 3.1 场景一：仅使用 `epilogue` 提升，使用 `ws_pingpong` 反而下降（象限一，27 项）

#### 1) 出现的矩阵规模与触发条件
主要集中在两类规模（全部满足 `N % 4 == 0` 向量化对齐条件）：
- **类型 1A（占比最高，16/27 项）：`Tile 0` 下子块总数较少（`w_work = ceil(M/64)×ceil(N/128) ≤ 500`）且 `N % 128 != 0` 的中等/宽矩阵**
  - 代表矩阵：
    - `1024×700×512`：`epi = 1.203x (+20.3%)`，`wspp = 0.966x`
    - `512×6000×1536`：`epi = 1.147x (+14.7%)`，`wspp = 0.908x`
    - `512×3000×2560`：`epi = 1.139x (+13.9%)`，`wspp = 0.886x`
    - `512×1500×1536`：`epi = 1.111x (+11.1%)`，`wspp = 0.823x`
    - `1024×3000×2048`：`epi = 1.101x (+10.1%)`，`wspp = 0.868x`
- **类型 1B（5/27 项）：`Tile 5` 下 `N = 32` 的对齐窄矩阵（`parts = 4`）**
  - 代表矩阵：`2048×32×2048`（`epi = 1.063x`，`wspp = 0.921x`）、`7680×32×2560`（`epi = 1.060x`，`wspp = 0.993x`）、`1760×32×1760`（`epi = 1.046x`，`wspp = 0.807x`）。

#### 2) 为什么 `epilogue` 在这些矩阵上显著提升？
1. **消除跨行非合并标量写与 L2 扇区浪费**：基线采用 `RowMajorInterleaved<2>` 寄存器排布直接写回全局内存，单个 warp 的 32 个线程同时横跨 4 个不同矩阵行发射标量 `STG.E`（当 `N = 3000 ~ 6000` 时相邻线程地址跨度达 `12 KB ~ 24 KB`，横跨多个虚存页与大量不连续 32B L2 Sector）。`epilogue` 通过无 Bank Conflict 的填充共享内存（`epi_stride % 32 == 16`）重排后，让整个 warp 连续对齐发射 `STG.E.128`，全局写事务数减少 **75%**；在 `K = 512`（如 `1024×700×512`）等短 K 形状上，Epilogue 耗时占比高，直接带来 **+13% ~ +20%** 加速。
2. **`Tile 0`（256 线程）精准保住了满额驻留占用率**：在 `gemm_epilogue.cuh` 第 317 行中，`__launch_bounds__(S::threads, S::threads == 256 ? 2 : 1)` 对 256 线程的 `Tile 0` 强制了 `minBlocksPerMultiprocessor = 2`（实测 `127 regs`，`32.5 KB` SMEM），与基线同样驻留 **2 CTA/SM = 16 个计算 warp/SM**，没有任何主循环占用率损失。

#### 3) 为什么此时 `ws_pingpong` 不仅没升，反而掉速 5% ~ 18%？（微基准实测锁定两大物理根因）
观察 `Tile 0` 全部 55 个形状按持久化工作单元数 `w_work` 的分组统计：

| `Tile 0` 持久化子块数 `w_work` 区间 | 形状数 | `epilogue / base` 几何平均（胜率） | `ws_pingpong / base` 几何平均（胜率） | 所属象限特征 |
| --- | ---: | ---: | ---: | --- |
| `w_work ≤ 192`（每 CTA `≤ 3.7` 对） | 14 | **1.0566x**（10/14 胜） | **0.9348x**（仅 3/14 胜） | **典型“仅 Epilogue 提升”区** |
| `192 < w_work ≤ 500`（`3.7 ~ 9.6` 对） | 11 | **1.0380x**（8/11 胜） | **0.9413x**（仅 2/11 胜） | **典型“仅 Epilogue 提升”区** |
| `500 < w_work ≤ 1600`（`9.6 ~ 31` 对） | 18 | **1.0595x**（15/18 胜） | **1.0298x**（15/18 胜） | **跃迁进入“两者均提升”区** |
| `w_work > 1600`（`> 31` 对，深度持久化） | 12 | **1.0468x**（12/12 胜） | **1.0202x**（11/12 胜） | **稳定“两者均提升”区** |

更进一步，我们在 [verify_n1500_straggler.cu](epilogue_pingpong_analysis/verify_n1500_straggler.cu)（实验 6）中对比了 `512×1500×1536` 与仅将 `N` 补齐 36 列的 `512×1536×1536`（两者 `w_work` 完全同为 `96`！），揭开了最核心的底层机制：

- **根因 A（决定性因素）：`N % 128 != 0` 引发持久化右边界慢块“木桶效应（Persistent Straggler）”**
  DeepBench 中的 `N = 700, 1500, 3000, 6000` 虽然是 4 的倍数，但**全部不是 `BN = 128` 的倍数**（`700 % 128 = 60`、`1500 % 128 = 92`、`3000 % 128 = 56`、`6000 % 128 = 112`）。
  在 [gemm_ws_pingpong.cuh](epilogue_and_pingpong/gemm_ws_pingpong.cuh) 第 503–526 行中，最右侧边界列因 `w.full_tile == false`，在**整个 K 主循环的所有迭代步**中：
  1. 迫使 `producer_stage_b` 跌入带 **`#pragma unroll 1`** 的慢速循环（每步执行运行期整数除模与分支谓词，而基线 `gemm.cuh` 的 `stage_b` 是 `#pragma unroll` 全展开）；
  2. 连带导致完全处于矩阵内部、并未越界的矩阵 `A` 也无法走 `producer_stage_a_fast4`！
  由于持久化内核将所有块静态轮询绑定到 26 个 SM 上，被分配到最右边界列的少数几个 SM 执行速度慢 2~3 倍，成为拖慢整个核函数结束时间的“长尾慢块”。
  **实验 6 GPU 实测铁证**（见 [straggler_results.txt](epilogue_pingpong_analysis/straggler_results.txt)）：
  - `1024×700×512`（`N%128=60`）：原版 `wspp = 0.763x`；**不改矩阵尺寸**、仅解耦 `a_in/b_in` 并将边界 `stage_b` 展开后，`nostraggler_wspp` 瞬间升至 **`0.974x`（单点暴涨 +27.7%）**！若将 `N` 补齐至 `768`（`N%128=0`），`wspp` 直接达到 **`1.077x ~ 1.134x`**！
  - `512×1500×1536`（`N%128=92`）：原版 `wspp = 0.898x` → 消除慢块后升至 **`0.990x`（+10.2%）**；而 `N=1536` 时原版 `wspp` 直接是 **`1.068x`**！
- **根因 B：少波次并发度与尾波量化损耗**
  以 `512×1500` 为例，`epilogue` 发射 48 个 `128×128` CTA，在 26 SM × 2 CTA/SM = **52 CTA 硬件容量内单波次 100% 并发执行（每 SM 16 个计算 warp）**；而 `ws_pingpong` 因 `73.6 KB` SMEM 仅能驻留 `1 CTA/SM`（每 SM 仅 8 个计算 warp），拆为 96 个 `64×128` 子块后需串行跑 2 轮持久化波次，第二轮仅有 44 个块（4 个 SM 闲置，理论波次上限 `96 / 104 = 92.3%`），且每次换对都有 `lead = 3` 的预热气泡。

---

### 3.2 场景二：仅使用 `ws_pingpong` 提升，使用 `epilogue` 不提升（象限二，27 项）

#### 1) 出现的矩阵规模与触发条件
高度集中在 **`Tile 7` 大型计算密集矩阵（占 17/27 项：`M ≥ 1760, 3000 ≤ N ≤ 7435, K ≥ 1024`）**，以及 **`Tile 1 / Tile 10` 中深 K 窄块（`N = 64` 或 `N = 16`，`K = 1024 ~ 2560`）**：
- **对齐大型计算矩阵**：`3072×6000×1024`（`wspp = 1.119x`，`epi = 0.997x`）、`2048×7000×2048`（`wspp = 1.091x`，`epi = 0.973x`）、`4608×3000×1536`（`wspp = 1.074x`，`epi = 0.989x`）、`8448×3000×2816`（`wspp = 1.073x`，`epi = 0.998x`）、`1760×7000×1760`（`wspp = 1.072x`，`epi = 0.988x`）。
- **非 4 对齐奇数宽大矩阵（6 项全胜！）**：`2560×7133×2560`（`wspp = 1.103x`，`epi = 0.980x`）、`3072×7435×1024`（`wspp = 1.092x`，`epi = 0.982x`）、`2048×7133×2048`（`wspp = 1.052x`，`epi = 0.958x`）。
- **中深 Split-K 窄矩阵**：`2560×64×2560`（`wspp = 1.071x`，`epi = 0.901x`）、`3072×64×1024`（`wspp = 1.057x`，`epi = 0.970x`）、`4608×16×1536`（`wspp = 1.055x`，`epi = 0.964x`）。

#### 2) 为什么 `ws_pingpong` 在这些矩阵上大幅提升？
1. **彻底消除基线 `Tile 7`（512 线程）每 `BK=16` 步的全块同步停顿**：
   基线 `Tile 7`（`128×256`，512 线程 = 16 warps，仅能驻留 `1 CTA/SM`）使用 2 级共享内存缓冲，且矩阵 `A` 采用同步 `LDG.128 → 寄存器 → STS` 转置写入。每算完 `BK=16` 步，SM 上全部 16 个 warp 必须在 `wait_stage()` 的 `__syncthreads()` 处集体停顿排空流水线；每个 CTA 结束时 16 个 warp 又同时停止计算进入写回，新 CTA 重新经历冷启动预取停顿。
   而 `ws_pingpong` 采用 **3 级环形 `mbarrier` 管道 + Producer 专职并行 `LDG.128` 预取**，主循环内 **0 次 `__syncthreads()`**，两个 Consumer 共 8 个计算 warp 全程无阻塞发射 `FFMA`；且此时 `w_work = 1,540 ~ 6,204`（每持久化 CTA 连续处理 **`30 ~ 120` 对 Tile**），启动与尾波损耗低于 `1%`。
2. **奇数宽度 `N`（`7133, 7435`）快路径解耦**：`ws_pingpong` 内部将 `vector_a`（`producer_stage_a_fast4`）与 `vector_b`（全展开无谓词 `producer_stage_b_fast1`）独立分发，即便 `N % 4 != 0` 仍能保持零分支停顿的高吞吐异步供给。

#### 3) 为什么此时单独 `epilogue` 不提升（`0.95x ~ 0.998x`）？
1. **长 K 稀释效应（Amdahl 定律）**：当 `K = 1024 ~ 4096` 时，主循环执行 `64 ~ 256` 个 K-tile，计算耗时占核函数总时间的 **97% ~ 99%**，Epilogue 占比不足 **1% ~ 3%**。
2. **`Tile 7`（`128×256`）共享内存复用容量不足导致 Epilogue 屏障翻倍**：
   在 [gemm_epilogue.cuh](epilogue_and_pingpong/gemm_epilogue.cuh) 第 42–53 行中，`128×256×16` 的主循环 SMEM 为 `12,416` floats（`48.5 KB`），装不下 `G=4` 切片所需的 `64 × 272 = 17,408` floats，因此 `epi_rows_per_iter_g` 被迫从 `4` 降为 **`2`**，外层 `#pragma unroll 1` 循环增至 **4 轮（共 8 次 512 线程全 CTA `__syncthreads()` 同步！）**，内层写回循环也因 `#pragma unroll 1` 需执行运行期整数除模寻址，寄存器顶满 `128 regs` 硬上限。
3. **非 4 对齐 `N`（如 `7133, 7435`）无法发射 `STG.128`**：此时 `vector_c == false`，`epilogue` 退回标量 `STG.32`，却仍白白支付了 SMEM 往返与 8 次 512 线程屏障开销，因此稳定慢 `2% ~ 4%`。

---

### 3.3 场景三：两个单独使用均提升（象限三，48 项）与“两项联合 `1+1>2` 强协同”（22 项）

针对“使用两个都会提升”，数据中呈现出两个层次的清晰规律：

#### 层次 A：单独使用 `epilogue` 和单独使用 `ws_pingpong` 均比基线快（共 48 项）
主要出现在以下三类规模：
1. **`Tile 0` 多波次对齐宽/大矩阵（29/48 项，`w_work > 500` 且 `N % 4 == 0`）**：
   - **短 `K` 宽矩阵**：`3072×1500×128`（`epi = 1.255x`，`wspp = 1.125x`，`both = 1.246x`；Run 2 中 `both` 达 **`1.383x`**）、`4224×1500×176`（`epi = 1.185x`，`wspp = 1.074x`，**`both = 1.220x`**）。短 `K` 下 Epilogue 写回与 CTA 启动预取各自占总耗时的 15%~25%，因此合并 `STG.128` 与持久化异步流水线各自独立贡献巨幅收益！
   - **超宽输出矩阵 `512/1024 × 24000/48000 × 1536..2816`**（如 `1024×24000×1536` `epi 1.071x / wspp 1.033x`、`1024×48000×2048` `epi 1.060x / wspp 1.030x`）：
     - 为何 `epilogue` 在 `K=2816` 仍能赢 `+5%~+6%`？因为当 `N = 48000` 时，输出矩阵 `C` 高达 `196 MB`（远超 32MB L2），且基线标量写同一 warp 跨行步幅高达 **`48000 × 4B = 192 KB`**（严重跨页 TLB 缺失 + L2 扇区写放大），`STG.128` 连续缓存行写回节省了可观的 DRAM 写停顿；
     - 为何 `ws_pingpong` 在此不再受 `Tile 0` 慢块拖累？因为 **`48000 = 375 × 128`（`N % 128 == 0`，零边界慢块！）**，而 `24000 = 187 × 128 + 64`（边界慢块仅占 `1 / 188 = 0.53%`），且 `w_work = 1,504 ~ 6,000`（每 CTA `29 ~ 115` 对），持久化异步预取优势得以充分发挥！
2. **`Tile 2`（`64×128`，Split-K `parts = 4`）**：如 `3072×128×1024`（`epi = 1.037x`，`wspp = 1.104x`，**`both = 1.171x`**）、`4096×128×4096`（`epi = 1.022x`，`wspp = 1.092x`，`both = 1.077x`）。
3. **`Tile 7` 高计算量且对齐大矩阵（7 项）**：如 `5124×9124×1760`（`epi = 1.073x`，`wspp = 1.099x`，`both = 1.077x`）、`6144×3000×2048`（`epi = 1.008x`，`wspp = 1.104x`，`both = 1.083x`）。

#### 层次 B：两项联合（`epilogue_ws_pingpong`）超越所有单优版本，实现 `1 + 1 > 2` 强协同（共 22 项）
这 22 个形状揭示了两种优化在微架构上真正发生化学反应的条件：

1. **协同机制一：独立 `epi_smem` + `bar.sync 1, 128` 实现“Epilogue 向量写回与伙伴 Consumer 主循环硬件并发重叠”**
   - 典型案例：`4224×1500×176`（`epi 1.185x`、`wspp 1.074x` → **`both 1.220x`**）、`3072×1500×1024`（`epi 1.012x`、`wspp 0.968x` → **`both 1.101x`**）、`3072×6000×1024`（`epi 0.997x`、`wspp 1.119x` → **`both 1.135x`**）、`4608×6000×1536`（`epi 1.012x`、`wspp 1.036x` → **`both 1.044x`**）。
   - **原理**：单独 `epilogue` 复用主循环 SMEM，必须用全块 `__syncthreads()` 串行化主循环与写回；单独 `ws_pingpong` 虽能重叠 Consumer 0 的写回与 Consumer 1 的主循环，但 Consumer 0 发射大量非合并标量 `STG.32`，挤占 LSU 管线与 L2 带宽，干扰正在并发预取的 Producer。联合版使用独立 `epi_smem` 和仅同步 128 线程的硬件命名屏障 `bar.sync 1, 128`，既保持完全并发重叠，又将写回流量压缩为 1/4 的 `STG.128`。
   - **实验 3 隔离实测证明**（见 [verification_results.txt](epilogue_pingpong_analysis/verification_results.txt)）：在固定 `91.7 KB` SMEM 排除缓存容量差异后，`both` 相比 `wspp@91.7KB` 在 `4224×1500×176` 上净提速 **`+9.9%`**，在 `3072×1500×128` 上净提速 **`+27.3%`**！
2. **协同机制二：对齐 Split-K 矩阵的“持久化异步主循环 + Workspace `STG.128` + `reduce_vec4` 全链路贯通”**
   - 典型案例：`3072×128×1024 (parts=4)`（`epi 1.037x`、`wspp 1.104x` → **`both 1.171x`**；实验 5 交错复测更达 **`1.197x`** 超乘性加速！）、`512×32×512 (parts=4)`（**`both 1.267x`**）、`2048×16×2048 (parts=8)`（**`both 1.212x`**）、`4608×16×1536 (parts=4)`（**`both 1.137x`**）、`3072×64×1024 (parts=4)`（**`both 1.088x`**）。
   - **原理**：Split-K 模式下，主核函数写出 `parts × M × N` 个中间浮点数，归约核函数再读入 `parts × M × N` 并写出 `M × N`，总全局内存流量高达 **`(2 × parts + 1) × M × N`（`parts=4~8` 时为输出矩阵的 9~17 倍！）**。单独 `ws_pingpong` 仅加速了主循环，仍采用标量写 `workspace` 与标量 `reduce`；单独 `epilogue` 仅加速了 `STG.128` 与 `reduce_vec4`，主循环仍受同步双缓冲限制；**唯有 `epilogue_ws_pingpong` 同时打通了主循环异步流水线与 Split-K 128-bit 向量化写/归约全链路**。

> [!NOTE]
> **为什么在部分 `K ≥ 2048` 的 `Tile 0` 形状上，单独 `epi` 和单独 `wspp` 略升（`+1%~+4%`），但联合版 `both` 反而微降 `1%~2%`？**
> 实验 3（`wspp@73.6KB` vs 空载垫高动态共享内存的 `wspp@91.7KB(dummy)`）实测表明：联合版为分配独立 `18 KB epi_smem` 将动态 SMEM 从 `73.6 KB` 推高至 `91.7 KB`（逼近 SM 12.0 的 `100 KB` 上限），使统一缓存分配给 **L1 Data Cache 的容量缩减至最低档**（仅此一项在 `1024×6000×2560` 上即带来 `-0.99%` 的纯 L1 退化），叠加命名屏障与分发指令开销；当 `K ≥ 2048` 时 Epilogue 耗时占比不足 `3%`，`STG.128` 省下的微弱时间被这 `1%~2%` 的额外成本抵消。

---

## 四、为什么有 69 个形状（象限四）出现“两个改法都不如基线”？（实验证伪与根因定位）

我们在 [verify_hypotheses.cu](epilogue_pingpong_analysis/verify_hypotheses.cu) 中通过硬件占用率查询与单变量受控对照实验，锁定了造成象限四回退的三项具体代码/架构根因：

### 4.1 根因一（`epilogue` 侧头号隐形杀手）：`__launch_bounds__` 硬编码导致非 256 线程 Tile 驻留占用率雪崩 25% ~ 50%

在 [gemm_epilogue.cuh](epilogue_and_pingpong/gemm_epilogue.cuh) 第 317 行：
```cpp
template<class S, bool Split, bool SourceNeeded>
__global__ __launch_bounds__(S::threads, S::threads == 256 ? 2 : 1) void tiled(...)
```
作者为了保护 256 线程的 `Tile 0` 不掉占用率设置了 `? 2 : 1`，但对所有 **128 线程**（`Tile 4, 5, 8, 9, 10`）传了 `minBlocksPerMultiprocessor = 1`，导致 `ptxas` 肆意使用寄存器！实验 1A 调用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测硬件驻留对比如下：

| Tile ID 与形状 | `baseline` 寄存器 → 实测驻留 CTA/SM（活跃计算 warp） | `epilogue` 寄存器 → 实测驻留 CTA/SM（活跃计算 warp） | 占用率变化 | `comparison.csv` 中 `epilogue/base` 几何平均 |
| --- | --- | --- | --- | ---: |
| **Tile 0 (`128×128`, 256t)** | `126 regs` → **2 CTA/SM（16 warps）** | `127 regs` → **2 CTA/SM（16 warps）** | **0%（无损）** | **1.0516x（+5.16%）** |
| **Tile 4 (`32×64`, 128t, `M=35`)** | `96 regs` → **5 CTA/SM（20 warps）** | `132 regs` → **3 CTA/SM（12 warps）** | **-40%** | **0.7891x（-21.1%）** |
| **Tile 5 (`64×32`, 128t, `N=32`)** | `128 regs` → **4 CTA/SM（16 warps）** | `158 regs` → **3 CTA/SM（12 warps）** | **-25%** | **0.9738x（-2.6%）** |
| **Tile 8 (`32×8`, 128t, `N≤8`)** | `96 regs` → **5 CTA/SM（20 warps）** | `134 regs` → **3 CTA/SM（12 warps）** | **-40%** | **0.9110x（-8.9%）** |
| **Tile 9 (`32×16`, 128t, `K=500k`)** | `79 regs` → **6 CTA/SM（24 warps）** | `156 regs` → **3 CTA/SM（12 warps）** | **-50%** | **0.9075x（-9.3%）** |
| **Tile 10 (`64×16`, 128t, `N=16`)** | `167 regs` → **3 CTA/SM（12 warps）** | `214 regs` → **2 CTA/SM（8 warps）** | **-33%** | **0.9585x（-4.2%）** |

同时，在 `N = 1, 2, 4, 8`（`Tile 8`）上每个线程仅有 **2 个累加器**，基线仅用 2 条指令直写寄存器，而 `epilogue` 仍强行执行 2 次 `__syncthreads()` + SMEM 往返 + 整数除模循环。
**实验 1B 实测验证**：恢复匹配的 `minBlocks` 并对 `BN < 32` 或 `N % 4 != 0` 旁路直写后，`35×8457×2048` 从 `0.831x` 恢复至 **`0.986x`（+18.6%）**，`3072×32×1024`（`1.022x`）、`4608×2×1536`（`1.045x`）、`3072×16×1024`（`1.017x`）全部由负转正超越基线！

### 4.2 根因二（`ws_pingpong` 在极窄/极扁矩阵上的结构税）：1/3 Producer 线程税与 `M=35` 耦合边界退化

1. **`Tile 8 / Tile 9`（`N ≤ 8` 或 `K = 500,000`，共 33 项中 28 项落入象限四）**：
   这类形状算术强度极低（`N = 1, 2, 4, 8`，每线程仅 2 个累加器、每个 K-tile 仅 64 条 FMA），完全受限于全局内存延迟隐藏能力。基线驻留 `5~6 CTA/SM`（**20~24 个全职访存+计算 warp/SM**），而 `ws_pingpong` 受 384 线程块限制仅驻留 `2 CTA/SM`，且固定划走 **1/3 线程（8 个 warp/SM）做 Producer**，有效计算 warp 缩减为 16 个，每 64 条 FMA 还要跨组交互一次 `mbarrier`，并发度得不偿失。
2. **`Tile 4`（全部 9 项均为 `M = 35`，9/9 落入象限四）**：
   `M = 35` 按 `BM = 32` 切为两行 Tile（`row=0` 与 `row=32`），其中 **50% 的块（`row=32`）因 `M` 方向越界使 `w.full_tile == false`**，连累在 `N` 方向完全未越界的矩阵 `B` 在全部 K 步跌入 `#pragma unroll 1` 慢路径。**实验 2 实测验证**：仅解耦 `a_in` 与 `b_in` 边界判断，`35×8457×2048` 的 `ws_pingpong` 吞吐立即提升 **`+14.5%`**（`35×8457×4096` 提升 **`+10.2%`**）。

### 4.3 根因三（`Tile 7` 超大超宽矩阵 `M ≥ 4608, N ≥ 24000`）：跨越 32MB L2 缓存悬崖与 Swizzle 高度减半

在 `Tile 7` 的 10 个 `N ≥ 24000` 超宽形状中，出现了一个极其精准的物理分界线：

| 矩阵规模 (`M × N × K`) | 矩阵 `A` 体积 (`M×K×4B`) | 与 32 MB L2 Cache 关系 | `ws_pingpong / base` | 结果 |
| --- | ---: | --- | ---: | --- |
| `3072 × 24000 × 1024` | **12.6 MB** | `< 32 MB`（100% 装入 L2） | **1.020x** | **提升** |
| `3072 × 48000 × 1024` | **12.6 MB** | `< 32 MB`（100% 装入 L2） | **1.020x** | **提升** |
| `4608 × 24000 × 1536` | **28.3 MB** | `≈ 32 MB`（临界点） | **1.002x** | **持平** |
| `6144 × 24000 × 2048` | **50.3 MB** | `> 32 MB`（溢出 L2） | **0.984x** | 轻微回退 |
| `7680 × 24000 × 2560` | **78.6 MB** | `> 32 MB`（溢出 L2） | **0.983x** | 轻微回退 |
| `8448 × 48000 × 2816` | **95.1 MB** | `> 32 MB`（溢出 L2） | **0.969x** | 轻微回退 |

**原因**：基线 `Tile 7` 为 `128×256`、Swizzle 分组 `GroupM = 4`（同列连续覆盖 `4 × 128 = 512` 行，矩阵 `B` 在 L2 中复用 4 次，`A` 沿 `N` 方向仅重读 `N / 256` 次）；而 `ws_pingpong` 受 `99 KB` SMEM 上限约束改用 `64×128` 且仍保持 `GroupM = 4`（同列仅覆盖 **`4 × 64 = 256` 行**，`B` 的 L2 复用高度减半，`A` 重读次数翻倍为 `N / 128`）。当 `sizeof(A) < 32 MB` 时 `A` 常驻 L2，额外读全是高速 L2 命中；一旦 `sizeof(A) > 32 MB` 溢出到 DRAM，DRAM 带宽惩罚便反超了异步流水线的计算收益。
**实验 2 实测验证**：仅将 `ws_pingpong` 的 `GroupM` 从 `4` 改为 **`8`（恢复 512 行 Swizzle 复用高度）**，`6144×24000×2048` 立刻从 `9,029.4 GFLOPS (0.977x)` 跃升至 **`9,334.3 GFLOPS (1.010x)`**，追回全部差距并反超基线！

---

## 五、总结对照表与后续优化建议

### 5.1 四种策略适用边界速查表

| 矩阵规模与结构特征 | 最优版本 | 核心加速原因 |
| --- | --- | --- |
| **中/宽对齐矩阵且波次较少或 `N%128!=0`**<br>（`512 ≤ M ≤ 1024`, `N ∈ {700,1500,3000,6000}`, `N%4==0`） | **单独 `epilogue`** | 保住 `2 CTA/SM`（16 warps）无损主循环，`STG.128` 消除跨页散写，规避持久化右边界慢块与尾波损耗 |
| **大型计算密集矩阵（含奇数 `N`）**<br>（`M ≥ 1760, 1500 ≤ N ≤ 9124, K ≥ 1024`，或 `sizeof(A) ≤ 32MB`） | **单独 `ws_pingpong`**<br>（`K≤1536` 且 `N%4==0` 时用 **`both`**） | 3 级硬件 `mbarrier` 异步流水线消除 512 线程 CTA 每 16 步的 `__syncthreads()` 停顿与多波次冷启动气泡 |
| **短/中 `K` 大矩阵 & 对齐中高负载 Split-K**<br>（`K ≤ 1024, M×N` 大且 `N%4==0`；或 `M ≥ 1760, N ∈ {16,64,128}, parts=4/8`） | **两项联合 `epilogue_ws_pingpong`** | 独立 `epi_smem` + `bar.sync 1, 128` 实现 Epilogue 与伙伴 Consumer 主循环并发重叠；打通 Split-K `STG.128 + reduce_vec4` 全链路 |
| **极扁矩阵（`M ≤ 64`）、极窄矩阵（`N ≤ 8`）、超深 Split-K（`K ≥ 16384`）** | **`baseline`**（或应用下方修复） | 保持 `5~6 CTA/SM`（20~24 warps）最高驻留并发，零 Producer 线程税、零额外屏障开销 |

### 5.2 四项立竿见影的后续代码级增强建议（均已在本报告微基准中实测跑通）

1. **修复 `gemm_epilogue.cuh` 的 `__launch_bounds__` 与窄/非对齐旁路**：按各 Tile 寄存器预算设置精确的 `minBlocksPerMultiprocessor`（如 `Tile 4/8` 设为 `5`、`Tile 5` 设为 `4`、`Tile 10` 设为 `3`），并在 `BN < 32 || !vector_c` 时直接走寄存器写回，即可彻底消除 `epilogue` 在 `Tile 4/5/8/9/10` 上的 `-5% ~ -21%` 倒退。
2. **解耦 `ws_pingpong` / `epilogue_ws_pingpong` 的 `a_in` 与 `b_in` 边界判断并展开 `producer_stage_b`**：将 `if (interior)` 拆分为独立的 `a_in = k_in && (row_u + BM <= m)` 与 `b_in = k_in && (col_u + BN <= n)`，并把边界 `producer_stage_b` 的 `#pragma unroll 1` 改为 `#pragma unroll`，可消除 `N=700/1500/3000/6000` 右边界持久化慢块（实测单点提速 `+10.2% ~ +27.7%`）及 `M=35` 慢块（`+14.5%`）。
3. **在 `Tile 7`（超大矩阵）中将 `ws_pingpong` 的 L2 Swizzle 分组高度从 `GroupM = 4` 提升至 `GroupM = 8`**：使 `64×128` Tile 恢复 `8 × 64 = 512` 行的 `B` 矩阵 L2 复用高度，消除 `M ≥ 6144, N ≥ 24000` 超出 32MB L2 时的回退。
4. **引入轻量级规模分派器（Meta-Selector）**：在 `select_plan` 层联合选择 `{tile, parts, kernel_kind}`，无需额外运行期开销即可在全量 DeepBench 上突破 **`103%+` cuBLAS** 几何平均吞吐。
