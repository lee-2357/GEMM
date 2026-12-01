# tuning_v2 简明说明

这是 kernel7 的四种 producer/consumer 调优实现，保持行主序 FP32。原 kernel7 在上级目录，未修改；不是原生 Hopper TMA/WGMMA 内核。

## 目录与文件

|文件/类别|作用|
|---|---|
|`kernel7_*.cuh`（四个）|公共入口：Cooperative、Ping-Pong、两者组合、组合加 Raster|
|`tuned_plans.h`|按矩阵形状选择 tile、线程数等配置；提供 `initialize()` / `run()`|
|`ws_core_v2.h`|最终核心：异步搬运、双缓冲、生产/消费同步、FP32 计算、结果写回|
|`benchmark_final.cu`|原 kernel7、四个改版、cuBLAS 的正确性与性能对比|
|`build.ps1` / `run.ps1`|编译与运行最终版本|
|`final_results.csv`|逐形状、逐方法的耗时、吞吐量与校验结果|
|`final_rounds.csv` / `final_policies.csv`|每轮时间 / 每个形状实际选用的配置|
|`summary_final.csv` / `regressions_final.csv`|综合统计 / 比原 kernel7 慢的用例|
|`REPORT.md` / `make_report_final.py`|完整报告 / 报告生成脚本|
|`final_*check*.log`|内存、同步和竞争检查日志|
|`tune*.cu`、`tuning_*.csv`|各轮候选参数搜索程序与记录|
|其他 `ws_core_v2_*.h`、`full_v*.csv`、`v1_archive/`|中间实现、历史测试和归档；最终入口不使用它们|
|`api_check.cu` / `diagnose.cu`|接口编译检查 / 辅助诊断|

## 代码关系

```text
kernel7_*.cuh
  → tuned_plans.h：选择 thin / narrow / short / small / medium / large
    → ws_core_v2.h：执行 GEMM
```

四个入口的区别：
- **Cooperative**：一条输出 lane，消费者协作计算一个 tile。
- **Ping-Pong**：两条输出 lane，各自计算不同 tile。
- **Cooperative + Ping-Pong**：两条 lane，每条内部再协作计算。
- **组合 + Raster**：在组合版上改变 tile 遍历顺序，提高缓存复用机会。

核心流程：producer 用 `cp.async` 搬入共享内存 → 命名 barrier 通知 consumer → consumer 通过双 fragment 执行 FP32 FMA → 释放缓冲槽 → 写回 C。共享 A 有行 padding；按对齐条件使用 16B 或 4B 异步拷贝。

## 使用

```cpp
#include "kernel7_cooperative.cuh"
Kernel7Cooperative plan;
// 检查各调用的返回值；initialize 每次选定 GPU 后调用一次。
plan.initialize();
plan.run(M,N,K,alpha,A,B,beta,C);
```

```powershell
.uild.ps1
.un.ps1 -Smoke  # 快速检查
.un.ps1         # 全量测试，会覆盖 final 前缀结果
```

先读 `tuned_plans.h` 和 `ws_core_v2.h` 即可了解最终代码。性能与局限看 `REPORT.md`；部分历史 tuning CSV 已作废，具体见 `TUNING_NOTES.md`。
