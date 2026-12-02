# `ws_core_standalone.h` 工作流程图

```mermaid
flowchart TD
    A["调用 Plan.run(M,N,K,alpha,A,B,beta,C)"] --> B{"参数有效且 M、N 非零？"}
    B -- 否 --> Z["返回错误或直接成功"]
    B -- 是 --> C["计算 M/N 方向 tile 数量和总任务数"]
    C --> D["确定 CTA 数量并启动 persistent kernel"]
    D --> E["CTA 按 batch 领取输出 tile 任务"]
    E --> F{"按 threadIdx.x 分配角色"}
    F -- "前 Producer 个线程" --> P1["Producer：遍历 batch、K 分块和输出 lane"]
    P1 --> P2["等待对应缓冲槽可复用"]
    P2 --> P3["异步将 A、B tile 搬入共享内存双缓冲"]
    P3 --> P4["等待异步拷贝完成，并通知 Consumer 数据已就绪"]
    P4 --> P1
    F -- "其余线程" --> Q1["Consumer：各自绑定一个输出 lane 和局部输出片段"]
    Q1 --> Q2["等待该 lane 的共享内存数据就绪"]
    Q2 --> Q3["从共享内存读取 A、B 片段，按 K 累加 FP32 FMA"]
    Q3 --> Q4["通知 Producer 缓冲槽已用完，可以复用"]
    Q4 --> Q2
    Q3 --> R["K 分块全部累加完成"]
    R --> S["写回有效的 C 元素：C = alpha × AB + beta × C"]
    S --> T{"该 CTA 还有 batch 任务？"}
    T -- 是 --> E
    T -- 否 --> U["kernel 结束"]
```

## 流程说明

- Host 侧根据矩阵尺寸选择 tile 配置，计算 tile 任务数和 CTA 数，然后启动 kernel。
- Producer 和 Consumer 是由 `threadIdx.x` 在代码中分配的工作角色，不是硬件固有的线程类别。
- Producer 将 A、B 的分块异步搬到共享内存；Consumer 计算当前分块时，流水线可准备后续数据。具名屏障协调数据就绪和缓冲槽复用。
- Persistent 调度表示 CTA 可以循环处理多个 batch：按 `blockIdx.x` 起步，以 `gridDim.x` 为步长领取后续任务，直到分到的任务完成。
- Consumer 累加完 K 方向后，写回其负责且位于矩阵边界内的 C 元素，计算公式为 `C = alpha × AB + beta × C`。
