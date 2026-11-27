from pathlib import Path
import csv, collections
p=Path(r'F:\workplaces\cuda_workplace\gemm\cublas_tile_benchmark')
read=lambda name:list(csv.DictReader((p/name).open(encoding='utf-8')))
best=read('best_results.csv'); tiles=read('tile_results.csv'); counts=read('search_counts.csv')
winners=[r for r in best if r['method']=='best_searched_tile']
num=lambda r,k:float(r[k])
lines=['# cuBLAS GEMM 分块实测报告','', '测试日期：2026-11-26。项目目录：`F:\\workplaces\\cuda_workplace\\gemm\\cublas_tile_benchmark`。', '', '## 结论','', '不存在适合所有矩阵的单一最优 tile。对于 NVIDIA 文档中的 M×N×K = 6912×2048×4096，本机严格 FP32 最快的已搜索配置为 **256×128**，允许 TF32 时为 **128×256**。小矩阵和窄矩阵的最优形状不同；部分情况下默认 cuBLAS 更快，应保留默认调用作为候选。', '', '这里的“最快”指下述有限搜索空间、当前硬件和本轮测量中的最低中位耗时，不代表 cuBLAS 内部所有实现的全局最优。', '', '## 环境','', '```text', (p/'environment.txt').read_text().strip(), 'Driver version=621.24', 'Windows WDDM; MSVC 14.52.37025', '```', '', '## 每种矩阵的最快已搜索分块','', '输入、输出均为 FP32，列主序，NN，C=A×B，alpha=1、beta=0。TF32 模式允许降低乘法输入精度，累加仍为 FP32；两种模式不可作为同精度性能直接比较。', '', '|模式|M×N×K|最佳 tile M×N|算法 ID / stage ID|耗时 ms|TFLOP/s|默认 cuBLAS ms|相对默认速度|', '|---|---|---|---|---:|---:|---:|---:|']
for r in winners:
    base=next(x for x in best if all(x[k]==r[k] for k in ['mode','M','N','K']) and x['method']=='cublas_default')
    lines.append(f"|{r['mode']}|{r['M']}×{r['N']}×{r['K']}|{r['tile_M']}×{r['tile_N']}|{r['algo_id']} / {r['stages_id']}|{num(r,'median_ms'):.6f}|{num(r,'TFLOPS'):.3f}|{num(base,'median_ms'):.6f}|{num(r,'speedup_vs_cublas'):.3f}×|")
lines += ['', '相对默认速度 = 默认 cuBLAS 耗时 / 已搜索配置耗时；小于 1 表示默认 cuBLAS 更快。stage ID 是 cuBLASLt 的枚举值，不是流水线层数本身。', '', '## 文档同尺寸下的分块比较','', 'M×N×K = 6912×2048×4096。以下对每个 tile 展示初筛选出的最佳算法/stage 配置的复测结果。不同 tile 的实现和 stage 可能不同，因此这是可用配置比较，不是只改变 tile 的严格单变量实验。','', '|tile M×N|严格 FP32 ms|严格 FP32 TFLOP/s|TF32 ms|TF32 TFLOP/s|', '|---|---:|---:|---:|---:|']
for m,n in [(256,128),(128,256),(128,128),(256,64),(64,256),(128,64),(64,128),(64,64)]:
    vals=[]
    for mode in ['fp32','tf32']:
        rows=[r for r in tiles if r['mode']==mode and r['M']=='6912' and r['tile_M']==str(m) and r['tile_N']==str(n)]
        if rows: vals += [f"{num(rows[0],'median_ms'):.6f}", f"{num(rows[0],'TFLOPS'):.3f}"]
        else: vals += ['本搜索未获支持配置','—']
    lines.append(f'|{m}×{n}|'+ '|'.join(vals)+'|')
lines += ['', '文档描述的是 A100-SXM4-80GB、CUDA 11.2、cuBLAS 11.4，本机为 RTX 5060 Laptop；文档列出的 tile 不保证在当前 GPU、数据类型与算法组合中都可用。未知/自动 tile ID=0 在完整 CSV 中以 0×0 表示，不能解释为实际分块大小。', '', '## 搜索与计时方法','', '1. 用 `cublasLtMatmulAlgoGetIds` 枚举当前计算模式的算法，查询各算法支持的 tile ID 与 stage ID；遍历其组合，使用 `cublasLtMatmulAlgoCheck` 检查形状与最多 64 MiB 工作区限制。', '2. 其余算法选项保留初始化默认值；没有枚举 split-K、swizzle、custom option、cluster 等配置，也没有在主机端将矩阵拆成多次 GEMM。没有显式控制 K 方向 tile 或 CUDA block 的线程数量。', '3. 严格 FP32 使用 `CUBLAS_COMPUTE_32F_PEDANTIC`；加速模式使用 `CUBLAS_COMPUTE_32F_FAST_TF32`。默认基线通过 `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT)` 调用相同计算精度的普通 cuBLAS。', '4. 每个有效配置先运行并校验，再预热、短时初筛；每个 tile 只保留初筛最快的算法/stage 进入复测。初筛不是穷举每个配置的长时稳定性能，噪声可能影响入选。', '5. 最终配置与默认基线随机交错测试 5 轮，每轮 3 次预热、3 次试测，自适应重复 5～1000 次，目标约 10 ms；使用 CUDA event，取每轮单次平均耗时的中位数。CSV 还提供五轮最小/最大值。大 GEMM 受最少 5 次限制，单轮可能超过 10 ms。', '6. TFLOP/s = 2×M×N×K / (ms×10^9)。统计的是重复调用、复用相同输入时的有效吞吐量，不包含主机与 GPU 数据拷贝、分配、搜索、校验。未测量相对硬件峰值的利用率。', '', '## 正确性与搜索规模','']
for mode in ['fp32','tf32']:
    c=[r for r in counts if r['mode']==mode]
    lines.append(f"- {mode}：9 种形状，总计检查 {sum(int(r['configurations']) for r in c)} 组配置，{sum(int(r['valid']) for r in c)} 组有效配置通过校验，{sum(int(r['validation_failed']) for r in c)} 组校验失败；不支持的配置正常跳过。")
lines += ['', '每个有效配置的全部输出与独立运行的严格 FP32 cuBLAS 参考比较；每个形状另抽取 32 个输出，以 CPU double 点积检查参考值和内存布局。严格 FP32 接受误差 `0.002 + 0.0002×|reference|`；TF32 接受误差 `0.005×sqrt(K) + 0.005×|reference|`。随机输入均匀分布于 [-1,1]，这些容差用于本次样本，不构成对任意输入的误差保证。', '', '性能在 Windows WDDM 笔记本环境中测量，未锁频、未锁功耗、未隔离其他 GPU 应用。存在温度、动态频率及调度波动；相差仅几个百分点的配置不宜视为稳定胜负，选型时应关注 CSV 的 min/max 并多次复测。本轮未做统计显著性检验。', '', '## 文件与复现','', '- `benchmark.cu`：完整 cuBLAS / cuBLASLt 测试与校验代码。', '- `tile_names.h`：从本机 CUDA 13.5 头文件生成的 tile ID 到 M×N 映射；升级 CUDA 时应重新生成。', '- `build.ps1`：编译；目标架构 sm_120。由于本机 MSVC 较新，使用 `-allow-unsupported-compiler`；本机实际编译和运行已通过。', '- `run.ps1`：全量测试；`run.ps1 -Smoke` 为小规模检查，会覆盖同名结果文件，建议在副本目录试运行。', '- `candidates.csv`：全部有效配置的初筛时间、配置参数与误差。', '- `tile_results.csv`：各 tile 入选配置复测结果和默认基线。', '- `best_results.csv`：每个矩阵的最佳已搜索 tile 及默认基线。', '- `search_counts.csv`：有效、无效配置数量。', '- `benchmark_run.log`、`environment.txt`：执行日志与环境。', '- `make_report.py`：根据 CSV 生成本报告。', '', '在此目录打开 PowerShell，CUDA Toolkit 的 bin 需在 PATH 中：', '', '```powershell', '.\\build.ps1', '.\\run.ps1', 'python .\\make_report.py', '```', '', '更换输入尺寸可修改 `benchmark.cu` 中的 `shapes` 列表后重新编译。调用最佳 cuBLASLt 配置时，需要一起保留计算模式、algo ID、tile ID、stage ID 和矩阵布局；不能仅把 tile 的两个数传给 `cublasSgemm`。', '', '## 参考','', '[NVIDIA Matrix Multiplication Background User’s Guide — GPU Implementation](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#cublas-tile-dim__fig8)', '']
(p/'BENCHMARK_REPORT.md').write_text('\n'.join(lines),encoding='utf-8-sig')
print('Report written; valid configs:',sum(int(r['valid']) for r in counts))
