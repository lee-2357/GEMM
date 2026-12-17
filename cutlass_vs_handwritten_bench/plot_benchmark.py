import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE, "summary_square_gflops.csv")
OUT_PNG = os.path.join(BASE, "square_benchmark_comparison.png")

rows = []
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append(r)

N = [int(r["N"]) for r in rows]
k13 = [float(r["cutlass_k13_GFLOPS"]) for r in rows]
k13_128 = [float(r["cutlass_k13_128x128_GFLOPS"]) for r in rows]
tma = [float(r["gemm_sq_tma_GFLOPS"]) for r in rows]
cb_ped = [float(r["cublas_sgemm_pedantic_GFLOPS"]) for r in rows]
cb_def = [float(r["cublas_sgemm_default_GFLOPS"]) for r in rows]
cb_tf32 = [float(r["cublas_sgemm_tf32_GFLOPS"]) for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
fig.suptitle("Square FP32 GEMM Benchmark on RTX 5060 Laptop (sm_120a) via CUTLASS Profiler\n"
             "Handwritten gemm_sq_tma vs CUTLASS kernel13 (OpClassSimt) vs cuBLAS",
             fontsize=13, fontweight="bold")

# Panel 1: Full sweep N = 256 .. 19456
ax = axes[0, 0]
x = np.arange(len(N))
ax.plot(x, cb_tf32, "--^", color="#8E44AD", linewidth=1.6, markersize=4, label="cuBLAS TF32 (Tensor Core Ref)")
ax.plot(x, tma, "-o", color="#E74C3C", linewidth=2.2, markersize=5, label="gemm_sq_tma (Handwritten FP32)")
ax.plot(x, cb_ped, "-s", color="#2980B9", linewidth=1.8, markersize=4.5, label="cuBLAS Pedantic (FP32)")
ax.plot(x, k13, "-D", color="#27AE60", linewidth=1.8, markersize=4.5, label="CUTLASS kernel13 (Auto Plan FP32)")
ax.plot(x, k13_128, ":x", color="#16A085", linewidth=1.3, markersize=4, label="CUTLASS kernel13 (128x128 FP32)")
ax.set_xticks(x)
ax.set_xticklabels([str(n) for n in N], rotation=55, fontsize=7.5)
ax.set_ylabel("Throughput (GFLOPS)")
ax.set_title("Full Square Sweep (N = 256 .. 19456)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right")

# Panel 2: Zoom on Large Matrices (N >= 4096) FP32 CUDA Core Only
ax = axes[0, 1]
idx_lg = [i for i, n in enumerate(N) if n >= 4096]
N_lg = [N[i] for i in idx_lg]
xl = np.arange(len(N_lg))
ax.plot(xl, [tma[i] for i in idx_lg], "-o", color="#E74C3C", linewidth=2.3, markersize=5.5, label="gemm_sq_tma (Handwritten)")
ax.plot(xl, [cb_ped[i] for i in idx_lg], "-s", color="#2980B9", linewidth=1.9, markersize=5, label="cuBLAS Pedantic")
ax.plot(xl, [cb_def[i] for i in idx_lg], "--.", color="#5DADE2", linewidth=1.3, markersize=4, label="cuBLAS Default")
ax.plot(xl, [k13[i] for i in idx_lg], "-D", color="#27AE60", linewidth=1.9, markersize=5, label="CUTLASS kernel13 (128x256)")
ax.plot(xl, [k13_128[i] for i in idx_lg], ":x", color="#16A085", linewidth=1.3, markersize=4, label="CUTLASS kernel13 (128x128)")
ax.set_xticks(xl)
ax.set_xticklabels([str(n) for n in N_lg], rotation=50, fontsize=8)
ax.set_ylim(8400, 12400)
ax.set_ylabel("Throughput (GFLOPS)")
ax.set_title("Large Square Zoom (N = 4096 .. 19456, Pure FP32 CUDA Core)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower left")

# Panel 3: Speedup Ratio (gemm_sq_tma vs CUTLASS k13 & cuBLAS)
ax = axes[1, 0]
r_k13 = [tma[i] / k13[i] for i in range(len(N))]
r_cb = [tma[i] / cb_ped[i] for i in range(len(N))]
r_k13_cb = [k13[i] / cb_ped[i] for i in range(len(N))]
ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
ax.plot(x, r_k13, "-o", color="#E74C3C", linewidth=2.0, markersize=4.5, label="gemm_sq_tma / CUTLASS k13")
ax.plot(x, r_cb, "-s", color="#2980B9", linewidth=1.8, markersize=4.5, label="gemm_sq_tma / cuBLAS Pedantic")
ax.plot(x, r_k13_cb, "--D", color="#27AE60", linewidth=1.4, markersize=4, label="CUTLASS k13 / cuBLAS Pedantic")
ax.set_xticks(x)
ax.set_xticklabels([str(n) for n in N], rotation=55, fontsize=7.5)
ax.set_ylabel("Relative Speedup (x)")
ax.set_title("Relative Efficiency Ratio Across Square Sizes")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="upper right")

# Panel 4: SASS Static Instruction Mix (FFMA Density vs Overhead)
ax = axes[1, 1]
labels = [
    "CUTLASS k13\n128x256x8\n(id=7)",
    "CUTLASS k13\n128x128x8\n(id=0)",
    "gemm_sq_tma\n128x128x32\n(DP)",
    "gemm_sq_tma\n256x128x32\n(SK)",
    "gemm_sq_tma\n256x128x32\n(DP, N>=5120)",
]
ffma_pct = [29.1, 29.8, 70.9, 74.9, 78.8]
mem_pct = [
    100.0 * (80 + 36 + 128 + 140) / 1976,   # LDG+LDS+STS
    100.0 * (84 + 36 + 128 + 144) / 1936,
    100.0 * (16 + 128) / 2888,              # TMA+LDS.128
    100.0 * (30 + 33 + 384) / 10944,
    100.0 * (16 + 192) / 5200,
]
other_pct = [100.0 - f - m for f, m in zip(ffma_pct, mem_pct)]
xb = np.arange(len(labels))
p1 = ax.bar(xb, ffma_pct, color="#E74C3C", label="CUDA Core FFMA (%)")
p2 = ax.bar(xb, mem_pct, bottom=ffma_pct, color="#3498DB", label="Memory (TMA/LDG/LDS/STS %)")
p3 = ax.bar(xb, other_pct, bottom=[f + m for f, m in zip(ffma_pct, mem_pct)], color="#BDC3C7", label="Control / ALU / Epilogue (%)")
for i, f in enumerate(ffma_pct):
    ax.text(i, f / 2, f"{f:.1f}%\nFFMA\n(0% TC)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
ax.set_xticks(xb)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 105)
ax.set_ylabel("Static SASS Instruction Share (%)")
ax.set_title("SASS Instruction Density (sm_120a) — 100% CUDA Core, 0% Tensor Core")
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT_PNG, dpi=150)
print(f"Saved chart to {OUT_PNG}")
