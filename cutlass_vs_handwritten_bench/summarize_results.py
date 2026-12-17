import csv
import glob
import os
import re
import statistics
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "raw_csv")
VERIFY_DIR = os.path.join(BASE, "verify_csv")
OUT_CSV = os.path.join(BASE, "summary_square_gflops.csv")

KERNELS = [
    "cutlass_k13",
    "cutlass_k13_128x128",
    "gemm_sq_tma",
    "cublas_sgemm_pedantic",
    "cublas_sgemm_default",
    "cublas_sgemm_tf32",
]

# 1. Check verification
print("=== Verification Summary ===")
vfiles = sorted(glob.glob(os.path.join(VERIFY_DIR, "verify_n*.gemm.csv")),
                key=lambda p: int(re.search(r"verify_n(\d+)", os.path.basename(p)).group(1)))
for vf in vfiles:
    n_val = int(re.search(r"verify_n(\d+)", os.path.basename(vf)).group(1))
    statuses = []
    with open(vf, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            op = row.get("Operation", "").strip()
            disp = row.get("Disposition", "").strip()
            statuses.append(f"{op}={disp}")
    print(f"N={n_val:5d}: " + ", ".join(statuses))

# 2. Aggregate performance across rounds
data_gflops = defaultdict(lambda: defaultdict(list))
data_ms = defaultdict(lambda: defaultdict(list))

for path in glob.glob(os.path.join(RAW_DIR, "n*_r*.gemm.csv")):
    m = re.match(r"n(\d+)_r(\d+)\.gemm\.csv", os.path.basename(path))
    if not m:
        continue
    n_val = int(m.group(1))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            op = row.get("Operation", "").strip()
            status = row.get("Status", "").strip()
            if status != "success":
                continue
            try:
                gf = float(row["GFLOPs"])
                rt = float(row["Runtime"])
            except (KeyError, ValueError):
                continue
            data_gflops[n_val][op].append(gf)
            data_ms[n_val][op].append(rt)

sizes = sorted(data_gflops.keys())
headers = ["N"]
for k in KERNELS:
    headers += [f"{k}_ms", f"{k}_GFLOPS"]
headers += [
    "sq_tma_over_k13",
    "sq_tma_over_cublas_pedantic",
    "k13_over_cublas_pedantic",
    "sq_tma_over_cublas_tf32",
]

print("\n=== Square Matrix Benchmark Results (Median GFLOPS across rounds) ===")
print(f"{'N':>6} | {'k13(auto)':>10} | {'k13(128)':>10} | {'sq_tma':>10} | {'cuBLAS(ped)':>11} | {'cuBLAS(def)':>11} | {'cuBLAS(TF32)':>12} | {'tma/k13':>7} | {'tma/cB':>7} | {'k13/cB':>7}")
print("-" * 116)

rows_out = []
for n in sizes:
    row = {"N": n}
    med_gf = {}
    med_ms = {}
    for k in KERNELS:
        gfs = data_gflops[n].get(k, [])
        mss = data_ms[n].get(k, [])
        if gfs:
            med_gf[k] = statistics.median(gfs)
            med_ms[k] = statistics.median(mss)
        else:
            med_gf[k] = 0.0
            med_ms[k] = 0.0
        row[f"{k}_ms"] = f"{med_ms[k]:.6f}"
        row[f"{k}_GFLOPS"] = f"{med_gf[k]:.2f}"

    k13_best = max(med_gf["cutlass_k13"], med_gf["cutlass_k13_128x128"])
    r_tma_k13 = (med_gf["gemm_sq_tma"] / med_gf["cutlass_k13"]) if med_gf["cutlass_k13"] > 0 else 0.0
    r_tma_cb  = (med_gf["gemm_sq_tma"] / med_gf["cublas_sgemm_pedantic"]) if med_gf["cublas_sgemm_pedantic"] > 0 else 0.0
    r_k13_cb  = (med_gf["cutlass_k13"] / med_gf["cublas_sgemm_pedantic"]) if med_gf["cublas_sgemm_pedantic"] > 0 else 0.0
    r_tma_tf  = (med_gf["gemm_sq_tma"] / med_gf["cublas_sgemm_tf32"]) if med_gf["cublas_sgemm_tf32"] > 0 else 0.0

    row["sq_tma_over_k13"] = f"{r_tma_k13:.4f}"
    row["sq_tma_over_cublas_pedantic"] = f"{r_tma_cb:.4f}"
    row["k13_over_cublas_pedantic"] = f"{r_k13_cb:.4f}"
    row["sq_tma_over_cublas_tf32"] = f"{r_tma_tf:.4f}"
    rows_out.append(row)

    print(f"{n:6d} | {med_gf['cutlass_k13']:10.2f} | {med_gf['cutlass_k13_128x128']:10.2f} | "
          f"{med_gf['gemm_sq_tma']:10.2f} | {med_gf['cublas_sgemm_pedantic']:11.2f} | "
          f"{med_gf['cublas_sgemm_default']:11.2f} | {med_gf['cublas_sgemm_tf32']:12.2f} | "
          f"{r_tma_k13:6.2f}x | {r_tma_cb:6.2f}x | {r_k13_cb:6.2f}x")

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=headers)
    w.writeheader()
    w.writerows(rows_out)

print(f"\nSaved summary to {OUT_CSV}")
