import os
import re
import subprocess
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(BASE, "ablation_bench.exe")
PTXAS = os.path.join(BASE, "ablation_build_ptxas.log")

# Parse ptxas register/spill
res_map = {}
with open(PTXAS, encoding="utf-8", errors="replace") as f:
    txt = f.read()
for m in re.finditer(
    r"Function properties for (\S+)\s+"
    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+"
    r"ptxas info\s*:\s*Used (\d+) registers(?:, used (\d+) barriers)?",
    txt
):
    res_map[m.group(1)] = (int(m.group(5)), int(m.group(3)) + int(m.group(4)), int(m.group(6) or 0))

sass = subprocess.check_output(["cuobjdump", "--dump-sass", EXE], text=True, errors="replace")
blocks = re.split(r"(?=Function\s*:\s*)", sass)

ns_map = {
    "gemm14_fused_epi_wspp": "baseline",
    "gemm14_ablation_no_interleave": "no_interleave",
    "gemm14_ablation_no_lane_map": "no_lane_map",
    "gemm14_ablation_no_a_pad": "no_a_pad",
    "gemm14_ablation_no_vec": "no_vec",
}

print("=== Tile 7 (64x128x16, Split=0, Beta=0, UseEpi=1) Static SASS Breakdown ===")
hdr = (
    f"{'Variant':14s} | {'Regs':>4} | {'Spill':>5} | {'Total':>5} | {'FFMA':>4} | "
    f"{'LDG.128':>7} | {'LDG.32':>6} | {'LDGSTS.128':>10} | {'LDGSTS.32':>9} | "
    f"{'STG.128':>7} | {'STG.32':>6} | {'LDS.128':>7} | {'LDS.32':>6} | {'STS.128':>7} | {'STS.32':>6}"
)
print(hdr)
print("-" * len(hdr))

for blk in blocks:
    m = re.match(r"Function\s*:\s*(\S+)", blk)
    if not m:
        continue
    fn = m.group(1)
    if "epilogue_ws_pingpong_kernel" not in fn:
        continue
    if "ShapeILi64ELi128ELi32ELi64ELi16ELi3ELi4ELi1ELj72ELj168ELj8EEELb0ELb0ELb1E" not in fn:
        continue
    vname = None
    for k, v in ns_map.items():
        if k in fn:
            vname = v
    if not vname:
        continue

    c = Counter()
    total = 0
    for line in blk.splitlines():
        im = re.search(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
        if not im:
            continue
        op = im.group(1)
        total += 1
        if op.startswith("FFMA"):
            c["FFMA"] += 1
        elif op.startswith("LDGSTS"):
            if ".128" in op:
                c["LDGSTS.128"] += 1
            else:
                c["LDGSTS.32"] += 1
        elif op.startswith("LDG"):
            if ".128" in op:
                c["LDG.128"] += 1
            else:
                c["LDG.32"] += 1
        elif op.startswith("STG"):
            if ".128" in op:
                c["STG.128"] += 1
            else:
                c["STG.32"] += 1
        elif op.startswith("LDS"):
            if ".128" in op:
                c["LDS.128"] += 1
            else:
                c["LDS.32"] += 1
        elif op.startswith("STS"):
            if ".128" in op:
                c["STS.128"] += 1
            else:
                c["STS.32"] += 1

    regs, spill, bars = res_map.get(fn, (0, 0, 0))
    print(
        f"{vname:14s} | {regs:4d} | {spill:5d} | {total:5d} | {c['FFMA']:4d} | "
        f"{c['LDG.128']:7d} | {c['LDG.32']:6d} | {c['LDGSTS.128']:10d} | {c['LDGSTS.32']:9d} | "
        f"{c['STG.128']:7d} | {c['STG.32']:6d} | {c['LDS.128']:7d} | {c['LDS.32']:6d} | {c['STS.128']:7d} | {c['STS.32']:6d}"
    )

# Exact Dynamic Memory Instruction Counts for 4096x4096x4096 (Tile 7: 64x128x16)
# M=4096, N=4096, K=4096 -> tiles_m=64, tiles_n=32 -> 2048 output tiles; k_steps=4096/16=256 per tile.
# Each output tile is processed by 1 Producer WG (4 warps=128 threads) + 1 Consumer WG (4 warps=128 threads).
tiles = (4096 // 64) * (4096 // 128)  # 2048
k_steps = 4096 // 16                  # 256
warps_per_wg = 4
total_k_tile_warps = tiles * k_steps * warps_per_wg  # 2,097,152 warp-K-tiles

print("\n=== Exact Dynamic Warp Memory Instruction Counts at 4096x4096x4096 (Tile 7: 64x128x16, 2048 tiles x 256 K-steps) ===")
# Producer per tile per K-step (per warp in 128-thread WG):
#   A tile = 64*16 = 1024 floats -> vec4: 256 float4 -> 2 LDG.128/thread (2 warp insts) + 8 STS.32/thread (8 warp insts)
#                                -> scalar: 1024 float -> 8 LDG.32/thread (8 warp insts) + 8 STS.32/thread (8 warp insts)
#   B tile = 16*128 = 2048 floats -> vec4: 512 float4 -> 4 LDGSTS.128/thread (4 warp insts)
#                                 -> scalar: 2048 float -> 16 LDGSTS.32/thread (16 warp insts)
# Consumer per tile per K-step (16 k-iters, per warp in 128-thread WG):
#   RM=8, RN=8 -> vec4 (subtile=4): (2 A + 2 B) * 16 = 64 LDS.128 warp insts
#              -> scalar (subtile=1 or no_vec): (8 A + 8 B) * 16 = 256 LDS.32 warp insts
# Epilogue per tile (2 iters x G=4 rows x 8 cols per thread):
#   Store accum -> epi_smem: vec4: 2 * 4 * 2 = 16 STS.128 warp insts; scalar: 2 * 4 * 8 = 64 STS.32 warp insts
#   Load epi_smem -> GMEM C (64*128 = 8192 floats per tile, 128 threads):
#     vec4: 2048 float4 -> 16 LDS.128 + 16 STG.128 warp insts per tile
#     scalar: 8192 float -> 64 LDS.32 + 64 STG.32 warp insts per tile

def dyn_counts(vec_gmem, vec_smem):
    gmem_ld_a = total_k_tile_warps * (2 if vec_gmem else 8)
    gmem_ld_b = total_k_tile_warps * (4 if vec_gmem else 16)
    gmem_st_c = tiles * warps_per_wg * (16 if vec_gmem else 64)
    smem_ld_main = total_k_tile_warps * (64 if vec_smem else 256)
    smem_st_prod = total_k_tile_warps * 8
    smem_st_epi = tiles * warps_per_wg * (16 if vec_smem else 64)
    smem_ld_epi = tiles * warps_per_wg * (16 if vec_gmem else 64)
    return {
        "GMEM_LD_A": gmem_ld_a,
        "GMEM_LD_B": gmem_ld_b,
        "GMEM_LD_TOTAL": gmem_ld_a + gmem_ld_b,
        "GMEM_ST_C": gmem_st_c,
        "GMEM_TOTAL": gmem_ld_a + gmem_ld_b + gmem_st_c,
        "SMEM_LD_TOTAL": smem_ld_main + smem_ld_epi,
        "SMEM_ST_TOTAL": smem_st_prod + smem_st_epi,
        "SMEM_TOTAL": smem_ld_main + smem_ld_epi + smem_st_prod + smem_st_epi,
    }

b_dyn = dyn_counts(True, True)
nv_dyn = dyn_counts(False, False)
nl_dyn = dyn_counts(True, False) # no_lane_map keeps GMEM vec4, loses SMEM mainloop/epi-store vec4

for label, d in [("baseline (With Vec)", b_dyn), ("no_vec (No Vec)", nv_dyn), ("no_lane_map (Strided)", nl_dyn)]:
    print(f"\n[{label}]")
    for k, v in d.items():
        ratio = v / b_dyn[k]
        print(f"  {k:16s}: {v:14,d} warp insts ({ratio:.2f}x vs baseline)")

# Exact Dynamic Bank Conflict Wavefronts at 4096x4096x4096 (Tile 7)
# Producer A STS per warp-K-tile:
#   baseline (stride_a=68): 8 STS ops -> 2-way -> 8 extra conflict wavefronts (16 total wf vs 8 ideal)
#   no_a_pad (stride_a=64): 8 STS ops -> 4-way -> 24 extra conflict wavefronts (32 total wf vs 8 ideal)
# Epilogue STS per warp-tile:
#   baseline (subtile=4, epi_stride=144): 0 conflict wavefronts
#   no_lane_map (subtile=1, epi_stride=144): 64 extra conflict wavefronts per warp-tile
print("\n=== Exact Dynamic Shared Memory Bank Conflict Wavefronts at 4096x4096x4096 (Tile 7) ===")
prod_conf_pad = total_k_tile_warps * 8
prod_conf_nopad = total_k_tile_warps * 24
epi_conf_nolm = tiles * warps_per_wg * 64
print(f"  baseline (A pad +4):  Producer A STS conflicts = {prod_conf_pad:12,d} wf (2-way), Consumer LDS = 0, Epilogue STS = 0")
print(f"  no_a_pad (A pad +0):  Producer A STS conflicts = {prod_conf_nopad:12,d} wf (4-way, 3.00x!), Consumer LDS = 0, Epilogue STS = 0")
print(f"  no_lane_map (strided):Producer A STS conflicts = {prod_conf_pad:12,d} wf (2-way), Consumer LDS = 0, Epilogue STS = {epi_conf_nolm:,d} wf (2-way)")
