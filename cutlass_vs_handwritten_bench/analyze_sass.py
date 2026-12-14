import re
import subprocess
import os
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(BASE, "cutlass_profiler_compare.exe")
PTXAS_LOG = os.path.join(BASE, "build_ptxas.log")
OUT_TXT = os.path.join(BASE, "sass_analysis.txt")

# 1. Dump SASS from cutlass_profiler_compare.exe
print("Running cuobjdump --dump-sass ...")
sass = subprocess.check_output(["cuobjdump", "--dump-sass", EXE], text=True, errors="replace")

# Split into functions
func_blocks = re.split(r"(?=Function\s*:\s*)", sass)

# Categories of SASS instructions
TENSOR_RE = re.compile(r"^(HMMA|QMMA|OMMA|IMMA|BMMA|DMMA|UTCMMA|WGMMA|GMMA|MMA|TCGEN05)\b")
CUDA_FP32_RE = re.compile(r"^(FFMA|FMUL|FADD|FSETP|FSEL|MUFU)\b")
TMA_RE = re.compile(r"^(UTMALDG|UTMASTG|UTMAPF|UTMACCTL)\b")
LDGSTS_RE = re.compile(r"^LDGSTS\b")
LDG_RE = re.compile(r"^LDG(\.|$)")
STG_RE = re.compile(r"^STG(\.|$)")
LDS_RE = re.compile(r"^LDS(\.|$)")
STS_RE = re.compile(r"^STS(\.|$)")
LOCAL_RE = re.compile(r"^(LDL|STL)(\.|$)")
BAR_RE = re.compile(r"^(BAR|MBAR|SYNCS|ELECT|WARPGROUP|SETMAXREG)\b")

# Parse ptxas resource usage
res_map = {}
if os.path.exists(PTXAS_LOG):
    with open(PTXAS_LOG, encoding="utf-16", errors="replace") as f:
        text = f.read()
    for m in re.finditer(
        r"Function properties for (\S+)\s+"
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+"
        r"ptxas info\s*:\s*Used (\d+) registers(?:, used (\d+) barriers)?(?:, (\d+) bytes smem)?",
        text
    ):
        res_map[m.group(1)] = {
            "stack": int(m.group(2)),
            "spill_st": int(m.group(3)),
            "spill_ld": int(m.group(4)),
            "regs": int(m.group(5)),
            "bars": int(m.group(6) or 0),
            "smem_static": int(m.group(7) or 0),
        }

# Filter interesting GEMM kernels
def friendly_name(fn):
    if "coop_tma_kernel" in fn:
        m = re.search(r"CoopCfgILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E.*?ELb([01])ELb([01])", fn)
        if m:
            bm, bn, bk, st, sm, bz, sk = m.groups()
            mode = "sk" if sk == "1" else "dp"
            beta = "b0" if bz == "1" else "bN"
            return f"gemm_sq_tma::coop_{mode}_{bm}x{bn}_bk{bk}_s{st}_{beta}"
    if "dual_tma_kernel" in fn:
        m = re.search(r"DualCfgILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E.*?ELb([01])", fn)
        if m:
            bm, bn, bk, st, bz = m.groups()
            beta = "b0" if bz == "1" else "bN"
            return f"gemm_sq_tma::dual_{bm}x{bn}_bk{bk}_s{st}_{beta}"
    if "fast_small_simt_kernel" in fn:
        m = re.search(r"fast_small_simt_kernelILi(\d+)ELi(\d+)ELi(\d+)ELb([01])", fn)
        if m:
            bm, bn, bk, sk = m.groups()
            return f"gemm_sq_tma::small_{bm}x{bn}_bk{bk}_sk{sk}"
    if "cutlass" in fn and "MmaPipelined" in fn and "GemmSplitK" not in fn:
        m = re.search(r"GemmShapeILi(\d+)ELi(\d+)ELi(\d+)E.*?MmaSimtINS6_ILi(\d+)ELi(\d+)ELi(\d+)E", fn)
        if m:
            bm, bn, bk, wm, wn, wk = m.groups()
            return f"cutlass_k13::Gemm_{bm}x{bn}x{bk}_W{wm}x{wn}"
    return None

lines_out = []
lines_out.append("=== SASS Static Instruction & Resource Analysis (sm_120a) ===\n")
header = (
    f"{'Kernel':42s} | {'Regs':>4} | {'Spill':>5} | {'Total':>5} | "
    f"{'FFMA':>5} | {'Tensor':>6} | {'TMA':>3} | {'LDGSTS':>6} | "
    f"{'LDG':>4} | {'LDS.128':>7} | {'LDS.32':>6} | {'STS':>4} | {'LDL/STL':>7} | {'FFMA%':>6}"
)
lines_out.append(header)
lines_out.append("-" * len(header))

key_kernels = []
for blk in func_blocks:
    m_fn = re.match(r"Function\s*:\s*(\S+)", blk)
    if not m_fn:
        continue
    fn = m_fn.group(1)
    fname = friendly_name(fn)
    if not fname:
        continue
    # Skip beta!=0 duplicates for cleaner table unless needed
    if fname.endswith("_bN"):
        continue

    opcodes = Counter()
    total_inst = 0
    ffma_cnt = 0
    fp32_other = 0
    tensor_cnt = 0
    tma_cnt = 0
    ldgsts_cnt = 0
    ldg_cnt = 0
    ldg128_cnt = 0
    lds128_cnt = 0
    lds32_cnt = 0
    sts_cnt = 0
    local_cnt = 0
    setmaxreg_cnt = 0

    for line in blk.splitlines():
        im = re.search(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
        if not im:
            continue
        op = im.group(1)
        base_op = op.split(".")[0]
        total_inst += 1
        opcodes[base_op] += 1
        if base_op == "FFMA":
            ffma_cnt += 1
        elif CUDA_FP32_RE.match(base_op):
            fp32_other += 1
        if TENSOR_RE.match(base_op):
            tensor_cnt += 1
        if TMA_RE.match(base_op):
            tma_cnt += 1
        if LDGSTS_RE.match(base_op):
            ldgsts_cnt += 1
        if LDG_RE.match(op):
            ldg_cnt += 1
            if ".128" in op:
                ldg128_cnt += 1
        if LDS_RE.match(op):
            if ".128" in op:
                lds128_cnt += 1
            else:
                lds32_cnt += 1
        if STS_RE.match(op):
            sts_cnt += 1
        if LOCAL_RE.match(op):
            local_cnt += 1
        if "SETMAXREG" in op or "WARPGROUP" in op:
            setmaxreg_cnt += 1

    r = res_map.get(fn, {"regs": 0, "spill_st": 0, "spill_ld": 0})
    spill = r["spill_st"] + r["spill_ld"]
    ffma_pct = (100.0 * ffma_cnt / total_inst) if total_inst else 0.0
    row_str = (
        f"{fname:42s} | {r['regs']:4d} | {spill:5d} | {total_inst:5d} | "
        f"{ffma_cnt:5d} | {tensor_cnt:6d} | {tma_cnt:3d} | {ldgsts_cnt:6d} | "
        f"{ldg_cnt:4d} | {lds128_cnt:7d} | {lds32_cnt:6d} | {sts_cnt:4d} | {local_cnt:7d} | {ffma_pct:5.1f}%"
    )
    lines_out.append(row_str)
    key_kernels.append((fname, opcodes, ldg128_cnt, setmaxreg_cnt))

lines_out.append("\n=== Detailed Top Opcodes for Representative Large-Matrix Kernels ===")
for fname, opcodes, ldg128_cnt, smr in key_kernels:
    if any(k in fname for k in ["Gemm_128x256", "Gemm_128x128", "Gemm_64x128", "coop_dp_256x128", "coop_sk_256x128", "dual_64x128_bk16"]):
        top12 = ", ".join(f"{k}:{v}" for k, v in opcodes.most_common(12))
        lines_out.append(f"\n[{fname}] (LDG.128={ldg128_cnt}, SETMAXREG={smr})")
        lines_out.append(f"  Top opcodes: {top12}")

out_text = "\n".join(lines_out)
print(out_text)
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(out_text + "\n")
print(f"\nSaved SASS analysis to {OUT_TXT}")

