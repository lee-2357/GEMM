import csv
import math
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# Configure clean Chinese + English font support on Windows
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

work_dir = r'F:\workplaces\cuda_workplace\gemm\kernel14_cuda\cutlass_profiler_square_bench'
csv_path = os.path.join(work_dir, 'square_summary.csv')

dims = [56, 120, 136, 256, 264, 512, 520, 1024, 1032, 4096, 8192]
ops = [
    'k14_original',
    'k14_combined',
    'k14_epilogue',
    'k14_ws_pingpong',
    'k14_epilogue_ws_pingpong',
    'k14_m1_epi_occ',
    'k14_m2_wspp_nostrag',
    'k14_m3_wspp_swiz8',
    'k14_m4_meta_orig',
    'k14_fused_wspp',
    'k14_fused_epi_wspp',
    'k14_fused_all',
]

labels = {
    'k14_original': 'original (combined/)',
    'k14_combined': 'combined (baseline)',
    'k14_epilogue': 'epilogue (epi_pp/)',
    'k14_ws_pingpong': 'ws_pingpong (epi_pp/)',
    'k14_epilogue_ws_pingpong': 'epi_wspp (epi_pp/)',
    'k14_m1_epi_occ': 'm1_epi_occ (refined/)',
    'k14_m2_wspp_nostrag': 'm2_nostrag (refined/)',
    'k14_m3_wspp_swiz8': 'm3_swiz8 (refined/)',
    'k14_m4_meta_orig': 'm4_meta_orig (refined/)',
    'k14_fused_wspp': 'fused_wspp (refined/)',
    'k14_fused_epi_wspp': 'fused_epi_wspp (refined/)',
    'k14_fused_all': 'fused_all (refined/)',
    'cublas_sgemm_pedantic': 'cuBLAS (FP32 Pedantic)',
}

gf = {}
pct = {}
with open(csv_path, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        N = int(r['N'])
        op = r['Operation']
        gf[(N, op)] = float(r['GFLOPS'])
        pct[(N, op)] = float(r['Pct_of_cuBLAS'])

def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))

x = np.arange(len(dims))
x_labels = [str(d) for d in dims]

fig = plt.figure(figsize=(20, 13.5), dpi=220)
fig.patch.set_facecolor('white')
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.12],
                      hspace=0.30, wspace=0.30, left=0.125, right=0.975, top=0.91, bottom=0.06)

fig.suptitle(
    'CUTLASS Profiler 方阵 SGEMM 性能对比（RTX 5060 Laptop SM 12.0 · FP32 · N = 56 ~ 8192）',
    fontsize=17, fontweight='bold', y=0.965
)

# ------------------------------------------------------------------
# Panel A: GFLOPS vs Square Dimension N (Key Evolution Curves + cuBLAS)
# ------------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
curve_specs = [
    ('cublas_sgemm_pedantic',   '#111111', '--', 's', 2.4, 6.0),
    ('k14_original',            '#8c8c8c', ':',  '^', 1.8, 5.0),
    ('k14_combined',            '#1f77b4', '-',  'o', 2.0, 5.5),
    ('k14_epilogue',            '#ff7f0e', '-',  'D', 1.8, 5.0),
    ('k14_ws_pingpong',         '#9467bd', '-',  'v', 1.9, 5.0),
    ('k14_fused_all',           '#2ca02c', '-.', 'P', 2.0, 5.5),
    ('k14_fused_epi_wspp',      '#d62728', '-',  '*', 2.8, 8.5),
]
for op, color, ls, mk, lw, ms in curve_specs:
    ys = [gf[(d, op)] for d in dims]
    ax1.plot(x, ys, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=labels[op])

ax1.set_title('(a) 关键版本与 cuBLAS 吞吐对比（GFLOPS）', fontsize=12.5, fontweight='bold', pad=8)
ax1.set_xticks(x)
ax1.set_xticklabels(x_labels, fontsize=9.5)
ax1.set_xlabel('方阵维度 N (M = N = K)', fontsize=10.5)
ax1.set_ylabel('吞吐量 (GFLOPS)', fontsize=10.5)
ax1.set_ylim(0, 12800)
ax1.grid(True, linestyle='--', alpha=0.35)
ax1.legend(loc='upper left', fontsize=8.5, frameon=True, framealpha=0.92)
ax1.annotate('10,002 GFLOPS\n(96.2% cuBLAS)', xy=(9, gf[(4096, 'k14_fused_epi_wspp')]),
             xytext=(6.6, 10800), fontsize=8.5, fontweight='bold', color='#d62728',
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))

# ------------------------------------------------------------------
# Panel B: % of cuBLAS vs Square Dimension N
# ------------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
ax2.axhline(100.0, color='#111111', linestyle='--', linewidth=1.8, label='cuBLAS = 100%')
for op, color, ls, mk, lw, ms in curve_specs[1:]:
    ys = [pct[(d, op)] for d in dims]
    ax2.plot(x, ys, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=labels[op])

# Highlight non-power-of-two regions subtly
for idx_d, d in enumerate(dims):
    if d in (264, 520, 1032):
        ax2.axvspan(idx_d - 0.32, idx_d + 0.32, color='#fff2cc', alpha=0.55, zorder=0)

ax2.set_title('(b) 相对 cuBLAS 运行效率百分比（%，浅黄底为非 2 的幂中大尺寸）', fontsize=12.5, fontweight='bold', pad=8)
ax2.set_xticks(x)
ax2.set_xticklabels(x_labels, fontsize=9.5)
ax2.set_xlabel('方阵维度 N (M = N = K)', fontsize=10.5)
ax2.set_ylabel('相对 cuBLAS 效率 (%)', fontsize=10.5)
ax2.set_ylim(55, 218)
ax2.grid(True, linestyle='--', alpha=0.35)
ax2.legend(loc='upper right', fontsize=8.5, ncol=2, frameon=True, framealpha=0.92)
ax2.annotate('264: 132%', xy=(4, pct[(264, 'k14_fused_epi_wspp')]), xytext=(4.3, 146),
             fontsize=8.5, fontweight='bold', color='#d62728',
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.1))
ax2.annotate('520: 108%', xy=(6, pct[(520, 'k14_fused_epi_wspp')]), xytext=(6.2, 124),
             fontsize=8.5, fontweight='bold', color='#d62728',
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.1))
ax2.annotate('1032: 101%', xy=(8, pct[(1032, 'k14_fused_epi_wspp')]), xytext=(7.8, 118),
             fontsize=8.5, fontweight='bold', color='#d62728',
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.1))

# ------------------------------------------------------------------
# Panel C: Grouped Horizontal Bar Chart of Geometric Mean (% cuBLAS) for ALL 12 Kernels
# ------------------------------------------------------------------
ax3 = fig.add_subplot(gs[1, 0])
y_pos = np.arange(len(ops))
gm_all = [geomean([pct[(d, op)] for d in dims]) for op in ops]
gm_ml = [geomean([pct[(d, op)] for d in dims if d >= 256]) for op in ops]
gm_lg = [geomean([pct[(d, op)] for d in dims if d >= 512]) for op in ops]

bar_h = 0.26
b1 = ax3.barh(y_pos - bar_h, gm_all, height=bar_h, color='#2b6cb0', label='全部 11 维 (56~8192)')
b2 = ax3.barh(y_pos,         gm_ml,  height=bar_h, color='#38a169', label='中大尺寸 8 维 (256~8192)')
b3 = ax3.barh(y_pos + bar_h, gm_lg,  height=bar_h, color='#dd6b20', label='大尺寸 6 维 (512~8192)')

ax3.axvline(100.0, color='#111111', linestyle='--', linewidth=1.4)
ax3.set_yticks(y_pos)
ax3.set_yticklabels([labels[op] for op in ops], fontsize=8.8)
ax3.invert_yaxis()
ax3.set_xlim(65, 122)
ax3.set_xlabel('几何平均相对 cuBLAS 效率 (%)', fontsize=10.5)
ax3.set_title('(c) 全部 12 份自研 GEMM 实现几何平均效率汇总', fontsize=12.5, fontweight='bold', pad=8)
ax3.grid(True, axis='x', linestyle='--', alpha=0.35)
ax3.legend(loc='lower right', fontsize=8.5, frameon=True, framealpha=0.92)

for idx_o in range(len(ops)):
    ax3.text(gm_all[idx_o] + 0.5, y_pos[idx_o] - bar_h, f'{gm_all[idx_o]:.1f}%', va='center', fontsize=7.5, color='#1a365d', fontweight='bold')
    ax3.text(gm_lg[idx_o] + 0.5,  y_pos[idx_o] + bar_h, f'{gm_lg[idx_o]:.1f}%',  va='center', fontsize=7.2, color='#9c4221')

# ------------------------------------------------------------------
# Panel D: Full 12 x 11 Heatmap (% of cuBLAS)
# ------------------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 1])
mat = np.array([[pct[(d, op)] for d in dims] for op in ops])
norm = TwoSlopeNorm(vmin=62.0, vcenter=100.0, vmax=175.0)
im = ax4.imshow(mat, cmap='RdYlGn', norm=norm, aspect='auto')

ax4.set_xticks(np.arange(len(dims)))
ax4.set_xticklabels(x_labels, fontsize=9)
ax4.set_yticks(np.arange(len(ops)))
ax4.set_yticklabels([labels[op] for op in ops], fontsize=8.5)
ax4.set_xlabel('方阵维度 N (M = N = K)', fontsize=10.5)
ax4.set_title('(d) 全部 12 份代码 × 11 种方阵维度效率热力图（% cuBLAS）', fontsize=12.5, fontweight='bold', pad=8)

for i in range(len(ops)):
    for j in range(len(dims)):
        val = mat[i, j]
        txt_color = 'white' if (val < 74 or val > 152) else '#111111'
        fw = 'bold' if val == np.max(mat[:, j]) else 'normal'
        ax4.text(j, i, f'{val:.0f}%', ha='center', va='center', color=txt_color, fontsize=8.2, fontweight=fw)

cbar = fig.colorbar(im, ax=ax4, fraction=0.032, pad=0.02)
cbar.set_label('% of cuBLAS', fontsize=9.5)

out_png = os.path.join(work_dir, 'square_gemm_comparison.png')
fig.savefig(out_png, dpi=220)
plt.close(fig)
print(f'Saved {out_png}')
