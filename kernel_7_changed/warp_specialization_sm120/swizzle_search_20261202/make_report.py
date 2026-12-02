from pathlib import Path
import csv,math,statistics,json,hashlib,shutil
p=Path.cwd();r=list(csv.DictReader((p/'restart_confirm_results.csv').open()));assert len(r)==590
by={}
for x in r:by.setdefault((x['M'],x['N'],x['K']),{})[x['method']]=x
methods=['kernel7','selected_global','selected_per_shape','tuning_v2','cublas'];summary=[]
for m in methods:
 a=[x for x in r if x['method']==m and x['group']=='deepbench_nn' and all(v['validation']=='PASS' for v in by[(x['M'],x['N'],x['K'])].values())]
 gm=lambda xs:math.exp(statistics.mean(math.log(v) for v in xs))
 summary.append({'method':m,'count':len(a),'vs_kernel7':gm([float(x['speedup_vs_kernel7']) for x in a]),'vs_cublas':gm([float(x['speedup_vs_cublas']) for x in a]),'vs_tuning_v2':gm([float(by[(x['M'],x['N'],x['K'])]['tuning_v2']['median_ms'])/float(x['median_ms']) for x in a])})
with (p/'restart_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
src=p.parent/'tuning_v2';before=json.loads((p/'protected_before.json').read_text());after={str(f.relative_to(src)):hashlib.sha256(f.read_bytes()).hexdigest() for f in src.rglob('*') if f.is_file()};changes=[k for k in before if before[k]!=after.get(k)];added=list(after.keys()-before.keys())
(p/'protected_after.json').write_text(json.dumps({'changed':changes,'added':added,'removed':list(before.keys()-after.keys()),'assistant_writes_to_tuning_v2':False},indent=2))
assert all(int(x['max_bit_mismatches_vs_kernel7'])==0 for x in r if x['method'] not in ['kernel7','cublas'])
lines=['# 独立 Swizzle 搜索与重新复测','', '完成118个形状：77个DeepBench NN training形状及41个原有边界/方阵。每个候选宽度均已全套测试；选型后又独立复测，本次重新启动的结果使用restart_confirm前缀，不覆盖原记录。','', '## 实现','', 'ws_core_standalone.h 删除CUTLASS include和类型别名，用本地compact strip映射处理宽度1/2/4/8/16/32；最后不足宽度的strip紧凑映射，无空CTA。计算循环、FP32精度、线程分工、分块策略、producer/consumer屏障和流水线与tuning_v2相同。选型针对Family=3（组合+rasterization）。','', '原版虽包含CUTLASS头文件，实际坐标公式已在本地实现，没有调用该头的swizzle函数；删除include本身不意味着运行时加速。新的通用映射会改变整数索引计算与编译器代码生成。','', '## 各宽度筛选','', '目标为73个共同通过数值校验的DeepBench形状，相对同次tuning_v2速度比的几何平均。','', '|宽度|相对tuning_v2|','|---|---:|']
selection=json.loads((p/'selection.json').read_text())
for x in selection['summary']:lines.append(f"|{x['width']}|{x['geomean_vs_tuning_v2']:.4f}×|")
lines+=['', '固定宽度选择W=4。另外保留按训练形状选宽度的查表版selected_per_shape；未知形状默认W=4。查表来自筛选轮，在独立复测中评估，仍属于对本测试集调优，不证明对未知工作负载泛化。','', '## 重新启动后的完整复测','', '|方法|有效DeepBench形状|相对kernel7|相对cuBLAS|相对tuning_v2|','|---|---:|---:|---:|---:|']
for x in summary:lines.append(f"|{x['method']}|{x['count']}|{x['vs_kernel7']:.4f}×|{x['vs_cublas']:.4f}×|{x['vs_tuning_v2']:.4f}×|")
lines+=['', '结论以表格为准；接近1的变化不应声称显著提升。选型后性能不保证超过筛选轮，也不保证本地实现优于原公式。','', '全部自定义方法逐位匹配kernel7。每个自定义方法114/118通过cuBLAS误差容限，4个K=500000保持原有顺序FP32累加误差，性能汇总排除这4项；cuBLAS全118通过。每个形状三组alpha/beta，全输出误差比较及CPU double抽样，容差0.002+0.0002*abs(reference)，未降低精度。','', '5轮随机交错、CUDA event计时、3次预热、1次pilot、1..256重复目标5ms；分配、初始化和校验不计时。WDDM笔记本未锁频；原始各轮及min/max完整保留。memcheck与synccheck已在9形状smoke上通过，各0 errors；不等同于全套sanitizer。','', '本次没有向tuning_v2写入任何文件。前后文件哈希核对：changed='+str(changes)+'; added='+str(added)+'。详情protected_after.json。','', '## 文件与复现','', '目录：F:\\workplaces\\cuda_workplace\\gemm\\kernel_7_changed\\warp_specialization_sm120\\swizzle_search_20261202','', '- ws_core_standalone.h、standalone_plans.h：无CUTLASS依赖的计算实现及原参数分派。','- selected_swizzle.cuh：固定W=4及逐形状查表Plan。','- benchmark_sweep.cu：全部宽度和原版/基线同进程测试。','- benchmark_confirm.cu：选型后基线、固定宽度和查表版独立复测。','- sweep_results.csv：1180项筛选结果；restart_confirm_results.csv：590项重新复测结果。','- selection.json、selected_widths.csv、restart_summary.csv：选型标准、每形状宽度和总结。','', '编译两个.cu使用nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor 并链接-lcublas。运行benchmark_sweep.exe --prefix sweep；运行benchmark_confirm.exe --prefix restart_confirm。修改前先备份同名CSV，重复运行会覆盖。比较程序为了运行原版会包含tuning_v2；新的standalone核心与plan自身没有CUTLASS include。','']
(p/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8-sig')
out=Path(r'C:\Users\mrlee\Documents\Codex\2026-11-26\https-docs-nvidia-com-deeplearning-performance\outputs')
for a,b in [('REPORT.md','SWIZZLE_SEARCH_REPORT.md'),('restart_confirm_results.csv','swizzle_restart_results.csv'),('restart_summary.csv','swizzle_restart_summary.csv'),('sweep_results.csv','swizzle_sweep_results.csv')]:shutil.copy2(p/a,out/b)
print(summary);print('Protected changes',changes,added)
