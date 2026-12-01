from pathlib import Path
import csv,math,statistics
p=Path(r'F:\workplaces\cuda_workplace\gemm\kernel_7_changed\cutlass_rasterization')
data={w:list(csv.DictReader((p/f'results_w{w}.csv').open())) for w in [0,1,2,4,8]}
for w,rows in data.items():assert len(rows)==118
key=lambda r:tuple(r[k] for k in ['M','N','K'])
base={key(r):r for r in data[0]}
rows=[]
for w in [1,2,4,8]:
 for r in data[w]:
  b=base[key(r)]; row=dict(r);row['swizzle_width']=w;row['original_ms']=b['custom_ms'];row['original_GFLOPS']=b['custom_GFLOPS'];row['speedup_vs_original']=float(b['custom_ms'])/float(r['custom_ms']) if float(r['custom_ms']) else 0;rows.append(row)
with (p/'comparison_all.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for w in [1,2,4,8]:
 rs=[r for r in rows if r['swizzle_width']==w and r['validation']=='PASS' and all(int(r[k])>0 for k in ['M','N','K'])]
 gm=math.exp(statistics.mean(math.log(r['speedup_vs_original']) for r in rs));print(w,len(rs),'geomean',gm,'wins5%',sum(r['speedup_vs_original']>1.05 for r in rs),'loss5%',sum(r['speedup_vs_original']<1/1.05 for r in rs))
print('All failure sets identical:',all({key(r) for r in rs if r['validation']=='FAIL'}=={key(r) for r in data[0] if r['validation']=='FAIL'} for rs in data.values()))
