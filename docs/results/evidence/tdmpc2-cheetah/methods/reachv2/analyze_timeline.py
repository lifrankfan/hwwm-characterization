"""Timeline union and shape census; no overlapping time summation."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from profiling.analysis import import_nsys, read_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
RAW, OUT = args.raw.resolve(), args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
def write(name,rs):
 if not rs:return
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def union(intervals):
 total=0;end=-1
 for a,b in sorted(intervals):
  total+=max(0,b-max(a,end));end=max(end,b)
 return total
summary=[];mix=[];shapes=[]
fig,axes=plt.subplots(2,1,figsize=(11,5))
for ax,device in zip(axes,['a100','a40']):
 ns=RAW/device/'nsys'
 rs=import_nsys(ns/'capture.sqlite',read_json(ns/'metadata.json',{})) if (ns/'capture.sqlite').is_file() else []
 write(f'{device}-kernels.csv',rs)
 if rs:
  intervals=[(int(r['start_ns']),int(r['end_ns'])) for r in rs];start=min(a for a,b in intervals);span=max(b for a,b in intervals)-start
  busy=union(intervals);grouped=defaultdict(float)
  for r in rs: grouped[r['family']]+=float(r['duration_ns'])/1e6
  for k,v in grouped.items():mix.append(dict(device=device,family=k,kernel_sum_ms=v))
  summary.append(dict(device=device,kernel_count=len(rs),kernel_union_ms=busy/1e6,first_to_last_kernel_span_ms=span/1e6,busy_fraction_within_kernel_span=busy/span,unmapped_kernels=sum(not r['stage_id'] for r in rs),scope='single instrumented Nsight call; span excludes boundary work before first/after last kernel'))
  groups=list(dict.fromkeys(r['group_id'] for r in rs));colors=plt.get_cmap('tab10')
  for j,g in enumerate(groups):
   bars=[((int(r['start_ns'])-start)/1e6,float(r['duration_ns'])/1e6) for r in rs if r['group_id']==g]
   ax.broken_barh(bars,(j-.35,.7),facecolors=colors(j),label=g)
  ax.set_yticks(range(len(groups)),[g.replace('_',' ') for g in groups],fontsize=7);ax.set_title(device.upper()+f': {busy/span:.1%} kernel-busy within first-to-last kernel span');ax.set_xlabel('ms since first kernel')
 else:
  ax.set_title(f'{device.upper()}: timeline unavailable')
 # Preserve unique per-stage GEMM shapes, including ensemble bmm batches.
 src=RAW/device/'shapes/operators.csv'
 if not src.is_file():continue
 counts=defaultdict(int)
 for r in csv.DictReader(src.open()):
  if r['operator'] not in ('aten::mm','aten::addmm','aten::bmm'):continue
  dims=json.loads(r['input_shapes']);op=r['operator'];stage=r['stage']
  if not stage:continue
  leaf=stage.split(':')[1]
  a,b=(dims[1],dims[2]) if op=='aten::addmm' else (dims[0],dims[1])
  if len(a)<2 or len(b)<2:continue
  key=(leaf,op,tuple(a),tuple(b));counts[key]+=1
 for (stage,op,a,b),count in counts.items():shapes.append(dict(device=device,leaf_stage_id=stage,operator=op,input_a=str(a),input_b=str(b),M_gemm=a[-2],N_gemm=b[-1],K_gemm=a[-1],batch=a[0] if len(a)==3 else 1,invocations=count,measurement_kind='shape_trace'))
plt.tight_layout()
for ext in ('png','pdf'):plt.savefig(OUT/f'timeline.{ext}',dpi=180)
plt.close()
write('timeline_summary.csv',summary);write('kernel_mix.csv',mix);write('gemm_shapes.csv',shapes)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,device in zip(axes,['a100','a40']):
 rs=sorted([r for r in mix if r['device']==device],key=lambda x:x['kernel_sum_ms'])
 ax.barh([r['family'] for r in rs],[r['kernel_sum_ms'] for r in rs]);ax.set_title(device.upper());ax.set_xlabel('Kernel duration sum (ms; profiler pass)')
plt.tight_layout()
for ext in ('png','pdf'):plt.savefig(OUT/f'kernel_mix.{ext}',dpi=180)
print(json.dumps(summary,indent=2))
