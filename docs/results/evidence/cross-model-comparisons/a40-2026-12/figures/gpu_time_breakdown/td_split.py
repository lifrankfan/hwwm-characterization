import csv,collections,re,json
RIDGE=22211182121682.77/561717096737.3928
K={}
for r in csv.DictReader(open('td_counter_kernels.csv')):
    if r['device']=='a40' and r['num_samples']=='512':
        K[(r['leaf_stage_id'],r['ordinal'],r['kernel_mangled'],r['grid'],r['block'])]=r
def fam(n):
    n=n.lower()
    if 'gemm' in n or 'gemv' in n or 'conv' in n: return 'matmul'
    return 'other'
m=[r for r in csv.DictReader(open('td_stage_launch_mapping.csv')) if r['device']=='a40' and r['num_samples']=='512']
miss=0
agg=collections.defaultdict(lambda:collections.defaultdict(float)); fagg=collections.defaultdict(lambda:collections.defaultdict(float))
for r in m:
    k=(r['leaf_stage_id'],r['ordinal'],r['kernel_mangled'],r['grid'],r['block'])
    d=int(r['duration_ns'])/3/1e6
    c=K.get(k)
    if c is None: miss+=1; cls='unknown'
    else:
        ai=float(c['AI']) if c['AI'] else 0.0
        cls='compute' if ai>=RIDGE else 'memory'
    agg[r['group_id']][cls]+=d
    fagg[r['group_id']][fam(r['kernel_name'])]+=d
print('ridge',RIDGE,'missing',miss)
for g in agg: print(g,{a:round(b,4) for a,b in agg[g].items()},{a:round(b,4) for a,b in fagg[g].items()})
json.dump({g:dict(v) for g,v in agg.items()},open('td_split.json','w'),indent=1)
