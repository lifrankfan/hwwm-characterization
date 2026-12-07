import csv, collections, json, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT=sys.argv[1]
RIDGE=22211182121682.77/561717096737.3928  # A40 strict FP32 calibration (Michael roofs.csv)
STAGES=['Encoder','Dynamics / predictor','Reward + value heads','Policy prior','Planner overhead']
COL={'Encoder':'#257de0','Dynamics / predictor':'#f47230','Reward + value heads':'#00b894','Policy prior':'#f2a600','Planner overhead':'#ee7fac'}
# ---- TD-MPC2 (Michael, A40, Reach-v2 N512 I6 H3): native nsys kernel time, AI from NCU replay vs ridge
TDMAP={'encode':'Encoder','rollout_dynamics':'Dynamics / predictor','prior_dynamics':'Dynamics / predictor',
 'rollout_reward':'Reward + value heads','reward_decode':'Reward + value heads','terminal_q':'Reward + value heads',
 'prior_policy':'Policy prior','terminal_policy':'Policy prior'}
K={}
for r in csv.DictReader(open('td_counter_kernels.csv')):
    if r['device']=='a40' and r['num_samples']=='512':
        K[(r['leaf_stage_id'],r['ordinal'],r['kernel_mangled'],r['grid'],r['block'])]=r
td=collections.defaultdict(float); ncalls=3
for r in csv.DictReader(open('td_stage_launch_mapping.csv')):
    if r['device']!='a40' or r['num_samples']!='512': continue
    c=K[(r['leaf_stage_id'],r['ordinal'],r['kernel_mangled'],r['grid'],r['block'])]
    cls='C' if c['AI'] and float(c['AI'])>=RIDGE else 'M'
    td[(TDMAP.get(r['leaf_stage_id'],'Planner overhead'),cls)]+=int(r['duration_ns'])/ncalls/1e6
# ---- DINO-WM (Tyler run-24795404, A40, Reach-v3 N64 I3 H3): nsys kernel+memcpy+memset time per coarse NVTX range
#      (dino_a40_split.py: each op assigned to its deepest non-FINAL range); GEMM/conv=compute, rest memory
import json
DMAP={'encode_observation':'Encoder','encode_goal':'Encoder','encode_proprioception':'Encoder','encode_actions':'Encoder',
 'predict_window':'Dynamics / predictor','candidate_rollout':'Dynamics / predictor'}
dn=collections.defaultdict(float)
for k,v in json.load(open('dino_a40_split.json')).items():
    rng,cls=k.rsplit('|',1); dn[(DMAP.get(rng,'Planner overhead'),cls)]+=v
rows=[('DINO-WM\n(A40)',dn),('TD-MPC2\n(A40)',td)]
table=[]
fig,ax=plt.subplots(figsize=(7.2,2.9),dpi=200)
plt.rcParams['hatch.linewidth']=0.8
for y,(name,d) in enumerate(rows):
    tot=sum(d.values()); left=0
    comp=sum(v for (s,c),v in d.items() if c=='C')/tot*100
    for cls in ('C','M'):
        start=left
        for s in STAGES:
            v=d.get((s,cls),0)/tot*100
            table.append([name.replace('\n',' '),s,'compute' if cls=='C' else 'memory',round(d.get((s,cls),0),4),round(v,2)])
            if v<=0: continue
            ax.barh(y,v,left=left,height=0.55,color=COL[s],edgecolor='#333333' if cls=='M' else 'white',
                    linewidth=0.6 if cls=='M' else 1.0,hatch='////' if cls=='M' else None)
            if v>=4:
                ax.text(left+v/2,y,f'{v:.1f}',ha='center',va='center',fontsize=8.5,fontweight='bold',
                        color='white' if (s=='Encoder' and cls=='C') else '#191919',
                        bbox=dict(boxstyle='round,pad=0.12',fc='white',ec='none',alpha=0.75) if cls=='M' else None)
            left+=v
        mid=(start+left)/2
        if left>start:
            ax.text(mid,y+0.42,('Comp: ' if cls=='C' else 'Mem: ')+f'{(left-start):.1f}%',ha='center',va='center',fontsize=8,color='#444444')
ax.set_yticks([0,1]); ax.set_yticklabels([r[0] for r in rows],fontsize=9,fontweight='bold')
ax.set_ylim(1.75,-0.55); ax.set_xlim(0,100)
ax.set_xlabel('Fraction of total GPU time (%)',fontsize=9)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.grid(axis='x',color='#dddddd',linewidth=0.6); ax.set_axisbelow(True)
h=[Patch(facecolor=COL[s],label=s) for s in STAGES]+[Patch(facecolor='white',edgecolor='#333',label='Compute-bound'),Patch(facecolor='white',edgecolor='#333',hatch='////',label='Memory-bound')]
ax.legend(handles=h,ncol=4,fontsize=7.2,loc='lower center',bbox_to_anchor=(0.5,1.0),frameon=False,handlelength=1.6,columnspacing=1.0)
plt.tight_layout()
fig.savefig(OUT+'/gpu_time_breakdown.png',bbox_inches='tight'); fig.savefig(OUT+'/gpu_time_breakdown.svg',bbox_inches='tight')
with open(OUT+'/gpu_time_breakdown_data.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['model','stage','bound','gpu_time_ms_per_decision','pct_of_total']); w.writerows(table)
for name,d in rows: print(name.replace('\n',' '),'total ms',round(sum(d.values()),2),{f'{s}|{c}':round(v,3) for (s,c),v in sorted(d.items())})
