"""Core performance figures, each backed by exported measurement tables."""
import json,textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from profiling.analysis import read_csv,write_csv
from analyze_completion import DEVICES,GROUPS,LABELS
COLORS=plt.get_cmap('tab10')


def avg(rows,key,**filters):
    v=[float(r[key]) for r in rows if r.get(key) not in (None,'') and all(str(r.get(k))==str(x) for k,x in filters.items())]
    return np.mean(v) if v else np.nan


def make_figures(out,t,contract):
    obs_width=contract["observation_shape"][0];action_width=contract["action_shape"][0]
    def save(n,name):
        plt.tight_layout()
        for ext in ('png','pdf'):plt.savefig(out/f'figure{n:02d}_{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close()
    latency=t['latency_blocks'];stages=t['stage_blocks'];energy=t['energy'];agg=t['counter_stage_aggregates'];counter=t['counter_kernels']
    workload=[['TD-MPC2 Cheetah Run',f'{obs_width} state → {action_width} action','N=256/512/1024; I=3/6/12\nH=3; proposals=24; elites=64','A100 + A40; this study'],['TD-MPC2 Reach-v2','Not established here','Outside requested task','Unmeasured'],['DINO-WM PushT','Not established here','Outside requested task','Unmeasured'],['DINO-WM Reach-v3','Not established here','Outside requested task','Unmeasured']]
    write_csv(out/'figure01_workloads.csv',[dict(workload=r[0],boundary=r[1],planner=r[2],status=r[3]) for r in workload])
    fig,ax=plt.subplots(figsize=(13,4));ax.axis('off');table=ax.table(cellText=workload,colLabels=['Workload','Native modality / output','Planner settings (one variable at a time)','Scope'],loc='center',cellLoc='left',colWidths=[.2,.18,.36,.26]);table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,2.6)
    ax.set_title('Cheetah Run: separate GPU action, CPU action, environment delivery, with fixed FP32 workload');save(1,'workload')
    fig,axs=plt.subplots(1,2,figsize=(12,4));bottom=np.zeros(2)
    for j,g in enumerate(GROUPS):
        vals=[avg(stages,'mean_ms',device=d,variant='strict_fp32',iterations=6,group_id=g) for d in DEVICES]
        axs[0].bar(DEVICES,vals,bottom=bottom,color=COLORS(j),label=LABELS[j]);bottom+=vals
    axs[0].set_ylabel('Exclusive CUDA-event intervals (ms)');axs[0].legend(fontsize=7,bbox_to_anchor=(1.01,1));axs[0].set_title('Instrumented stages; gaps included')
    for j,metric in enumerate(('p50_ms','p95_ms')):
        vals=[[r[metric] for r in latency if r['device']==d and r['variant']=='strict_fp32' and r['iterations']==6] for d in DEVICES]
        means=[np.mean(v) for v in vals];axs[1].errorbar(np.arange(2)+j*.12,means,yerr=[[m-min(v,default=m) for m,v in zip(means,vals)],[max(v,default=m)-m for m,v in zip(means,vals)]],fmt='o',capsize=4,label=metric)
    axs[1].set_xticks([.06,1.06],[d.upper() for d in DEVICES]);axs[1].set_ylabel('Clean CPU-state → CPU-action latency (ms)');axs[1].legend();axs[1].set_title('3 processes × 100 calls; block range');save(2,'stages')
    mix=[]
    from profiling.analysis import kernel_family
    for e in t['timeline_events']:
        if e['lane']=='GPU kernels' and e['num_samples']==512 and e['iterations']==6:mix.append(dict(device=e['device'],family=kernel_family(e['name']),duration_ms=e['duration_ms']))
    write_csv(out/'figure03_kernel_mix.csv',mix)
    fig,axs=plt.subplots(1,2,figsize=(13,4));families=sorted(set(r['family'] for r in mix));bottom=np.zeros(2)
    for j,f in enumerate(families):
        vals=[sum(r['duration_ms'] for r in mix if r['device']==d and r['family']==f)/3 for d in DEVICES];axs[0].bar(DEVICES,vals,bottom=bottom,label=f);bottom+=vals
    axs[0].legend(fontsize=7,bbox_to_anchor=(1.01,1));axs[0].set_ylabel('Kernel-duration sum (ms / profiler call)');axs[0].set_title('Operation time, not invocation count')
    shape=[['Encoder','1',f'{obs_width} → 256 → 512','1'],['Proposal actor/dynamics','24','512 / 518 → 512','1'],['Rollout input','N','518 → 512','1'],['Rollout hidden','N','512 → 512','1'],['Reward head','N','512 → 101','1'],['Terminal Q','N','518 → 512 → 101','5']]
    axs[1].axis('off');tb=axs[1].table(cellText=shape,colLabels=['Region','M_gemm','K_gemm → N_gemm','Batch'],loc='center',colWidths=[.37,.14,.34,.15]);tb.auto_set_font_size(False);tb.set_fontsize(8);tb.scale(1,1.6);axs[1].set_title('Observed shapes: N=256,512,1024');save(3,'shapes')
    # One capture, three views; CPU and GPU lanes share the recorded clock.
    events=[r for r in t['timeline_events'] if r['device']=='a40' and r['num_samples']==512 and r['iterations']==6 and r['call_id']=='0']
    fig,axs=plt.subplots(3,1,figsize=(13,7));lanes=['CPU launch','CPU wait','GPU kernels','GPU copies'];gpu=[r for r in events if r['lane']=='GPU kernels'];it=[r for r in gpu if str(r['iteration'])=='0'];leaf=[r for r in it if r['leaf_stage_id']=='rollout_dynamics' and str(r['step'])=='0']
    views=[]
    for subset,title,margin in ((events,'Whole decision',0),(it,'Iteration 0',0),
                                (leaf,'Rollout dynamics, iteration 0 step 0',.05)):
        if subset:
            views.append((min(r['start_ms'] for r in subset)-margin,
                          max(r['start_ms']+r['duration_ms'] for r in subset)+margin,title))
        else:
            views.append((0,1,f'{title} (timeline unavailable)'))
    for ax,(lo,hi,title) in zip(axs,views):
        for j,lane in enumerate(lanes):
            rs=[r for r in events if r['lane']==lane and r['start_ms']<hi and r['start_ms']+r['duration_ms']>lo]
            for r in rs:ax.broken_barh([(r['start_ms'],r['duration_ms'])],(j-.3,.6),facecolors=COLORS(GROUPS.index(r['group_id'])) if r['group_id'] in GROUPS else 'gray')
        ax.set_xlim(lo,hi);ax.set_yticks(range(4),lanes);ax.set_title(title);ax.set_xlabel('ms since host call NVTX start; intrusive Nsight capture')
    save(4,'timeline')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,d in zip(axs,DEVICES):
        for j,v in enumerate(('strict_fp32',)):
            roof=next((r for r in t['roofs'] if r['device']==d and r['variant']==v),None)
            if roof:
                x=np.logspace(-3,5,200);ax.loglog(x,np.minimum(roof['compute_flop_s'],x*roof['bandwidth_byte_s'])/1e12,label=v+' empirical roof',ls='-' if v=='strict_fp32' else '--')
        ks=[r for r in counter if r['device']==d and r['num_samples']==512 and r['AI'] and r['rate_flop_s']]
        if ks:ax.scatter([r['AI'] for r in ks],[r['rate_flop_s']/1e12 for r in ks],s=10,alpha=.35,color='gray',label='Strict FP32 replay kernels')
        for r in agg:
            if r['device']==d and r['num_samples']==512 and r['AI'] and r['replay_rate_flop_s']:
                ax.scatter(r['AI'],r['replay_rate_flop_s']/1e12,marker='D',s=40,alpha=.3+.7*r['kernel_time_coverage'],color=COLORS(GROUPS.index(r['group_id'])),label=LABELS[GROUPS.index(r['group_id'])]+f' ({r["kernel_time_coverage"]:.0%})')
        if not ks:ax.text(.05,.05,'Workload counters unavailable;\nno measured workload points',transform=ax.transAxes)
        ax.set_title(d.upper()+'; cold replay bytes + replay duration');ax.set_xlabel('Scalar FP32 FLOP / DRAM byte');ax.set_ylabel('TFLOP/s');ax.legend(fontsize=6);ax.grid(alpha=.2)
    save(5,'roofline')
    cand=read_csv(out.parent/'candidate-scaling/latency_blocks.csv')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for d in DEVICES:
        for ax,rs,axis,values in [(axs[0],cand,'num_samples',(256,512,1024)),(axs[1],[r for r in latency if r['variant']=='strict_fp32'],'iterations',(3,6,12))]:
            vs=[[float(r['p50_ms']) for r in rs if r['device']==d and int(r[axis])==v] for v in values];means=[np.mean(v) for v in vs];ax.errorbar(values,means,yerr=[[m-min(v,default=m) for m,v in zip(means,vs)],[max(v,default=m)-m for m,v in zip(means,vs)]],fmt='o-',capsize=4,label=d.upper());ax.set_xlabel('Candidate count N (I=6)' if axis=='num_samples' else 'Serial iterations I (N=512)');ax.set_ylabel('Clean block median ms');ax.legend()
        for group,ls in [('rollout_and_score','-'),('estimate_tail','--')]:axs[2].plot([3,6,12],[avg(stages,'mean_ms',device=d,variant='strict_fp32',iterations=i,group_id=group) for i in (3,6,12)],marker='o',ls=ls,label=d.upper()+' '+group.replace('_',' '))
    axs[2].set_xlabel('Iterations I');axs[2].set_ylabel('Instrumented stage ms');axs[2].legend(fontsize=6);save(6,'scaling')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for d in DEVICES:
        for metric,ls in [('max_leaf_peak_bytes','-'),('reserved_bytes','--')]:axs[0].plot([256,512,1024],[avg(t['capacity'],metric,device=d,num_samples=n)/1e6 for n in (256,512,1024)],marker='o',ls=ls,label=d.upper()+' '+metric)
        measured=[n for n in (256,512,1024) if any(r['device']==d and r['num_samples']==n and r['dram_bytes_per_call'] is not None for r in agg)]
        if not measured:continue
        coverage={n:sum(r['kernel_busy_ms_per_call']*r['kernel_time_coverage'] for r in agg if r['device']==d and r['num_samples']==n)/sum(r['kernel_busy_ms_per_call'] for r in agg if r['device']==d and r['num_samples']==n) for n in measured}
        full=[n for n in measured if coverage[n]>=.95];partial=[n for n in measured if coverage[n]<.95]
        for metric,ls in [('dram_bytes_per_call','-'),('l2_bytes_per_call','--')]:
            value=lambda n:sum(r[metric] or 0 for r in agg if r['device']==d and r['num_samples']==n)/1e6
            line,=axs[1].plot(full,[value(n) for n in full],marker='o',ls=ls,label=d.upper()+' '+metric)
            if partial:axs[1].scatter(partial,[value(n) for n in partial],marker='x',color=line.get_color(),label='Partial coverage '+metric)
            if metric=='dram_bytes_per_call':
                for n in measured:axs[1].annotate(f'{coverage[n]:.0%} time coverage',(n,value(n)),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
    axs[0].set_ylabel('Allocator memory MB (not additive)');axs[1].set_ylabel('Measured-representative traffic MB / decision');axs[1].set_title('Cold replay, covered kernels only; see coverage')
    for ax in axs:
        ax.set_xlabel('Candidate count N')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
    save(7,'memory')
    fig,axs=plt.subplots(1,2,figsize=(12,4));ratios=[avg(stages,'mean_ms',device='a40',variant='strict_fp32',iterations=6,group_id=g)/avg(stages,'mean_ms',device='a100',variant='strict_fp32',iterations=6,group_id=g) for g in GROUPS]
    axs[0].barh(LABELS,ratios,color=[COLORS(i) for i in range(9)]);axs[0].axvline(1,color='k',ls='--');axs[0].set_xlabel('A40 time / A100 time');axs[0].set_title('Matched native strict FP32, N=512 I=6')
    lratio=avg(latency,'p50_ms',device='a40',variant='strict_fp32',iterations=6)/avg(latency,'p50_ms',device='a100',variant='strict_fp32',iterations=6);eratio=avg(energy,'energy_per_call_J',device='a40',variant='strict_fp32')/avg(energy,'energy_per_call_J',device='a100',variant='strict_fp32')
    axs[1].bar(['Clean latency','GPU joules','Projected account\nhours/decision'],[lratio,eratio,lratio*.5]);axs[1].axhline(1,color='k',ls='--');axs[1].set_ylabel('A40 / A100');axs[1].set_title('Performance comparison; cost excludes startup/idle');save(8,'device_comparison')
    # Figure 9 (precision/quality) deferred by explicit user scope.
    recommendations=[]
    for d in DEVICES:
        native=avg(latency,'p50_ms',device=d,variant='strict_fp32',iterations=6);opt=avg(latency,'p50_ms',device=d,variant='inference_mode',iterations=6);benefit=100*(native-opt)/native
        recommendations.append(dict(stage='Whole runtime ('+d.upper()+')',shapes='1 / 24 / 512 matrix rows',evidence=f'inference_mode: {benefit:.1f}% clean median change',recommendation='Measured exact replay equivalence; task quality deferred',confidence='Measured, 3 processes; block range reported',whole_call_benefit=f'{benefit:.1f}% measured; no new transfers',transfer_cost='0 additional crossings'))
    recommendations += [dict(stage='Roll out and score + Estimate tail',shapes='N×518×512; Q batch=5',evidence='Stage share, counter diagnostics and recorded submission gaps',recommendation='Reduce dispatch overhead; evaluate fusion as next experiment',confidence='Measured share; fusion benefit unmeasured',whole_call_benefit='Stage-share upper bound only, no speedup forecast',transfer_cost='CPU offload needs per-step latent/action copies; not measured'),dict(stage='Device selection',shapes='Matched Cheetah Run N=512 I=6',evidence=f'A40/A100 clean ratio {lratio:.3f}; account ratio {lratio*.5:.3f}',recommendation='A40 cost candidate for this fixed profiling workload',confidence='Device/host/software combination; one checkpoint',whole_call_benefit=f'{lratio:.3f}× latency; energy ratio {eratio:.3f}',transfer_cost=f'{contract["input_bytes"]} B H2D + {contract["output_bytes"]} B D2H; included'),dict(stage='TPU/custom accelerator',shapes='Actual measured matrix and reduction shapes',evidence='No device/compiler measurements',recommendation='Hypothesis only; do not claim deployable speedup',confidence='Unmeasured',whole_call_benefit='Unknown',transfer_cost='Unknown; must beat added synchronization/copies')]
    write_csv(out/'recommendations.csv',recommendations)
    fig,ax=plt.subplots(figsize=(16,5));ax.axis('off');tb=ax.table(cellText=[['\n'.join(textwrap.wrap(r[k],width)) for k,width in zip(('stage','shapes','evidence','whole_call_benefit'),(28,28,46,42))] for r in recommendations],colLabels=['Target','Shapes','Evidence / limits','Whole-call implication'],colWidths=[.2,.2,.32,.28],loc='center',cellLoc='left');tb.auto_set_font_size(False);tb.set_fontsize(8);tb.scale(1,3.1);ax.set_title('Recommendations follow measured runtime, shapes, energy and account rates');save(10,'recommendations')
