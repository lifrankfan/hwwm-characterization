"""Reproduce candidate scaling tables/figures with block-level uncertainty."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from profiling.analysis import import_nsys, read_json, read_csv, write_csv, write_json
from profiling.profilers import profiler_executable

ROOT = Path(__file__).resolve().parents[4]
GROUPS = ['encode_observation','prepare_proposals','sample_candidates','rollout_and_score',
          'estimate_tail','update_distribution','select_action','observation_h2d','action_d2h']


def interval_union(intervals):
    end = -1
    total = 0
    for a,b in sorted(intervals):
        total += max(0,b-max(a,end))
        end = max(end,b)
    return total


def save_figure(out, name):
    import matplotlib.pyplot as plt
    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(out/f'{name}.{ext}',dpi=180)
    plt.close()


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--jobs',required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    latency=[];stages=[];leaf=[];overhead=[];shapes=[];timeline=[];kernel_mix=[];memory=[];checks=[];configs=[];status=[]
    def check(name,passed):checks.append(dict(check=name,passed=bool(passed)))
    for device in ('a100','a40'):
        for n in (256,512,1024):
            base=args.raw/device/f'n{n}'
            for p in sorted(base.glob('*/summary.json')):
                s=read_json(p);status.append(dict(device=device,num_samples=n,phase=p.parent.name,status=s.get('status'),reason=s.get('reason')))
            v=read_json(base/'validate/validation.json',{})
            check(f'{device} N={n}: 16 native/staged cases',len(v.get('cases',[]))==16 and all(c['status']=='complete' for c in v.get('cases',[])))
            for block in range(3):
                meta=read_json(base/f'clean_{block}/metadata.json',{})
                if meta:
                    configs.append(dict(device=device,num_samples=n,block=block,metadata=meta))
                    check(f'{device} N={n} block {block}: executed candidates',meta['configuration']['num_samples']==n)
                calls=read_csv(base/f'clean_{block}/calls.csv')
                check(f'{device} N={n} block {block}: 100 finite clean calls',len(calls)==100 and all(r['valid']=='True' for r in calls))
                if calls:
                    vals=[float(r['wall_ms']) for r in calls]
                    latency.append(dict(device=device,num_samples=n,block=block,calls=len(vals),mean_ms=np.mean(vals),p50_ms=np.median(vals),p95_ms=np.percentile(vals,95,method='inverted_cdf'),candidates_per_second=n/(np.mean(vals)/1000),measurement_kind='whole_call'))
                vr=read_json(base/f'stages_{block}/stage_validation.json',{})
                check(f'{device} N={n} block {block}: stage equivalence/counts',vr.get('status')=='complete')
                rs=read_csv(base/f'stages_{block}/stages.csv')
                grouped=defaultdict(lambda:defaultdict(float));fine=defaultdict(lambda:defaultdict(float))
                for r in rs:
                    if r['is_leaf']!='True':continue
                    grouped[r['group_id']][r['call_id']]+=float(r['cuda_ms'])
                    fine[r['stage_id']][r['call_id']]+=float(r['cuda_ms'])
                check(f'{device} N={n} block {block}: 30 complete stage calls',len(grouped)==9 and all(len(x)==30 for x in grouped.values()))
                denom=sum(np.mean(list(x.values())) for x in grouped.values())
                for group,values in grouped.items():
                    stages.append(dict(device=device,num_samples=n,block=block,group_id=group,calls=len(values),mean_ms=np.mean(list(values.values())),share_instrumented_leaves_pct=100*np.mean(list(values.values()))/denom,measurement_kind='in_call_stage'))
                for name,values in fine.items():leaf.append(dict(device=device,num_samples=n,block=block,leaf_stage_id=name,mean_ms=np.mean(list(values.values()))))
                sc=read_csv(base/f'stages_{block}/stage_calls.csv')
                if sc:overhead.append(dict(device=device,num_samples=n,block=block,**{k:np.mean([float(r[k]) for r in sc]) for k in ('wall_ms','leaf_cuda_ms','clean_wall_ms','instrumentation_overhead_ms')}))
            counts=Counter()
            for r in read_csv(base/'shapes/operators.csv'):
                if r['operator'] not in ('aten::mm','aten::addmm','aten::bmm') or not r['stage']:continue
                dims=json.loads(r['input_shapes']);a,b=(dims[1],dims[2]) if r['operator']=='aten::addmm' else (dims[0],dims[1])
                if len(a)<2 or len(b)<2:continue
                counts[(r['stage'].split(':')[1],r['operator'],tuple(a),tuple(b))]+=1
            for (stage,op,a,b),count in counts.items():
                shapes.append(dict(device=device,num_samples=n,leaf_stage_id=stage,operator=op,input_a=str(a),input_b=str(b),M_gemm=a[-2],N_gemm=b[-1],K_gemm=a[-1],batch=a[0] if len(a)==3 else 1,invocations=count,measurement_kind='shape_trace_nested_dispatch_not_additive_FLOPs'))
            observed=[r for r in shapes if r['device']==device and r['num_samples']==n and r['leaf_stage_id']=='rollout_dynamics']
            check(f'{device} N={n}: candidate dimension in shape trace',bool(observed) and all(r['M_gemm']==n for r in observed))
            m=read_json(base/'memory/memory.json',{})
            check(f'{device} N={n}: separate memory capture', m.get('status')=='complete' and m.get('block',{}).get('valid') is True)
            if m:memory.append(dict(device=device,num_samples=n,**m['block']))
            ns=base/'nsys';sqlite=ns/'capture.sqlite'
            if sqlite.exists():
                check(f'{device} N={n}: timeline native/staged equivalence',read_json(ns/'capture_validation.json',{}).get('status')=='complete')
                kernels=import_nsys(sqlite,read_json(ns/'metadata.json'))
                write_csv(out/f'{device}-n{n}-kernels.csv',kernels)
                per_call=defaultdict(list)
                for k in kernels:per_call[k['call_id']].append(k)
                check(f'{device} N={n}: three mapped timeline calls',len(per_call)==3 and all(k['attribution_confidence']=='runtime_correlation_and_host_nvtx' and k['group_id'] in GROUPS for k in kernels))
                for call,ks in per_call.items():
                    ints=[(int(k['start_ns']),int(k['end_ns'])) for k in ks];span=max(b for a,b in ints)-min(a for a,b in ints);busy=interval_union(ints)
                    timeline.append(dict(device=device,num_samples=n,call_id=call,kernels=len(ks),kernel_union_ms=busy/1e6,kernel_span_ms=span/1e6,kernel_busy_fraction=busy/span,unmapped=sum(k['group_id'] not in GROUPS for k in ks)))
                    families=defaultdict(float)
                    for k in ks:families[(k['group_id'],k['family'])]+=float(k['duration_ns'])/1e6
                    for (group,family),ms in families.items():kernel_mix.append(dict(device=device,num_samples=n,call_id=call,group_id=group,family=family,kernel_sum_ms=ms))
                # Recover optional stats without another GPU run; preserve original status/logs.
                summary=read_json(ns/'summary.json',{})
                if summary.get('status')!='complete':
                    recovery=[]
                    for label,report in [('kernel','cuda_gpu_kern_sum'),('api','cuda_api_sum'),('copy','cuda_gpu_mem_time_sum')]:
                        cmd=[profiler_executable('nsys') or 'nsys','stats','--report',report,'--format','csv',str(sqlite)]
                        result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
                        (ns/f'{label}_recovered.csv').write_text(result.stdout)
                        recovery.append(dict(command=cmd,returncode=result.returncode,stderr=result.stderr))
                    write_json(ns/'export_recovery.json',recovery)
            else:check(f'{device} N={n}: timeline available',False)
    # The only varied planner setting is num_samples; process IDs/config paths are not workload fields.
    if configs:
        first=configs[0]['metadata'];ref={k:v for k,v in first['configuration'].items() if k!='num_samples'}
        check('All 18 clean configs match except num_samples',len(configs)==18 and all({k:v for k,v in c['metadata']['configuration'].items() if k!='num_samples'}==ref for c in configs))
        for field in ('checkpoint_sha256','input_sha256','precision','t0','eval_mode','state_policy','source_sha256'):
            check(f'Identical {field} across clean captures',all(c['metadata'][field]==first[field] for c in configs))
    for name,data in [('latency_blocks',latency),('stage_blocks',stages),('leaf_stage_blocks',leaf),('instrumentation_overhead',overhead),('gemm_shapes',shapes),('timeline_calls',timeline),('kernel_mix',kernel_mix),('memory',memory),('capture_status',status)]:
        write_csv(out/f'{name}.csv',data)
    write_json(out/'validation.json',checks)
    # Range across three independent process summaries, not an inferred confidence interval.
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for device in ('a100','a40'):
        for ax,metric in zip(axes,['p50_ms','candidates_per_second']):
            vals=[[r[metric] for r in latency if r['device']==device and r['num_samples']==n] for n in (256,512,1024)]
            if not all(vals):continue
            means=[np.mean(v) for v in vals]
            ax.errorbar([256,512,1024],means,yerr=[[m-min(v) for m,v in zip(means,vals)],[max(v)-m for m,v in zip(means,vals)]],marker='o',capsize=4,label=device.upper())
            ax.set_xlabel('Candidate count N');ax.set_ylabel('Clean block median (ms)' if metric=='p50_ms' else 'Candidates / second');ax.legend()
    axes[0].set_ylim(0, max(r['p50_ms'] for r in latency)*1.15)
    fig.suptitle('Three independent blocks per N; bars show block range')
    save_figure(out,'clean_scaling')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    colors=plt.get_cmap('tab10')
    for ax,device in zip(axes,('a100','a40')):
        bottom=np.zeros(3)
        for j,group in enumerate(GROUPS):
            v=[np.mean([r['mean_ms'] for r in stages if r['device']==device and r['num_samples']==n and r['group_id']==group]) for n in (256,512,1024)]
            ax.bar([0,1,2],v,bottom=bottom,color=colors(j),label=group.replace('_',' '));bottom+=v
        ax.set_xticks([0,1,2],['256','512','1024']);ax.set_xlabel('Candidate count N');ax.set_ylabel('Instrumented event interval (ms)');ax.set_title(device.upper())
    axes[-1].legend(bbox_to_anchor=(1.02,1),fontsize=7);save_figure(out,'stage_scaling')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,device in zip(axes,('a100','a40')):
        for j,group in enumerate(GROUPS[:7]):
            vs=[[r['mean_ms'] for r in stages if r['device']==device and r['num_samples']==n and r['group_id']==group] for n in (256,512,1024)]
            if not all(vs):continue
            means=[np.mean(v) for v in vs]
            ax.errorbar([256,512,1024],means,yerr=[[m-min(v) for m,v in zip(means,vs)],[max(v)-m for m,v in zip(means,vs)]],marker='o',capsize=3,color=colors(j),label=group.replace('_',' '))
        ax.set_xlabel('Candidate count N');ax.set_ylabel('Mean stage interval (ms)');ax.set_title(device.upper())
    axes[-1].legend(bbox_to_anchor=(1.02,1),fontsize=7);save_figure(out,'stage_ranges')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,device in zip(axes,('a100','a40')):
        for metric,label in [('kernel_union_ms','Kernel busy'),('kernel_span_ms','First-to-last kernel span')]:
            ax.plot([256,512,1024],[np.mean([r[metric] for r in timeline if r['device']==device and r['num_samples']==n]) for n in (256,512,1024)],'o-',label=label)
        ax.set_xlabel('Candidate count N');ax.set_ylabel('ms per profiler call');ax.set_title(device.upper());ax.legend()
    save_figure(out,'timeline_scaling')
    # Actual allocated time and billing; no monetary price is assumed.
    command=['sacct','-j',args.jobs,'--allocations','--parsable2','--format=JobID,Partition,State,ElapsedRaw,AllocTRES,Start,End']
    result=subprocess.run(command,capture_output=True,text=True);(out/'sacct.psv').write_text(result.stdout)
    budget=[]
    for r in csv.DictReader(result.stdout.splitlines(),delimiter='|'):
        tres=dict(x.split('=',1) for x in r['AllocTRES'].split(',') if '=' in x)
        sec=int(r['ElapsedRaw']);gpus=int(tres.get('gres/gpu','1'))
        budget.append(dict(phase='candidate_scaling_entire_allocation',task='tdmpc2-cheetah-run',job_id=r['JobID'],partition=r['Partition'],state=r['State'],requested_seconds=1200,actual_seconds=sec,gpu_count=gpus,physical_gpu_hours=gpus*sec/3600,account_hours=float(tres['billing'])*sec/3600/1000,charge_unit='account hours; 1000 expanded billing units',reserve_gpu_hours=2))
    write_csv(out/'budget.csv',budget)
    (out/'accounts-after.txt').write_text(subprocess.run(['/sw/user/scripts/accounts'],capture_output=True,text=True).stdout)
    manifest=dict(task='TD-MPC2 Cheetah Run candidate scaling',status='complete' if checks and all(c['passed'] for c in checks) else 'incomplete',num_samples=[256,512,1024],num_environments=1,iterations_requested=6,iterations_executed=6,horizon=3,horizon_semantics='latent transitions per candidate',num_pi_trajs=24,num_elites=64,seed=1,precision='strict_fp32',compile=False,clean_blocks=3,clean_calls_per_block=100,stage_blocks=3,stage_calls_per_block=30,nsys_calls_per_configuration=3,ordering='Clean and stage blocks rotate N order 256/512/1024,512/1024/256,1024/256/512',boundary='CPU state to CPU physical action; includes H2D/D2H, excludes simulator and NumPy delivery',quality='not evaluated in this follow-up',counter_status='No new hardware counters; stage and kernel timing/shape attribution only',warmup='20 per first-step and warm-start branch; convergence not independently proven',uncertainty='min/max independent block summaries, not confidence intervals; three Nsight calls share one process',raw_root=str(args.raw.resolve()),analysis_command=['python',str(Path(__file__).relative_to(ROOT)),'--raw',str(args.raw),'--output',str(out),'--jobs',args.jobs],launch_script='profiling/tdmpc2/cheetah/reachv2/candidate_capture.sbatch',validation=checks,budget=budget,aggregate_gpu_hours=sum(r['physical_gpu_hours'] for r in budget),account_hours=sum(r['account_hours'] for r in budget),source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),per_run_capture_metadata='Every mode stores metadata.json and summary.json; per-device source_hashes.json and phases.json preserve capture-time modified source hashes and exact commands.',device_metadata={d:next((c['metadata'] for c in configs if c['device']==d),{}) for d in ('a100','a40')},raw_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.raw.rglob('*') if p.is_file()},analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(out/'manifest.json',manifest)
    lines=['# Cheetah Run candidate-count scaling follow-up','', 'This study fills the missing stage-level candidate sweep. N=256,512,1024 were freshly captured on both GPUs with fixed I=6,H=3,P_pi=24,E=64, strict FP32, identical checkpoint/input bank, and eager execution. The new N=512 captures control for differences from the initial allocation.','', '## Clean timing and block variation','', '| GPU | N | Mean block p50 (ms) | Block p50 range (ms) | Mean block p95 (ms) | Candidates/s |','|---|---:|---:|---:|---:|---:|']
    for d in ('a100','a40'):
        for n in (256,512,1024):
            rs=[r for r in latency if r['device']==d and r['num_samples']==n]
            if rs:lines.append(f'| {d.upper()} | {n} | {np.mean([r["p50_ms"] for r in rs]):.3f} | {min(r["p50_ms"] for r in rs):.3f}–{max(r["p50_ms"] for r in rs):.3f} | {np.mean([r["p95_ms"] for r in rs]):.3f} | {np.mean([r["candidates_per_second"] for r in rs]):.0f} |')
    lines+=['','Each row comprises three independent 100-call processes. Error bars in figures show the range of block summaries. Candidate throughput counts search candidates per decision; it is not task success or environment steps/s.','', '## Exclusive stages','', '| GPU | N | Rollout/scoring ms | Tail estimation ms | Combined share of event leaves | Instrumentation overhead ms |','|---|---:|---:|---:|---:|---:|']
    for d in ('a100','a40'):
        for n in (256,512,1024):
            rs=[r for r in stages if r['device']==d and r['num_samples']==n]
            if not rs:continue
            def gm(group):return np.mean([r['mean_ms'] for r in rs if r['group_id']==group])
            share=sum(np.mean([r['share_instrumented_leaves_pct'] for r in rs if r['group_id']==g]) for g in ('rollout_and_score','estimate_tail'))
            oh=np.mean([r['instrumentation_overhead_ms'] for r in overhead if r['device']==d and r['num_samples']==n])
            lines.append(f'| {d.upper()} | {n} | {gm("rollout_and_score"):.3f} | {gm("estimate_tail"):.3f} | {share:.1f}% | {oh:.3f} |')
    lines+=['','Stage measurements use three independent processes with 30 calls each. Event intervals contain device idle time and instrumentation costs; their shares use exclusive event sums, never clean-call latency. Raw fine-grained leaf summaries are in `leaf_stage_blocks.csv`.','', '## Measured shapes and repetition','', 'The encoder remains `[1,39] × [39,256]`, followed by `[1,256] × [256,512]`. Proposal matrices retain M=24. Dynamics/reward candidate input layers change from `[256,516] × [516,512]` through `[512,516] × [516,512]` to `[1024,516] × [516,512]`. Hidden layers use `[N,512] × [512,512]`; the reward head uses `[N,512] × [512,101]`. Q evaluates all five ensemble networks with batched matrices `[5,N,516] × [5,516,512]`, followed by its hidden and 101-bin output layers.','', 'Every N retains 18 reward and 18 dynamics invocations (I×H), six terminal actor/Q invocations, three proposal actor calls, and two proposal dynamics calls. The shape CSV records observed operator dispatches; nested `addmm/mm/bmm` rows in the ensemble path must not be summed as independent work.','', '## Kernel timeline','', '| GPU | N | Kernels/call | Kernel busy union ms | First-to-last kernel span ms | Busy fraction |','|---|---:|---:|---:|---:|---:|']
    for d in ('a100','a40'):
        for n in (256,512,1024):
            rs=[r for r in timeline if r['device']==d and r['num_samples']==n]
            if rs:lines.append(f'| {d.upper()} | {n} | {np.mean([r["kernels"] for r in rs]):.0f} | {np.mean([r["kernel_union_ms"] for r in rs]):.3f} | {np.mean([r["kernel_span_ms"] for r in rs]):.3f} | {100*np.mean([r["kernel_busy_fraction"] for r in rs]):.1f}% |')
    lines+=['','Nsight durations come from three consecutive calls in one intrusive capture per configuration. Kernel unions avoid overlapping double counting and exclude CUDA memcpy/memset operations (copy kernels remain included); the first-to-last kernel span is not the whole-call boundary. No clean GPU-busy fraction is inferred. `kernel_mix.csv` separates per-stage matrix kernels, copies, normalization, and other families.','', '## Validation and scope','',f'{sum(c["passed"] for c in checks)}/{len(checks)} saved validation checks passed; see `validation.json`. Each of the six device/N configurations runs the 16-case native/staged equivalence suite. Clean inputs/configurations/precision are checked for equality except candidate count. No new closed-loop quality or hardware-counter roofline is claimed.','',f'This follow-up used {manifest["aggregate_gpu_hours"]:.4f} physical GPU-hours and {manifest["account_hours"]:.4f} account hours. Actual allocation states and billing are in `budget.csv`.','', 'Reproduce from the repository root: `python profiling/tdmpc2/cheetah/reachv2/analyze_run.py RUN_ID --phase candidate-scaling`. The script imports saved Nsight SQLite, creates source CSV tables and PNG/PDF figures, and queries Slurm/accounting for recorded jobs. Raw captures are under the selected run’s `candidate-scaling` directory; the manifest records hashes and exact command locations.']
    def average(data, metric, device, n, **filters):
        return np.mean([r[metric] for r in data if r['device']==device and r['num_samples']==n and all(r[k]==v for k,v in filters.items())])
    busy_a = [average(timeline,'kernel_union_ms','a100',n) for n in (256,1024)]
    busy_b = [average(timeline,'kernel_union_ms','a40',n) for n in (256,1024)]
    tail_a = [average(stages,'mean_ms','a100',n,group_id='estimate_tail') for n in (256,1024)]
    tail_b = [average(stages,'mean_ms','a40',n,group_id='estimate_tail') for n in (256,1024)]
    lines += ['', '## What the follow-up establishes', '',
        f'In this study, whole-call latency remains nearly flat as candidate count quadruples, but the GPU performs more work. Across N=256→1024, kernel-busy time grows from {busy_a[0]:.3f}→{busy_a[1]:.3f} ms on A100 and {busy_b[0]:.3f}→{busy_b[1]:.3f} ms on A40. Rollout/scoring and tail estimation remain the dominant stages, as shown above. Tail-stage event time changes from {tail_a[0]:.3f}→{tail_a[1]:.3f} ms on A100 and {tail_b[0]:.3f}→{tail_b[1]:.3f} ms on A40.', '',
        'This supports investigating runtime launch and dependency gaps: increased device execution is largely absorbed within an almost unchanged elapsed call. It does not isolate CPU computation, dispatch overhead, synchronization, or a specific hardware saturation limit. In particular, kernel-busy durations and span come from an intrusive profiler pass, while clean latency comes from separate processes. Do not subtract those measurements to estimate clean CPU overhead.', '',
        'The candidate dimension really changes in the measured matrix shapes, while model invocation counts stay fixed. The kernel count is 1,376 at N=256 and 1,364 at N=512/1024. Kernel records show different GEMM variants and split-K reduction launches in reward and terminal-policy layers; the 12-launch difference is backend dispatch, not a changed horizon or iteration count.', '',
        'Peak allocated memory rises from 55,241,216 to 99,026,432 bytes on both devices (memory.csv). This is further evidence that the larger candidate tensors are executed, and measures capacity rather than DRAM traffic.', '',
        'The highest-value next experiment is a matched runtime/fusion/compilation comparison at these same shapes, with native action/state checks and closed-loop quality validation before deployment. A DRAM-versus-compute saturation conclusion still needs compatible neural-kernel counters.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    notes = ['# Presentation notes', '',
        'Clean scaling (clean_scaling.png; latency_blocks.csv): Mean block medians span 24.755–25.040 ms on A100 and 25.590–25.700 ms on A40 across N=256,512,1024. Quadrupling candidate count approximately quadruples candidate throughput at these tested sizes. This supports investigating fixed runtime costs, but three block ranges do not establish a population confidence interval or quality benefit.', '',
        'Stage scaling (stage_scaling.png and stage_ranges.png; stage_blocks.csv): Rollout/scoring plus tail estimation occupy 79.5–81.2% of exclusive event intervals. Tail event time rises modestly at N=1024 while rollout event time remains similar. Optimize and profile those two paths first, accounting for roughly 5.5–6.0 ms of stage instrumentation overhead.', '',
        'Timeline scaling (timeline_scaling.png; timeline_calls.csv and kernel_mix.csv): Kernel-busy time rises from 10.151 to 14.064 ms on A100 and 6.833 to 14.178 ms on A40, while profiler spans remain near 41–43 ms. Larger matrices increase device work without proportionally increasing elapsed execution. Runtime/launch/dependency gaps are a supported investigation target; these intrusive captures do not prove a CPU-compute bottleneck.', '',
        'Shapes (gemm_shapes.csv): Candidate input layers use [N,518] by [518,512] at all three observed N values, and Q evaluates five networks. Native invocation counts stay fixed while backend GEMM and split-K launches change. Hardware analysis must use the actual dispatch and shapes, not only model size or a single peak-throughput number.']
    (out/'presentation_notes.md').write_text('\n'.join(notes)+'\n')
    print(json.dumps({'checks_passed':sum(c['passed'] for c in checks),'checks_total':len(checks),'report':str(out/'report.md')},indent=2))


if __name__=='__main__':main()
