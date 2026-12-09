#!/usr/bin/env python3
"""CPU-only reporting, run AFTER the GPU allocation exits; never imports torch."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
from protocol import dump, quantile

def rows(path):
    if not path.exists(): return []
    result=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        try: result.append(json.loads(line))
        except json.JSONDecodeError: pass  # Killed trailing record; never replace with zero.
    return result

def table(path, data):
    if not data: return
    columns=list(dict.fromkeys(k for r in data for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows(data)

def union(intervals):
    total=0; left=right=None
    for a,b in sorted(intervals):
        if left is None: left,right=a,b
        elif a>right: total+=right-left; left,right=a,b
        else: right=max(right,b)
    return total+(right-left if left is not None else 0)

def timeline(run,out):
    """Export Nsight data and correlate launches to innermost NVTX ranges."""
    rep=run/'timeline.nsys-rep'; database=out/'timeline.sqlite'
    exports=[]
    if rep.exists() and shutil.which('nsys') and not database.exists():
        r=subprocess.run(['nsys','export','--type','sqlite','--output',str(database),str(rep)],capture_output=True,text=True)
        exports.append(dict(command='nsys export sqlite',exit_code=r.returncode,stderr=r.stderr))
    dump(out/'profiler-exports.json',exports)
    if not database.exists():
        torch_trace=run/'timeline/timeline.json'
        if torch_trace.exists():
            events=json.loads(torch_trace.read_text()).get('traceEvents',[])
            kernels=[x for x in events if x.get('cat')=='kernel' and 'dur' in x]
            intervals=[(x['ts'],x['ts']+x['dur']) for x in kernels]
            span=max((b for a,b in intervals),default=0)-min((a for a,b in intervals),default=0)
            return dict(status='partial',method='torch trace',kernel_count=len(kernels),
                  kernel_busy_seconds=union(intervals)/1e6,envelope_seconds=span/1e6,
                  stage_mapping='pending; raw Chrome trace retained',counter_coverage=None)
        return dict(status='unavailable',reason='No exported timeline; run report where nsys is available')
    db=sqlite3.connect(database); db.row_factory=sqlite3.Row
    names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    def read(name): return [dict(r) for r in db.execute('SELECT * FROM "'+name+'"')] if name in names else []
    strings={r['id']:r['value'] for r in read('StringIds')}
    kernels=read('CUPTI_ACTIVITY_KIND_KERNEL'); copies=read('CUPTI_ACTIVITY_KIND_MEMCPY')
    runtime=read('CUPTI_ACTIVITY_KIND_RUNTIME'); nvtx=read('NVTX_EVENTS')
    launches=defaultdict(list)
    for r in runtime: launches[r.get('correlationId')].append(r)
    ranges=defaultdict(list)
    for r in nvtx:
        text=r.get('text') or strings.get(r.get('textId'),'')
        if r.get('end') and '/iteration=' in text:
            ranges[r.get('globalTid')].append(dict(r,label=text))
    mapped=[]
    for category,events in [('kernel',kernels),('copy',copies)]:
        for event in events:
            launch=launches.get(event.get('correlationId'),[])
            # A correlation ID must identify a unique runtime event; ambiguity stays unmapped.
            candidates=[]
            if len(launch)==1:
                r=launch[0]
                candidates=[v for v in ranges[r.get('globalTid',-1)] if v['start']<=r['start'] and v['end']>=r['end']]
            parent=min(candidates,key=lambda v:v['end']-v['start']) if candidates else None
            label=parent['label'] if parent else 'unmapped'
            mapped.append(dict(kind=category,name=strings.get(event.get('demangledName'),str(event.get('demangledName','copy'))),
                 leaf=label.split('/')[0],range=label,start_ns=event['start'],end_ns=event['end'],
                 duration_seconds=(event['end']-event['start'])/1e9,correlation_id=event.get('correlationId'),
                 bytes=event.get('bytes'),copy_kind=event.get('copyKind'),stream=event.get('streamId')))
    table(out/'stage-to-launch.csv',mapped)
    table(out/'transfers.csv',[r for r in mapped if r['kind']=='copy'])
    family=defaultdict(lambda:[0,0.])
    for r in mapped:
        if r['kind']=='kernel':
            key=(r['leaf'],r['name']); family[key][0]+=1; family[key][1]+=r['duration_seconds']
    table(out/'stage-kernel-ranking.csv',[dict(stage=k[0],kernel=k[1],count=v[0],kernel_seconds=v[1])
               for k,v in sorted(family.items(),key=lambda kv:-kv[1][1])])
    intervals=[(r['start'],r['end']) for r in kernels]
    activity=intervals+[(r['start'],r['end']) for r in copies]
    span=max((b for a,b in activity),default=0)-min((a for a,b in activity),default=0)
    total=sum(r['duration_seconds'] for r in mapped if r['kind']=='kernel')
    unmapped=sum(r['duration_seconds'] for r in mapped if r['kind']=='kernel' and r['leaf']=='unmapped')
    db.close()
    return dict(status='collected',kernel_count=len(kernels),copy_count=len(copies),
         kernel_time_sum_seconds=total,kernel_busy_union_seconds=union(intervals)/1e9,
         device_activity_union_seconds=union(activity)/1e9,device_envelope_seconds=span/1e9,
         unmapped_kernel_seconds=unmapped,unmapped_time_fraction=unmapped/total if total else None,
         note='Busy union is not occupancy; runtime waits overlap device execution; copies are not DRAM traffic')

def counters(run,out):
    result=[]
    for path in sorted(run.glob('counter-*-metrics.csv')):
        lines=path.read_text(errors='replace').splitlines()
        start=next((i for i,x in enumerate(lines) if '"Metric Name"' in x and '"Metric Value"' in x),None)
        if start is None: continue
        for row in csv.DictReader(io.StringIO('\n'.join(lines[start:]))):
            if row.get('Metric Name'):
                result.append(dict(capture=path.stem,**row))
    table(out/'counter-metrics.csv',result)
    grouped=defaultdict(dict)
    units={}
    for r in result:
        try: value=float(r['Metric Value'].replace(',',''))
        except (ValueError,AttributeError): continue
        key=(r['capture'],r.get('ID'),r.get('Kernel Name'))
        grouped[key][r['Metric Name']]=value
        units[(key,r['Metric Name'])]=r.get('Metric Unit','')
    samples=[]
    for key,m in grouped.items():
        read=m.get('dram__bytes_read.sum'); write=m.get('dram__bytes_write.sum'); duration=m.get('gpu__time_duration.sum')
        unit=units.get((key,'gpu__time_duration.sum'))
        scales={'nsecond':1e-9,'usecond':1e-6,'msecond':1e-3,'second':1.}
        seconds=duration*scales[unit] if duration is not None and unit in scales else None
        bytes_ok=all(units.get((key,n))=='byte' for n in ['dram__bytes_read.sum','dram__bytes_write.sum'])
        traffic=read+write if bytes_ok and read is not None and write is not None else None
        names=['smsp__sass_thread_inst_executed_op_fadd_pred_on.sum','smsp__sass_thread_inst_executed_op_fmul_pred_on.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']
        flops=m[names[0]]+m[names[1]]+2*m[names[2]] if all(n in m for n in names) else None
        samples.append(dict(capture=key[0],launch_id=key[1],kernel=key[2],seconds=seconds,dram_bytes=traffic,
             scalar_FP32_FLOPs=flops,scalar_AI=flops/traffic if flops is not None and traffic else None,
             scalar_FLOPs_per_second=flops/seconds if flops is not None and seconds else None,
             DRAM_bytes_per_second=traffic/seconds if traffic is not None and seconds else None,
             occupancy_percent=m.get('sm__warps_active.avg.pct_of_peak_sustained_active'),
             scope='bounded captured launches; scalar-only work; no whole-stage occurrence expansion'))
    table(out/'counter-samples.csv',samples)
    probe=[r['DRAM_bytes_per_second'] for r in samples if r['capture']=='counter-probe-metrics' and r['DRAM_bytes_per_second']]
    return dict(status='partial' if samples else 'unavailable',sampled_kernels=len(samples),
          empirical_stream_DRAM_reference_bytes_per_second=max(probe) if probe else None,
          achieved_stage_time_coverage=None,
          limitation='First 64 launches of each selected native instance; not proven 95% coverage. Later layouts and tensor work unmeasured.'),samples

def energy(run):
    result=[]
    for phase in sorted(run.glob('native-*')):
        if not phase.is_dir() or not (phase/'power.csv').exists(): continue
        samples=[]
        for row in csv.reader((phase/'power.csv').read_text().splitlines()):
            try:
                t=datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
                samples.append((t,float(row[1])))
            except (ValueError,IndexError): continue
        for call in rows(phase/'calls.jsonl'):
            if call['kind']!='energy_pass': continue
            left=call['start_unix_ns']/1e9; right=call['end_unix_ns']/1e9
            joules=covered=0.;max_gap=0.
            for (t0,p0),(t1,p1) in zip(samples,samples[1:]):
                lo=max(left,t0); hi=min(right,t1)
                if hi<=lo or t1<=t0: continue
                max_gap=max(max_gap,t1-t0)
                if t1-t0>.5: continue
                plo=p0+(p1-p0)*(lo-t0)/(t1-t0); phi=p0+(p1-p0)*(hi-t0)/(t1-t0)
                joules+=(hi-lo)*(plo+phi)/2; covered+=hi-lo
            result.append(dict(block=call['block'],config='native',GPU_joules=joules if covered else None,
                  duration_seconds=right-left,covered_seconds=covered,coverage_fraction=covered/(right-left),
                  mean_watts=joules/covered if covered else None,max_sample_gap_seconds=max_gap,
                  method='trapezoids; boundary interpolation; exclude gaps >0.5 seconds',
                  above_idle_joules=None,limitation='steady idle not established; GPU-only telemetry; separate power pass'))
    return result

def analyze(run):
    out=run/'analysis'; out.mkdir(exist_ok=True)
    calls=[]; memory=[]; stages=[]; quality=[]; paired=[]; drift={}
    for phase in sorted(run.iterdir()):
        if not phase.is_dir() or phase.name in ['analysis','prepared']: continue
        calls+=rows(phase/'calls.jsonl'); memory+=rows(phase/'memory.jsonl')
        stages+=rows(phase/'stages.jsonl'); quality+=rows(phase/'quality-episodes.jsonl')
        if phase.name.startswith(('native-','comparison-')):
            for r in rows(phase/'drift.jsonl'): drift[(r['config'],int(phase.name.rsplit('-',1)[1]))]=r
    completion=json.loads((run/'completion.json').read_text()) if (run/'completion.json').exists() else {}
    group=defaultdict(list)
    for r in calls:
        if r['kind']=='measured': group[(r['config'],r['block'])].append(r)
    summaries=[]
    for (name,block),values in group.items():
        times=[r['seconds'] for r in values]; c=values[0]['settings']; median=quantile(times,.5)
        check=drift.get((name,block),{})
        valid=(len(times)==10 and all(r.get('warmup_converged',False) for r in values)
               and check.get('passed') and check.get('replay_plan_identical') and completion.get('source_consistent'))
        summaries.append(dict(config=name,block=block,n=len(times),p50_seconds=median,p95_seconds=quantile(times,.95),
                acceptance='accepted' if valid else 'descriptive_only_check_validation',
                drift_passed=check.get('passed'),replay_identical=check.get('replay_plan_identical'),
                source_consistent=completion.get('source_consistent'),
                warmup_converged=all(r.get('warmup_converged',False) for r in values),
                candidate_future_steps_per_second=c['samples']*c['iterations']*c['horizon']/median,
                predictor_calls_expected=c['iterations']*c['horizon'],**c))
    pairs=defaultdict(dict)
    for r in calls:
        if r['kind']=='paired': pairs[(r['block'],r['pair'])][r['cached']]=r
    for (block,pair),values in pairs.items():
        if False in values and True in values:
            base,opt=values[False],values[True]
            paired.append(dict(block=block,pair=pair,native_seconds=base['seconds'],cached_seconds=opt['seconds'],
                      speedup=base['seconds']/opt['seconds'],saved_fraction=1-opt['seconds']/base['seconds'],
                      order=base['order'],exact_plan_match=base['plan_sha256']==opt['plan_sha256']))
    table(out/'latency.csv',summaries); table(out/'calls.csv',calls); table(out/'memory.csv',memory)
    table(out/'stage-events.csv',stages); table(out/'paired-results.csv',paired)
    table(out/'quality-episodes.csv',quality); table(out/'energy.csv',energy(run))
    stagegroups=defaultdict(float)
    for r in stages: stagegroups[(r['config'],r['group_id'])]+=r['exclusive_seconds']
    table(out/'stage-summary.csv',[dict(config=k[0],stage=k[1],exclusive_seconds=v,
           method='instrumented synchronized exclusive wall; not clean or kernel time') for k,v in stagegroups.items()])
    try: trace=timeline(run,out)
    except Exception as e: trace=dict(status='parse_failed',reason=str(e))
    counter_status,samples=counters(run,out)
    dump(out/'timeline-summary.json',trace); dump(out/'counter-summary.json',counter_status)
    status=json.loads((run/'phase-status.json').read_text()) if (run/'phase-status.json').exists() else []
    questions=[
      ('Q1 Critical path','Collected' if stages else 'Pending',
       'stage-summary.csv, latency.csv, timeline-summary.json; overhead.jsonl in diagnostics. Keep wall stages, kernel sums and clean calls distinct.'),
      ('Q2 Shapes','Collected' if (run/'diagnostics/module-shapes.json').exists() else 'Pending',
       'diagnostics/module-shapes.json and operators.json; one native-size iteration, exact per-instance strides; not whole-call FLOP accounting.'),
      ('Q3 Limiting resource','Partial' if samples else 'Pending',
       'counter-samples.csv, calibrate/roofs.json, timeline; sampled traffic/scalar FLOPs/occupancy only. Coverage and causal bottleneck require review.'),
      ('Q4 Task/GPU/batch dependence','Partial',
       'latency.csv and memory.csv test candidate and serial-iteration dependence. Other tasks and second GPU are not collected; previous PushT is descriptive context only.'),
      ('Q5 Cheapest useful improvement','Measured pairs' if paired else 'Pending',
       'paired-results.csv plus five-seed exact equivalence in each comparison block. Native-size parity is separate; timing benefit applies to N64/I3/H3.'),
      ('Q6 Deployability','Pilot only' if quality else 'Pending',
       'quality-episodes.csv, quality-steps.jsonl, memory.csv, energy.csv, allocation accounting. Three seeds/ten actions cannot establish population noninferiority; paired optimization energy and cost tariff remain unmeasured.')]
    dump(out/'question-status.json',[dict(question=q,status=s,evidence=e) for q,s,e in questions])
    missing=[]
    protocol=run/'quality/quality-protocol.json'
    if protocol.exists():
        observed={(r['seed'],r['config'],r['cached']) for r in quality}
        missing=[x for x in json.loads(protocol.read_text())['requested'] if (x['seed'],x['config'],x['cached']) not in observed]
    dump(out/'quality-missing.json',missing)
    # Small-sample success intervals are descriptive, no noninferiority decision.
    quality_summary=[]
    for name,cached in [('native',False),('comparison',False),('comparison',True)]:
        complete=[r for r in quality if r['config']==name and r['cached']==cached and r['status']=='complete']
        n=len(complete); successes=sum(r['success'] is True for r in complete)
        if n:
            phat=successes/n; z=1.96; den=1+z*z/n
            center=(phat+z*z/(2*n))/den
            half=z*((phat*(1-phat)/n+z*z/(4*n*n))**.5)/den
        quality_summary.append(dict(config=name,cached=cached,requested=3 if protocol.exists() else 0,complete=n,successes=successes,
              success_rate=successes/n if n else None,Wilson95_low=center-half if n else None,
              Wilson95_high=center+half if n else None,note='Completed episodes only; censored/missing not imputed'))
    table(out/'quality-summary.csv',quality_summary)
    report=['# Reach-v3 comparison results','',
       'This report indexes measured evidence and unresolved questions. It does not declare a device winner or a proven bottleneck automatically.','',
       '| Plan question | Status | Evidence / limit |','|---|---|---|']
    report += [f'| {q} | {s} | {e} |' for q,s,e in questions]
    report += ['',f'Complete measured configuration/block summaries: {len(summaries)}. Complete optimization pairs: {len(paired)}.',
               f'Quality episode records: {len(quality)}. Requested episodes without final records: {len(missing)}.',
               '', '## Phase outcomes','']
    report += [f"- {r['phase']}: {r['status']}" for r in status]
    report += ['', '## Interpretation rules','',
       'Check warmup convergence, drift, exact replay/parity, phase truncation and source consistency before accepting comparisons. '
       'Do not pool calls across GPUs/nodes/configurations or treat within-process calls as independent process replications. '
       'Nearest-rank p95 with ten calls is effectively the sample maximum. '
       'Power is a separate pass; no stable idle subtraction. Counter cache replay timings are not clean latency. '
       'Counter DRAM references are empirical samples, scalar FLOPs omit unsupported arithmetic, and first-launch samples do not establish complete-stage roofs.',
       '', '## Next decision','',
       'Review Q3 counter coverage and Q6 censored episodes first. Spend the optional one-hour reserve on one identified gap. '
       'A second GPU/four-task study and statistically powered quality evaluation require a separately budgeted study.']
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    try: figures(out,summaries,memory,stagegroups,paired,quality_summary,samples,run)
    except ImportError:
        (out/'figures-unavailable.txt').write_text('Install matplotlib in the reporting environment, then rerun report.py. Raw tables were saved.\n')
    job=json.loads((run/'allocation.json').read_text()).get('job') if (run/'allocation.json').exists() else None
    if job and shutil.which('sacct'):
        r=subprocess.run(['sacct','-j',str(job),'--parsable2','--format=JobID,ElapsedRaw,AllocTRES,State,ExitCode'],capture_output=True,text=True)
        (out/'scheduler-accounting.txt').write_text(r.stdout+'\n'+r.stderr)
    print(out/'RESULTS.md')

def figures(out,summaries,memory,stages,paired,quality,samples,run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=180); fig.savefig(out/(name+'.pdf')); plt.close(fig)
    # Keep unaccepted rows in CSV, but do not present them as accepted evidence.
    summaries=[r for r in summaries if r['acceptance']=='accepted']
    fig,ax=plt.subplots(figsize=(7,4))
    native=[r for r in summaries if r['config']=='native']
    ax.plot([r['block'] for r in native],[r['p50_seconds'] for r in native],'o',label='p50')
    ax.plot([r['block'] for r in native],[r['p95_seconds'] for r in native],'x',label='p95 (10 calls)')
    ax.set(title='Accepted native blocks: N300 / I10 / future H5',xlabel='Independent process',ylabel='Physical-action boundary seconds');ax.legend()
    save(fig,'00_native_latency')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,names,title in [(axes[0],['candidates16','comparison','candidates256'],'Candidate scaling: I3 / future H3'),
                          (axes[1],['iterations1','comparison','iterations6'],'Serial scaling: N64 / future H3')]:
        for block in range(3):
            r=[next((v for v in summaries if v['config']==n and v['block']==block),None) for n in names]
            r=[x for x in r if x]
            ax.plot([x['samples'] if ax is axes[0] else x['iterations'] for x in r],[x['p50_seconds'] for x in r],'o-',label=f'process {block}')
        ax.set(title=title,ylabel='Median physical-action call (s)',xlabel='Candidates' if ax is axes[0] else 'Iterations');ax.legend()
    save(fig,'01_scaling')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,name in zip(axes,['native','comparison']):
        r=[(k[1],v) for k,v in stages.items() if k[0]==name]
        ax.barh([k for k,v in r],[v for k,v in r]);ax.set(title=name+' instrumented stages',xlabel='Exclusive synchronized wall seconds')
    save(fig,'02_stages')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for block in range(3):
        r=[x for x in paired if x['block']==block]
        axes[0].plot([x['pair'] for x in r],[100*x['saved_fraction'] for x in r],'o-',label=f'block {block}')
    axes[0].axhline(0,color='gray');axes[0].set(title='N64/I3/H3 exact-parity history reuse',xlabel='Pair',ylabel='Wall-time reduction (%)');axes[0].legend()
    r=[x for x in memory if not x['cached']]
    axes[1].scatter([x['config'] for x in r],[x['peak_allocated_bytes']/2**30 for x in r]);axes[1].tick_params(axis='x',rotation=35)
    axes[1].set(title='Separate memory passes',ylabel='Peak allocated GiB')
    save(fig,'03_reuse_and_capacity')
    fig,ax=plt.subplots(figsize=(8,4))
    r=[x for x in quality if x['complete']]
    ax.bar([x['config']+(' cached' if x['cached'] else '')+f"\n(n={x['complete']}/3)" for x in r],[x['success_rate'] for x in r])
    ax.set(ylim=(0,1),ylabel='Success fraction among completed episodes',title='Ten-action quality pilot; censored episodes excluded')
    save(fig,'04_quality_pilot')
    # A scalar-only sampled roofline is allowed ONLY with measured traffic/reference.
    probe=[x['DRAM_bytes_per_second'] for x in samples if x['capture']=='counter-probe-metrics' and x['DRAM_bytes_per_second']]
    roofs=run/'calibrate/roofs.json'
    points=[x for x in samples if x['capture']!='counter-probe-metrics' and x['scalar_AI'] and x['scalar_FLOPs_per_second']]
    if probe and roofs.exists() and points:
        compute=max(x['FLOPs_per_second'] for x in json.loads(roofs.read_text())['gemm']); bw=max(probe)
        xs=[10**(-3+i/20) for i in range(161)]
        fig,ax=plt.subplots(figsize=(8,5))
        ax.loglog(xs,[min(compute,bw*x) for x in xs],label='Empirical FP32 / measured streaming reference')
        ax.scatter([x['scalar_AI'] for x in points],[x['scalar_FLOPs_per_second'] for x in points])
        ax.set(xlabel='Measured scalar FP32 FLOPs / DRAM byte',ylabel='Scalar FLOP/s (counter replay)',
               title='Selected launches only; scalar work and coverage incomplete')
        ax.legend(); save(fig,'05_sampled_scalar_roofline')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path)
    analyze(p.parse_args().run.resolve())
