#!/usr/bin/env python3
"""CPU-only export with explicit gaps; no reconstruction of missing counters."""
import argparse
from collections import defaultdict,Counter
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics as stats
from suite import CONFIGS,OUTPUT,config_id,final_module,plan

def json_file(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default

def write_csv(path,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in records)

def energy_rows(directory,common):
    samples=[]
    if (directory/'power.csv').exists():
        for row in csv.reader((directory/'power.csv').read_text().splitlines()):
            try:samples.append((datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp(),float(row[1])))
            except (ValueError,IndexError):continue
    result=[]
    for window in common.rows(directory/'energy-windows.jsonl'):
        values=common.integrate(samples,window['start_unix_ns']/1e9,window['end_unix_ns']/1e9)
        result.append(dict(window,**values,joules_per_invocation=values['gpu_joules']/window['invocations'] if values['gpu_joules'] is not None else None,
            status='measured' if values['coverage_fraction']>=.99 else 'partial',
            source=str(directory/'power.csv'),scope='GPU only; no idle subtraction; isolated components overlap'))
    return result

def validate_pair(measurements,counters):
    identities=[]
    for directory,part in [(measurements,'measurements'),(counters,'counters')]:
        allocation=json_file(directory/'allocation.json',{})
        if allocation.get('part')!=part or 'a40' not in allocation.get('gpu','').lower():
            raise ValueError('Wrong part or hardware: '+str(directory))
        manifest=json_file(directory/'prepared/manifest.json',{})
        if manifest.get('collection_suite')!='reach_sweep' or manifest.get('configs')!=CONFIGS:
            raise ValueError('Wrong sweep manifest: '+str(directory))
        identities.append(allocation.get('prepared_manifest_sha256'))
    if not identities[0] or identities[0]!=identities[1]:raise ValueError('Parts were not produced from the same prepared snapshot')

def main():
    p=argparse.ArgumentParser();p.add_argument('measurements',type=Path);p.add_argument('counters',type=Path)
    p.add_argument('--nsys');p.add_argument('--output',type=Path);a=p.parse_args()
    validate_pair(a.measurements,a.counters)
    analysis=final_module('assemble')
    import common
    out=a.output or OUTPUT/'analysis'/f'{a.measurements.name}__{a.counters.name}'
    out.mkdir(parents=True,exist_ok=True)
    latency=[];stages=[];memory=[];energy=[];kernel_rows=[];counter_rows=[];coverage=[];summaries=[]
    probe=analysis.metrics(a.counters/'n64-i3/probe-metrics.csv')
    bw=max((r['bandwidth_byte_per_second'] for r in probe if r['bandwidth_byte_per_second']),default=None)
    cal=json_file(a.counters/'n64-i3/calibrate/roofs.json',{})
    compute=max((r['FLOPs_per_second'] for r in cal.get('gemm',[])),default=None)
    for name,config in CONFIGS.items():
        common.CONFIG.clear();common.CONFIG.update(config)
        analysis.CONFIG=common.CONFIG
        identity=dict(config=name,config_id=config_id(config),**config,gpu='A40')
        m=a.measurements/name;c=a.counters/name;dest=out/name;dest.mkdir(exist_ok=True)
        stable=[];medians=[]
        for block in range(3):
            folder=m/f'clean-{block}';calls=[r for r in common.rows(folder/'calls.jsonl') if r['kind']=='measured']
            warm=common.rows(folder/'warmup.jsonl');drift=common.rows(folder/'drift.jsonl')
            accepted=len(calls)==6 and bool(warm and warm[-1]['converged']) and bool(drift and drift[-1]['passed'] and drift[-1]['replay_plan_identical']) and (folder/'complete.json').exists()
            stable.append(accepted)
            if calls:medians.append(stats.median(r['seconds'] for r in calls))
            latency.append(dict(identity,block=block,count=len(calls),median_seconds=stats.median(r['seconds'] for r in calls) if calls else None,
                accepted_stable_block=accepted,source=str(folder/'calls.jsonl')))
            memory.extend(dict(r,**identity) for r in common.rows(folder/'memory.jsonl'))
        stage_input=common.rows(m/'diagnostics/stages.jsonl');by_decision=defaultdict(list)
        for r in stage_input:by_decision[r['decision']].append(r)
        complete_decisions=[]
        for decision,records in by_decision.items():
            end=next((r for r in records if r['leaf_stage_id']=='end_to_end'),None)
            if not end or abs(sum(r['exclusive_seconds'] for r in records)-end['inclusive_seconds'])>1e-4:continue
            complete_decisions.append(decision);grouped=defaultdict(float)
            for r in records:grouped[r['group_id']]+=r['exclusive_seconds']
            for stage,seconds in grouped.items():
                share=seconds/end['inclusive_seconds']
                stages.append(dict(identity,decision=decision,stage=stage,seconds=seconds,total_seconds=end['inclusive_seconds'],
                    share=share,amdahl_2x=common.amdahl(share,2),amdahl_ideal=common.amdahl(share),
                    boundary='exclusive synchronized wall; not clean critical path',source=str(m/'diagnostics/stages.jsonl')))
        native=[];timeline_status={'status':'missing'}
        if (m/'timeline/shapes.json').exists():
            shapes=json_file(m/'timeline/shapes.json');common.dump(dest/'shapes.json',shapes)
            if a.nsys or (dest/'timeline.sqlite').exists():native,timeline_status=analysis.timeline(m,dest,a.nsys,identity)
            else:timeline_status={'status':'shapes_only','note':'Supply --nsys to export native kernel correlation on CPU'}
        kernel_rows.extend(native)
        for phase in ['energy','isolated-energy']:
            energy.extend(dict(r,**identity) for r in energy_rows(m/phase,common))
        target_summary={}
        shapes=json_file(m/'timeline/shapes.json',[])
        for target,info in common.TARGETS.items():
            file=c/f'counter-{target}-metrics.csv';samples=analysis.metrics(file)
            candidates=[s for s in shapes if s['module']==info['path'].removesuffix('.forward') and analysis.batch(s)==config['samples']]
            selected=candidates[info['invocation']]['shape_id'] if len(candidates)>info['invocation'] else None
            reference=[r for r in native if selected and selected in r['ancestor_shape_ids']]
            counts=Counter(r['kernel_name'] for r in samples);matched=0
            for r in reference:
                if counts[r['kernel_name']]>0:matched+=r['kernel_seconds'];counts[r['kernel_name']]-=1
            total=sum(r['kernel_seconds'] for r in reference)
            fraction=matched/total if total else None
            finished=(c/f'counter-{target}/complete.json').exists()
            complete_metrics=bool(samples) and all(all(r[k] is not None for k in ['counter_seconds','scalar_fp32_flops','dram_read_bytes','dram_write_bytes']) for r in samples)
            target_summary[target]=dict(kernel_records=len(samples),worker_completed=finished,
                complete_scalar_metrics=complete_metrics,selected_invocation_time_coverage=fraction)
            coverage.append(dict(identity,target=target,**target_summary[target],whole_stage_coverage=None,
                note='Selected invocation only; symbol/multiplicity matching across separate captures'))
            for r in samples:counter_rows.append(dict(r,**identity,target=target,stage=info['stage'],
                source=str(file),worker_completed=finished,selected_invocation_time_coverage=fraction,
                compute_reference_FLOPs=compute,dram_reference_bytes_per_second=bw,
                scalar_only=True,overlap='Parent predictor includes child attention/GEMM; do not sum targets'))
        de=[r for r in energy if r['config']==name and r['target']=='decision' and r['status']=='measured']
        summaries.append(dict(identity,stable_blocks=sum(stable),observed_block_median_mean_seconds=stats.mean(medians) if medians else None,
            complete_stage_decisions=len(complete_decisions),timeline=timeline_status,
            decision_energy_windows=len(de),decision_joules_mean=stats.mean(r['joules_per_invocation'] for r in de) if de else None,
            counter_targets=target_summary))
    tables={'latency':latency,'stages':stages,'memory':memory,'energy':energy,'native_kernels':kernel_rows,
            'counter_kernels':counter_rows,'counter_coverage':coverage}
    for name,records in tables.items():common.dump(out/(name+'.json'),records);write_csv(out/(name+'.csv'),records)
    phase_coverage=[]
    for directory,part in [(a.measurements,'measurements'),(a.counters,'counters')]:
        actual={(r['config'],r['label']):r for r in json_file(directory/'phase-status.json',[])}
        for task in plan(part):phase_coverage.append(dict(task,part=part,status=actual.get((task['config'],task['label']),{}).get('status','missing')))
    common.dump(out/'summary.json',summaries);common.dump(out/'phase_coverage.json',phase_coverage)
    lines=['# Reach sweep evidence audit','',
        'Two one-hour jobs. Missing/partial observations remain explicit. Six clean calls per process cannot establish reliable tail latency. Unconverged blocks are descriptive only.',
        '', '| Config | Stable clean blocks / 3 | Complete stage decisions / 3 | Energy windows / 3 | GPU J/decision |',
        '|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"| {r['config_id']} | {r['stable_blocks']} | {r['complete_stage_decisions']} | {r['decision_energy_windows']} | {r['decision_joules_mean']} |")
    lines+=['','Inspect `phase_coverage.json` and `counter_coverage.csv` before using results. Kernel replay measurements are selected scalar-FP32 samples; missing arithmetic is never filled with zero. Parent/child counter and isolated-energy targets overlap.',
        '', 'Stage shares use instrumented wall time, not clean latency. Amdahl bounds are hypothetical. Energy is GPU total without idle subtraction. Native kernel sums are separate from stage wall intervals. No new task-quality or history-reuse intervention study is included.',
        '', f'Measurement source: `{a.measurements}`',f'Counter source: `{a.counters}`']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(out)

if __name__=='__main__':main()
