#!/usr/bin/env python3
"""CPU-only tables/figures for Reach characterization; no GPU or scheduler actions."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import statistics as st

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('energy',HERE/'reach-sweep-energy.py')
energy=importlib.util.module_from_spec(spec);spec.loader.exec_module(energy)

def records(path):
    result=[]
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:pass # preserve completed rows after timeout
    return result

def write_csv(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--figures',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    files=sorted(a.run.glob('*/calls.jsonl'))
    if (a.run/'results.jsonl').exists():files=[a.run/'results.jsonl']
    telemetry=[]
    if (a.run/'power.csv').exists():
        for r in csv.reader((a.run/'power.csv').open()):
            try:telemetry.append((datetime.strptime(r[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp(),float(r[1])))
            except (ValueError,IndexError):pass
    telemetry=sorted(dict(telemetry).items())
    summary=[];all_calls=[];stage_rows=[];groups=defaultdict(list);overheads=[]
    spec=importlib.util.spec_from_file_location('char',HERE/'reach-characterize.py')
    char=importlib.util.module_from_spec(spec);spec.loader.exec_module(char)
    for f in files:
        data=records(f);block=f.parent.name
        if any(x.get('kind')=='metadata' for x in data):block='historical-single-run'
        idle=[x for x in data if x.get('kind')=='idle'];idle_power=None
        try:
            if len(idle)==2:
                idle_power=sum(energy.integrate(telemetry,x['start_unix_ns']/1e9,x['end_unix_ns']/1e9) for x in idle)/sum((x['end_unix_ns']-x['start_unix_ns'])/1e9 for x in idle)
        except ValueError:pass
        by_point=defaultdict(list)
        for x in data:
            if x.get('kind')!='call':continue
            point=x.get('point',x)
            row=dict(block=block,phase=x['phase'],samples=point['samples'],iterations=point['iterations'],horizon=point['horizon'],
                elites=point.get('topk',point.get('elites')),repeat=x['repeat'],wall_seconds=x['wall_seconds'],
                cpu_seconds=x['cpu_seconds'],cuda_span_seconds=x['cuda_span_seconds'],energy_joules=None,above_idle_joules=None,
                energy_status='not integrated outside measured phase')
            if x['phase']=='measured':
                try:
                    row['energy_joules']=energy.integrate(telemetry,x['start_unix_ns']/1e9,x['end_unix_ns']/1e9)
                    duration=(x['end_unix_ns']-x['start_unix_ns'])/1e9
                    if idle_power is not None:row['above_idle_joules']=row['energy_joules']-idle_power*duration
                    row['energy_status']='covered; dynamic available' if idle_power is not None else 'covered; idle baseline unavailable'
                except ValueError as e:row['energy_status']=str(e)
                by_point[point['samples']].append(row)
            all_calls.append(row)
        for n,rs in by_point.items():
            walls=[x['wall_seconds'] for x in rs];joules=[x['energy_joules'] for x in rs if x['energy_joules'] is not None]
            dynamic=[x['above_idle_joules'] for x in rs if x['above_idle_joules'] is not None]
            summary.append(dict(block=block,samples=n,iterations=rs[0]['iterations'],horizon=rs[0]['horizon'],elites=rs[0]['elites'],
                measured_calls=len(rs),median_seconds=st.median(walls),mean_seconds=st.mean(walls),p95_seconds=char.sweep.percentile(walls,.95),
                median_joules=st.median(joules) if joules else None,median_above_idle_joules=st.median(dynamic) if dynamic else None,
                model_resident_idle_watts=idle_power,cpu_core_equivalent=sum(x['cpu_seconds'] for x in rs)/sum(walls)))
        sf=f.parent/'stages.jsonl'
        if sf.exists():
            sr=records(sf);per=defaultdict(float)
            for x in sr:
                stage_rows.append(dict(block=block,**x))
                per[x['decision'],x['group_id']]+=x['exclusive_seconds']
                if x['leaf_stage_id']=='end_to_end':overheads.append(dict(block=block,decision=x['decision'],clean_seconds=x['paired_clean_seconds'],stage_seconds=x['inclusive_seconds'],ratio=x['inclusive_seconds']/x['paired_clean_seconds']))
            for (decision,group),secs in per.items():groups[block,group].append(secs)
        else:
            for x in data:
                if x.get('kind')=='stages':
                    # Old aggregate cannot split initial/subsequent action embedding.
                    per=defaultdict(float)
                    for name,v in x['stages'].items():
                        group=char.GROUPS[name] if name!='encode_actions' else 'Action embeddings (initial/future unresolved)'
                        per[group]+=v['self_seconds']
                    for group,secs in per.items():groups[block,group].append(secs)
    stage_summary=[dict(task='reach-v3',block=b,measurement_kind='in_call_stage',group_id=g,repetitions=len(v),mean_seconds=st.mean(v),
         FLOPs=None,DRAM_bytes=None,AI=None,achieved_rate=None,counter_coverage=None,bottleneck=None,
         evidence='synchronized exclusive wall timing',confidence='within-run only; counters unavailable') for (b,g),v in groups.items()]
    write_csv(a.output/'calls.csv',all_calls);write_csv(a.output/'summary.csv',summary)
    write_csv(a.output/'stages.csv',stage_rows);write_csv(a.output/'stage_summary.csv',stage_summary);write_csv(a.output/'instrumentation-overhead.csv',overheads)
    baseline=[x['median_seconds'] for x in summary if x['block'].startswith('clean-') and x['samples']==300]
    uncertainty={'independent_baseline_blocks':len(baseline),'block_medians_seconds':baseline,
        'block_median_range_seconds':[min(baseline),max(baseline)] if baseline else None,
        'block_median_sample_stdev_seconds':st.stdev(baseline) if len(baseline)>1 else None,
        'caveat':'Three blocks in one allocation do not establish cross-node uncertainty. No reliable p99 claim.'}
    (a.output/'uncertainty.json').write_text(json.dumps(uncertainty,indent=2)+'\n')
    notes=['# Reach-v3 DINO-WM characterization notes','',f'Source artifacts: {a.run.resolve()}','',
           'Only collected evidence is plotted. Clean timing, instrumented timing and historical results are separate. Missing counters/quality/device comparisons remain unmeasured.','']
    for row in summary:
        notes += [f"- Observation: {row['block']}, N={row['samples']}, I={row['iterations']}, H={row['horizon']}: median {row['median_seconds']:.4f} s, p95 {row['p95_seconds']:.4f} s over {row['measured_calls']} calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality."]
    for row in stage_summary:
        notes += [f"- Observation: {row['group_id']} in {row['block']} averages {row['mean_seconds']:.6f} s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware."]
    (a.output/'presentation_notes.md').write_text('\n'.join(notes)+'\n')
    if a.figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if summary:
            fig,ax=plt.subplots(figsize=(10,5));labels=[f"{x['block']}\nN={x['samples']}, I={x['iterations']}" for x in summary]
            ax.bar(range(len(summary)),[x['median_seconds'] for x in summary],label='Clean wall median')
            ax.scatter(range(len(summary)),[x['p95_seconds'] for x in summary],color='black',label='p95 (interpolated)')
            ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right');ax.set_ylabel('Seconds / planning decision');ax.set_title('Reach-v3 · DINO-WM · fixed real fixture · FP32 / TF32 off');ax.legend();fig.tight_layout()
            for ext in ['png','pdf']:fig.savefig(a.output/f'clean-latency.{ext}',dpi=180)
            plt.close(fig)
        if stage_summary:
            blocks=list(dict.fromkeys(x['block'] for x in stage_summary));names=list(dict.fromkeys(x['group_id'] for x in stage_summary));fig,ax=plt.subplots(figsize=(10,6));bottom=[0.]*len(blocks)
            for group in names:
                values=[sum(x['mean_seconds'] for x in stage_summary if x['block']==b and x['group_id']==group) for b in blocks]
                ax.bar(blocks,values,bottom=bottom,label=group);bottom=[x+y for x,y in zip(bottom,values)]
            ax.set_ylabel('Exclusive instrumented seconds / decision');ax.set_title('Reach-v3 · separate stage pass; not clean latency');ax.legend(bbox_to_anchor=(1.01,1));fig.tight_layout()
            for ext in ['png','pdf']:fig.savefig(a.output/f'stage-time.{ext}',dpi=180)
            plt.close(fig)
    print(a.output)
if __name__=='__main__':main()
