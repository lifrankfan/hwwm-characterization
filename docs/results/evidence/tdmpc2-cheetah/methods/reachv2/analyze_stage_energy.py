"""Export isolated A40 energy and native operator shapes into durable tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
from profiling.stages import STAGE_GROUPS, MAIN_GROUPS
from profiling.common import write_csv


def main():
    p=argparse.ArgumentParser(); p.add_argument('--raw',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    raw=a.raw.resolve(); out=a.output.resolve()
    summary=json.loads((raw/'summary.json').read_text())
    if summary['status']!='complete': raise RuntimeError('Incomplete raw capture')
    out.mkdir(parents=True,exist_ok=False)
    energy=list(csv.DictReader((raw/'stage_energy.csv').open()))
    totals=[]
    for group in MAIN_GROUPS:
        rows=[r for r in energy if r['group_id']==group]
        if len(rows)!=3 or any(r['status']!='complete' for r in rows): raise RuntimeError('Incomplete group '+group)
        values=[float(r['energy_per_bundle_J']) for r in rows]
        totals.append(dict(group_id=group,measurement_kind='isolated_component',occurrences_per_bundle=int(rows[0]['occurrences_per_bundle']),mean_bundle_J=statistics.mean(values),min_bundle_J=min(values),max_bundle_J=max(values),std_bundle_J=statistics.stdev(values),above_idle_bundle_J=statistics.mean(float(r['above_idle_per_bundle_J']) for r in rows),mean_invocation_J=statistics.mean(float(r['energy_per_invocation_J']) for r in rows),mean_power_W=statistics.mean(float(r['average_power_W']) for r in rows),native_in_call_energy_J=None))
    write_csv(out/'stage_energy_summary.csv',totals)
    shapes=json.loads((raw/'shapes/operators_detailed.json').read_text())
    for r in shapes: r['group_id']=STAGE_GROUPS.get(r['leaf_stage_id'],'unmapped')
    compact={}
    def shape_only(x):
        if isinstance(x,dict): return x.get('shape', {k:shape_only(v) for k,v in x.items()})
        if isinstance(x,list): return [shape_only(v) for v in x]
        return x
    for r in shapes:
        selected=any(op in r['operator'] for op in ('addmm','bmm','topk','randn','index.Tensor','index_select','sum.dim'))
        if not selected: continue
        row=dict(group_id=r['group_id'],leaf_stage_id=r['leaf_stage_id'],operator=r['operator'],input_shapes=json.dumps(shape_only(r['inputs'])),output_shapes=json.dumps(shape_only(r['outputs'])))
        key=tuple(row.values())
        if key not in compact: compact[key]={**row,'invocations_per_decision':0}
        compact[key]['invocations_per_decision']+=r['invocations']
    write_csv(out/'stage_shapes_summary.csv',list(compact.values()))
    (out/'stage_shapes.json').write_text(json.dumps(shapes,indent=2)+'\n')
    write_csv(out/'stage_shapes.csv',[{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in shapes])
    for name in ('stage_energy.csv','validation.json','metadata.json','allocation.json','source_hashes.json','extracted_stage_sources.json','summary.json'):
        shutil.copy2(raw/name,out/name)
    text=['# A40 TD-MPC2 Cheetah Run: isolated stage energy and native shapes','',
          'Baseline: N=512, I=6, H=3, 24 proposals, 64 elites, strict FP32, eager execution. Native stage shapes were freshly captured from a real replay observation using ATen dispatch, including input/output shapes, strides, dtypes and invocation contexts. See `stage_shapes_summary.csv` for selected matrix/sampling/selection/reduction shapes and invocation counts; `stage_shapes.csv` / `stage_shapes.json` contain the full census.', '',
          '**Energy is an isolated-stage experiment, not a decomposition of native decision energy.** One bundle replays every occurrence of a group from one fixed real-input decision. These repetitions change cache reuse and dependencies, include Python execution/dispatch overhead, and keep captured fixtures resident. Do not sum stage rows or compare their sum to native J/decision. Native in-call stage energy remains unresolved.', '',
          'Three consecutive sustained power blocks per group share one process. The range is observed block variation, not a confidence interval or independent-process uncertainty. GPU energy excludes CPU/system power. Above-idle energy subtracts model-and-fixture-resident idle telemetry before/after the blocks. Poll interval is 100 ms; no finer sensor resolution is asserted.', '',
          '| Stage | Occurrences/bundle | GPU J/bundle | Block range (J) | Above-idle J/bundle | GPU J/invocation |',
          '|---|---:|---:|---:|---:|---:|']
    for r in totals:
        text.append(f"| {r['group_id']} | {r['occurrences_per_bundle']} | {r['mean_bundle_J']:.6f} | {r['min_bundle_J']:.6f}–{r['max_bundle_J']:.6f} | {r['above_idle_bundle_J']:.6f} | {r['mean_invocation_J']:.6f} |")
    text+=['','A rollout/scoring invocation includes all three horizon steps; preparation includes initialization, three proposal actors and two proposal dynamics calls; tail includes actor and full five-network Q; updates include elite selection and distribution refitting.', '',
           'Validation checks native/staged agreement, then exact isolated outputs and RNG/planner state at all 27 group occurrences. Uninitialized candidate slots in proposal preparation are excluded from output comparison; they are filled by sampling before use.', '',f'Raw telemetry, integration windows, and block accounting: `{raw}`. Source hashes and extracted operations are retained with these tables.']
    (out/'report.md').write_text('\n'.join(text)+'\n')
    manifest={'raw_directory':str(raw),'raw_sha256':{str(f.relative_to(raw)):hashlib.sha256(f.read_bytes()).hexdigest() for f in raw.rglob('*') if f.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(out/'report.md')


if __name__=='__main__': main()
