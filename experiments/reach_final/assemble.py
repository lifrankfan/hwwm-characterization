#!/usr/bin/env python3
"""CPU-only evidence assembly. Exit 2 on incomplete required Reach evidence."""
import argparse
from collections import defaultdict,Counter
import csv
from datetime import datetime,timezone
import io
import json
import math
from pathlib import Path
import sqlite3
import statistics
import subprocess
from common import OUTPUT,TARGETS,METRICS,CONFIG,dump,rows,amdahl,integrate,sha

def base(run,m,gpu):
 return dict(model='dino_wm',task='reach_v3',gpu=gpu,run_id=run.name,config_id='N64-E8-I3-futureH3',
  checkpoint_sha256=m['source_and_asset_sha256'][m['checkpoint']],
  input_sha256=m['source_and_asset_sha256'][m['fixture']],
  source_revision_or_hash=m['source_and_asset_sha256'].get(str(Path(m['root'])/'experiments/reach_final/worker.py')),
  precision='FP32; TF32 disabled',boundary='CPU observations to first physical CPU action',
  missing_reason=None)

def batch(info):
 x=info['arguments'][0]
 if 'visual' in x:x=x['visual']
 return x.get('shape',[None])[0]

def timeline(run,out,nsys,common):
 database=out/'timeline.sqlite'
 if not database.exists():
  if not nsys: return [],dict(status='missing',reason='Supply --nsys for raw trace export')
  r=subprocess.run([nsys,'export','--type','sqlite','--output',str(database),str(run/'timeline.nsys-rep')],capture_output=True,text=True,timeout=300)
  dump(out/'timeline-export.json',dict(returncode=r.returncode,stderr=r.stderr))
  if r.returncode!=0:return [],dict(status='failed',reason='Nsight SQLite export failed')
 db=sqlite3.connect(database);db.row_factory=sqlite3.Row
 names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
 def read(name):return [dict(r) for r in db.execute('SELECT * FROM "'+name+'"')] if name in names else []
 strings={r['id']:r['value'] for r in read('StringIds')}
 shapes_path=run/'timeline/shapes.json'
 if not shapes_path.exists():db.close();return [],dict(status='missing',reason='Native shape ranges missing')
 shapes={r['shape_id']:r for r in json.loads(shapes_path.read_text())}
 occurrence=defaultdict(int)
 for shape in shapes.values():
  shape['module_invocation']=occurrence[shape['module']];occurrence[shape['module']]+=1
  if shape['module']=='predict':
   shape['iteration']=shape['module_invocation']//CONFIG['horizon']
   shape['predictor_step']=shape['module_invocation']%CONFIG['horizon']
  elif shape['module']=='encode_obs' and batch(shape)==CONFIG['samples']:
   shape['iteration']=shape['module_invocation']-1
 runtime=defaultdict(list)
 for r in read('CUPTI_ACTIVITY_KIND_RUNTIME'):runtime[r.get('correlationId')].append(r)
 ranges=defaultdict(list)
 for r in read('NVTX_EVENTS'):
  text=r.get('text') or strings.get(r.get('textId'),'')
  if r.get('end') and text.startswith('FINAL|'):
   r['shape_id']=text.split('|')[1];ranges[r.get('globalTid')].append(r)
 def ancestors(identity):
  ids=[]
  while identity and identity in shapes:
   if identity in ids:raise ValueError('Cycle in shape hierarchy')
   ids.append(identity);identity=shapes[identity]['parent_shape_id']
  return ids
 result=[]
 for event in read('CUPTI_ACTIVITY_KIND_KERNEL'):
  launches=runtime[event.get('correlationId')];candidates=[]
  if len(launches)==1:
   r=launches[0];candidates=[v for v in ranges[r.get('globalTid')] if v['start']<=r['start'] and v['end']>=r['end']]
  parent=min(candidates,key=lambda v:v['end']-v['start']) if candidates else None
  shape=shapes.get(parent['shape_id']) if parent else None;chain=ancestors(shape['shape_id']) if shape else []
  stage='Unmapped GPU work'
  for identity in reversed(chain):
   ancestor=shapes[identity]
   if ancestor['module']=='encode_obs':stage='Encode goal' if batch(ancestor)==1 else 'Encode candidate histories';break
   if ancestor['module']=='predict':stage='Predict candidate futures';break
  if stage=='Unmapped GPU work' and shape:stage=shape['stage']
  context=next((shapes[i] for i in chain if 'iteration' in shapes[i]),{})
  result.append(dict(common,stage=stage,leaf=shape['module'] if shape else None,
   iteration=context.get('iteration'),predictor_step=context.get('predictor_step'),
   kernel_family=shape['stage'] if shape else 'unmapped',storage_dtype='float32',
   accumulation_dtype=None,
   shape=shape['arguments'] if shape else None,stride='retained per tensor in shape',
   shape_id=shape['shape_id'] if shape else None,ancestor_shape_ids=chain,
   kernel_name=strings.get(event.get('demangledName'),str(event.get('demangledName'))),
   correlation_id=event.get('correlationId'),kernel_seconds=(event['end']-event['start'])/1e9,
   start_ns=event['start'],end_ns=event['end'],invocations=1,
   measurement_kind='in_call_stage',timing_method='CUDA kernel duration, unique innermost CPU launch range',
   status='measured' if shape else 'partial',source_path=str(run/'timeline.nsys-rep')))
 db.close()
 total=sum(r['kernel_seconds'] for r in result);mapped=sum(r['kernel_seconds'] for r in result if r['shape_id'])
 for r in result:
  r.update(share=r['kernel_seconds']/total if total else None,share_denominator='sum of all captured CUDA kernel durations; not wall critical path',mapped_time_fraction=mapped/total if total else None)
 return result,dict(status='measured' if result else 'missing',kernel_count=len(result),
  kernel_seconds_sum=total,mapped_time_fraction=mapped/total if total else None,
  note='Kernel sums can overlap streams; not a critical-path fraction. Unmapped rows retained.')

def metrics(path):
 if not path.exists():return []
 lines=path.read_text(errors='replace').splitlines()
 start=next((i for i,line in enumerate(lines) if '"Kernel Name"' in line and
  (('"Metric Name"' in line and '"Metric Value"' in line) or '"gpu__time_duration.sum"' in line)),None)
 if start is None:return []
 grouped=defaultdict(dict)
 reader=csv.DictReader(io.StringIO('\n'.join(lines[start:])))
 long_format='Metric Name' in reader.fieldnames
 units={}
 for row in reader:
  if not long_format and not row.get('ID'):
   # Nsight 2026 raw CSV: metric columns, followed by a separate units row.
   if row.get('gpu__time_duration.sum'):units=row
   continue
  if not row.get('Kernel Name'):continue
  items=[(row.get('Metric Name'),row.get('Metric Value'),row.get('Metric Unit'))] if long_format else [
   (name,row.get(name),units.get(name)) for name in reader.fieldnames if '__' in name]
  for name,raw,unit in items:
   try:value=float(raw.replace(',',''))
   except (ValueError,TypeError,AttributeError):continue
   if not math.isfinite(value):continue
   grouped[(row.get('ID'),row.get('Kernel Name'))][name]=(value,unit)
 result=[]
 for (identity,kernel),m in grouped.items():
  def value(name,unit):
   item=m.get(name)
   return item[0] if item and item[1] in unit else None
  t=m.get('gpu__time_duration.sum');scale={'nsecond':1e-9,'ns':1e-9,'usecond':1e-6,'us':1e-6,'msecond':1e-3,'ms':1e-3,'second':1.,'s':1.}
  seconds=t[0]*scale[t[1]] if t and t[1] in scale else None
  read=value('dram__bytes_read.sum',{'byte','B'});write=value('dram__bytes_write.sum',{'byte','B'})
  inst=[value(n,{'inst','instruction','instructions'}) for n in METRICS[3:]]
  flop=inst[0]+inst[1]+2*inst[2] if all(x is not None for x in inst) else None
  traffic=read+write if read is not None and write is not None else None
  result.append(dict(launch_id=identity,kernel_name=kernel,counter_seconds=seconds,dram_read_bytes=read,dram_write_bytes=write,
    scalar_fp32_flops=flop,arithmetic_intensity_flop_per_byte=flop/traffic if flop is not None and traffic else None,
    rate_flop_per_second=flop/seconds if flop is not None and seconds else None,
    bandwidth_byte_per_second=traffic/seconds if traffic is not None and seconds else None,
    metric_names_units={k:dict(value=v[0],unit=v[1]) for k,v in m.items()}))
 return result

def counters(run,native,common):
 probe=metrics(run/'probe-metrics.csv')
 bandwidth=max((r['bandwidth_byte_per_second'] for r in probe if r['bandwidth_byte_per_second']),default=None)
 cal=run/'calibrate/roofs.json'
 compute=max((r['FLOPs_per_second'] for r in json.loads(cal.read_text())['gemm']),default=None) if cal.exists() else None
 shapes_path=run/'timeline/shapes.json';shapes=json.loads(shapes_path.read_text()) if shapes_path.exists() else []
 result=[];coverage=[]
 for name,target in TARGETS.items():
  filename=run/(f'counter-{name}-metrics.csv');samples=metrics(filename)
  path=target['path'].removesuffix('.forward')
  candidates=[s for s in shapes if s['module']==path and batch(s)==CONFIG['samples']]
  selected=candidates[target['invocation']]['shape_id'] if len(candidates)>target['invocation'] else None
  reference=[r for r in native if selected and selected in r['ancestor_shape_ids']]
  remaining=Counter(r['kernel_name'] for r in samples);matched=0.
  for r in reference:
   if remaining[r['kernel_name']]>0:matched+=r['kernel_seconds'];remaining[r['kernel_name']]-=1
  total=sum(r['kernel_seconds'] for r in reference)
  cov=matched/total if total else None
  coverage.append(dict(target=name,native_selected_kernels=len(reference),counter_kernels=len(samples),
   selected_invocation_time_coverage=cov,whole_stage_time_coverage=None,
   scope='Matching kernel names with multiplicity within selected native invocation; no extrapolation to all decisions/layers'))
  for r in samples:
   accepted=all(r[k] is not None for k in ['counter_seconds','dram_read_bytes','dram_write_bytes','scalar_fp32_flops','arithmetic_intensity_flop_per_byte','rate_flop_per_second']) and compute is not None and bandwidth is not None
   result.append(dict(common,**r,target=name,stage=target['stage'],measurement_kind='counter_replay',
     native_instance=selected,shape=candidates[target['invocation']]['arguments'] if selected else None,
     stride='retained in shape',flops=r['scalar_fp32_flops'],occurrences=1,
     roof_source=[str(run/'probe-metrics.csv'),str(cal)],coverage_source=str(run/'timeline.nsys-rep'),
     status='measured_scalar_sample' if accepted else 'partial',source_path=str(filename),
     compute_roof_flop_per_second=compute,dram_roof_byte_per_second=bandwidth,
     selected_invocation_time_coverage=cov,whole_stage_time_coverage=None,
     math_mode='strict FP32; scalar work only; unsupported arithmetic not included',
     flop_accounting='thread FADD + FMUL + 2*FFMA; no warp multiplier',
     cache_policy='all',clock_policy='none',replay_policy='kernel replay; selected native invocation',
     caveat='Empirical calibration reference; dynamic clocks and replay/cache effects retained. Parent predictor and child attention/GEMM overlap.'))
 return result,coverage

def energy(run,common):
 file=run/'energy/power.csv';samples=[]
 if file.exists():
  for r in csv.reader(file.read_text().splitlines()):
   try:
    sample=(datetime.strptime(r[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp(),float(r[1]))
    if math.isfinite(sample[1]) and sample[1]>=0:samples.append(sample)
   except (ValueError,IndexError):continue
 decision=[];stages=[]
 for window in rows(run/'energy/energy-windows.jsonl'):
  begin=window['start_unix_ns']/1e9;end=window['end_unix_ns']/1e9;values=integrate(samples,begin,end)
  energy_per=values['gpu_joules']/window['invocations'] if values['gpu_joules'] is not None else None
  peak=max((p for t,p in samples if begin<=t<=end),default=None)
  row=dict(common,**window,**values,gpu_joules_per_invocation=energy_per,peak_sampled_watts=peak,
   stage=TARGETS.get(window['target'],{}).get('stage'),native_or_isolated=window['measurement_kind'],
   invocations_in_window=window['invocations'],window_seconds=end-begin,elapsed_seconds=end-begin,
   gpu_joules_per_window=values['gpu_joules'],start_timestamp=begin,end_timestamp=end,
   integration_method='clipped trapezoids; gaps above 0.5 seconds excluded',
   clock_alignment_method='UTC host timestamps for window and nvidia-smi samples',
   baseline_method='total GPU energy, no idle subtraction',power_trace_path=str(file),
   status='measured' if values['coverage_fraction']>=.99 else 'partial',source_path=str(file),
   uncertainty_note='Telemetry sample-window estimate; peak is sampled power, not instantaneous peak. Isolated windows are not native stage attribution.')
  (decision if window['target']=='decision' else stages).append(row)
 return decision,stages

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--nsys');p.add_argument('--allow-partial',action='store_true')
 a=p.parse_args();run=a.run.resolve();out=run/'analysis';out.mkdir(exist_ok=True)
 m=json.loads((run/'prepared/manifest.json').read_text());allocation=json.loads((run/'allocation.json').read_text())
 common=base(run,m,allocation['gpu']);failures=[]
 complete=json.loads((run/'completion.json').read_text()) if (run/'completion.json').exists() else {}
 if not complete.get('source_consistent'):failures.append('Missing/failed source consistency')
 for name,cap in __import__('common').PHASES:
  if not (run/name/'complete.json').exists():failures.append('Missing successful phase: '+name)
 for label in ['timeline']+['counter-'+name for name in TARGETS]:
  parity=rows(run/label/'capture-parity.jsonl')
  if len(parity)!=1 or parity[0].get('status')!='passed':failures.append('Missing capture parity: '+label)
 try:native,trace_status=timeline(run,out,a.nsys or allocation.get('tools',{}).get('nsys'),common)
 except Exception as e:native=[];trace_status=dict(status='failed',reason=str(e))
 if trace_status.get('status')!='measured':failures.append('Native timeline mapping unavailable')
 stages=rows(run/'diagnostics/stages.jsonl');bounds=[]
 eq=rows(run/'diagnostics/equivalence.jsonl')
 if len(eq)!=5 or not all(r['status']=='passed' and r.get('predictor_calls')==9 for r in eq):failures.append('Missing stage instrumentation parity / predictor counts')
 if len({r['decision'] for r in stages})!=3:failures.append('Missing three stage decompositions')
 for decision in sorted({r['decision'] for r in stages}):
  rr=[r for r in stages if r['decision']==decision];total=next(r['inclusive_seconds'] for r in rr if r['leaf_stage_id']=='end_to_end')
  shares=defaultdict(float)
  for r in rr:shares[r['group_id']]+=r['exclusive_seconds']/total
  for stage,f in shares.items():
   for speedup in [2,None]:bounds.append(dict(common,stage=stage,decision=decision,measurement_kind='hypothetical_bound',
     measured_share=f,assumed_stage_speedup=speedup,ideal_elimination=speedup is None,
     whole_call_speedup_bound=amdahl(f,speedup),status='derived_qualified',
     infinite_bound=(speedup is None and f==1),share_source=str(run/'diagnostics/stages.jsonl'),
     overhead_assumptions='zero optimization overhead',critical_path_eligibility=False,
     source_path=str(run/'diagnostics/stages.jsonl'),share_method='nested exclusive synchronized wall',
     caveat='Instrumented approximation, not a clean critical-path decomposition; no optimization overhead included'))
 points,coverage=counters(run,native,common)
 for target in TARGETS:
  if not any(r['target']==target and r['status']=='measured_scalar_sample' for r in points):failures.append('No usable roofline point: '+target)
  cov=next(r['selected_invocation_time_coverage'] for r in coverage if r['target']==target)
  if cov is None or cov<.95:failures.append('Selected-invocation counter coverage below 95% or unknown: '+target)
 decisions,stage_energy=energy(run,common)
 if len([r for r in decisions if r['status']=='measured'])<3:failures.append('Fewer than three accepted decision energy windows')
 for target in TARGETS:
  if len([r for r in stage_energy if r['target']==target and r['status']=='measured'])<3:failures.append('Incomplete isolated energy windows: '+target)
 paired=[];clean=[]
 for block in range(3):
  cc=rows(run/f'clean-{block}/calls.jsonl');measured=[r for r in cc if r['kind']=='measured']
  dd=rows(run/f'clean-{block}/drift.jsonl')
  if len(measured)!=10 or not all(r.get('warmup_converged') for r in measured) or not dd or not all(r['passed'] and r['replay_plan_identical'] for r in dd):failures.append(f'Invalid clean block {block}')
  clean.extend(dict(common,**r,source_path=str(run/f'clean-{block}/calls.jsonl')) for r in measured)
  eq=rows(run/f'paired-{block}/equivalence.jsonl')
  if len(eq)!=5 or not all(r['status']=='passed' for r in eq):failures.append(f'Missing five-seed parity block {block}')
  memory={r['cached']:r for r in rows(run/f'paired-{block}/memory.jsonl')}
  extra_peak=memory[True]['peak_allocated_bytes']-memory[False]['peak_allocated_bytes'] if set(memory)=={False,True} else None
  pairs=defaultdict(dict)
  for r in rows(run/f'paired-{block}/calls.jsonl'):
   if r['kind']=='paired':pairs[r['pair']][r['cached']]=r
  if len(pairs)!=10:failures.append(f'Missing pairs block {block}')
  for pair,v in pairs.items():
   if set(v)!={False,True}:failures.append(f'Incomplete pair {block}/{pair}');continue
   match=v[False]['plan_sha256']==v[True]['plan_sha256']
   if not match:failures.append(f'Plan mismatch {block}/{pair}')
   paired.append(dict(common,intervention='DINO-WM history reuse',block=block,pair=pair,
    reference_seconds=v[False]['seconds'],optimized_seconds=v[True]['seconds'],
    relative_reduction=1-v[True]['seconds']/v[False]['seconds'],order=v[False]['order'],parity_status=match,
    aggregation_method='individual pair; retain process blocks for subsequent uncertainty analysis',
    parity_source=str(run/f'paired-{block}/equivalence.jsonl'),extra_peak_bytes=extra_peak,
    measurement_kind='whole_call',status='measured' if match else 'invalid',source_path=str(run/f'paired-{block}/calls.jsonl')))
 tables={'unified_stage_shape_kernel':native,'amdahl':bounds,'interventions':paired,'roofline':points,
         'decision_energy':decisions,'stage_energy':stage_energy,'clean_calls':clean}
 # Preserve the integration contract; unknowns stay null, never invented zeros.
 contract=json.loads((OUTPUT/'schema.json').read_text())
 for name,values in tables.items():
  for row in values:
   for field in contract['common_required_fields']+contract['tables'].get(name,[]):row.setdefault(field,None)
   missing=[field for field in contract['tables'].get(name,[]) if row[field] is None]
   if missing:row['missing_reason']='Unmeasured or not applicable fields: '+', '.join(missing)
 for name,values in tables.items():dump(out/(name+'.json'),dict(rows=values))
 dump(out/'counter_coverage.json',coverage);dump(out/'timeline_summary.json',trace_status)
 dump(out/'acceptance.json',dict(status='accepted_selected_reach_scope' if not failures else 'incomplete',failures=failures,
  whole_stage_counter_coverage='not established by selected-invocation coverage',
  four_workload_deliverables_complete=False,reason='TD-MPC2 Cheetah/Reach and PushT evidence must be imported separately'))
 dump(out/'evidence-package.json',dict(schema_version=1,scope=common,tables=tables,
  acceptance=json.loads((out/'acceptance.json').read_text()),
  raw_run=str(run),manifest_sha256=sha(run/'prepared/manifest.json')))
 print(json.dumps(dict(output=str(out),failures=failures),indent=2))
 if failures and not a.allow_partial:raise SystemExit(2)

if __name__=='__main__':main()
