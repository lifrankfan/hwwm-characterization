"""Reproduce the completion study from immutable raw captures and prior N sweep."""
import argparse,csv,hashlib,json,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from profiling.analysis import read_json,read_csv,write_csv,write_json
from completion_metrics import timeline,counter_analysis
DEVICES=('a100','a40')
GROUPS=['encode_observation','prepare_proposals','sample_candidates','rollout_and_score','estimate_tail','update_distribution','select_action','observation_h2d','action_d2h']
LABELS=['Encode observation','Prepare proposals','Sample candidates','Roll out and score','Estimate tail','Update distribution','Select action','Observation H2D','Action D2H']


def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',required=True);a=p.parse_args();raw=a.raw;out=a.output;out.mkdir(parents=True,exist_ok=True)
 tables=defaultdict(list);checks=[];kernels_by={};allcalls=[];configs=[]
 environment=read_json(raw.parent/'environment.json')
 from profiling.runtime import fixture_sidecar
 bank=Path(environment['input_bank'])
 fixture=read_json(fixture_sidecar(bank))
 obs_width=fixture['observation_shape'][0];action_width=fixture['environment']['action_dim']
 input_bytes=4*obs_width;output_bytes=4*action_width
 contract=dict(fixture['environment'],observation_shape=[obs_width],action_shape=[action_width],
               history_frames=1,history_semantics='One native Cheetah Run state vector per decision',
               frameskip=fixture['environment']['action_repeat'], input_bytes=input_bytes,
               output_bytes=output_bytes, fixture=fixture, paths=environment)
 write_json(out/'environment_contract.json',contract)
 def check(name,value,evidence):checks.append(dict(check=name,passed=bool(value),evidence=str(evidence)))
 def clean(path,device,variant,iterations=6):
  rows=read_csv(path/'calls.csv');m=read_json(path/'metadata.json',{});block=path.name
  check(f'{device} {variant} {iterations} {block}: 100 finite clean calls',len(rows)==100 and all(r['valid']=='True' for r in rows),path)
  if not rows:return
  configs.append(dict(device=device,variant=variant,iterations=iterations,metadata=m));x=[float(r['wall_ms']) for r in rows]
  tables['latency_blocks'].append(dict(device=device,variant=variant,iterations=iterations,num_samples=512,block=block,p50_ms=np.median(x),p95_ms=np.percentile(x,95,method='inverted_cdf'),mean_ms=np.mean(x),calls=len(rows),measurement_kind='whole_call',boundary='CPU state to CPU action'))
  for r in rows:allcalls.append(dict(device=device,variant=variant,iterations=iterations,source=str(path),**r))
  cold=read_json(path/'cold_start.json',{});tables['startup'].append(dict(device=device,variant=variant,iterations=iterations,block=block,agent_construction_ms=cold.get('agent_construction_ms'),checkpoint_load_ms=cold.get('checkpoint_load_ms'),startup_to_loaded_ms=cold.get('startup_to_loaded_ms'),first_branch_calls=json.dumps(cold.get('first_branch_calls'))))
 def stages(path,device,variant,iterations=6):
  validation=read_json(path/'stage_validation.json',{});check(f'{device} {variant} I={iterations} {path.name}: native/staged equivalence',validation.get('status')=='complete',path)
  rs=read_csv(path/'stages.csv');gs=defaultdict(lambda:defaultdict(float));fs=defaultdict(lambda:defaultdict(float))
  for r in rs:
   if r['is_leaf']!='True':continue
   gs[r['group_id']][r['call_id']]+=float(r['cuda_ms']);fs[r['stage_id']][r['call_id']]+=float(r['cuda_ms'])
  check(f'{device} {variant} I={iterations} {path.name}: complete exclusive leaves',len(gs)==9 and all(len(v)==30 for v in gs.values()),path)
  total=sum(np.mean(list(v.values())) for v in gs.values())
  for g,v in gs.items():tables['stage_blocks'].append(dict(device=device,variant=variant,iterations=iterations,block=path.name,group_id=g,display_name=LABELS[GROUPS.index(g)],mean_ms=np.mean(list(v.values())),share_pct=100*np.mean(list(v.values()))/total,measurement_kind='in_call_stage'))
  for g,v in fs.items():tables['leaf_stage_blocks'].append(dict(device=device,variant=variant,iterations=iterations,block=path.name,leaf_stage_id=g,mean_ms=np.mean(list(v.values()))))
  sc=read_csv(path/'stage_calls.csv')
  if sc:tables['instrumentation_overhead'].append(dict(device=device,variant=variant,iterations=iterations,block=path.name,**{k:np.mean([float(r[k]) for r in sc]) for k in ('wall_ms','leaf_cuda_ms','clean_wall_ms','instrumentation_overhead_ms')}))
 for d in DEVICES:
  base=raw/d
  for r in read_json(base/'phases.json',[]):
   tables['capture_status'].append(dict(device=d,**r))
  for i in (3,6,12):
   for block in range(3):clean(base/f'iterations/i{i}/clean{block}',d,'strict_fp32',i);stages(base/f'iterations/i{i}/stages{block}',d,'strict_fp32',i)
  for block in range(3):
   clean(base/f'optimization/block{block}',d,'inference_mode')
   v=read_json(base/f'optimization/block{block}/optimization_validation.json',{})
   check(f'{d} optimization block{block}: exact sequential action/state/RNG',bool(v) and all(v.values()),base/f'optimization/block{block}')
   br=read_csv(base/f'boundaries/block{block}/boundary_calls.csv');val=read_json(base/f'boundaries/block{block}/boundaries.json',{})
   check(f'{d} boundaries block{block}: 600 calls and equivalence',len(br)==600 and all(v['action_equal'] and v['mean_equal'] for v in val.get('validation',[])),base/f'boundaries/block{block}')
   for b in ('native_gpu','cpu_action','deployment_numpy'):
    for branch in ('True','False'):
     x=[float(r['wall_ms']) for r in br if r['boundary']==b and r['t0']==branch]
     if x:tables['boundaries'].append(dict(device=d,block=block,boundary=b,t0=branch,p50_ms=np.median(x),p95_ms=np.percentile(x,95),input_bytes=input_bytes,output_bytes=output_bytes,crossings=0 if b=='native_gpu' else 2,h2d_transfer_bytes=0 if b=='native_gpu' else input_bytes,d2h_transfer_bytes=0 if b=='native_gpu' else output_bytes))
  for path in sorted((base/'warmup').glob('*/convergence.json')):
   if path.parent.name not in ('n256','n512','n1024','i3','i12','inference_mode'):continue
   data=read_json(path);finite=all(r['finite']=='True' for r in read_csv(path.parent/'warmup_calls.csv'))
   check(f'{d} {path.parent.name}: finite warmup trace',finite,path)
   check(f'{d} {path.parent.name}: both branches converged',data['all_converged'],path)
   for v in data['convergence']:tables['warmup'].append(dict(device=d,configuration=path.parent.name,**v))
  for n in (256,512,1024):
   cap=read_json(base/f'capacity/n{n}/capacity.json',{})
   check(f'{d} N={n}: resident/live memory inventory',cap.get('status')=='complete',base/f'capacity/n{n}')
   if cap:tables['capacity'].append(dict(device=d,num_samples=n,**cap))
   census=read_json(base/f'census/n{n}/summary.json',{})
   check(f'{d} N={n}: detailed shapes/strides/dtypes and equivalence',census.get('status')=='complete',base/f'census/n{n}')
   for operator in read_json(base/f'census/n{n}/operators_detailed.json',[]):
    op=operator['operator'];inputs=operator['inputs']
    if op not in ('aten.mm.default','aten.addmm.default','aten.bmm.default','aten.baddbmm.default'):continue
    matrix_a,matrix_b=(inputs[1],inputs[2]) if op in ('aten.addmm.default','aten.baddbmm.default') else (inputs[0],inputs[1])
    if not isinstance(matrix_a,dict) or not isinstance(matrix_b,dict):continue
    x,y=matrix_a['shape'],matrix_b['shape'];batch=int(np.prod(x[:-2])) if len(x)>2 else 1
    tables['useful_gemm_work'].append(dict(device=d,num_samples=n,leaf_stage_id=operator['leaf_stage_id'],iteration=operator['iteration'],step=operator['step'],operator=op,M_gemm=x[-2],N_gemm=y[-1],K_gemm=x[-1],batch=batch,invocations=operator['invocations'],analytic_matrix_flops=2*x[-2]*y[-1]*x[-1]*batch*operator['invocations'],input_dtype=matrix_a['dtype'],input_a_stride=json.dumps(matrix_a['stride']),input_b_stride=json.dumps(matrix_b['stride']),scope='Matrix product work only, FMA=2; excludes bias, special/integer math, padding and other operators. ATen dispatch census; not summed with nested framework shape trace.'))

  powerpath=base/'precision/strict_fp32/power'
  rows=read_csv(powerpath/'energy_blocks.csv');check(f'{d}: three baseline power blocks',len(rows)==3 and all(r['status']=='complete' for r in rows),powerpath)
  for r in rows:tables['energy'].append(dict(device=d,variant='strict_fp32',**r))
  roof=read_json(base/'roofs/strict_fp32/roofs.json',{})
  check(f'{d}: strict FP32 compute and DRAM roof',roof.get('status')=='complete',base/'roofs/strict_fp32')
  if roof:
   tables['roofs'].append(dict(device=d,variant='strict_fp32',compute_flop_s=roof['empirical_compute_flop_s'],bandwidth_byte_s=roof['streaming_copy_read_write_byte_s'],ridge_flop_byte=roof['empirical_ridge_flop_byte'],stream_buffer_bytes=roof['stream_buffer_bytes']))
   for r in roof['gemm']:tables['gemm_calibration'].append(dict(device=d,variant='strict_fp32',**r))
  for n in (256,512,1024):
   # Fresh baseline timeline for N=512; existing N sweep has identical model code.
   path=base/'iterations/i6/nsys/capture.sqlite' if n==512 else raw.parent/f'candidate-scaling/{d}/n{n}/nsys/capture.sqlite'
   if not path.exists():
    check(f'{d} N={n}: timeline available',False,path);continue
   kernels,tr,events,gaps=timeline(path,d,n);kernels_by[(d,n)]=kernels;tables['timeline'].extend(tr);tables['timeline_events'].extend(events);tables['timeline_gaps'].extend(gaps)
   check(f'{d} N={n}: three fully mapped timeline calls',len(tr)==3 and all(r['unmapped_kernels']==0 for r in tr),path)
   check(f'{d} N={n}: exact H2D/D2H boundary bytes and crossing counts',len(tr)==3 and all(r['h2d_count']==r['d2h_count']==1 and r['h2d_bytes']==input_bytes and r['d2h_bytes']==output_bytes for r in tr),path)
  for i in (3,12):
   path=base/f'iterations/i{i}/nsys/capture.sqlite'
   if path.exists():
    kernels,tr,events,gaps=timeline(path,d,512,i);tables['timeline'].extend(tr);tables['timeline_events'].extend(events);tables['timeline_gaps'].extend(gaps)
    check(f'{d} I={i}: timeline mapping',len(tr)==3 and all(r['unmapped_kernels']==0 for r in tr),path)
   else:
    check(f'{d} I={i}: timeline available',False,path)
 # Supplement uses the identical workload/source and completes explicit search-state checks.
 for d in DEVICES:
  base=raw/(d+'-supplement')
  for r in read_json(base/'phases.json',[]):tables['capture_status'].append(dict(device=d,**r))
  for name in ('n256','n512','n1024','i3','i12'):
   path=base/'search'/name/'search_validation.json';v=read_json(path,{})
   check(f'{d} {name}: explicit per-iteration elites/values/weights/mean/std',v.get('status')=='complete' and len(v.get('cases',[]))==4,path)
   for case in v.get('cases',[]):
    for r in case['checks']:tables['search_validation'].append(dict(device=d,configuration=name,t0=case['t0'],eval_mode=case['eval_mode'],**r))
 for row in tables['latency_blocks']:
  row['decisions_per_second']=1000/row['p50_ms']
  row['candidate_rollout_steps_per_second']=row['num_samples']*row['iterations']*3*1000/row['p50_ms']
 candidate_rows=read_csv(out.parent/'candidate-scaling/latency_blocks.csv')
 for row in candidate_rows:
  tables['scaling'].append(dict(device=row['device'],axis='candidates',num_samples=int(row['num_samples']),iterations=6,block=row['block'],p50_ms=float(row['p50_ms']),decisions_per_second=1000/float(row['p50_ms']),candidate_rollout_steps_per_second=int(row['num_samples'])*6*3*1000/float(row['p50_ms']),source='../candidate-scaling/latency_blocks.csv'))
 for row in tables['latency_blocks']:
  if row['variant']=='strict_fp32':tables['scaling'].append(dict(device=row['device'],axis='iterations',num_samples=512,iterations=row['iterations'],block=row['block'],p50_ms=row['p50_ms'],decisions_per_second=row['decisions_per_second'],candidate_rollout_steps_per_second=row['candidate_rollout_steps_per_second'],source='latency_blocks.csv'))
 counters,coverage,aggregates,later=counter_analysis(raw,out,kernels_by)
 tables['counter_kernels']=counters;tables['counter_coverage']=coverage;tables['counter_stage_aggregates']=aggregates
 for name,data in tables.items():write_csv(out/(name+'.csv'),data)
 (out/'calls.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allcalls))
 # Compare only workload fields; run modes/paths/host IDs may differ.
 for variant in ('strict_fp32','inference_mode'):
  for i in ((3,6,12) if variant=='strict_fp32' else (6,)):
   rows=[c for c in configs if c['variant']==variant and c['iterations']==i]
   if rows:
    first=rows[0]['metadata'];fields=('configuration','checkpoint_sha256','input_sha256','precision','source_sha256','state_policy','versions','cuda_version')
    check(f'{variant} I={i}: identical workload/assets/precision/model source',len(rows)==6 and all(c['metadata'][f]==first[f] for c in rows for f in fields),'metadata.json in each matched clean process')
 write_json(out/'validation.json',checks)
 audit=['# Cheetah Run requirements audit','',
        '| Requirement | Status | Evidence |','|---|---|---|']
 for item in checks:
  audit.append(f'| {item["check"]} | {"Passed" if item["passed"] else "Review"} | {item["evidence"]} |')
 audit.extend(['','Precision sensitivity, closed-loop quality and Figure 9 are deferred.',
               'See counter_coverage.csv and capture_status.csv for hardware counter limits.'])
 (out/'requirements_audit.md').write_text('\n'.join(audit)+'\n')
 write_json(out/'metric_recipe.json',dict(
     clean='Mean of independent process p50s at the CPU observation to CPU action boundary',
     stages='Exclusive CUDA-event intervals, summed within each decision before aggregation',
     gemm='Analytic matrix-only work, 2*M*N*K per matrix',
     counters='Paired Nsight Compute replay bytes and replay duration with matched kernel coverage',
     energy='GPU-only sampled power integration with resident idle baseline',
     transfers=dict(h2d_bytes=input_bytes,d2h_bytes=output_bytes)))
 budget(out,raw,a.jobs)
 from completion_figures import make_figures
 make_figures(out,tables,contract)
 from completion_report import report
 report(out,raw,tables,checks,configs,contract)
 print(json.dumps({'passed':sum(c['passed'] for c in checks),'total':len(checks),'report':str(out/'report.md')},indent=2))


def budget(out,raw,jobs):
 cmd=['sacct','-j',jobs,'--allocations','--parsable2','--format=JobID,Partition,State,ElapsedRaw,AllocTRES,Start,End'];r=subprocess.run(cmd,capture_output=True,text=True);(out/'sacct.psv').write_text(r.stdout)
 rows=[];phases=[]
 for v in csv.DictReader(r.stdout.splitlines(),delimiter='|'):
  tres=dict(x.split('=',1) for x in v['AllocTRES'].split(',') if '=' in x);sec=int(v['ElapsedRaw']);gpus=int(tres.get('gres/gpu',0));rate=float(tres.get('billing',0))/1000;device='a100' if 'A100' in v['Partition'] else 'a40'
  capture_root=raw/device
  for candidate in raw.glob('*/allocation.json'):
   allocation=read_json(candidate,{});slurm=allocation.get('slurm',allocation)
   if slurm.get('SLURM_JOB_ID')==v['JobID']:capture_root=candidate.parent
  requested=1500 if 'supplement' in capture_root.name else 3600
  rows.append(dict(phase=capture_root.name,task='tdmpc2-cheetah-run',device=device,job_id=v['JobID'],state=v['State'],requested_seconds=requested,actual_seconds=sec,gpu_count=gpus,physical_gpu_hours=sec*gpus/3600,account_hours=sec*rate/3600,charge_unit='account hours, 1000 billing units',remaining_balance='accounts-after.txt (rounded)',reserve_gpu_hours=2))
  parts=read_json(capture_root/'phases.json',[]);used=0
  for p in parts:
   elapsed=p.get('elapsed_seconds',0);used+=elapsed;phases.append(dict(device=device,job_id=v['JobID'],phase=p['name'],status=p['status'],actual_seconds=elapsed,physical_gpu_hours=elapsed/3600,account_hours=elapsed*rate/3600))
  phases.append(dict(device=device,job_id=v['JobID'],phase='setup_export_orchestration_unassigned',status=v['State'],actual_seconds=sec-used,physical_gpu_hours=(sec-used)/3600,account_hours=(sec-used)*rate/3600))
 write_csv(out/'budget.csv',rows);write_csv(out/'phase_budget.csv',phases)
 (out/'accounts-after.txt').write_text(subprocess.run(['/sw/user/scripts/accounts'],capture_output=True,text=True).stdout)

if __name__=='__main__':main()
