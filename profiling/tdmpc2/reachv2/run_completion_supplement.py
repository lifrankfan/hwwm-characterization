"""Bounded core supplement: search-state validation and selected-stage counters."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from run_planner_sweep import hydra_argument
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--input-bank',required=True);a=p.parse_args()
out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise SystemExit('Fresh output required')
start=time.monotonic();records=[];root=Path(__file__).resolve().parent
(out/'source_hashes.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob('*.py')},indent=2))
(out/'allocation.json').write_text(json.dumps({k:v for k,v in os.environ.items() if k.startswith('SLURM_')},indent=2))
base=dict(task='mw-reach',model_size=5,compile=False,save_video=False,seed=1,checkpoint=a.checkpoint,profile_input_bank=a.input_bank,profile_warmup_calls=200)
def run(name,mode,settings=None,script='profile_planner.py',timeout=240):
 target=out/name;target.parent.mkdir(parents=True,exist_ok=True);opts={**base,**(settings or {}),'profile_mode':mode,'profile_output_dir':str(target)}
 cmd=[sys.executable,str(root/script),*[hydra_argument(k,v) for k,v in opts.items()],'hydra.run.dir=.','hydra.output_subdir=null','hydra/launcher=basic','hydra.job.chdir=false','hydra/job_logging=disabled','hydra/hydra_logging=disabled']
 row=dict(name=name,mode=mode,command=cmd,start_unix=time.time(),status='pending');records.append(row)
 (out/'phases.json').write_text(json.dumps(records,indent=2))
 remaining=1440-(time.monotonic()-start)
 if remaining<30:
  row['status']='pending_budget';(out/'phases.json').write_text(json.dumps(records,indent=2));return
 with (target.parent/(target.name+'.log')).open('w') as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:code=proc.wait(timeout=min(timeout,remaining))
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();code=124
 row.update(status='complete' if code==0 else 'failed',returncode=code,elapsed_seconds=time.time()-row['start_unix']);(out/'phases.json').write_text(json.dumps(records,indent=2));print(name,row['status'],flush=True)
configs=[('n256',dict(num_samples=256)),('n512',{}),('n1024',dict(num_samples=1024)),('i3',dict(iterations=3)),('i12',dict(iterations=12))]
for name,opts in configs:run('search/'+name,'validate',opts,'supplement_search.py')
# Precision and task-quality experiments deferred by the user. Preserve existing
# captures, but spend remaining GPU time only on the main performance metrics.
main_output=out.with_name(out.name.replace('-supplement',''))
main_phases=json.loads((main_output/'phases.json').read_text())
probe=next((r for r in main_phases if r['name']=='counters/probe'),{})
resource_failure=any('driver resource was unavailable' in f.read_text(errors='replace') or 'ERR_NVGPUCTRPERM' in f.read_text(errors='replace') for f in (main_output/'counters').glob('n*/*/profiler_stdout.log'))
if probe.get('status')=='complete' and not resource_failure:
 from run_completion import METRICS
 os.environ['PATH']+=':/usr/local/cuda/bin'
 leaves=[('encode',None,None),('planner_init',None,None),('prior_policy',None,0),('prior_dynamics',None,0),('sample_actions',0,None),('rollout_reward',0,0),('reward_decode',0,0),('rollout_dynamics',0,0),('return_accumulate',0,None),('terminal_policy',0,None),('terminal_q',0,None),('elite_select',0,None),('distribution_update',0,None),('action_select',None,None)]
 counter_start=time.monotonic();failed=False
 for n in (512,256,1024):
  for leaf,iteration,step in leaves:
   if time.monotonic()-counter_start>900:break
   existing=main_output/f'counters/n{n}/{leaf}/summary.json'
   if existing.exists() and json.loads(existing.read_text()).get('status')=='complete':continue
   run(f'counters/n{n}/{leaf}','ncu',dict(num_samples=n,profile_capture_stage=leaf,profile_capture_iteration=iteration,profile_capture_step=step,profile_ncu_launch_count=128,profile_ncu_metrics=METRICS,profile_warmup_calls=20),timeout=120)
   log=out/f'counters/n{n}/{leaf}/profiler_stdout.log'
   if log.exists() and ('driver resource was unavailable' in log.read_text() or 'ERR_NVGPUCTRPERM' in log.read_text()):failed=True;break
  if failed or time.monotonic()-counter_start>900:break
 for leaf in ('rollout_dynamics','terminal_q'):
  if not failed and time.monotonic()-counter_start<900:run(f'counters/later/{leaf}','ncu',dict(profile_capture_stage=leaf,profile_capture_iteration=5,profile_capture_step=2 if leaf=='rollout_dynamics' else None,profile_ncu_launch_count=128,profile_ncu_metrics=METRICS,profile_warmup_calls=20),timeout=120)
(out/'workflow.json').write_text(json.dumps(dict(status='complete' if all(r['status']=='complete' for r in records) else 'partial',elapsed_seconds=time.monotonic()-start),indent=2))
