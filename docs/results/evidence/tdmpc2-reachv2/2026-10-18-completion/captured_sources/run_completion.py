"""Execute every remaining Reach-v2 measurement in bounded separate processes."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from run_planner_sweep import hydra_argument

METRICS=','.join(['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum','l1tex__t_bytes.sum','smsp__sass_inst_executed_op_local_ld.sum','smsp__sass_inst_executed_op_local_st.sum','lts__t_sector_hit_rate.pct','smsp__sass_thread_inst_executed_op_fadd_pred_on.sum','smsp__sass_thread_inst_executed_op_fmul_pred_on.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','sm__throughput.avg.pct_of_peak_sustained_elapsed','dram__throughput.avg.pct_of_peak_sustained_elapsed','sm__warps_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','launch__grid_size','launch__block_size','smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct'])


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--input-bank',required=True);p.add_argument('--max-minutes',type=float,default=55);a=p.parse_args()
 out=a.output.resolve()
 if out.exists() and any(out.iterdir()):raise SystemExit('Fresh output directory required')
 out.mkdir(parents=True,exist_ok=True);start=time.monotonic();deadline=start+a.max_minutes*60;records=[]
 os.environ['PATH']+=':/usr/local/cuda/bin'
 script=Path(__file__).with_name('profile_planner.py')
 for name,cmd in [('nvidia-smi-start.txt',['nvidia-smi','-q']),('lscpu.txt',['lscpu']),('ncu-metrics.txt',['ncu','--query-metrics','--query-metrics-mode','all'])]:
  with (out/name).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=60)
 base=dict(task='mw-reach',model_size=5,compile=False,save_video=False,seed=1,checkpoint=a.checkpoint,profile_input_bank=a.input_bank,profile_warmup_calls=200)
 hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in script.parent.rglob('*.py')}
 (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
 (out/'allocation.json').write_text(json.dumps({'slurm':{k:v for k,v in os.environ.items() if k.startswith('SLURM_')},'launch':sys.argv,'deadline_minutes':a.max_minutes},indent=2))
 def run(name,mode,settings=None,timeout=240):
  target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
  opts={**base,**(settings or {}),'profile_mode':mode,'profile_output_dir':str(target)}
  cmd=[sys.executable,str(script),*[hydra_argument(k,v) for k,v in opts.items()],'hydra.run.dir=.','hydra.output_subdir=null','hydra/job_logging=disabled','hydra/hydra_logging=disabled']
  row=dict(name=name,mode=mode,command=cmd,start_unix=time.time(),status='pending');records.append(row)
  def save():(out/'phases.json').write_text(json.dumps(records,indent=2))
  save();remaining=deadline-time.monotonic()
  if remaining<30:row['status']='pending_budget';save();return False
  with (target.parent/(target.name+'.log')).open('w') as log:
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=proc.wait(timeout=min(timeout,remaining))
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();code=124
  row.update(status='complete' if code==0 else 'failed',returncode=code,elapsed_seconds=time.time()-row['start_unix']);save();print(name,row['status'],flush=True)
  return code==0
 # A fresh neural-kernel probe on this allocation. A failing device is not retried.
 counters=run('counters/probe','ncu',dict(profile_capture_stage='rollout_dynamics',profile_capture_iteration=0,profile_capture_step=0,profile_ncu_launch_count=1,profile_ncu_kernel_regex='.*sgemm.*',profile_ncu_metrics=METRICS,profile_warmup_calls=20))
 # CPU preparation already verified the environment. Baseline quality must work.
 if not run('quality/strict_fp32','quality',timeout=300):raise SystemExit('Baseline closed-loop quality failed; fix prerequisite before continuing')
 configs=[('n256',dict(num_samples=256)),('n512',{}),('n1024',dict(num_samples=1024)),('i3',dict(iterations=3)),('i12',dict(iterations=12)),('tf32',dict(profile_precision='tf32')),('bf16',dict(profile_precision='bf16_autocast')),('inference_mode',dict(profile_variant='inference_mode'))]
 for name,opts in configs:run('warmup/'+name,'warmup',opts)
 for block in range(3):
  run(f'boundaries/block{block}','boundaries')
  run(f'optimization/block{block}','optimization')
  for i in (3,6,12):
   run(f'iterations/i{i}/clean{block}','clean',dict(iterations=i))
   run(f'iterations/i{i}/stages{block}','stages',dict(iterations=i,profile_measured_calls=30))
 for n in (256,512,1024):
  run(f'census/n{n}','census',dict(num_samples=n));run(f'capacity/n{n}','capacity',dict(num_samples=n))
 for i in (3,6,12):
  run(f'iterations/i{i}/shapes','shapes',dict(iterations=i));run(f'iterations/i{i}/nsys','nsys',dict(iterations=i,profile_capture_calls=3))
 for name,precision in [('strict_fp32','strict_fp32'),('tf32','tf32'),('bf16','bf16_autocast')]:
  opts=dict(profile_precision=precision)
  run(f'roofs/{name}','roofs',opts)
  if name=='strict_fp32':run('precision/strict_fp32/power','power',opts,timeout=180)
  if name!='strict_fp32':
   run(f'precision/{name}/diagnostics','precision_diagnostics',opts)
   for block in range(3):run(f'precision/{name}/clean{block}','clean',opts)
   run(f'precision/{name}/stages','stages',dict(opts,profile_measured_calls=30))
   run(f'precision/{name}/memory','memory',opts)
   run(f'precision/{name}/power','power',opts,timeout=180)
   run(f'quality/{name}','quality',opts,timeout=300)
 run('quality/inference_mode','quality',dict(profile_variant='inference_mode'),timeout=300)
 # Measure optimization energy in a separate process through a wrapper mode.
 run('optimization/power','optimized_power',dict(profile_variant='inference_mode'),timeout=180)
 if counters:
  # Cover all neural/selection/elementwise leaf families at each candidate size.
  leaves=[('encode',None,None),('planner_init',None,None),('prior_policy',None,0),('prior_dynamics',None,0),('sample_actions',0,None),('rollout_reward',0,0),('reward_decode',0,0),('rollout_dynamics',0,0),('return_accumulate',0,None),('terminal_policy',0,None),('terminal_q',0,None),('elite_select',0,None),('distribution_update',0,None),('action_select',None,None)]
  counter_start=time.monotonic();counter_resource_failure=False
  for n in (512,256,1024):
   for leaf,iteration,step in leaves:
    if time.monotonic()-counter_start>900:break
    opts=dict(num_samples=n,profile_capture_stage=leaf,profile_capture_iteration=iteration,profile_capture_step=step,profile_ncu_launch_count=128,profile_ncu_metrics=METRICS,profile_warmup_calls=20)
    ok=run(f'counters/n{n}/{leaf}','ncu',opts,timeout=120)
    if not ok:
     # Do not repeatedly retry driver/counter resource failures.
     logs=''.join(p.read_text(errors='replace') for p in (out/f'counters/n{n}/{leaf}').glob('profiler*log'))
     if 'resource was unavailable' in logs or 'ERR_NVGPUCTRPERM' in logs:
      counter_resource_failure=True;break
   else:continue
   break
  for leaf in ('rollout_dynamics','terminal_q'):
   if not counter_resource_failure and time.monotonic()-counter_start<900:run(f'counters/later/{leaf}','ncu',dict(profile_capture_stage=leaf,profile_capture_iteration=5,profile_capture_step=2 if leaf=='rollout_dynamics' else None,profile_ncu_launch_count=128,profile_ncu_metrics=METRICS,profile_warmup_calls=20),timeout=120)
 (out/'workflow.json').write_text(json.dumps({'status':'complete' if all(r['status']=='complete' for r in records) else 'partial','counters_probe_succeeded':counters,'elapsed_seconds':time.monotonic()-start},indent=2))


if __name__=='__main__':main()
