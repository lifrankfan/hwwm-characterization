"""Bounded sequential capture, launched inside a single-GPU Slurm job."""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--input-bank',required=True);a=p.parse_args()
out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
os.environ["PATH"] += ":/usr/local/cuda/bin"
if (out/'phases.json').exists():
    raise SystemExit('Choose a fresh output directory; existing study is preserved.')
start=time.monotonic(); records=[]
script=Path(__file__).with_name('profile_planner.py')
base=[sys.executable,str(script),'task=mw-reach','model_size=5','compile=false','save_video=false',f'checkpoint={a.checkpoint}',f'+profile_input_bank={a.input_bank}','hydra.run.dir=.','hydra.output_subdir=null','hydra/job_logging=disabled','hydra/hydra_logging=disabled']
def run(name,mode,extra=()):
    remaining=23*60-(time.monotonic()-start)
    if remaining<30:
        records.append(dict(name=name,status='pending_budget'));return False
    target=out/name
    cmd=base+[f'+profile_mode={mode}',f'+profile_output_dir={target}',*extra]
    begin=time.time()
    with (out/(name+'.log')).open('w') as f:
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try: code=proc.wait(timeout=min(remaining,240))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
            code=124
    records.append(dict(name=name,mode=mode,command=cmd,returncode=code,start_unix=begin,elapsed_seconds=time.time()-begin))
    (out/'phases.json').write_text(json.dumps(records,indent=2))
    print(name,code,flush=True)
    return code==0
if not run('validate','validate',['+profile_warmup_calls=2']): sys.exit(1)
run('calibrate','calibrate')
for block in range(3): run(f'clean_{block}','clean')
run('first_step','clean',['+profile_t0=true'])
run('stages','stages',['+profile_measured_calls=30'])
run('memory','memory')
run('shapes','shapes')
run('nsys','nsys')
run('ncu_probe','ncu',['+profile_capture_stage=rollout_dynamics','+profile_capture_iteration=0','+profile_capture_step=0','+profile_ncu_launch_count=1'])
for n in (256,1024): run(f'candidates_{n}','clean',[f'num_samples={n}'])
for i in (3,12): run(f'iterations_{i}','clean',[f'iterations={i}'])
run('power','power')
