#!/usr/bin/env python3
"""One authorized srun, with automatic allocation release and CPU report monitoring."""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/dino-wm/reach-v3/a100'
NAME='reach-char-srun-20261018'
def main():
 with (BASE/'srun-supervisor.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  env=os.environ.copy();env.update(HWWM_ROOT=str(ROOT),REACH_PREPARED=str(BASE/'prepared-v2'),NCU='/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/12.9/Nsight_Compute/ncu',REACH_AVAILABLE_GPU_SECONDS='8100')
  cmd=['srun','--account=bikd-delta-gpu','--partition=gpuA100x4','--nodes=1','--ntasks=1','--gpus-per-node=1','--cpus-per-task=4','--mem=24G','--time=02:15:00',f'--job-name={NAME}','--kill-on-bad-exit=1','--unbuffered','--output=outputs/dino-wm/reach-v3/a100/characterize-srun-%j.log','bash','scripts/reach-characterize-srun.sh']
  job=None;child=None;monitor=None
  record=dict(launcher='srun',command=cmd,prepared=str(BASE/'prepared-v2'),cap_gpu_seconds=8100,replaces='22994987',supervisor_pid=os.getpid(),created_utc=datetime.now(timezone.utc).isoformat(),release_policy='srun owns allocation; workload exec exits automatically; supervisor cancels any leftover allocation on exit')
  def save():
   tmp=BASE/'active-characterization.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(BASE/'active-characterization.json')
  def stop(sig,frame):raise KeyboardInterrupt
  signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
  try:
   child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL)
   record['srun_pid']=child.pid;save()
   while child.poll() is None:
    if job is None:
     found=subprocess.run(['squeue','-h','-u',os.environ.get('USER','tandreas'),'--name',NAME,'-o','%A'],capture_output=True,text=True,timeout=20)
     ids=set(found.stdout.split())
     if len(ids)>1:raise RuntimeError('Ambiguous job identity; refusing to attach monitor')
     if ids:
      job=ids.pop();record['job']=job;save()
      with (BASE/f'{job}-watcher.log').open('a') as f:
       monitor=subprocess.Popen([sys.executable,str(ROOT/'scripts/watch-reach-characterization.py'),job],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
      record['monitor_pid']=monitor.pid;save()
      print(json.dumps(record),flush=True)
    time.sleep(5)
   record['srun_exit_code']=child.returncode
  finally:
   if child is not None and child.poll() is None:
    child.terminate()
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:child.kill();child.wait()
   if job is not None:
    # Normally srun already released everything. Explicitly remove any survivor.
    result=subprocess.run(['squeue','-h','-j',job,'-o','%T'],capture_output=True,text=True,timeout=20)
    if result.stdout.strip():
     subprocess.run(['scancel',job],check=True,timeout=20)
     record['leftover_allocation_cancelled']=True
    record['release_checked_utc']=datetime.now(timezone.utc).isoformat()
   record['supervisor_finished_utc']=datetime.now(timezone.utc).isoformat();save();print(json.dumps(record),flush=True)
if __name__=='__main__':main()
