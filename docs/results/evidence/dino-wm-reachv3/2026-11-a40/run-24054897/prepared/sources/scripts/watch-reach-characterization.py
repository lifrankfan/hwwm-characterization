#!/usr/bin/env python3
"""Bounded read-only Slurm monitor and CPU postprocessing. Never submits GPU work."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}
def main():
 p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('--hours',type=float,default=48);a=p.parse_args()
 base=ROOT/'outputs/dino-wm/reach-v3/a100';statefile=base/(a.job+'-status.json');deadline=time.monotonic()+a.hours*3600
 with (base/(a.job+'-watch.lock')).open('w') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  count=0;last=None
  while time.monotonic()<deadline:
   try:
    r=subprocess.run(['sacct','-j',a.job,'--noheader','--allocations','--parsable2','--format=JobID,State,ElapsedRaw'],text=True,capture_output=True,timeout=20);r.check_returncode()
    row=next(x.split('|') for x in r.stdout.splitlines() if x.startswith(a.job+'|'));state=row[1].split()[0]
    status=dict(job=a.job,state=state,elapsed_seconds=int(row[2]),pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),report_path=str(base/(a.job+'-report')/'RESULTS.md'),monitor_scope='Reads scheduler and files; CPU-only postprocessing; no GPU launches')
    tmp=statefile.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(statefile)
    (base/(a.job+'-STATUS.md')).write_text(f"# Reach-v3 / DINO-WM characterization\n\nJob **{a.job}**: **{state}**. Last checked: {status['updated_utc']}.\n\nAllocated elapsed time: {status['elapsed_seconds']} seconds. Hard job cap: 2 hours 15 minutes.\n\nThe monitor will run CPU-only postprocessing after Slurm reaches a terminal state. Results are expected at `{status['report_path']}`. They do not exist until postprocessing completes.\n\nRaw data: `{base/a.job}`. The final report records measured, missing and failed evidence separately; no complete roofline or task-quality result is assumed.\n")
    if state!=last:print(json.dumps(status),flush=True);last=state
    count=count+1 if state in TERMINAL else 0
    if count>=3:
     with (base/(a.job+'-postprocess.log')).open('a') as log:
      env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR='/tmp/reach-matplotlib')
      result=subprocess.run([sys.executable,str(ROOT/'scripts/finish-reach-characterization.py'),a.job],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
     status.update(postprocess_exit=result.returncode,report_status='generated' if result.returncode==0 else 'failed; inspect postprocess log')
     statefile.write_text(json.dumps(status,indent=2)+'\n')
     with (base/(a.job+'-STATUS.md')).open('a') as f:
      f.write('\nPostprocessing: **'+status['report_status']+'**.\n')
      if result.returncode==0:f.write(f"\n[Open results]({a.job}-report/RESULTS.md).\n")
     print(json.dumps(status),flush=True);return
   except Exception as e:print(json.dumps({'error':repr(e),'utc':datetime.now(timezone.utc).isoformat()}),flush=True)
   time.sleep(30)
  statefile.write_text(json.dumps(dict(job=a.job,monitor_expired=True,reason='48-hour monitoring limit; no job changed'),indent=2)+'\n')
if __name__=='__main__':main()
