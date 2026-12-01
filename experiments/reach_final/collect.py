#!/usr/bin/env python3
"""CPU preflight + bounded Reach-only A40/H200 collection. Never submits jobs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from common import ROOT,HERE,OUTPUT,CONFIG,TARGETS,METRICS,PHASES,dump,sha

def locate(name):
 explicit=os.environ.get(name.upper())
 if explicit:
  found=shutil.which(explicit)
  if not found:raise FileNotFoundError(f'{name.upper()} points to unavailable executable: {explicit}')
  return found
 found=shutil.which(name)
 if found:return found
 # Existing Delta installation convention; no privileged/system changes.
 base=Path('/opt/nvidia/hpc_sdk/Linux_x86_64')
 suffix='Nsight_Compute/ncu' if name=='ncu' else 'Nsight_Systems/target-linux-x64/nsys'
 matches=sorted(base.glob('*/profilers/*/'+suffix),reverse=True)
 return str(matches[0]) if matches else None

def query(argv,timeout=30):
 try:
  r=subprocess.run(argv,text=True,capture_output=True,timeout=timeout)
  return dict(argv=argv,exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
 except (OSError,subprocess.TimeoutExpired) as e:return dict(argv=argv,exit_code=None,error=str(e))

def discover():
 data={name:locate(name) for name in ['ncu','nsys']}
 data['versions']={k:query([data[k],'--version']) for k in ['ncu','nsys'] if data[k]}
 data['ready']=all(data[k] for k in ['ncu','nsys']) and all(v['exit_code']==0 for v in data['versions'].values())
 if data['ncu']:
  help_result=query([data['ncu'],'--help'])
  help_text=help_result.get('stdout','')+help_result.get('stderr','')
  data['ncu_cli_check']={'exit_code':help_result['exit_code'],
   'print_units_supported':'print-units' in help_text}
  data['ready']=bool(data['ready'] and help_result['exit_code']==0 and data['ncu_cli_check']['print_units_supported'])
 return data

def prepare(a):
 tools=discover()
 print(json.dumps(tools,indent=2))
 if not tools['ready']:raise RuntimeError('Nsight tools missing. Load the site profiler module or set NCU and NSYS explicitly BEFORE allocation.')
 cmd=[sys.executable,str(ROOT/'experiments/reach_comparison/study.py'),'prepare',
      '--prepared',str(a.prepared),'--checkpoint',str(a.checkpoint)]
 if a.config:cmd+=['--config',str(a.config)]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NCU=tools['ncu'])
 subprocess.run(cmd,env=env,check=True)
 p=a.prepared/'manifest.json';m=json.loads(p.read_text())
 m['collection_suite']='reach_final';m['collection_config']=CONFIG;m['collection_targets']=TARGETS
 m['collection_phases']=PHASES;m['required_tools']=tools;m['allocation_cap_seconds_per_gpu']=9000
 m['scope']='Reach A40/H200 only; other three workloads imported, never recollected here'
 m['energy_scope']='Whole-decision windows and isolated stage windows; not native per-stage energy attribution'
 m.update(profile='reach-final',phases=PHASES,planned_phase_cap_seconds=sum(v for _,v in PHASES),
  normal_hard_cap_seconds=9000,reserve_seconds=0,quality_scheduled=False,counters_scheduled=True,
  commands={'launch':'sbatch experiments/reach_final/run-{a40,h200}.sbatch',
            'report':'python experiments/reach_final/assemble.py RUN_DIRECTORY'})
 for f in HERE.glob('*'):
  if f.is_file():
   m['source_and_asset_sha256'][str(f.resolve())]=sha(f)
   dest=a.prepared/'sources/experiments/reach_final'/f.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
 dump(p,m)
 print('Prepared:',a.prepared,'; submit the A40 or H200 batch script. No GPU used.')

def bounded(argv,path,seconds):
 with path.open('w') as log:
  child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:return child.wait(timeout=seconds)
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   return 124
  except BaseException:
   if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
   raise

def ncu_args(exe,out,label,probe=False,roofline=True):
 args=[exe,'--target-processes','all','--profile-from-start','off','--launch-count','1' if probe else '2048',
       '--metrics',','.join(METRICS),'--cache-control','all','--clock-control','none',
       '--csv','--page','raw','--print-units','base','--log-file',str(out/(label+'-metrics.csv')),
       '--export',str(out/(label+'.ncu-rep'))]
 if roofline:args+=['--section','SpeedOfLight_RooflineChart']
 return args

def run(a):
 if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('Requires a one-GPU Slurm allocation')
 m=json.loads((a.prepared/'manifest.json').read_text())
 if m.get('collection_suite')!='reach_final':raise ValueError('Prepare with reach_final/collect.py, not the older launcher')
 for p,h in m['source_and_asset_sha256'].items():
  if sha(p)!=h:raise ValueError(f'Changed source/asset: {p}; prepare a new directory')
 tools=discover()
 if not tools['ready']:raise RuntimeError('Required profilers unavailable on compute node; stopping before expensive inference')
 import torch
 if torch.cuda.device_count()!=1 or a.gpu not in torch.cuda.get_device_name(0).lower():raise ValueError('Allocated GPU does not match requested profile')
 out=OUTPUT/'captures/dino_wm/reach_v3'/a.gpu/('run-'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False)
 shutil.copytree(a.prepared,out/'prepared')
 start=time.monotonic();deadline=start+8880
 dump(out/'allocation.json',dict(job=os.environ['SLURM_JOB_ID'],gpu=a.gpu,gpu_name=torch.cuda.get_device_name(0),
  start_unix=time.time(),tools=tools,cap_seconds=9000,config=CONFIG,
  scheduler=query(['scontrol','show','job',os.environ['SLURM_JOB_ID']]),nvidia_smi=query(['nvidia-smi','-q'])))
 # Explicit capability discovery, persisted even when later GPU permission fails.
 metrics=query([tools['ncu'],'--query-metrics','--query-metrics-mode','all'],90)
 sections=query([tools['ncu'],'--list-sections'],30)
 dump(out/'profiler-capabilities.json',dict(metrics=metrics,sections=sections))
 if metrics['exit_code']!=0:raise RuntimeError('Metric discovery failed; see profiler-capabilities.json')
 missing=[n for n in METRICS if n not in metrics.get('stdout','')]
 if missing:dump(out/'missing-metrics.json',missing);raise RuntimeError('Required counters unsupported; no fabricated roofline')
 roofline='SpeedOfLight_RooflineChart' in sections.get('stdout','')
 status=[];probe_passed=False
 for label,cap in PHASES:
  seconds=min(cap,int(deadline-time.monotonic()-15))
  if seconds<30:
   status.append(dict(phase=label,status='skipped_budget'));dump(out/'phase-status.json',status);continue
  is_counter=label=='probe' or label.startswith('counter-')
  if label.startswith('counter-') and not probe_passed:
   status.append(dict(phase=label,status='blocked',reason='Initial permission/metric probe failed; no automatic retries'))
   dump(out/'phase-status.json',status);continue
  phase=label;block=0
  if label.startswith(('clean-','paired-')):phase,block=label.split('-');block=int(block)
  args=[sys.executable,str(HERE/'worker.py'),'--prepared',str(a.prepared),'--output',str(out/label),
        '--phase',phase,'--gpu',a.gpu,'--seconds',str(seconds-10),'--block',str(block)]
  prefix=[]
  if is_counter:prefix=ncu_args(tools['ncu'],out,label,label=='probe',roofline)
  if label=='timeline':prefix=[tools['nsys'],'profile','--trace=cuda,nvtx,osrt','--sample=none',
     '--capture-range=cudaProfilerApi','--capture-range-end=stop','--output='+str(out/'timeline'),'--force-overwrite=false']
  dump(out/'phase-status.json',status+[dict(phase=label,status='running',command=prefix+args)])
  t=time.monotonic();rc=bounded(prefix+args,out/(label+'.log'),seconds)
  row=dict(phase=label,status='executed' if rc==0 else 'partial_or_failed',exit_code=rc,
           elapsed_seconds=time.monotonic()-t,cap_seconds=cap,command=prefix+args)
  status.append(row);dump(out/'phase-status.json',status)
  if label=='probe':
   csvfile=out/'probe-metrics.csv'
   probe_passed=rc==0 and csvfile.exists() and 'dram__bytes_read.sum' in csvfile.read_text(errors='replace')
  print(label,row['status'],flush=True)
 # CPU export is deferred to after allocation; raw capture remains intact.
 changed=[p for p,h in m['source_and_asset_sha256'].items() if not Path(p).exists() or sha(p)!=h]
 dump(out/'completion.json',dict(status='executed' if all(r['status']=='executed' for r in status) and not changed else 'partial',
   elapsed_seconds=time.monotonic()-start,source_consistent=not changed,changed_files=changed,
   note='Run assemble.py on CPU. Required evidence acceptance is independent of process exits.'))
 print('Saved',out)

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['tools','plan','prepare','run'])
 p.add_argument('--gpu',choices=['a40','h200']);p.add_argument('--prepared',type=Path,default=OUTPUT/'prepared-reach-final-v1')
 p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
 p.add_argument('--config',type=Path);a=p.parse_args()
 if a.mode=='tools':print(json.dumps(discover(),indent=2))
 elif a.mode=='plan':print(json.dumps(dict(config=CONFIG,targets=TARGETS,phases=PHASES,phase_cap_seconds=sum(v for _,v in PHASES),allocation_cap=9000),indent=2))
 elif a.mode=='prepare':prepare(a)
 else:
  if not a.gpu:p.error('--gpu required')
  run(a)

if __name__=='__main__':main()
