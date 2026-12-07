#!/usr/bin/env python3
"""GPU worker: source-native scoped counters, shape-aware NVTX, energy windows."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT,CONFIG,TARGETS,dump,append

# Reuse the already validated native call and exact-parity helpers, not a new CEM.
sys.path.insert(0,str(ROOT/'experiments/reach_comparison'))
spec=importlib.util.spec_from_file_location('comparison_worker',ROOT/'experiments/reach_comparison/worker.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def describe(x,torch):
 if torch.is_tensor(x):return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device))
 if isinstance(x,dict):return {k:describe(v,torch) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [describe(v,torch) for v in x]
 return x

def preserve_layout(x,torch):
 """Clone a nonoverlapping native view, retaining expanded zero-stride axes."""
 if torch.is_tensor(x):
  slices=tuple(slice(0,1) if s==0 else slice(None) for s in x.stride())
  source=x[slices];copy=torch.empty_strided(source.shape,source.stride(),dtype=x.dtype,device=x.device)
  copy.copy_(source);return copy.expand(x.shape)
 if isinstance(x,dict):return {k:preserve_layout(v,torch) for k,v in x.items()}
 if isinstance(x,tuple):return tuple(preserve_layout(v,torch) for v in x)
 if isinstance(x,list):return [preserve_layout(v,torch) for v in x]
 return x

def resolve(model,path):
 parts=path.split('.');obj=model
 for part in parts[:-1]:obj=getattr(obj,part)
 return obj,parts[-1]

@contextmanager
def replace(obj,name,fn):
 had=name in obj.__dict__;previous=obj.__dict__.get(name)
 setattr(obj,name,fn)
 try:yield
 finally:
  if had:setattr(obj,name,previous)
  else:delattr(obj,name)

def selected_call(w,target,mode):
 """Capture one actual method invocation in a normal supplementary decision."""
 import torch
 info=TARGETS[target];obj,name=resolve(w.model,info['path']);original=getattr(obj,name)
 seen=0;captured=False;fixture={}
 def wrapper(*args,**kwargs):
  nonlocal seen,captured
  x=args[0];batch=(x['visual'] if isinstance(x,dict) else x).shape[0]
  if batch!=CONFIG['samples']:return original(*args,**kwargs) # Exclude goal encode.
  index=seen;seen+=1
  if index!=info['invocation']:return original(*args,**kwargs)
  captured=True
  metadata=dict(target=target,**info,arguments=describe(args,torch),kwargs=describe(kwargs,torch),
   config=CONFIG,scope='one selected invocation inside native CEM',
   nested_overlap='predictor includes attention and GEMM; never sum parent and child captures')
  dump(w.out/'fixture.json',metadata)
  if mode=='fixture':
   fixture.update(fn=original,args=preserve_layout(args,torch),kwargs=preserve_layout(kwargs,torch))
   return original(*args,**kwargs)
  torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
  try:
   result=original(*args,**kwargs);torch.cuda.synchronize();return result
  finally:torch.cuda.cudart().cudaProfilerStop()
 _,reference=w.call(CONFIG)
 with replace(obj,name,wrapper):_,actual=w.call(CONFIG)
 if not captured:raise RuntimeError(f'Target did not execute: {target}')
 w.np.testing.assert_array_equal(reference,actual)
 append(w.out/'capture-parity.jsonl',dict(target=target,status='passed',check='exact full CPU plan',mode=mode))
 return fixture

def trace(w):
 """One full decision, with native method and nested attention/linear ranges."""
 import torch
 from contextlib import ExitStack
 registrations=[];current=[];sequence=0
 def wrap(original,stage,path):
  def measured(*args,**kwargs):
   nonlocal sequence
   identity=f'shape-{sequence}';sequence+=1
   parent=current[-1] if current else None
   row=dict(shape_id=identity,parent_shape_id=parent,stage=stage,module=path,
            arguments=describe(args,torch),kwargs=describe(kwargs,torch))
   registrations.append(row);current.append(identity)
   torch.cuda.nvtx.range_push(f'FINAL|{identity}|{stage}|{path}')
   try:return original(*args,**kwargs)
   finally:torch.cuda.nvtx.range_pop();current.pop()
  return measured
 for _ in range(3):_,reference=w.call(CONFIG)
 with ExitStack() as stack:
  for path,stage in [('encode_obs','Encode observation (goal/history by shape)'),('predict','Predict candidate futures'),
                     ('encode_act','Encode actions'),('encode_proprio','Encode proprioception')]:
   stack.enter_context(replace(w.model,path,wrap(getattr(w.model,path),stage,path)))
  for path,module in w.model.named_modules():
   if isinstance(module,torch.nn.Linear) or type(module).__name__ in ['Attention','MemEffAttention']:
    stack.enter_context(replace(module,'forward',wrap(module.forward,'Attention' if 'Attention' in type(module).__name__ else 'GEMM linear',path)))
  regions=w.old.Regions(nvtx=True)
  torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
  try:
   with regions.measure('end_to_end'):_,actual=w.call(CONFIG,regions=regions)
   torch.cuda.synchronize()
  finally:torch.cuda.cudart().cudaProfilerStop()
 dump(w.out/'shapes.json',registrations)
 w.np.testing.assert_array_equal(reference,actual)
 append(w.out/'capture-parity.jsonl',dict(target='full_timeline',status='passed',check='exact full CPU plan'))
 dump(w.out/'trace-scope.json',dict(config=CONFIG,full_decision=True,leaf_ranges='FINAL|shape_id|stage|module',
  warning='Nested parent/child ranges overlap; use unique innermost launch attribution'))

def diagnostics(w):
 w.parity('comparison',range(2000,2005),staged=True)
 for i in range(3):
  ref,_=w.timed('comparison','instrumentation_reference')
  w.reset(2000);r=w.old.Regions(sync=True)
  with r.measure('end_to_end'):w.call(CONFIG,regions=r)
  end=next(x for x in r.rows if x['leaf_stage_id']=='end_to_end')
  if abs(sum(x['exclusive_seconds'] for x in r.rows)-end['inclusive_seconds'])>1e-4:raise ValueError('Stage partition failed')
  for row in r.rows:append(w.out/'stages.jsonl',dict(row,decision=i,reference_seconds=ref))

def power_windows(w):
 import torch
 tracefile=(w.out/'power.csv').open('w')
 p=subprocess.Popen(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
  '--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu',
  '--format=csv,noheader,nounits','--loop-ms=50'],stdout=tracefile,stderr=subprocess.STDOUT)
 try:
  time.sleep(1)
  if p.poll() is not None:raise RuntimeError('Power telemetry failed; inspect power.csv')
  for _ in range(3):w.call(CONFIG)
  # Repeated whole calls make sensor windows sufficiently long. Counts recorded.
  def window(label,fn,kind,block):
   w.check(8);torch.cuda.synchronize();start_ns=time.time_ns();start=time.monotonic();n=0
   while time.monotonic()-start<5:
    result=fn();del result;n+=1;torch.cuda.synchronize()
   end_ns=time.time_ns()
   append(w.out/'energy-windows.jsonl',dict(target=label,measurement_kind=kind,block=block,
    invocations=n,start_unix_ns=start_ns,end_unix_ns=end_ns,method='repeated native or isolated invocations in >=5-second telemetry window',
    sample_period_seconds=.05,idle_settled=False,above_idle_joules=None))
  for block in range(3):
   window('decision',lambda:w.call(CONFIG),'whole_call',block)
  for target in TARGETS:
   w.check(25)
   fixture=selected_call(w,target,'fixture')
   dump(w.out/(target+'-fixture.json'),json.loads((w.out/'fixture.json').read_text()))
   fn=lambda:fixture['fn'](*fixture['args'],**fixture['kwargs'])
   for _ in range(3):fn()
   for block in range(3):window(target,fn,'isolated_component',block)
   del fixture
 finally:
  p.terminate()
  try:p.wait(timeout=5)
  except subprocess.TimeoutExpired:p.kill();p.wait()
  tracefile.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--phase',required=True);p.add_argument('--seconds',type=int,required=True);p.add_argument('--block',type=int,default=0)
 p.add_argument('--gpu',choices=['a40','h200'],required=True)
 a=p.parse_args();a.torch_trace=False
 if not os.environ.get('SLURM_JOB_ID'):p.error('GPU allocation required')
 import torch
 if torch.cuda.device_count()!=1 or a.gpu not in torch.cuda.get_device_name(0).lower():raise RuntimeError('Wrong GPU allocation')
 w=old.Worker(a)
 if w.cfg.num_hist!=3:raise ValueError('This comparison requires history length three')
 if any(p.dtype!=torch.float32 for p in w.model.parameters()):raise ValueError('Strict FP32 parameters required')
 for target in TARGETS.values():
  obj,name=resolve(w.model,target['path'])
  if not callable(getattr(obj,name)):raise ValueError('Target method unavailable: '+target['path'])
 dump(w.out/'workload.json',dict(config=CONFIG,gpu=a.gpu,task='reach-v3',model='dino_wm',
  measurement_boundary='CPU observations to first physical CPU action',
  native_or_supplementary='supplementary N64/E8/I3/future H3, nine predictions'))
 with torch.inference_mode():
  if a.phase=='probe':
   w.a.phase='counter-probe';w.counter()
  elif a.phase=='calibrate':w.calibrate()
  elif a.phase=='diagnostics':diagnostics(w)
  elif a.phase=='timeline':trace(w)
  elif a.phase.startswith('counter-'):
   for _ in range(2):w.call(CONFIG)
   selected_call(w,a.phase.removeprefix('counter-'),'counter')
  elif a.phase=='clean':w.clean('comparison');w.memory('comparison')
  elif a.phase=='paired':
   w.parity('comparison',range(2000,2005))
   for _ in range(5):w.timed('comparison','optimized_warmup',cached=True)
   for pair in range(10):
    order=[False,True] if pair%2==0 else [True,False];plans=[]
    for cached in order:
     _,plan=w.timed('comparison','paired',cached=cached,pair=pair,order=order);plans.append(plan)
    w.np.testing.assert_array_equal(*plans)
   w.memory('comparison');w.memory('comparison',cached=True)
  elif a.phase=='energy':power_windows(w)
  else:raise ValueError(a.phase)
 dump(w.out/'complete.json',dict(status='executed',elapsed_seconds=time.monotonic()-w.start,
  note='Execution success is not final evidence validation; run assemble.py'))

if __name__=='__main__':main()
