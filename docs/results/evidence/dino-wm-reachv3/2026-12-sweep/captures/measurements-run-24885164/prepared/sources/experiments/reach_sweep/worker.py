#!/usr/bin/env python3
"""GPU process. Reuse the existing native planner; never edit its source."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from suite import CONFIGS,bind_config,final_module,config_id

def energy(w, final, isolated):
    torch=w.torch;stream=(w.out/'power.csv').open('w')
    process=subprocess.Popen(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu',
        '--format=csv,noheader,nounits','--loop-ms=50'],stdout=stream,stderr=subprocess.STDOUT)
    def window(target,fn,block):
        w.check(6);torch.cuda.synchronize();start=time.time_ns();mono=time.monotonic();count=0
        while time.monotonic()-mono<5:
            w.check();value=fn();del value;count+=1;torch.cuda.synchronize()
        final.append(w.out/'energy-windows.jsonl',dict(target=target,block=block,invocations=count,
            start_unix_ns=start,end_unix_ns=time.time_ns(),idle_settled=False,above_idle_joules=None,
            measurement_kind='isolated_component' if isolated else 'whole_call',sample_period_seconds=.05))
    try:
        time.sleep(1)
        if process.poll() is not None:raise RuntimeError('Power telemetry failed')
        if not isolated:
            for _ in range(2):w.check();w.call(final.CONFIG)
            for block in range(3):window('decision',lambda:w.call(final.CONFIG),block)
        else:
            # Parent/child fixtures overlap; these are per-invocation energy.
            for target in final.TARGETS:
                w.check();fixture=final.selected_call(w,target,'fixture')
                final.dump(w.out/(target+'-fixture.json'),json.loads((w.out/'fixture.json').read_text()))
                fn=lambda:fixture['fn'](*fixture['args'],**fixture['kwargs'])
                for _ in range(2):w.check();fn()
                for block in range(3):window(target,fn,block)
                del fixture
    finally:
        process.terminate()
        try:process.wait(timeout=3)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        stream.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--config-id',choices=CONFIGS,required=True)
    p.add_argument('--phase',required=True);p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--block',type=int,default=0);a=p.parse_args();a.torch_trace=False
    if not os.environ.get('SLURM_JOB_ID'):p.error('GPU Slurm allocation required')
    final=final_module('worker')
    import common
    config=bind_config(common,final,a.config_id)
    import torch
    if torch.cuda.device_count()!=1 or 'a40' not in torch.cuda.get_device_name(0).lower():
        raise RuntimeError('Requires exactly one A40')
    w=final.old.Worker(a)
    if w.cfg.num_hist!=3 or any(x.dtype!=torch.float32 for x in w.model.parameters()):
        raise ValueError('Requires history 3 and FP32 parameters')
    final.dump(w.out/'workload.json',dict(config=config,config_id=config_id(config),gpu='a40',
        model='dino_wm',task='reach-v3',expected_predictor_calls=config['iterations']*config['horizon'],
        measurement_boundary='CPU observations to first physical CPU action',history_frames=3,
        horizon_semantics='additional future controls; supplied action length=5',precision='FP32; TF32 disabled'))
    with torch.inference_mode():
        if a.phase=='clean':
            # Bound warmup, preserve its real convergence outcome and reserve six calls.
            def warmup(name):
                w.timed(name,'first');values=[]
                for _ in range(15):
                    if values and w.end-time.monotonic()<8*values[-1]+10:break
                    dt,_=w.timed(name,'warmup');values.append(dt)
                    if final.old.converged(values):break
                stable=final.old.converged(values)
                final.append(w.out/'warmup.jsonl',dict(config=name,converged=stable,seconds=values,cap=15,
                    note='Budgeted sweep; unconverged samples remain descriptive, not accepted stable baselines'))
                return stable
            w.warmup=warmup;w.clean('comparison',repeats=6);w.memory('comparison')
        elif a.phase=='diagnostics':
            w.parity('comparison',[2000],staged=True)
            for decision in range(3):
                ref,_=w.timed('comparison','instrumentation_reference');w.reset(2000)
                regions=w.old.Regions(sync=True)
                with regions.measure('end_to_end'):w.call(config,regions=regions)
                total=next(r['inclusive_seconds'] for r in regions.rows if r['leaf_stage_id']=='end_to_end')
                if abs(sum(r['exclusive_seconds'] for r in regions.rows)-total)>1e-4:raise ValueError('Stage partition failed')
                for row in regions.rows:final.append(w.out/'stages.jsonl',dict(row,decision=decision,reference_seconds=ref))
        elif a.phase=='timeline':final.trace(w)
        elif a.phase in ['energy','isolated-energy']:energy(w,final,a.phase=='isolated-energy')
        elif a.phase=='probe':w.a.phase='counter-probe';w.counter()
        elif a.phase=='calibrate':w.calibrate()
        elif a.phase.startswith('counter-'):
            w.call(config);final.selected_call(w,a.phase.removeprefix('counter-'),'counter')
        else:raise ValueError(a.phase)
    final.dump(w.out/'complete.json',dict(status='executed',elapsed_seconds=time.monotonic()-w.start))

if __name__=='__main__':main()
