#!/usr/bin/env python3
"""One isolated GPU measurement process. Imports existing Reach code read-only."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
import hashlib
from types import SimpleNamespace
from protocol import ROOT, CONFIGS, NATIVE, MATCHED, append, dump, converged, quantile

sys.path.insert(0, str(ROOT/'scripts'))

def existing():
    spec=importlib.util.spec_from_file_location('reach_characterization', ROOT/'scripts/reach-characterize.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@contextmanager
def reuse_history(model, population):
    """Cache only encode_obs on the identical expanded observation tensor.

    The original batch arithmetic is retained. Action encodings stay native.
    Fresh output clones protect the stored features from rollout mutation.
    Scope is ONE decision. Goal batch=1 is excluded.
    """
    had='encode_obs' in model.__dict__
    old=model.__dict__.get('encode_obs')
    original=model.encode_obs
    cached={}
    def encode(obs):
        if obs['visual'].shape[0] != population:
            return original(obs)
        key=tuple((k, v.data_ptr(), tuple(v.shape), tuple(v.stride()), str(v.dtype)) for k,v in sorted(obs.items()))
        if key not in cached:
            cached[key]={k:v.clone() for k,v in original(obs).items()}
        return {k:v.clone() for k,v in cached[key].items()}
    model.encode_obs=encode
    try:
        yield
    finally:
        if had: model.encode_obs=old
        else: delattr(model,'encode_obs')

class Worker:
    def __init__(self, a):
        import torch
        import numpy as np
        self.torch=torch; self.np=np; self.a=a
        self.start=time.monotonic(); self.end=self.start+a.seconds
        self.m=json.loads((a.prepared/'manifest.json').read_text())
        self.out=a.output; self.out.mkdir(parents=True,exist_ok=False)
        self.old=existing()
        self.args=SimpleNamespace(checkpoint=Path(self.m['checkpoint']),config=Path(self.m['config_path']),**NATIVE)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.bundle=self.old.load(self.args,'cuda')
        self.model,self.cfg,self.fixture,self.indices,self.obs,self.past,self.mean,self.std,self.transform=self.bundle
        self.last_rng=None; self.call_id=0
        self.hardware=dict(gpu=torch.cuda.get_device_name(0),device_properties=str(torch.cuda.get_device_properties(0)),
             torch=torch.__version__,cuda=torch.version.cuda,job=os.environ.get('SLURM_JOB_ID'),
             block=a.block,phase=a.phase,cpu_affinity=sorted(os.sched_getaffinity(0)),
             startup_and_load_seconds=time.monotonic()-self.start,
             weights_bytes=sum(p.numel()*p.element_size() for p in self.model.parameters()),
             buffers_bytes=sum(p.numel()*p.element_size() for p in self.model.buffers()),
             precision='FP32; TF32 disabled', fixture=str(self.fixture),indices=self.indices,
             encoder_image_size=self.model.encoder_image_size,patch_size=self.model.encoder.patch_size,
             encoder_width=self.model.encoder.emb_dim,conditioning_width=self.model.emb_dim)
        dump(self.out/'hardware.json',self.hardware)

    def check(self, estimate=0):
        if time.monotonic()+estimate+5 >= self.end:
            raise TimeoutError('Phase soft budget reached; incomplete work remains explicit')

    def reset(self,seed):
        random.seed(seed); self.np.random.seed(seed); self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)

    def call(self, config, seed=2000, cached=False, regions=None, audit=None, obs=None, past=None):
        from reach_planning import transform_observations, plan_cem
        from reach_timing import measure_stage
        from contextlib import nullcontext
        torch=self.torch
        obs=self.obs if obs is None else obs
        past=self.past if past is None else past
        with measure_stage(regions,'preprocess_and_h2d'):
            current={k:v.to('cuda') for k,v in transform_observations(obs[:-1],self.transform,self.mean,self.std).items()}
            goal={k:v.to('cuda') for k,v in transform_observations(obs[-1:],self.transform,self.mean,self.std).items()}
        with measure_stage(regions,'encode_goal'):
            goal_features=self.model.encode_obs(goal)
        generator=torch.Generator(device='cuda').manual_seed(seed)
        with reuse_history(self.model,config['samples']) if cached else nullcontext():
            plan=plan_cem(self.model,current,goal_features,past,horizon=config['horizon'],
                 num_samples=config['samples'],iterations=config['iterations'],topk=config['elites'],
                 generator=generator,timings=regions,audit=audit)
        # No additional device crossing: native already returns the full CPU sequence.
        action=plan[0].copy()
        if not self.np.isfinite(plan).all(): raise ValueError('Nonfinite plan')
        # Diagnostic-only RNG readback; never part of a clean timed call.
        if audit is not None: self.last_rng=generator.get_state().clone()
        return action,plan

    def timed(self,name,kind,seed=2000,cached=False,**extra):
        torch=self.torch; self.check()
        self.reset(seed)  # Outside timing, fixed replay, identical across process blocks.
        torch.cuda.synchronize()
        cpu=time.process_time(); start_ns=time.time_ns(); start=time.perf_counter()
        action,plan=self.call(CONFIGS[name],seed,cached)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        row=dict(call_id=self.call_id,config=name,settings=CONFIGS[name],block=self.a.block,
             kind=kind,measurement_kind='whole_call',method='synchronized wall',boundary='CPU physical first action',
             seconds=elapsed,cpu_seconds=time.process_time()-cpu,seed=seed,cached=cached,
             start_unix_ns=start_ns,end_unix_ns=time.time_ns(),
             plan_sha256=hashlib.sha256(plan.tobytes()).hexdigest(),action=action.tolist(),
             replay='fixed fixture and restored RNG, fresh CEM distribution',**extra)
        self.call_id+=1; append(self.out/'calls.jsonl',row)
        return elapsed,plan

    def warmup(self,name):
        self.timed(name,'first')
        values=[]
        for _ in range(25):
            # Leave room for ten clean calls; failed convergence remains visible.
            if values and self.end-time.monotonic() < 13*values[-1]+10:
                break
            seconds,_=self.timed(name,'warmup')
            values.append(seconds)
            if converged(values): break
        result=dict(config=name,converged=converged(values),seconds=values,cap=25,
                    windows=3,window_calls=5,median_span_limit=.02,p95_span_limit=.05)
        append(self.out/'warmup.jsonl',result)
        return result['converged']

    def clean(self,name,repeats=10):
        stable=self.warmup(name)
        values=[]; hashes=[]
        for rep in range(repeats):
            dt,plan=self.timed(name,'measured',repeat=rep,warmup_converged=stable)
            values.append(dt); hashes.append(hashlib.sha256(plan.tobytes()).hexdigest())
        half=len(values)//2
        drift=abs(quantile(values[:half],.5)/quantile(values[half:],.5)-1)
        append(self.out/'drift.jsonl',dict(config=name,median_half_drift=drift,limit=.05,
               passed=drift<=.05,replay_plan_identical=len(set(hashes))==1))

    def memory(self,name,cached=False):
        torch=self.torch; self.check()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        baseline=torch.cuda.memory_allocated()
        self.reset(2000); self.call(CONFIGS[name],cached=cached); torch.cuda.synchronize()
        append(self.out/'memory.jsonl',dict(config=name,cached=cached,block=self.a.block,
             baseline_allocated_bytes=baseline,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             incremental_peak_allocated_bytes=torch.cuda.max_memory_allocated()-baseline,
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             max_cpu_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             scope='separate call after timing; resident fixture/model; reserved allocator may retain prior shapes',
             device_memory_used_bytes=None))

    def stream_span(self,name):
        # Event instrumentation is kept out of clean latency samples.
        torch=self.torch; self.check(); self.reset(2000)
        begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        begin.record(); end.record(); torch.cuda.synchronize()  # initialize events outside sample
        start=time.perf_counter(); begin.record()
        self.call(CONFIGS[name]); end.record(); torch.cuda.synchronize()
        append(self.out/'stream-spans.jsonl',dict(config=name,block=self.a.block,
               cuda_span_seconds=begin.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-start,
               method='preinitialized CUDA events on current stream; separate diagnostic call',
               limitation='Includes launch gaps; not kernel busy time or clean baseline'))

    def parity(self,name,seeds,staged=False,obs=None,past=None):
        torch=self.torch
        for seed in seeds:
            self.check(); observations=[[],[]]; states=[]; plans=[]
            regions=self.old.Regions(sync=True) if staged else None
            for variant in range(2):
                self.reset(seed)
                def observer(**values):
                    observations[variant].append({k:v.detach().cpu().clone() for k,v in values.items()})
                _,plan=self.call(CONFIGS[name],seed,cached=bool(variant and not staged),
                    regions=regions if variant else None,audit=observer,obs=obs,past=past)
                plans.append(plan); states.append(self.last_rng)
            self.np.testing.assert_array_equal(*plans)
            assert len(observations[0])==len(observations[1])==CONFIGS[name]['iterations']
            for left,right in zip(*observations):
                for key in left: torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
            torch.testing.assert_close(*states,rtol=0,atol=0)
            if staged:
                count=sum(x['leaf_stage_id']=='predict_window' for x in regions.rows)
                assert count==CONFIGS[name]['iterations']*CONFIGS[name]['horizon']
                assert sum(x['leaf_stage_id']=='encode_observation' for x in regions.rows)==CONFIGS[name]['iterations']
            append(self.out/'equivalence.jsonl',dict(config=name,seed=seed,
                   experiment='stage_instrumentation' if staged else 'history_reuse',status='passed',
                   rtol=0,atol=0,checks=['full plan/physical action','costs/elites/mu/std','terminal latents','RNG state'],
                   history_frames=len(self.obs if obs is None else obs)-1,
                   predictor_calls=count if staged else None))

    def comparison(self):
        # Timing in clean processes precedes diagnostic/memory observers.
        for name in ['comparison','candidates16','candidates256','iterations1','iterations6']:
            self.clean(name)
        self.parity('comparison',range(2000,2005))
        for _ in range(3): self.timed('comparison','optimized_warmup',cached=True)
        for pair in range(10):
            order=[False,True] if pair%2==0 else [True,False]
            plans=[]
            for cached in order:
                _,plan=self.timed('comparison','paired',seed=2000,cached=cached,pair=pair,order=order)
                plans.append(plan)
            self.np.testing.assert_array_equal(*plans)
        for name in ['comparison','candidates16','candidates256','iterations1','iterations6']:
            self.memory(name)
        self.memory('comparison',cached=True)

    def diagnostics(self):
        torch=self.torch
        for name in ['native','comparison']:
            self.parity(name,[2000],staged=True)
            ref,_=self.timed(name,'instrumentation_reference')
            self.reset(2000); regions=self.old.Regions(sync=True)
            with regions.measure('end_to_end'): self.call(CONFIGS[name],regions=regions)
            end=next(x for x in regions.rows if x['leaf_stage_id']=='end_to_end')
            assert abs(sum(x['exclusive_seconds'] for x in regions.rows)-end['inclusive_seconds'])<1e-4
            for row in regions.rows:
                append(self.out/'stages.jsonl',dict(row,config=name,decision=0,
                     method='nested synchronized exclusive wall',paired_reference_seconds=ref))
            append(self.out/'overhead.jsonl',dict(config=name,reference_seconds=ref,
                  instrumented_seconds=end['inclusive_seconds'],ratio=end['inclusive_seconds']/ref,
                  note='One diagnostic pair, not a clean latency estimate'))
            self.memory(name)
            self.stream_span(name)
        self.parity('native',[2000]) # native-size intervention check, not a paired native speed claim
        # Preserve actual per-instance strides and module paths; one native-size iteration.
        shapes=[]; handles=[]
        def hook(name):
            def capture(module,inputs):
                shapes.append(dict(module=name,type=type(module).__name__,
                    inputs=[dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device))
                            for x in inputs if torch.is_tensor(x)]))
            return capture
        for name,module in self.model.named_modules():
            if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.LayerNorm)):
                handles.append(module.register_forward_pre_hook(hook(name)))
        self.check()
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
                self.call(dict(NATIVE,iterations=1),regions=self.old.Regions())
            prof.export_chrome_trace(str(self.out/'operators-trace.json'))
            rows=[dict(operator=x.key,shapes=x.input_shapes,count=x.count,self_cpu_us=x.self_cpu_time_total)
                  for x in prof.key_averages(group_by_input_shape=True)]
            dump(self.out/'operators.json',rows)
            dump(self.out/'module-shapes.json',shapes)
            dump(self.out/'census-scope.json',dict(config=dict(NATIVE,iterations=1),
                 scope='one native-size iteration, not whole-decision counts',device_times=None))
        finally:
            for handle in handles: handle.remove()

    def timeline(self):
        torch=self.torch
        for _ in range(2): self.timed('native','trace_warmup')
        self.check(); regions=self.old.Regions(nvtx=not self.a.torch_trace)
        torch.cuda.synchronize()
        if self.a.torch_trace:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                with regions.measure('end_to_end'): self.call(NATIVE,regions=regions)
            prof.export_chrome_trace(str(self.out/'timeline.json'))
        else:
            torch.cuda.cudart().cudaProfilerStart()
            try:
                with regions.measure('end_to_end'): self.call(NATIVE,regions=regions)
                torch.cuda.synchronize()
            finally: torch.cuda.cudart().cudaProfilerStop()
        dump(self.out/'timeline-scope.json',dict(config=NATIVE,full_native_decision=True,
             method='torch CPU+CUDA' if self.a.torch_trace else 'Nsight Systems CUDA/NVTX/OSRT',
             caution='Unsynchronized host NVTX spans are launch attribution, not GPU stage elapsed time'))

    def counter(self):
        torch=self.torch; phase=self.a.phase
        if phase=='counter-probe':
            # One streaming kernel provides the permission probe AND a measured
            # DRAM calibration sample, with the same cache/clock policy as captures.
            a=torch.ones(64*1024*1024,device='cuda'); b=torch.empty_like(a)
            for _ in range(5): torch.add(a,0,out=b)
            dump(self.out/'counter-fixture.json',dict(target='streaming add-zero',
                 buffer_bytes=a.numel()*a.element_size(),launch_cap=1,
                 cache_control='all',clock_control='none',
                 interpretation='empirical streaming DRAM reference from measured bytes/time; not theoretical peak'))
            torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStart()
            try:
                torch.add(a,0,out=b); torch.cuda.synchronize()
            finally: torch.cuda.cudart().cudaProfilerStop()
            return
        target='encode_obs' if phase=='counter-history' else 'predict'
        original=getattr(self.model,target); had=target in self.model.__dict__; old=self.model.__dict__.get(target)
        captured=False
        def capture(*args,**kwargs):
            nonlocal captured
            x=args[0]
            batch=(x['visual'] if isinstance(x,dict) else x).shape[0]
            if captured or batch!=NATIVE['samples']: return original(*args,**kwargs)
            captured=True
            dump(self.out/'counter-fixture.json',dict(target=target,native_batch=batch,
                 instance='first candidate-history encoding' if target=='encode_obs' else 'first predictor window',
                 config=dict(NATIVE,iterations=1),launch_cap=1 if phase=='counter-probe' else 64,
                 cache_control='all',clock_control='none',coverage='bounded first launches, not 95% stage coverage',
                 accounting='scalar thread FADD + FMUL + 2*FFMA; unsupported tensor work stays null'))
            torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStart()
            try:
                value=original(*args,**kwargs); torch.cuda.synchronize(); return value
            finally: torch.cuda.cudart().cudaProfilerStop()
        # Warm native shapes before the capture range (one iteration only).
        self.call(dict(NATIVE,iterations=1))
        setattr(self.model,target,capture)
        try: self.call(dict(NATIVE,iterations=1))
        finally:
            if had: setattr(self.model,target,old)
            else: delattr(self.model,target)
        if not captured: raise RuntimeError('Target method did not execute at native batch')

    def calibrate(self):
        torch=self.torch; rows=[]
        for m in [1,256,4096]:
            self.check(); a=torch.randn(m,4096,device='cuda'); b=torch.randn(4096,4096,device='cuda')
            c=torch.empty(m,4096,device='cuda')
            for _ in range(5): torch.mm(a,b,out=c)
            torch.cuda.synchronize(); start=time.perf_counter()
            for _ in range(20): torch.mm(a,b,out=c)
            torch.cuda.synchronize(); dt=(time.perf_counter()-start)/20
            rows.append(dict(M=m,N=4096,K=4096,seconds=dt,analytic_FLOPs=2*m*4096**2,
                             FLOPs_per_second=2*m*4096**2/dt))
        # 256 MiB each exceeds A100 L2. Logical bytes are NOT counter-derived traffic.
        a=torch.ones(64*1024*1024,device='cuda'); b=torch.empty_like(a)
        for _ in range(5): b.copy_(a)
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(30): b.copy_(a)
        torch.cuda.synchronize(); dt=(time.perf_counter()-start)/30
        dump(self.out/'roofs.json',dict(gemm=rows,strict_fp32=True,buffer_bytes=a.numel()*4,
             effective_logical_copy_bytes_per_second=2*a.numel()*4/dt,
             measured_DRAM_ceiling=None,ridge=None,
             limitation='Logical copy bandwidth reference, not a measured DRAM roof; no automatic bottleneck classification'))

    def power(self):
        """Separate telemetry pass; clean timing has no telemetry subprocess."""
        stream=(self.out/'power.csv').open('w')
        command=['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu',
            '--format=csv,noheader,nounits','--loop-ms=100']
        p=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try:
            start=time.time_ns(); time.sleep(5)
            append(self.out/'energy-windows.jsonl',dict(kind='idle_before',start_unix_ns=start,end_unix_ns=time.time_ns(),
                  settled=False,reason='Five-second sample only; steady idle not established'))
            self.timed('native','energy_pass')
            start=time.time_ns(); time.sleep(5)
            append(self.out/'energy-windows.jsonl',dict(kind='idle_after',start_unix_ns=start,end_unix_ns=time.time_ns(),settled=False))
        finally:
            p.terminate()
            try: p.wait(timeout=3)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            stream.close()

    def quality(self):
        from reach_env import make_env, matched_goal, observation
        np=self.np
        meta=self.m['data_metadata']; image_size=int(meta['image_size']); camera=meta['camera']
        self.parity('comparison',range(2000,2005))
        for history in range(1,self.cfg.num_hist):
            self.parity('comparison',range(2000,2005),obs=self.obs[:history]+[self.obs[-1]],past=self.past[:history-1])
        requested=[dict(seed=seed,config=name,cached=cached) for seed in [41000,41001,41002]
                   for name,cached in [('native',False),('comparison',False),('comparison',True)]]
        dump(self.out/'quality-protocol.json',dict(requested=requested,max_actions=10,goal_settle_steps=1,
             success='info.success; terminate at first success',distance='info.obj_to_target meters',
             pilot=True,quality_tolerance='No population noninferiority claim from this three-seed pilot',
             action_deadline_seconds=1,deadline_scope='diagnostic 1 Hz target, not an environment guarantee',
             note='All configs get same ten-action budget; early exhaustion is failure, wall timeout is censored.'))
        for item in requested:
            self.check(); seed=item['seed']; name=item['config']; cached=item['cached']
            episode_start=time.monotonic()
            append(self.out/'quality-events.jsonl',dict(event='episode_start',**item))
            goal,initial=matched_goal(seed,image_size,camera,settle_steps=1)
            env=make_env(seed,image_size,camera,max_steps=10)
            result=dict(**item,status='running',success=False,steps=0,final_distance_m=None,
                        minimum_distance_m=None,time_to_success_seconds=None,first_success_step=None)
            try:
                state,_=env.reset(seed=seed); np.testing.assert_allclose(state,initial,atol=1e-6,rtol=0)
                history=[observation(env,state)]; past=[]
                dump(self.out/f'goal-{seed}.json',dict(seed=seed,goal_proprio=goal['proprio'].tolist(),
                     initial_state=initial.tolist(),goal_visual_sha256=hashlib.sha256(goal['visual'].tobytes()).hexdigest()))
                for step in range(10):
                    # Preserve enough room for next action using historical native runtime.
                    if time.monotonic()+ (60 if name=='native' else 10)+5 >= self.end:
                        result['status']='censored_budget'; result['success']=None; break
                    cycle=time.perf_counter(); self.reset(seed+step)
                    planning=time.perf_counter()
                    action,plan=self.call(CONFIGS[name],seed+step,cached,obs=history+[goal],past=past)
                    planner_seconds=time.perf_counter()-planning
                    state,_,terminated,truncated,info=env.step(action)
                    history.append(observation(env,state)); past.append(action.copy())
                    if len(history)>self.cfg.num_hist: history.pop(0); past.pop(0)
                    distance=float(info['obj_to_target']) if 'obj_to_target' in info else None
                    result['steps']=step+1; result['final_distance_m']=distance
                    if distance is not None:
                        result['minimum_distance_m']=min(distance,result['minimum_distance_m']) if result['minimum_distance_m'] is not None else distance
                    result['success']=bool(info.get('success',False))
                    append(self.out/'quality-steps.jsonl',dict(**item,step=step+1,action=action.tolist(),
                         distance_m=distance,success=result['success'],planner_seconds=planner_seconds,
                         control_cycle_seconds=time.perf_counter()-cycle,deadline_missed=planner_seconds>1))
                    if result['success']:
                        result.update(status='complete',first_success_step=step+1,
                                      time_to_success_seconds=time.monotonic()-episode_start); break
                    if terminated or truncated: result['status']='complete'; break
                else: result['status']='complete'
            finally:
                env.close()
                result['episode_seconds']=time.monotonic()-episode_start
                if result['status']=='running': result.update(status='interrupted',success=None)
                append(self.out/'quality-episodes.jsonl',result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',required=True); p.add_argument('--block',type=int,default=0)
    p.add_argument('--seconds',type=int,required=True); p.add_argument('--torch-trace',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): p.error('GPU allocation required')
    w=Worker(a)
    with w.torch.inference_mode():
        if a.phase=='native':
            w.clean('native'); w.memory('native'); w.check(70); w.power()
        elif a.phase=='comparison': w.comparison()
        elif a.phase=='diagnostics': w.diagnostics()
        elif a.phase=='timeline': w.timeline()
        elif a.phase=='calibrate': w.calibrate()
        elif a.phase.startswith('counter'): w.counter()
        elif a.phase=='quality': w.quality()
        else: raise ValueError(a.phase)
    dump(w.out/'complete.json',dict(status='complete',elapsed_seconds=time.monotonic()-w.start))

if __name__=='__main__': main()
