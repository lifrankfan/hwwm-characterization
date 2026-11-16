#!/usr/bin/env python3
"""Reach-only characterization. Offline by default; GPU phases require allocation + opt-in."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import os
import resource
import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sweep', ROOT / 'scripts/reach-sweep.py')
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)
GROUPS = {'preprocess_and_h2d': 'Prepare inputs', 'encode_goal': 'Encode goal',
          'candidate_preparation': 'Initialize search', 'candidate_sampling': 'Sample candidates',
          'encode_observation': 'Encode candidate histories', 'encode_proprioception': 'Encode candidate histories',
          'encode_actions': 'Predict candidate futures', 'predict_window': 'Predict candidate futures',
          'candidate_rollout': 'Rollout assembly (unresolved split)', 'goal_scoring': 'Score and refit',
          'elite_selection_and_distribution_update': 'Score and refit', 'action_selection_and_return': 'Return action',
          'end_to_end': 'Unattributed host/instrumentation'}
# Caps include process startup, exports and telemetry. Reserve is not submitted automatically.
PHASES = [('clean', 3, 900), ('scaling', 1, 1500), ('stages', 1, 1800),
          ('trace', 1, 600), ('counters', 1, 900), ('calibrate', 1, 300)]

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')

def command(args):
    try:
        r = subprocess.run(args, text=True, capture_output=True, timeout=20)
        return {'command': args, 'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'command': args, 'unavailable': str(e)}

def plan():
    # Calibrated on completed run 22976895; scaling is provisional, not a bound.
    t = 51.85951266900714
    return {'task': 'Reach-v3', 'model': 'DINO-WM', 'device_target': 'one A100 40GB',
            'baseline': dict(num_samples=300, num_elites=30, iterations_requested=10, horizon=5),
            'prior_run_gpu_hours': .5, 'prior_run': '22976895',
            'phases': [dict(phase=p, independent_processes=n, allocation_cap_seconds_each=s) for p,n,s in PHASES],
            'phase_caps_hours': sum(n*s for _,n,s in PHASES)/3600,
            'new_allocation_cap_hours': 2.25,
            'reserve_hours_not_automatically_used': 1,
            'expected_new_hours': [1.5, 2.0],
            'clean_baseline_compute_seconds': 3*13*t,
            'scaling_compute_seconds': 13*t*(.5+1.5),
            'stage_compute_seconds': 25*t,
            'scope_exclusions': ['training', 'exhaustive grid', 'other tasks', 'second GPU', 'closed-loop quality'],
            'billing_balance': None, 'billing_status': 'Must verify site balance before submission; GPU-hours are not billing units.'}

def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint.resolve(); config = args.config.resolve()
    import numpy as np
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(config)
    if cfg.env.name != 'reach-v3' or cfg.frameskip != 1:
        raise ValueError('Expected Reach-v3 with frameskip=1')
    data = Path(cfg.env.dataset.data_path)
    bank = []
    for f in sorted((data/'val').glob('episode_*.npz')):
        with np.load(f) as x:
            bank.append(dict(path=str(f), sha256=sweep.digest(f), shapes={k:list(x[k].shape) for k in x.files},
                             selected_history=list(range(cfg.num_hist)), goal_index=len(x['visual'])-1))
    if not bank: raise ValueError('No real validation input bank')
    assets = [checkpoint, config, data/'stats.npz', ROOT/'scripts/reach-characterize.py',
              ROOT/'scripts/reach-characterize-job.sh', ROOT/'scripts/report-reach-characterization.py', ROOT/'scripts/reach-sweep.py',
              ROOT/'scripts/reach_planning.py', ROOT/'scripts/reach_timing.py',
              ROOT/'scripts/reach_env.py', ROOT/'dino_wm/models/visual_world_model.py']
    hashes = {str(f):sweep.digest(f) for f in assets}
    hashes.update({x['path']:x['sha256'] for x in bank})
    snapshots=args.output/'sources';snapshots.mkdir()
    for f in assets[3:]: shutil.copy2(f,snapshots/f.name)
    shutil.copy2(config,args.output/'resolved-source-config.yaml')
    manifest = dict(task='reach-v3', model='DINO-WM', planner='CEM', gradient_mode='inference_mode',
        repository=str(ROOT), revisions={r:command(['git','-C',str(ROOT/r),'rev-parse','HEAD']) for r in ['.','dino_wm']},
        source_and_asset_sha256=hashes, checkpoint=str(checkpoint), config_path=str(config), config=OmegaConf.to_container(cfg,resolve=True),
        input_bank=bank, selected_input=bank[0], num_environments=1, num_samples=300,
        iterations_requested=10, iterations_executed_expected=10, num_elites=30, num_pi_trajs=0,
        horizon=5, horizon_semantics='additional future controls; supplied action length = history_frames - 1 + horizon = 7',
        predictor_calls_expected=50, history_frames=cfg.num_hist, context_capacity=cfg.num_hist,
        num_patches_expected=196, frameskip=cfg.frameskip, action_repeat=1,
        first_step_behavior='fresh mean=0/std=1 on every call; no inter-call warm start',
        native_boundary='CPU real observation/goal arrays -> normalized CPU NumPy sequence [5,4]; no simulator',
        deployment_boundary='Native already includes 80-byte sequence D2H. First physical action selection/environment delivery excluded.',
        deployment_transfer_status='80 bytes is analytic output payload, not measured bus traffic/crossing count',
        precision='FP32, CUDA matmul/cudnn TF32 disabled', quality_status='not measured in this study; historical development trials separate',
        resolved_plan=plan(), tools={x:command([os.environ.get('NCU','ncu') if x=='ncu' else x,'--version']) for x in ['nsys','ncu']},
        packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        commands={'validate':f'{sys.executable} scripts/reach-characterize.py validate',
                  'launch':'See docs/reach-characterization.md; no automatic submission'},
        validation_status='pending CPU and GPU equivalence', hardware_comparison='one device; second device unmeasured')
    for name in ['metadata.json','collection.json']:
        if (data/name).exists(): manifest[name]=json.loads((data/name).read_text())
    dump(args.output/'manifest.json',manifest)
    dump(args.output/'plan.json',plan())
    for r,label in [('.', 'root'),('dino_wm','dino')]:
        (args.output/f'{label}-changes.patch').write_text(command(['git','-C',str(ROOT/r),'diff']) .get('stdout',''))
    with (args.output/'budget.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['phase','processes','requested_seconds_each','actual_seconds','gpu_count','physical_gpu_hours_cap','charge_amount','charge_unit','remaining_balance'])
        for p,n,s in PHASES:w.writerow([p,n,s,'',1,n*s/3600,'','',''])
    print(args.output/'manifest.json')

def load(args, device):
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return sweep.load_fixture(args, device)

def make_call(bundle, args, device):
    import torch
    from reach_planning import transform_observations, plan_cem
    from reach_timing import measure_stage
    model,cfg,fixture,indices,obs,past,mean,std,transform=bundle
    def call(seed, timings=None, samples=None, iterations=None, audit=None):
        with measure_stage(timings,'preprocess_and_h2d'):
            current={k:v.to(device) for k,v in transform_observations(obs[:-1],transform,mean,std).items()}
            goal={k:v.to(device) for k,v in transform_observations(obs[-1:],transform,mean,std).items()}
        with measure_stage(timings,'encode_goal'):
            goal_features=model.encode_obs(goal)
        return plan_cem(model,current,goal_features,past,horizon=args.horizon,num_samples=samples or args.samples,
            iterations=iterations or args.iterations,topk=args.elites,
            generator=torch.Generator(device=device).manual_seed(seed),timings=timings,audit=audit)
    return call

class Regions:
    """Nested exclusive wall intervals + framework/NVTX ranges, without rewriting CEM."""
    def __init__(self, sync=False, nvtx=False):
        self.sync=sync;self.nvtx=nvtx;self.rows=[];self.stack=[];self.iteration=-1;self.step=-1
    def clock(self):
        if self.sync:
            import torch
            torch.cuda.synchronize()
        return time.perf_counter()
    @contextmanager
    def measure(self,name):
        import torch
        if name=='candidate_sampling':self.iteration+=1;self.step=-1
        if name=='predict_window':self.step+=1
        label=f'{name}/iteration={self.iteration}/step={self.step}'
        parent=self.stack[-1]['leaf_stage_id'] if self.stack else None
        row=dict(leaf_stage_id=name,parent=parent,iteration=self.iteration,step=self.step,
                 group_id=GROUPS[name],measurement_kind='in_call_stage',children_seconds=0.)
        # Initial action encoding occurs before the first predictor call.
        if name=='encode_actions' and self.step<0:row['group_id']='Encode candidate histories'
        if name=='encode_proprioception' and parent=='encode_goal':row['group_id']='Encode goal'
        with torch.profiler.record_function(label):
            if self.nvtx:torch.cuda.nvtx.range_push(label)
            row['start_seconds']=self.clock();self.stack.append(row)
            try:yield
            finally:
                row['end_seconds']=self.clock();self.stack.pop()
                row['inclusive_seconds']=row['end_seconds']-row['start_seconds']
                row['exclusive_seconds']=max(0.,row['inclusive_seconds']-row['children_seconds'])
                if self.stack:self.stack[-1]['children_seconds']+=row['inclusive_seconds']
                self.rows.append(row)
                if self.nvtx:torch.cuda.nvtx.range_pop()

def validate(args, device='cpu', bundle=None):
    import numpy as np
    import torch
    bundle=bundle or load(args,device)
    call=make_call(bundle,args,device)
    audits=[[],[]]
    def observer(which):
        def collect(**values):audits[which].append({k:v.detach().cpu().clone() for k,v in values.items()})
        return collect
    with torch.inference_mode():
        a=call(1234,audit=observer(0));regions=Regions(sync=device=='cuda')
        with regions.measure('end_to_end'):b=call(1234,timings=regions,audit=observer(1))
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
    assert len(audits[0])==len(audits[1])==args.iterations
    for left,right in zip(*audits):
        for key in left:torch.testing.assert_close(left[key],right[key],rtol=1e-5,atol=1e-6)
    count=sum(r['leaf_stage_id']=='predict_window' for r in regions.rows)
    assert count==args.iterations*args.horizon,(count,args.iterations*args.horizon)
    assert sum(r['leaf_stage_id']=='encode_observation' for r in regions.rows)==args.iterations
    end=next(r for r in regions.rows if r['leaf_stage_id']=='end_to_end')
    assert abs(sum(r['exclusive_seconds'] for r in regions.rows)-end['inclusive_seconds'])<1e-4
    result=dict(status='passed',device=device,samples=args.samples,iterations=args.iterations,horizon=args.horizon,
        checks=['same RNG seed/device','final actions','per-iteration costs/elite indices/mean/std','terminal predicted latents','predictor/encoder counts','exclusive stage partition'],
        predictor_calls=count,cuda_initialized=torch.cuda.is_initialized())
    if device=='cpu':assert not result['cuda_initialized']
    return result

def run(args):
    sweep.gpu_guard(args.allow_gpu)
    import numpy as np
    import torch
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();bundle=load(args,'cuda');model=bundle[0];call=make_call(bundle,args,'cuda')
    def deadline():
        if time.monotonic()-started>args.seconds:raise TimeoutError('Soft phase budget reached; external timeout bounds current call')
    gpu=torch.cuda.get_device_properties(0)
    dump(args.output/'hardware.json',dict(gpu=str(gpu),torch=torch.__version__,cuda=torch.version.cuda,
         job=os.environ['SLURM_JOB_ID'],cpu_affinity=sorted(os.sched_getaffinity(0)),nvidia_smi=command(['nvidia-smi','-q']),
         weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
         buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
         settings=vars(args),encoder_image_size=model.encoder_image_size,patch_size=model.encoder.patch_size,
         encoder_width=model.encoder.emb_dim,conditioning_width=model.emb_dim))
    def event(kind,**kw):
        with (args.output/'calls.jsonl').open('a') as f:f.write(json.dumps(dict(kind=kind,**kw),default=str)+'\n')
    with torch.inference_mode():
        if args.phase in ['clean','scaling']:
            torch.cuda.synchronize(); idle_start=time.time_ns(); time.sleep(5)
            event('idle',position='model_resident_before',start_unix_ns=idle_start,end_unix_ns=time.time_ns())
        if args.phase=='calibrate':
            # Empirical effective-copy roof, NOT hardware-counter DRAM traffic.
            roofs=[]
            for n in [1,256,4096]:
                deadline();a=torch.randn(n,4096,device='cuda');b=torch.randn(4096,4096,device='cuda');out=torch.empty(n,4096,device='cuda')
                for _ in range(3):torch.mm(a,b,out=out)
                torch.cuda.synchronize();s=time.perf_counter()
                for _ in range(20):torch.mm(a,b,out=out)
                torch.cuda.synchronize();dt=(time.perf_counter()-s)/20
                roofs.append(dict(kind='GEMM',M=n,N=4096,K=4096,seconds=dt,analytic_FLOPs=2*n*4096**2,TFLOPs=2*n*4096**2/dt/1e12))
            a=torch.empty(64*1024*1024,device='cuda');a.fill_(1);b=torch.empty_like(a)
            for _ in range(3):b.copy_(a)
            torch.cuda.synchronize();s=time.perf_counter()
            for _ in range(30):b.copy_(a)
            torch.cuda.synchronize();dt=(time.perf_counter()-s)/30
            dump(args.output/'roofs.json',dict(precision='FP32 TF32 disabled',gemm=roofs,stream_buffer_bytes=a.numel()*a.element_size(),
                 effective_copy_GBs=2*a.numel()*a.element_size()/dt/1e9,actual_DRAM_bytes=None,
                 caveat='Effective analytic read+write payload bandwidth, not counter-measured DRAM bandwidth. No measured DRAM ridge claimed.'))
            return
        if args.phase=='stages':
            deadline();dump(args.output/'equivalence.json',validate(args,'cuda',bundle))
        points=[args.samples] if args.phase!='scaling' else [150,450]
        for n in points:
            clean_times={}
            repetitions=args.repeats if args.phase in ['clean','scaling','stages'] else 1
            for rep in range(3+repetitions):
                deadline();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start_ns=time.time_ns();cpu=time.process_time();start=time.perf_counter();begin.record()
                action=call(args.seed+rep,samples=n);end.record();torch.cuda.synchronize();wall=time.perf_counter()-start
                assert np.isfinite(action).all()
                phase='first' if rep==0 else ('warmup' if rep<3 else 'measured')
                event('call',measurement_kind='whole_call',phase=phase,samples=n,iterations=args.iterations,horizon=args.horizon,
                      max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      elites=args.elites,repeat=rep,seed=args.seed+rep,wall_seconds=wall,cpu_seconds=time.process_time()-cpu,
                      cuda_span_seconds=begin.elapsed_time(end)/1000,start_unix_ns=start_ns,end_unix_ns=time.time_ns(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                clean_times[rep]=wall
                if args.phase=='stages' and rep>=3:
                    deadline();regions=Regions(sync=True)
                    with regions.measure('end_to_end'):staged=call(args.seed+rep,regions,samples=n)
                    np.testing.assert_allclose(action,staged,rtol=1e-5,atol=1e-6)
                    with (args.output/'stages.jsonl').open('a') as f:
                        for row in regions.rows:f.write(json.dumps(dict(row,decision=rep,paired_clean_seconds=wall))+'\n')
            if args.phase in ['trace','counters']:
                deadline();regions=Regions(nvtx=True)
                if args.phase=='trace':
                    shapes=[];hooks=[]
                    def shape_hook(name):
                        def record(module, inputs):
                            shapes.append(dict(module=name, type=type(module).__name__, inputs=[dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device)) for x in inputs if torch.is_tensor(x)]))
                        return record
                    for name,module in model.named_modules():
                        if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.LayerNorm)):
                            hooks.append(module.register_forward_pre_hook(shape_hook(name)))
                    # CPU-only operator census avoids competing CUPTI subscribers under Nsight.
                    # One serial iteration preserves baseline batch/history/horizon shapes.
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
                        with regions.measure('end_to_end'):call(args.seed,regions,samples=n,iterations=1)
                    dump(args.output/'census-config.json',dict(samples=n,iterations=1,horizon=args.horizon,activities=['CPU'],gpu_operator_times=None,reason='GPU kernel timing comes from the separate full-baseline Nsight capture'))
                    for hook in hooks:hook.remove()
                    dump(args.output/'module-shapes.json',shapes)
                    prof.export_chrome_trace(str(args.output/'operators-trace.json'))
                    with (args.output/'operators.csv').open('w') as f:
                        w=csv.writer(f);w.writerow(['operator','input_shapes','count','self_cpu_us','self_device_us'])
                        for op in prof.key_averages(group_by_input_shape=True):w.writerow([op.key,str(op.input_shapes),op.count,op.self_cpu_time_total,None])
                torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
                try:
                    capture_regions=Regions(nvtx=True)
                    with capture_regions.measure('end_to_end'):call(args.seed,capture_regions,samples=n)
                    torch.cuda.synchronize()
                finally:torch.cuda.cudart().cudaProfilerStop()
        if args.phase in ['clean','scaling']:
            torch.cuda.synchronize(); idle_start=time.time_ns(); time.sleep(5)
            event('idle',position='model_resident_after',start_unix_ns=idle_start,end_unix_ns=time.time_ns())
    event('complete',elapsed_seconds=time.monotonic()-started)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['plan','prepare','validate','run'],nargs='?',default='plan')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/dino-wm/reach-v3/a100/prepared-v1')
    p.add_argument('--phase',choices=[x[0] for x in PHASES],default='clean')
    p.add_argument('--samples',type=int,default=300);p.add_argument('--elites',type=int,default=30)
    p.add_argument('--iterations',type=int,default=10);p.add_argument('--horizon',type=int,default=5)
    p.add_argument('--repeats',type=int,default=10);p.add_argument('--seed',type=int,default=2000)
    p.add_argument('--seconds',type=int,default=780);p.add_argument('--allow-gpu',action='store_true')
    a=p.parse_args();a.config=a.config or a.checkpoint.parent.parent/'hydra.yaml'
    if not 2<=a.elites<=a.samples or min(a.iterations,a.horizon,a.repeats,a.seconds)<1:p.error('Invalid positive CEM/budget settings')
    if a.mode=='plan':print(json.dumps(plan(),indent=2))
    elif a.mode=='prepare':prepare(a)
    elif a.mode=='validate':
        os.environ['CUDA_VISIBLE_DEVICES']=''
        # Small diagnostic, explicitly not the baseline workload.
        a.samples=2;a.elites=2;a.iterations=2;a.horizon=2
        result=validate(a)
        if a.output.exists():dump(a.output/'cpu-equivalence.json',result)
        print(json.dumps(result,indent=2))
    else:run(a)

if __name__=='__main__':main()
