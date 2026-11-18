"""Independent shape census and empirical roofs; neither is clean planner timing."""
import json
import time
from contextlib import contextmanager
from .common import atomic_json, write_csv


def run_shapes(ctx):
    import torch
    from .stages import StageRecorder, staged_act
    recorder = StageRecorder(ctx.agent.device, events=False, nvtx=False)
    original = recorder.range
    @contextmanager
    def region(name, iteration=None, step=None):
        with torch.profiler.record_function(f"stage:{name}:iteration={iteration}:step={step}"):
            with original(name, iteration, step):
                yield
    recorder.range = region
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True, with_flops=True) as prof:
        with ctx.autocast():
            staged_act(ctx.agent, ctx.observations[0], recorder, t0=False, eval_mode=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(ctx.output_dir / 'trace.json'))
    rows=[]
    for e in prof.events():
        parent=e.cpu_parent
        while parent and not parent.name.startswith('stage:'):
            parent=parent.cpu_parent
        rows.append(dict(operator=e.name, stage=parent.name if parent else None, input_shapes=json.dumps(e.input_shapes), cpu_time_us=e.cpu_time_total, self_cpu_time_us=e.self_cpu_time_total, device_time_us=e.device_time_total, flops=e.flops, measurement_kind='shape_trace_not_clean_timing'))
    write_csv(ctx.output_dir/'operators.csv',rows)
    return {'status':'complete','measurement_kind':'shape_trace','caveat':'Profiler FLOPs are partial analytic estimates, not executed FLOPs. Parent/child times overlap.'}


def run_calibrate(ctx):
    import torch
    def timed(fn,n=20):
        for _ in range(5): fn()
        torch.cuda.synchronize()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n): fn()
        b.record(); b.synchronize()
        return a.elapsed_time(b)/n/1000
    rows=[]
    obs_width = ctx.cfg.obs_shape[ctx.cfg.obs][0]
    latent_input = ctx.cfg.latent_dim + ctx.cfg.action_dim
    for m,n,k in [(4096,4096,4096),(1,512,obs_width),(24,512,latent_input),(512,512,latent_input)]:
        a=torch.randn(m,k,device='cuda');b=torch.randn(k,n,device='cuda');c=torch.empty(m,n,device='cuda')
        sec=timed(lambda:torch.mm(a,b,out=c))
        rows.append(dict(M_gemm=m,N_gemm=n,K_gemm=k,seconds=sec,flops=2*m*n*k,flops_per_second=2*m*n*k/sec))
    a=torch.empty(64*1024*1024,device='cuda').fill_(1);b=torch.empty_like(a)
    sec=timed(lambda:b.copy_(a))
    result=dict(status='complete',precision='strict_fp32',gemm=rows,streaming_copy=dict(buffer_bytes=a.numel()*4,seconds=sec,algorithmic_read_write_bytes_per_second=2*a.numel()*4/sec),caveat='Empirical copy ceiling uses analytic read+write bytes, not hardware counters. No workload DRAM AI is inferred.',dram_workload_bytes=None)
    atomic_json(ctx.output_dir/'roofs.json',result)
    return result
