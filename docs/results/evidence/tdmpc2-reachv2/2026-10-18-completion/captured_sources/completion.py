"""Separate passes closing the Reach-v2 characterization requirements."""
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import time
import types
import numpy as np
import torch
from .common import atomic_json,write_csv,stats
from .runtime import capture_state,restore_state,seed_all,configure_precision


def variant_context(ctx):
    return torch.inference_mode() if ctx.options.get('variant')=='inference_mode' else nullcontext()


def run_warmup(ctx):
    rows=[];windows=[];verdict=[]
    for branch in (True,False):
        ctx.agent._prev_mean.zero_();seed_all(ctx.cfg.seed)
        for i in range(200):
            torch.cuda.synchronize();t=time.perf_counter_ns()
            with variant_context(ctx):a=ctx.call(i,t0=branch)
            torch.cuda.synchronize();ms=(time.perf_counter_ns()-t)/1e6
            rows.append(dict(branch_t0=branch,call_id=i,wall_ms=ms,finite=bool(torch.isfinite(a).all())))
        vals=[r['wall_ms'] for r in rows if r['branch_t0']==branch]
        for start in range(0,200,20):
            v=vals[start:start+20];windows.append(dict(branch_t0=branch,start=start,count=20,median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))))
        ws=[w for w in windows if w['branch_t0']==branch][-3:]
        med=[w['median_ms'] for w in ws];p95=[w['p95_ms'] for w in ws]
        verdict.append(dict(branch_t0=branch,converged=(max(med)-min(med))/np.mean(med)<.02 and (max(p95)-min(p95))/np.mean(p95)<.05,median_relative_span=(max(med)-min(med))/np.mean(med),p95_relative_span=(max(p95)-min(p95))/np.mean(p95)))
    write_csv(ctx.output_dir/'warmup_calls.csv',rows);write_csv(ctx.output_dir/'warmup_windows.csv',windows)
    result=dict(status='complete',convergence=verdict,criterion='Last three disjoint 20-call windows: median span/mean <2%, p95 span/mean <5%; both first-step and warm-start branches.',selected_warmup_calls=200,all_converged=all(x['converged'] for x in verdict),limitations='Empirical stability in this process; not a guarantee against later clock/host drift.')
    atomic_json(ctx.output_dir/'convergence.json',result);return result


def run_boundaries(ctx):
    original_state=capture_state(ctx.agent);rows=[];validation=[]
    obs_gpu=[x.to(ctx.agent.device).unsqueeze(0) for x in ctx.observations]
    for branch in (True,False):
        restore_state(ctx.agent,original_state)
        ref=ctx.call(0,t0=branch);state_after=capture_state(ctx.agent)
        restore_state(ctx.agent,original_state)
        with ctx.autocast():gpu_action=ctx.agent.plan(obs_gpu[0],t0=branch,eval_mode=True,task=None)
        validation.append(dict(t0=branch,action_equal=torch.equal(ref,gpu_action.cpu()),mean_equal=torch.equal(state_after['prev_mean'],ctx.agent._prev_mean)))
    if not all(v['action_equal'] and v['mean_equal'] for v in validation):raise RuntimeError('Native GPU boundary disagrees with original act')
    for boundary in ('native_gpu','cpu_action','deployment_numpy'):
        for branch in (True,False):
            ctx.options['t0']=branch;ctx.reset_measurement_state()
            for i in range(100):
                torch.cuda.synchronize();start=time.perf_counter_ns()
                with ctx.autocast():
                    if boundary=='native_gpu':a=ctx.agent.plan(obs_gpu[i%len(obs_gpu)],t0=branch,eval_mode=True,task=None)
                    else:
                        a=ctx.call(i,t0=branch)
                        if boundary=='deployment_numpy':a=a.numpy()
                torch.cuda.synchronize();end=time.perf_counter_ns()
                rows.append(dict(boundary=boundary,t0=branch,call_id=i,wall_ms=(end-start)/1e6,input_device='cuda' if boundary=='native_gpu' else 'cpu',output_device='cuda' if boundary=='native_gpu' else 'cpu',input_bytes=156,output_bytes=16,crossings=0 if boundary=='native_gpu' else 2,measurement_kind='whole_call'))
    write_csv(ctx.output_dir/'boundary_calls.csv',rows)
    result=dict(status='complete',validation=validation,summary={f'{b}:{t}':stats(r['wall_ms'] for r in rows if r['boundary']==b and r['t0']==t) for b in ('native_gpu','cpu_action','deployment_numpy') for t in (True,False)},normalization='Native state unchanged and action clamped [-1,1], one physical action; NumPy conversion shares CPU storage.',delivery='deployment_numpy ends at environment-call-ready NumPy array; actual wrapper delivery and simulator measured separately in quality pass')
    atomic_json(ctx.output_dir/'boundaries.json',result);return result


def run_census(ctx):
    from torch.utils._python_dispatch import TorchDispatchMode
    from .stages import StageRecorder,staged_act,validate_equivalence
    check=validate_equivalence(ctx.agent,ctx.observations[0],eval_mode=True,autocast=ctx.autocast)
    if check['status']!='complete':raise RuntimeError('Census equivalence failed')
    recorder=StageRecorder(ctx.agent.device,events=False,nvtx=False)
    current={'leaf':None,'iteration':None,'step':None};counts=Counter();detail={}
    from contextlib import contextmanager
    original=recorder.range
    @contextmanager
    def region(name,iteration=None,step=None):
        current.update(leaf=name,iteration=iteration,step=step)
        with original(name,iteration,step):yield
        current.update(leaf=None,iteration=None,step=None)
    recorder.range=region
    def describe(x):
        if isinstance(x,torch.Tensor):return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device),storage_offset=x.storage_offset(),contiguous=x.is_contiguous())
        if isinstance(x,(tuple,list)):return [describe(v) for v in x]
        if isinstance(x,dict):return {str(k):describe(v) for k,v in x.items()}
        return x if isinstance(x,(str,int,float,bool,type(None))) else str(x)
    class Census(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            ins=describe(args);kw=describe(kwargs or {});out=func(*args,**(kwargs or {}))
            row=dict(operator=str(func),leaf_stage_id=current['leaf'],iteration=current['iteration'],step=current['step'],inputs=ins,kwargs=kw,outputs=describe(out),measurement_kind='operator_census_no_timing')
            key=json.dumps(row,sort_keys=True);counts[key]+=1;detail[key]=row
            return out
    with Census(),ctx.autocast():staged_act(ctx.agent,ctx.observations[0],recorder,t0=False,eval_mode=True)
    rows=[dict(v,invocations=counts[k]) for k,v in detail.items()]
    atomic_json(ctx.output_dir/'operators_detailed.json',rows)
    write_csv(ctx.output_dir/'operators.csv',[{**r,'inputs':json.dumps(r['inputs']),'kwargs':json.dumps(r['kwargs']),'outputs':json.dumps(r['outputs'])} for r in rows])
    return dict(status='complete',unique_operator_contexts=len(rows),equivalence=check,scope='All ATen dispatch inputs/outputs and scalar arguments, including reduction extents, top-k/gather indices, strides and dtypes. Execution times come from separate Nsight pass. Accumulation follows installed operator/backend; kernel instruction counters establish arithmetic separately.')


def run_capacity(ctx):
    from .stages import StageRecorder,staged_act
    parameters=list(ctx.agent.model.named_parameters());buffers=list(ctx.agent.model.named_buffers())
    seen=set();inventory=[]
    for kind,items in [('parameter',parameters),('buffer',buffers)]:
        for name,t in items:
            key=(t.untyped_storage().data_ptr(),t.untyped_storage().nbytes());unique=key not in seen;seen.add(key)
            inventory.append(dict(kind=kind,name=name,shape=str(list(t.shape)),dtype=str(t.dtype),logical_bytes=t.numel()*t.element_size(),storage_bytes=key[1],unique_storage=unique))
    write_csv(ctx.output_dir/'resident_tensors.csv',inventory)
    baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    recorder=StageRecorder(ctx.agent.device,events=False,nvtx=False);original=recorder.range;rows=[]
    from contextlib import contextmanager
    @contextmanager
    def region(name,iteration=None,step=None):
        torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        with original(name,iteration,step):yield
        torch.cuda.synchronize()
        rows.append(dict(leaf_stage_id=name,iteration=iteration,step=step,before_bytes=before,after_bytes=torch.cuda.memory_allocated(),peak_bytes=torch.cuda.max_memory_allocated(),temporary_above_entry_bytes=torch.cuda.max_memory_allocated()-before,measurement_kind='intrusive_memory_only'))
    recorder.range=region
    with ctx.autocast():staged_act(ctx.agent,ctx.observations[0],recorder,t0=False,eval_mode=True)
    write_csv(ctx.output_dir/'live_memory_by_leaf.csv',rows)
    snapshot=torch.cuda.memory_snapshot();atomic_json(ctx.output_dir/'allocator_snapshot.json',snapshot)
    free,total=torch.cuda.mem_get_info()
    result=dict(status='complete',unique_parameter_buffer_bytes=sum(r['storage_bytes'] for r in inventory if r['unique_storage']),resident_allocated_bytes=baseline,planner_state_bytes=ctx.agent._prev_mean.numel()*ctx.agent._prev_mean.element_size(),max_leaf_peak_bytes=max(r['peak_bytes'] for r in rows),reserved_bytes=torch.cuda.memory_reserved(),device_free_bytes=free,device_total_bytes=total,limitation='PyTorch allocator separates resident/live/temporary tensors but cannot label opaque cuBLAS workspace allocations individually; device-used includes context and other processes. Per-leaf peaks are not additive.')
    atomic_json(ctx.output_dir/'capacity.json',result);return result


def run_quality(ctx):
    from .reach_environment import make_reach,environment_manifest
    episodes=[];calls=[]
    for seed in range(1,11):
        seed_all(seed);ctx.cfg.seed=seed;env=make_reach(ctx.cfg);ctx.agent._prev_mean.zero_();obs=env.reset();ret=0.;success=False
        simulator_calls=[];core=env.unwrapped;original_step=core.step
        def timed_simulator(action):
            begin=time.perf_counter_ns();result=original_step(action);end=time.perf_counter_ns()
            simulator_calls.append((begin,end));return result
        core.step=timed_simulator
        for step in range(100):
            torch.cuda.synchronize();t0=time.perf_counter_ns()
            with variant_context(ctx),ctx.autocast():a=ctx.agent.act(obs,t0=step==0,eval_mode=True)
            torch.cuda.synchronize();t1=time.perf_counter_ns();arr=a.numpy();t2=time.perf_counter_ns()
            # Native TensorWrapper.step performs the same .numpy conversion; call its
            # underlying environment with the prepared array, then identical observation conversion.
            simulator_calls.clear();next_obs,reward,done,info=env.env.step(arr);t3=time.perf_counter_ns();obs=env._obs_to_tensor(next_obs)
            ret+=float(reward);success=success or bool(info.get('success',0))
            distance=float(np.linalg.norm(env.unwrapped.get_endeff_pos()-env.unwrapped._target_pos))
            calls.append(dict(seed=seed,step=step,act_ms=(t1-t0)/1e6,unpack_ms=(t2-t1)/1e6,delivery_and_simulator_ms=(t3-t2)/1e6,simulator_ms=sum(b-a for a,b in simulator_calls)/1e6,wrapper_delivery_and_postprocess_ms=((t3-t2)-sum(b-a for a,b in simulator_calls))/1e6,first_delivery_ms=(simulator_calls[0][0]-t2)/1e6,simulator_crossings=len(simulator_calls),return_increment=float(reward),success=float(info.get('success',0)),distance=distance))
            if done:break
        episodes.append(dict(seed=seed,steps=step+1,return_value=ret,final_success=float(info.get('success',0)),any_success=success,final_distance=distance))
        write_csv(ctx.output_dir/'quality_episodes.csv',episodes);write_csv(ctx.output_dir/'quality_calls.csv',calls);env.close()
    result=dict(status='complete',episodes=episodes,mean_return=float(np.mean([e['return_value'] for e in episodes])),final_success_rate=float(np.mean([e['final_success'] for e in episodes])),mean_final_distance=float(np.mean([e['final_distance'] for e in episodes])),environment=environment_manifest(),variant=ctx.options.get('variant','native'),quality_tolerance='Pilot criterion: no decrease in paired final-success count and mean final-distance increase <=0.01 m relative to strict FP32 native; 10 seeds do not establish statistical equivalence.',seed_protocol='Fresh environment per seed 1..10; reset Python/NumPy/CPU/CUDA RNG before construction; one 100-decision episode per seed.')
    atomic_json(ctx.output_dir/'quality.json',result);return result


def run_optimization(ctx):
    from .collector import run_clean
    state=capture_state(ctx.agent);refs=[]
    for i in range(64):refs.append(ctx.call(i).clone())
    refstate=capture_state(ctx.agent);restore_state(ctx.agent,state)
    with torch.inference_mode():actual=[ctx.call(i).clone() for i in range(64)]
    actualstate=capture_state(ctx.agent)
    checks=dict(actions_equal=all(torch.equal(a,b) for a,b in zip(refs,actual)),mean_equal=torch.equal(refstate['prev_mean'],actualstate['prev_mean']),cuda_rng_equal=all(torch.equal(a,b) for a,b in zip(refstate['cuda'],actualstate['cuda'])),cpu_rng_equal=torch.equal(refstate['cpu'],actualstate['cpu']))
    atomic_json(ctx.output_dir/'optimization_validation.json',checks)
    if not all(checks.values()):raise RuntimeError('inference_mode changed native action/state/RNG')
    restore_state(ctx.agent,state)
    with torch.inference_mode():result=run_clean(ctx)
    result.update(variant='inference_mode',validation=checks);return result


def run_precision_diagnostics(ctx):
    """Paired state reset, intermediate latents, and candidate value ranks."""
    state=capture_state(ctx.agent);rows=[];precision=ctx.options['precision']
    for i in range(16):
        obs=ctx.observations[i].to(ctx.agent.device).unsqueeze(0)
        restore_state(ctx.agent,state);configure_precision('strict_fp32')
        with torch.no_grad():
            z=ctx.agent.model.encode(obs,None);actions=torch.randn(ctx.cfg.horizon,ctx.cfg.num_samples,ctx.cfg.action_dim,device='cuda').clamp(-1,1)
            before=capture_state(ctx.agent);ref=ctx.agent._estimate_value(z.repeat(ctx.cfg.num_samples,1),actions,None);ref_order=torch.argsort(ref.flatten());ref_elite=torch.topk(ref.flatten(),ctx.cfg.num_elites).indices
        restore_state(ctx.agent,before);configure_precision(precision)
        with torch.no_grad(),ctx.autocast():
            z2=ctx.agent.model.encode(obs,None);val=ctx.agent._estimate_value(z2.repeat(ctx.cfg.num_samples,1),actions,None);order=torch.argsort(val.flatten());elite=torch.topk(val.flatten(),ctx.cfg.num_elites).indices
        ranks=torch.argsort(ref_order).float();ranks2=torch.argsort(order).float();corr=torch.corrcoef(torch.stack([ranks,ranks2]))[0,1]
        rows.append(dict(input_id=i,latent_max_abs_error=float((z.float()-z2.float()).abs().max()),value_max_abs_error=float((ref.float()-val.float()).abs().max()),rank_spearman=float(corr),elite_overlap_fraction=float(torch.isin(elite,ref_elite).float().mean()),reference='strict_fp32',precision=precision))
    configure_precision(precision);restore_state(ctx.agent,state);write_csv(ctx.output_dir/'precision_ranks.csv',rows)
    return dict(status='complete',comparisons=len(rows),scope='Same observation and candidate action tensor; restored RNG/planner state; rank statistics complement full-planner action diagnostics and paired closed-loop episodes.')


def run_optimized_power(ctx):
    from .power import run_power
    with torch.inference_mode():
        return run_power(ctx)


def run_roofs(ctx):
    precision=ctx.options['precision'];rows=[]
    for m,n,k in ((4096,4096,4096),(1,256,39),(1,512,256),(24,512,516),(256,512,516),(512,512,516),(1024,512,516)):
        dtype=torch.bfloat16 if precision=='bf16_autocast' else torch.float32
        a=torch.randn(m,k,device='cuda',dtype=dtype);b=torch.randn(k,n,device='cuda',dtype=dtype);c=torch.empty(m,n,device='cuda',dtype=dtype)
        fn=lambda:torch.mm(a,b,out=c)
        for _ in range(10):fn()
        pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(3)]
        for block,(s,e) in enumerate(pairs):
            s.record()
            for _ in range(30):fn()
            e.record();e.synchronize();sec=s.elapsed_time(e)/30000
            rows.append(dict(precision=precision,storage_dtype=str(dtype),M_gemm=m,N_gemm=n,K_gemm=k,block=block,seconds=sec,analytic_flops=2*m*n*k,flops_per_second=2*m*n*k/sec))
    a=torch.empty(64*1024*1024,device='cuda',dtype=torch.float32).fill_(1);b=torch.empty_like(a)
    for _ in range(10):b.copy_(a)
    bandwidth=[]
    for _ in range(3):
        s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);s.record()
        for _ in range(30):b.copy_(a)
        e.record();e.synchronize();bandwidth.append(2*a.numel()*4/(s.elapsed_time(e)/30000))
    ceiling=max(r['flops_per_second'] for r in rows if r['M_gemm']==4096);bw=max(bandwidth)
    result=dict(status='complete',precision=precision,math_flags=ctx.metadata['precision'],gemm=rows,empirical_compute_flop_s=ceiling,streaming_copy_read_write_byte_s=bw,stream_buffer_bytes=a.numel()*4,empirical_ridge_flop_byte=ceiling/bw,bandwidth_blocks=bandwidth,work_count='Analytic GEMM work with FMA=2; copy read+write bytes; empirical throughput ceilings, not theoretical peaks or measured workload traffic.',accumulation='FP32 accumulation for FP32/TF32 and BF16 GEMM; actual native strict-FP32 kernel instruction counters are collected separately.')
    atomic_json(ctx.output_dir/'roofs.json',result);return result
