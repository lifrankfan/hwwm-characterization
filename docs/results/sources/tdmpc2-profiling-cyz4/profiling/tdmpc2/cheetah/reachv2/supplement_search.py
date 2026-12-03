"""Untimed explicit per-iteration elite/value/distribution equivalence audit."""
import inspect,sys
from contextlib import contextmanager,nullcontext
from pathlib import Path
import profile_planner as entry
from profiling.common import atomic_json,file_sha256
from profiling.runtime import build_runtime,capture_state,restore_state
from profiling.stages import StageRecorder,staged_act,staged_plan
import torch


@contextmanager
def search_locals(function):
    function=inspect.unwrap(function);source,start=inspect.getsourcelines(function)
    # Trace the next source line, after the native std clamp has executed.
    line=start+next(i for i,s in enumerate(source) if 'std = std.clamp(' in s)+1
    records=[];previous=sys.gettrace()
    def trace(frame,event,arg):
        if frame.f_code is function.__code__ and event=='line' and frame.f_lineno==line:
            records.append({k:frame.f_locals[k].detach().cpu().clone() for k in ('value','elite_idxs','elite_value','elite_actions','score','mean','std')})
        return trace if frame.f_code is function.__code__ else None
    sys.settrace(trace)
    try:yield records
    finally:sys.settrace(previous)


def execute(cfg):
    opts=entry._profile_options(cfg);out=entry._output_directory(opts);entry._prepare_output(out,opts)
    ctx=build_runtime(cfg,out,opts);ctx.warmup();cases=[]
    try:
        for t0 in (True,False):
            for evaluation in (True,False):
                state=capture_state(ctx.agent)
                with ctx.autocast(),search_locals(ctx.agent._plan) as ref:
                    ref_action=ctx.agent.act(ctx.observations[0],t0=t0,eval_mode=evaluation)
                refstate=capture_state(ctx.agent);restore_state(ctx.agent,state)
                optimized=opts.get('variant')=='inference_mode'
                function=ctx.agent._plan if optimized else staged_plan
                with ctx.autocast(),torch.inference_mode() if optimized else nullcontext(),search_locals(function) as actual:
                    action=ctx.agent.act(ctx.observations[0],t0=t0,eval_mode=evaluation) if optimized else staged_act(ctx.agent,ctx.observations[0],StageRecorder(ctx.agent.device,events=False,nvtx=False),t0=t0,eval_mode=evaluation)
                after=capture_state(ctx.agent)
                checks=[dict(name='iteration_count',passed=len(ref)==len(actual)==ctx.cfg.iterations),dict(name='action',passed=torch.equal(action,ref_action)),dict(name='prev_mean',passed=torch.equal(after['prev_mean'],refstate['prev_mean'])),dict(name='CPU_RNG',passed=torch.equal(after['cpu'],refstate['cpu'])),dict(name='CUDA_RNG',passed=all(torch.equal(a,b) for a,b in zip(after['cuda'],refstate['cuda'])))]
                for i,(x,y) in enumerate(zip(ref,actual)):
                    for k in x:checks.append(dict(name=f'iteration{i}:{k}',passed=torch.equal(x[k],y[k]),max_abs_error=float((x[k]-y[k]).abs().max())))
                cases.append(dict(t0=t0,eval_mode=evaluation,checks=checks,status='complete' if all(c['passed'] for c in checks) else 'failed'))
                torch.save({'reference':ref,'actual':actual},out/f'search_t0{t0}_eval{evaluation}.pt');restore_state(ctx.agent,state)
        result=dict(status='complete' if all(c['status']=='complete' for c in cases) else 'failed',cases=cases,mode='search_validation',variant=opts.get('variant','native_vs_staged'),scope='Every iteration: candidate values, elite indices/values/actions, normalized weights, mean and std; exact equality. Untimed Python line trace, RNG/planner restored.',source_sha256={str(Path(__file__).resolve()):file_sha256(Path(__file__))})
        atomic_json(out/'search_validation.json',result);atomic_json(out/'summary.json',result)
        return 0 if result['status']=='complete' else 1
    except Exception as exc:
        import traceback
        (out/'error.log').write_text(traceback.format_exc());atomic_json(out/'summary.json',dict(status='failed',reason=str(exc)));return 1

if __name__=='__main__':
    import hydra
    code=1
    @hydra.main(config_path=str(entry.TDMPC2_ROOT/'tdmpc2'),config_name='config',version_base=None)
    def main(cfg):
        global code
        code=execute(cfg)
    main();raise SystemExit(code)
