"""Paired quality with the exact Reach-v2 native TCP distance and success contract."""
from pathlib import Path
import hashlib,time
import numpy as np
import torch
import profile_planner as entry
from profiling.common import atomic_json,write_csv
from profiling.runtime import build_runtime,seed_all
from profiling.completion import variant_context
def run_quality_native(ctx):
    from profiling.reach_environment import make_reach,environment_manifest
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
            distance=float(info['obj_to_target']);hand_distance=float(np.linalg.norm(env.unwrapped.get_endeff_pos()-env.unwrapped._target_pos))
            measured=float(np.linalg.norm(env.unwrapped.tcp_center-env.unwrapped._target_pos))
            if abs(distance-measured)>1e-10 or bool(info['success'])!=(distance<=.05):raise RuntimeError('Native Reach distance/success contract mismatch')
            calls.append(dict(seed=seed,step=step,act_ms=(t1-t0)/1e6,unpack_ms=(t2-t1)/1e6,delivery_and_simulator_ms=(t3-t2)/1e6,simulator_ms=sum(b-a for a,b in simulator_calls)/1e6,wrapper_delivery_and_postprocess_ms=((t3-t2)-sum(b-a for a,b in simulator_calls))/1e6,first_delivery_ms=(simulator_calls[0][0]-t2)/1e6,simulator_crossings=len(simulator_calls),return_increment=float(reward),success=float(info.get('success',0)),distance=distance,hand_body_distance=hand_distance))
            if done:break
        episodes.append(dict(seed=seed,steps=step+1,return_value=ret,final_success=float(info.get('success',0)),any_success=success,final_distance=distance,hand_body_distance=hand_distance))
        write_csv(ctx.output_dir/'quality_episodes.csv',episodes);write_csv(ctx.output_dir/'quality_calls.csv',calls);env.close()
    result=dict(status='complete',distance_definition='Native info.obj_to_target: Euclidean gripper finger-center to target distance, meters; success iff <=0.05 m. Independently verified against tcp_center every step.',source_sha256={str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},episodes=episodes,mean_return=float(np.mean([e['return_value'] for e in episodes])),final_success_rate=float(np.mean([e['final_success'] for e in episodes])),mean_final_distance=float(np.mean([e['final_distance'] for e in episodes])),environment=environment_manifest(),variant=ctx.options.get('variant','native'),quality_tolerance='Pilot criterion: no decrease in paired final-success count and mean final-distance increase <=0.01 m relative to strict FP32 native; 10 seeds do not establish statistical equivalence.',seed_protocol='Fresh environment per seed 1..10; reset Python/NumPy/CPU/CUDA RNG before construction; one 100-decision episode per seed.')
    atomic_json(ctx.output_dir/'quality.json',result);return result


def execute(cfg):
    opts=entry._profile_options(cfg);out=entry._output_directory(opts);entry._prepare_output(out,opts)
    ctx=build_runtime(cfg,out,opts);ctx.warmup()
    try:
        result=run_quality_native(ctx);atomic_json(out/'summary.json',result);return 0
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
