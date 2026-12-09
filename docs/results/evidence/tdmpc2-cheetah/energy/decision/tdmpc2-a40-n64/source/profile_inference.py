"""Direct inference-stage and observation-to-action GPU benchmarks."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCH_HOME', str(ROOT / '.cache/torch'))
os.environ.setdefault('MUJOCO_GL', 'egl')
import torch


def finite(value):
    if isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all(), 'Nonfinite inference output'
    elif isinstance(value, dict):
        for v in value.values():
            finite(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            finite(v)


def measure(fn, warmup, repeats):
    for _ in range(warmup):
        value = fn()
        finite(value)
        del value
    torch.cuda.synchronize()
    wall, gpu, peaks, reserved, increments = [], [], [], [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = time.perf_counter()
        start.record()
        value = fn()
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t) * 1000)
        gpu.append(start.elapsed_time(end))
        peaks.append(torch.cuda.max_memory_allocated())
        reserved.append(torch.cuda.max_memory_reserved())
        increments.append(max(0, peaks[-1] - baseline))
        finite(value)  # Validation is outside the timed interval.
        del value
    p95 = sorted(wall)[max(0, int(len(wall) * .95 + .999) - 1)]
    return dict(wall_ms_median=statistics.median(wall), wall_ms_p95=p95,
                wall_ms_samples=wall, cuda_stream_ms_samples=gpu,
                cuda_stream_ms_median=statistics.median(gpu),
                peak_allocated_mib=max(peaks) / 2**20,
                peak_reserved_mib=max(reserved) / 2**20,
                peak_incremental_allocated_mib=max(increments) / 2**20)


def dino(args):
    sys.path.insert(0, str(ROOT / 'dino_wm'))
    import hydra
    from omegaconf import OmegaConf
    from datasets.pusht_dset import PushTDataset
    from datasets.img_transforms import default_transform
    from preprocessor import Preprocessor
    from planning.cem import CEMPlanner
    from planning.objectives import create_objective_fn

    checkpoint = args.checkpoint or ROOT / 'checkpoints/outputs/pusht/checkpoints/model_latest.pth'
    checkpoint = Path(checkpoint).resolve()
    cfg = OmegaConf.load(checkpoint.parents[1] / 'hydra.yaml')
    if cfg.env.name != 'pusht':
        raise ValueError('DINO benchmark currently supports the pretrained PushT checkpoint')
    # Upstream checkpoints contain an attention mask that is not a registered buffer.
    # Match the native loader: deserialize onto the inference device.
    payload = torch.load(checkpoint, map_location='cuda:0', weights_only=False)
    encoder = payload.get('encoder')
    if encoder is None:
        encoder = hydra.utils.instantiate(cfg.encoder)
    model = hydra.utils.instantiate(
        cfg.model, encoder=encoder, predictor=payload['predictor'], decoder=None,
        proprio_encoder=payload['proprio_encoder'], action_encoder=payload['action_encoder'],
        proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
        concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
        num_proprio_repeat=cfg.num_proprio_repeat).cuda()
    model.eval()
    model.requires_grad_(False)
    del payload
    dset = PushTDataset(n_rollout=2, data_path=str(ROOT / 'data/pusht_noise/val'))
    history = [i * cfg.frameskip for i in range(cfg.num_hist)]
    goal_index = getattr(args, 'goal_index', None)
    if goal_index is None:
        goal_index = (cfg.num_hist + args.horizon) * cfg.frameskip
    if goal_index >= dset.get_seq_length(0):
        raise ValueError('Requested horizon exceeds fixture trajectory length')
    def raw(indices):
        obs, _, _, _ = dset.get_frames(0, indices)
        return {'visual': (obs['visual'].permute(0, 2, 3, 1) * 255).byte().numpy()[None],
                'proprio': (obs['proprio'] * dset.proprio_std + dset.proprio_mean).numpy()[None]}
    initial, goal = raw(history), raw([goal_index])
    pre = Preprocessor(dset.action_mean, dset.action_std, dset.state_mean,
                       dset.state_std, dset.proprio_mean, dset.proprio_std,
                       default_transform(cfg.img_size))
    if getattr(args, 'native_only', False):
        class NoLogging:
            def log(self, *args, **kwargs):
                pass
        planner = CEMPlanner(horizon=args.horizon, topk=args.elites,
            num_samples=args.samples, var_scale=1, opt_steps=args.iterations,
            eval_every=1, wm=model, action_dim=cfg.frameskip * dset.action_dim,
            objective_fn=create_objective_fn(alpha=1, base=2, mode='last'),
            preprocessor=pre, evaluator=None, wandb_run=NoLogging(), log_filename=None)
        args.runtime.update(model=model, planner=planner, initial=initial, goal=goal,
                            preprocessor=pre, physical_action_dim=dset.action_dim)
        return {}, checkpoint, dict(task='pusht', observation='dataset validation episode 0',
            history=cfg.num_hist, frameskip=cfg.frameskip, goal_index=goal_index,
            action_dim=cfg.frameskip * dset.action_dim, physical_action_dim=dset.action_dim,
            image_size=cfg.img_size, decoder='excluded: not used for action selection'), None
    def preprocess():
        return tuple({k: v.cuda() for k, v in pre.transform_obs(o).items()} for o in (initial, goal))
    obs, target = preprocess()
    n, h, a = args.samples, args.horizon, cfg.frameskip * dset.action_dim
    candidates = torch.randn(n, h, a, device='cuda')
    repeated = {k: v.repeat(n, *([1] * (v.ndim - 1))) for k, v in obs.items()}
    target_z = model.encode_obs(target)
    target_z = {k: v.repeat(n, *([1] * (v.ndim - 1))) for k, v in target_z.items()}
    predicted, latent = model.rollout(repeated, candidates)
    objective = create_objective_fn(alpha=1, base=2, mode='last')
    class NoLogging:
        def log(self, *args, **kwargs):
            pass
    planner = CEMPlanner(horizon=h, topk=args.elites, num_samples=n,
        var_scale=1, opt_steps=args.iterations, eval_every=1, wm=model, action_dim=a,
        objective_fn=objective, preprocessor=pre, evaluator=None,
        wandb_run=NoLogging(), log_filename=None)
    def end_to_end():
        actions, _ = planner.plan(initial, goal)
        physical = pre.denormalize_actions(actions.cpu().reshape(1, -1, dset.action_dim))
        return physical[0, 0]  # First physical control, including device-to-host transfer.
    losses = objective(predicted, target_z)
    def update_candidates():
        elite = candidates[torch.argsort(losses)[:args.elites]]
        return elite.mean(0), elite.std(0)
    selected = candidates[0].unsqueeze(0)
    stages = {
        'preprocess_and_h2d': preprocess,
        'encode_observation': lambda: model.encode_obs(obs),
        'encode_goal': lambda: model.encode_obs(target),
        'encode_actions': lambda: model.encode_act(candidates),
        'predict_window': lambda: model.predict(latent[:, :model.num_hist]),
        'candidate_rollout': lambda: model.rollout(repeated, candidates),
        'goal_scoring': lambda: objective(predicted, target_z),
        'elite_selection_and_distribution_update': update_candidates,
        'action_selection_and_d2h': lambda: pre.denormalize_actions(
            selected.cpu().reshape(1, -1, dset.action_dim))[0, 0],
        'end_to_end': end_to_end,
    }
    action = end_to_end()
    assert action.shape == (dset.action_dim,)
    return stages, checkpoint, dict(task='pusht', observation='dataset validation episode 0',
        history=cfg.num_hist, frameskip=cfg.frameskip, action_dim=a,
        physical_action_dim=dset.action_dim, image_size=cfg.img_size,
        decoder='excluded: not used for action selection'), action


def tdmpc(args):
    sys.path.insert(0, str(ROOT / 'tdmpc2/tdmpc2'))
    from omegaconf import OmegaConf
    from common import MODEL_SIZE
    from common.parser import cfg_to_dataclass
    from common.world_model import WorldModel
    from tdmpc2 import TDMPC2
    from envs import make_env
    cfg = OmegaConf.load(ROOT / 'tdmpc2/tdmpc2/config.yaml')
    cfg.task, cfg.model_size, cfg.compile = args.task, 5, args.execution == 'compiled'
    for k, v in MODEL_SIZE[5].items():
        cfg[k] = v
    cfg.multitask, cfg.task_dim, cfg.tasks = False, 0, [args.task]
    cfg.obs, cfg.num_samples, cfg.num_elites = 'state', args.samples, args.elites
    cfg.iterations, cfg.horizon = args.iterations, args.horizon
    cfg.num_pi_trajs = min(cfg.num_pi_trajs, args.samples // 2)
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    cfg = cfg_to_dataclass(cfg)
    env = make_env(cfg)
    obs = env.reset()  # Simulator initialization stays outside measurement.
    checkpoint = Path(args.checkpoint or ROOT / f'checkpoints/tdmpc2/{args.task}-1.pt').resolve()
    class InferenceAgent(TDMPC2):
        def __init__(self, cfg):
            # Reuse upstream act/plan/load; construct no optimizers or training state.
            torch.nn.Module.__init__(self)
            self.cfg, self.device = cfg, torch.device('cuda:0')
            self.model = WorldModel(cfg).to(self.device)
            self.model.eval()
            self.model.requires_grad_(False)
            self.cfg.iterations += 2 * int(cfg.action_dim >= 20)
            self.discount = self._get_discount(cfg.episode_length)
            self._prev_mean = torch.nn.Buffer(torch.zeros(cfg.horizon, cfg.action_dim, device=self.device))
    agent = InferenceAgent(cfg)
    agent.load(checkpoint)
    if getattr(args, 'native_only', False):
        args.runtime.update(model=agent.model, agent=agent, observation=obs)
        return {}, checkpoint, dict(task=args.task, observation='DMControl reset state, seed 1',
            observation_dim=obs.numel(), action_dim=cfg.action_dim, model_size=5,
            effective_iterations=cfg.iterations, compile=cfg.compile,
            num_pi_trajs=cfg.num_pi_trajs), None
    observation = obs.cuda().unsqueeze(0)
    z = agent.model.encode(observation, None)
    z_candidates = z.repeat(args.samples, 1)
    actions = torch.rand(cfg.horizon, cfg.num_samples, cfg.action_dim, device='cuda') * 2 - 1
    stages = {
        'observation_h2d': lambda: obs.cuda().unsqueeze(0),
        'encode_observation': lambda: agent.model.encode(observation, None),
        'dynamics_step': lambda: agent.model.next(z_candidates, actions[0], None),
        'reward_prediction': lambda: agent.model.reward(z_candidates, actions[0], None),
        'policy_prior': lambda: agent.model.pi(z_candidates, None),
        'terminal_value': lambda: agent.model.Q(z_candidates, actions[0], None, return_type='avg'),
        'trajectory_scoring': lambda: agent._estimate_value(z_candidates, actions, None),
        'planning': lambda: agent.plan(observation, t0=True, eval_mode=True),
        'end_to_end': lambda: agent.act(obs, t0=True, eval_mode=True),
    }
    action = stages['end_to_end']()
    assert action.shape == (cfg.action_dim,) and not hasattr(agent, 'optim')
    return stages, checkpoint, dict(task=args.task, observation='DMControl reset state, seed 1',
        observation_dim=obs.numel(), action_dim=cfg.action_dim, model_size=5,
        effective_iterations=cfg.iterations, compile=cfg.compile, t0=True,
        num_pi_trajs=cfg.num_pi_trajs), action


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['dino', 'tdmpc2'])
    p.add_argument('--task', choices=['cheetah-run', 'dog-run'], default='cheetah-run')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--elites', type=int, default=8)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--trace', action='store_true', help='Write a separate untimed Chrome trace')
    p.add_argument('--execution', choices=['eager', 'compiled'], default='eager')
    p.add_argument('--stages', nargs='+', help='Select stages; use end_to_end for native decision timing')
    args = p.parse_args()
    if args.model == 'dino' and args.execution != 'eager':
        p.error('Compiled execution is currently supported only for TD-MPC2')
    if not (args.samples >= args.elites >= 2 and args.horizon >= 3 and
            args.iterations > 0 and args.repeats > 0 and args.warmup > 0):
        p.error('Require samples >= elites >= 2, horizon >= 3, and positive counts')
    assert torch.cuda.is_available(), 'Run inside an NVIDIA GPU allocation'
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '8')))
    with torch.inference_mode():
        stages, checkpoint, workload, action = (dino if args.model == 'dino' else tdmpc)(args)
        if args.stages:
            unknown = set(args.stages) - stages.keys()
            if unknown:
                p.error(f'Unknown stages: {sorted(unknown)}')
            stages = {name: stages[name] for name in args.stages}
        def capture(command):
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            return dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        report = dict(model=args.model, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
            execution=args.execution,
            protocol='fixed observation; evolving RNG; first-step planning; isolated stages overlap',
            capture_metadata=dict(
                repository=capture(['git', 'rev-parse', 'HEAD']),
                submodules=capture(['git', 'submodule', 'status']),
                working_tree=capture(['git', 'status', '--short']),
                profiler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                gpu=capture(['nvidia-smi', '--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,power.limit', '--format=csv']),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                slurm_job_id=os.getenv('SLURM_JOB_ID')),
            cuda_runtime=torch.version.cuda, dtype='float32', seed=1,
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            checkpoint=str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            workload=workload, parameters={k: getattr(args, k) for k in
                ('samples', 'elites', 'horizon', 'iterations', 'warmup', 'repeats')},
            action=action.tolist(), stages={})
        for name, fn in stages.items():
            report['stages'][name] = measure(fn, args.warmup, args.repeats)
            print(name, report['stages'][name], flush=True)
        if args.trace:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True,
                    profile_memory=True) as prof:
                for name, fn in stages.items():
                    with torch.profiler.record_function(name):
                        fn()
                        torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print('Saved', args.output)


if __name__ == '__main__':
    main()
