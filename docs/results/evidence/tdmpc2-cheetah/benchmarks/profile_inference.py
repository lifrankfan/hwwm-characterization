#!/usr/bin/env python3
"""Latency profiling for the pinned TD-MPC2 planner (no training or env steps).

Run from an allocated GPU node; see README.md in this directory for examples.
Dependencies are imported after CLI validation so --help works without PyTorch.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "e9f59321933cbc8e11a002b842adc7d4ffae8ff1"
STAGES = (
    "encode_observation", "prepare_proposals", "sample_candidates",
    "roll_out_and_score", "estimate_tail", "update_distribution", "select_action",
)
PRESETS = {
    "upstream": dict(num_samples=512, horizon=3, iterations=6, num_pi_trajs=24, num_elites=64),
    "custom": dict(num_samples=64, horizon=5, iterations=3, num_pi_trajs=24, num_elites=8),
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="cheetah-run", help="Single-task DMControl task")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--checkpoint", type=Path, help="Profile only this checkpoint")
    parser.add_argument("--preset", choices=PRESETS, default="upstream")
    for name in PRESETS["upstream"]:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    parser.add_argument("--model-size", type=int, choices=[1, 5, 19, 48, 317], default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument('--cold-worker', choices=['eager', 'compiled', 'instrumented'], help=argparse.SUPPRESS)
    parser.add_argument('--roofline', action='store_true', help='Collect warmed eager stage hardware counters with Nsight Compute')
    parser.add_argument('--roofline-candidates', type=int, nargs='+', default=[64, 128, 256, 512, 1024])
    parser.add_argument('--roofline-axis', choices=list(PRESETS['upstream']), default='num_samples')
    parser.add_argument('--roofline-values', type=int, nargs='+', help='Values for a one-parameter-at-a-time roofline sweep')
    parser.add_argument('--roofline-stage', choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--compiled-attribution-pilot", action="store_true",
                        help="Trace unchanged compiled planner for one explicit checkpoint using Nsight")
    parser.add_argument("--pilot-decisions", type=int, default=10)
    parser.add_argument("--pilot-phase", choices=['baseline', 'trace'], help=argparse.SUPPRESS)
    parser.add_argument("--execution", choices=["both", "eager", "compiled"], default="both",
                        help="End-to-end modes; eager stage profiling is always collected")
    args = parser.parse_args(argv)
    if (args.roofline or args.cold_worker) and args.checkpoint is None:
        parser.error('Roofline/cold worker requires an explicit --checkpoint')
    if args.roofline:
        values = args.roofline_values or (args.roofline_candidates if args.roofline_axis == 'num_samples' else {
            'horizon': [1, 3, 5, 10], 'iterations': [1, 3, 6],
            'num_pi_trajs': [0, 8, 24, 64], 'num_elites': [8, 32, 64, 128]}[args.roofline_axis])
        args.roofline_values = values
        for value in values:
            valid = (value >= 64 if args.roofline_axis == 'num_samples' else
                     0 <= value <= 512 if args.roofline_axis == 'num_pi_trajs' else
                     1 <= value <= 512 if args.roofline_axis == 'num_elites' else value >= 1)
            if not valid:
                parser.error('Invalid roofline sweep value for ' + args.roofline_axis)
    if args.compiled_attribution_pilot:
        if args.checkpoint is None:
            parser.error('--compiled-attribution-pilot requires --checkpoint')
        if args.task != 'cheetah-run' or args.checkpoint.name != 'cheetah-run-1.pt':
            parser.error('Initial attribution pilot requires cheetah-run / cheetah-run-1.pt')
        if args.preset != 'upstream' or args.model_size != 5:
            parser.error('Initial attribution pilot requires upstream preset and model-size 5')
        if args.pilot_decisions < 1:
            parser.error('--pilot-decisions must be positive')
    elif args.pilot_phase:
        parser.error('--pilot-phase is internal to --compiled-attribution-pilot')
    settings = PRESETS[args.preset].copy()
    for name in settings:
        override = getattr(args, name)
        if override is not None:
            if args.preset != "custom":
                parser.error("Planning overrides require --preset custom")
            settings[name] = override
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")
    if min(settings[n] for n in ("num_samples", "num_elites", "horizon", "iterations")) < 1:
        parser.error("Candidates, elites, horizon, and iterations must be positive")
    if not 0 <= settings["num_pi_trajs"] <= settings["num_samples"]:
        parser.error("Policy proposals must be between zero and num-samples")
    if settings["num_elites"] > settings["num_samples"]:
        parser.error("num-elites must not exceed num-samples")
    paths = ([args.checkpoint] if args.checkpoint else
             [args.checkpoint_dir / f"{args.task}-{seed}.pt" for seed in (1, 2, 3)])
    paths = [p.expanduser().resolve() for p in paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        parser.error("Missing checkpoints:\n" + "\n".join(missing))
    return args, settings, paths


def summarize(samples):
    ordered = sorted(samples)
    # Linear interpolation, equivalent to numpy's default percentile method.
    index = (len(ordered) - 1) * 0.95
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return dict(samples_ms=samples, median_ms=statistics.median(samples),
                p95_ms=ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo))


class StageRecorder:
    """Preallocate events; never synchronize within a planning call."""
    def __init__(self, iterations, trace=False):
        self.trace = trace
        self.expected = {s: iterations if s in STAGES[2:6] else 1 for s in STAGES}
        self.events = {s: [(torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True))
                           for _ in range(n)] for s, n in self.expected.items()}
        self.outer = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        # Materialize lazily created event handles outside measurements.
        for pairs in self.events.values():
            for start, end in pairs:
                start.record()
                end.record()
        for event in self.outer:
            event.record()
        torch.cuda.synchronize()
        self.reset()

    def reset(self):
        self.counts = dict.fromkeys(STAGES, 0)

    @contextlib.contextmanager
    def stage(self, name):
        index = self.counts[name]
        self.counts[name] += 1
        start, end = self.events[name][index]
        label = torch.profiler.record_function(name) if self.trace else contextlib.nullcontext()
        with label:
            start.record()
            yield
            end.record()

    def result(self):
        if self.counts != self.expected:
            raise RuntimeError(f"Unexpected stage counts: {self.counts}")
        times = {s: sum(a.elapsed_time(b) for a, b in pairs)
                 for s, pairs in self.events.items()}
        span = self.outer[0].elapsed_time(self.outer[1])
        if not all(value > 0 for value in times.values()):
            raise RuntimeError(f"Nonpositive stage timings: {times}")
        if sum(times.values()) > span + max(0.05, span * 0.01):
            raise RuntimeError("Stage timings exceed enclosing planning span")
        return times, span


def instrumented_plan(agent, obs, recorder, t0):
    """Mirror upstream _plan/_estimate_value; stage boundaries are the only additions.

    v1 supports single-task state MPC. In particular Q still evaluates its entire
    ensemble and draws its two members, exactly as the original implementation.
    """
    cfg, model = agent.cfg, agent.model
    with recorder.stage("encode_observation"):
        z = model.encode(obs, None)
    with recorder.stage("prepare_proposals"):
        if cfg.num_pi_trajs > 0:
            pi_actions = torch.empty(cfg.horizon, cfg.num_pi_trajs, cfg.action_dim, device=agent.device)
            _z = z.repeat(cfg.num_pi_trajs, 1)
            for t in range(cfg.horizon - 1):
                pi_actions[t], _ = model.pi(_z, None)
                _z = model.next(_z, pi_actions[t], None)
            pi_actions[-1], _ = model.pi(_z, None)
        z = z.repeat(cfg.num_samples, 1)
        mean = torch.zeros(cfg.horizon, cfg.action_dim, device=agent.device)
        std = torch.full((cfg.horizon, cfg.action_dim), cfg.max_std, dtype=torch.float, device=agent.device)
        if not t0:
            mean[:-1] = agent._prev_mean[1:]
        actions = torch.empty(cfg.horizon, cfg.num_samples, cfg.action_dim, device=agent.device)
        if cfg.num_pi_trajs > 0:
            actions[:, :cfg.num_pi_trajs] = pi_actions
    for _ in range(cfg.iterations):
        with recorder.stage("sample_candidates"):
            r = torch.randn(cfg.horizon, cfg.num_samples - cfg.num_pi_trajs, cfg.action_dim, device=std.device)
            actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
            actions_sample = actions_sample.clamp(-1, 1)
            actions[:, cfg.num_pi_trajs:] = actions_sample
        with recorder.stage("roll_out_and_score"):
            G, discount = 0, 1
            termination = torch.zeros(cfg.num_samples, 1, dtype=torch.float32, device=z.device)
            rollout_z = z
            for t in range(cfg.horizon):
                reward = math.two_hot_inv(model.reward(rollout_z, actions[t], None), cfg)
                rollout_z = model.next(rollout_z, actions[t], None)
                G = G + discount * (1 - termination) * reward
                discount_update = agent.discount
                discount = discount * discount_update
                if cfg.episodic:
                    termination = torch.clip(termination + (model.termination(rollout_z, None) > 0.5).float(), max=1.)
        with recorder.stage("estimate_tail"):
            action, _ = model.pi(rollout_z, None)
            value = G + discount * (1 - termination) * model.Q(rollout_z, action, None, return_type='avg')
        with recorder.stage("update_distribution"):
            value = value.nan_to_num(0)
            elite_idxs = torch.topk(value.squeeze(1), cfg.num_elites, dim=0).indices
            elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]
            max_value = elite_value.max(0).values
            score = torch.exp(cfg.temperature * (elite_value - max_value))
            score = score / score.sum(0)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
            std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1) / (score.sum(0) + 1e-9)).sqrt()
            std = std.clamp(cfg.min_std, cfg.max_std)
    with recorder.stage("select_action"):
        rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
        actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
        a, std = actions[0], std[0]
        agent._prev_mean.copy_(mean)
        return a.clamp(-1, 1)


def rng_state():
    return torch.get_rng_state(), torch.cuda.get_rng_state()


def restore(agent, previous_mean, rng):
    agent._prev_mean.copy_(previous_mean)
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])


def validate_action(action):
    if not torch.isfinite(action).all().item() or (action.abs() > 1).any().item():
        raise RuntimeError("Invalid action returned by planner")


def profile_case(agent, obs, t0, args):
    gpu_obs = obs.to(agent.device).unsqueeze(0)
    torch.manual_seed(args.seed)
    agent.cfg.compile = False
    agent.__dict__.pop('_plan_val', None)
    agent._prev_mean.zero_()
    if not t0:
        agent.act(obs, t0=True, eval_mode=True)
    previous_mean = agent._prev_mean.clone()
    rng = rng_state()
    recorder = StageRecorder(agent.cfg.iterations)

    # Exact eager parity is required before collecting any statistics.
    restore(agent, previous_mean, rng)
    expected = agent.act(obs, t0=t0, eval_mode=True)
    expected_mean = agent._prev_mean.clone()
    restore(agent, previous_mean, rng)
    recorder.outer[0].record()
    actual_gpu = instrumented_plan(agent, gpu_obs, recorder, t0)
    recorder.outer[1].record()
    actual = actual_gpu.cpu()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(agent._prev_mean, expected_mean, rtol=0, atol=0)
    validate_action(actual)
    recorder.result()

    modes = ['eager', 'compiled'] if args.execution == 'both' else [args.execution]
    end_to_end = {}
    for mode in modes:
        print(f"  {'first_step' if t0 else 'warm_started'}: {mode} end-to-end", flush=True)
        agent.cfg.compile = mode == 'compiled'
        agent.__dict__.pop('_plan_val', None)
        samples = []
        for i in range(args.warmup + args.repeats):
            restore(agent, previous_mean, rng)
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            action = agent.act(obs, t0=t0, eval_mode=True)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            validate_action(action)
            if i >= args.warmup:
                samples.append(elapsed)
        end_to_end[mode] = summarize(samples)
        agent.__dict__.pop('_plan_val', None)
    agent.cfg.compile = False
    stages = {s: [] for s in STAGES}
    spans, wall_spans, totals, residuals = [], [], [], []
    for i in range(args.warmup + args.repeats):
        restore(agent, previous_mean, rng)
        recorder.reset()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        # Transfers are inside the instrumented wall boundary, outside stage events.
        transferred_obs = obs.to(agent.device, non_blocking=True).unsqueeze(0)
        recorder.outer[0].record()
        action = instrumented_plan(agent, transferred_obs, recorder, t0)
        recorder.outer[1].record()
        action = action.cpu()
        torch.cuda.synchronize()
        wall = (time.perf_counter_ns() - start) / 1e6
        validate_action(action)
        times, span = recorder.result()
        if i >= args.warmup:
            for stage, elapsed in times.items():
                stages[stage].append(elapsed)
            spans.append(span)
            wall_spans.append(wall)
            total = sum(times.values())
            totals.append(total)
            residuals.append(wall - total)
    trace = None
    if args.trace:
        recorder = StageRecorder(agent.cfg.iterations, trace=True)
        restore(agent, previous_mean, rng)
        torch.cuda.synchronize()
        trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA])
        with trace:
            instrumented_plan(agent, gpu_obs, recorder, t0).cpu()
            torch.cuda.synchronize()
    return dict(end_to_end=end_to_end, stages={s: summarize(v) for s, v in stages.items()},
                stage_counts=recorder.expected, stage_total=summarize(totals),
                instrumented_planning_span=summarize(spans),
                instrumented_end_to_end=summarize(wall_spans),
                transfer_and_boundary_residual=summarize(residuals),
                eager_parity="exact"), trace


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(argv=None):
    args, settings, paths = arguments(argv)
    if args.roofline and not args.roofline_stage:
        from roofline import launch
        launch(args, paths[0])
        return
    if args.compiled_attribution_pilot and not args.pilot_phase:
        from compiled_attribution import launch
        launch(args, paths[0])
        return
    os.environ.setdefault('MUJOCO_GL', 'egl')
    sys.path.insert(0, str(ROOT / 'tdmpc2'))
    global torch, math
    import torch
    from common import math
    from common.parser import parse_cfg
    from common.seed import set_seed
    from envs import make_env
    from omegaconf import OmegaConf
    import hydra
    from tdmpc2 import TDMPC2

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; run inside a GPU allocation')
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != PINNED_COMMIT:
        raise RuntimeError(f'Planner mirror requires {PINNED_COMMIT}, found {commit}')
    torch.backends.cudnn.benchmark = True
    # parse_cfg uses get_original_cwd(), which requires initialized Hydra state.
    with hydra.initialize_config_dir(config_dir=str(ROOT / 'tdmpc2'), version_base=None):
        raw = hydra.compose(config_name='config', return_hydra_config=True)
        from hydra.core.hydra_config import HydraConfig
        raw.hydra.runtime.cwd = str(ROOT)
        HydraConfig.instance().set_config(raw)
        raw = OmegaConf.masked_copy(raw, [key for key in raw if key != 'hydra'])
        raw.task, raw.model_size, raw.seed = args.task, args.model_size, args.seed
        raw.compile, raw.obs, raw.mpc = False, 'state', True
        raw.save_video, raw.enable_wandb = False, False
        for key, value in settings.items():
            raw[key] = value
        cfg = parse_cfg(raw)
    if cfg.multitask:
        raise ValueError('Only single-task state-observation MPC is supported')
    set_seed(args.seed)
    env = make_env(cfg)
    try:
        obs = env.reset().detach().cpu().clone()
    finally:
        # Upstream DMControlWrapper has no close(), so Gym's close chain fails.
        # Release the underlying MuJoCo physics directly (no rendering is used).
        env.unwrapped.physics.free()
        del env
    if args.pilot_phase:
        from compiled_attribution import collect
        collect(args, cfg, obs, paths[0], TDMPC2)
        return
    if args.cold_worker or args.roofline_stage:
        from roofline import collect_worker
        collect_worker(args, cfg, obs, paths[0], TDMPC2)
        return
    run_dir = args.output_dir.expanduser().resolve() / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + f'-{args.task}-{args.preset}')
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(commit=commit, task=args.task, preset=args.preset, model_size=args.model_size,
                    sampling_protocol='cold_first_inference_v2',
                    input_seed=args.seed, warmup=args.warmup, repeats=args.repeats,
                    requested_planning=settings, observation_shape=list(obs.shape), action_dim=cfg.action_dim,
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                    gpu_properties=str(torch.cuda.get_device_properties(0)),
                    cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                    slurm_job_id=os.getenv('SLURM_JOB_ID'),
                    timing_notes=[
                        'End-to-end: original act(), CPU observation to CPU action, synchronized wall time.',
                        'Stages: separate eager CUDA-event pass; repeated occurrences summed per decision.',
                        'CUDA spans include host launch gaps; they are not sums of kernel execution times.',
                        'Residual: instrumented wall minus stage sum for the same decision; includes transfers, boundary gaps and instrumentation.',
                        'first_step is one cold inference in a fresh process; compiled cold includes compilation. warm_started excludes compilation and warm-up.',
                        'Fixed observation and RNG; warm-start state restored before every call.',
                    ])
    manifest = dict(metadata=metadata, status='running', reports=[])
    write_json(run_dir / 'manifest.json', manifest)
    try:
        for checkpoint in paths:
            print(f'Profiling {checkpoint.name}', flush=True)
            # Constructor mutates iterations, so every checkpoint gets a fresh config.
            import copy
            agent = TDMPC2(copy.deepcopy(cfg))
            agent.load(str(checkpoint))
            agent.model.eval()
            report = dict(metadata=metadata, checkpoint=str(checkpoint),
                          checkpoint_sha256=checkpoint_hash(checkpoint),
                          dtype=str(next(agent.model.parameters()).dtype),
                          effective_planning={key: getattr(agent.cfg, key) for key in settings},
                          cases={})
            with torch.no_grad():
                from roofline import cold_measurements
                report['cases']['first_step'] = cold_measurements(args, settings, checkpoint, run_dir)
                report['cases']['first_step']['measurement_semantics'] = 'one first inference per fresh subprocess; compiled includes compilation; simulator initialization excluded'
                for case, t0 in [('warm_started', False)]:
                    result, trace = profile_case(agent, obs, t0, args)
                    if trace is not None:
                        filename = f'{checkpoint.stem}-{case}-eager-trace.json'
                        trace.export_chrome_trace(str(run_dir / filename))
                        result['trace'] = filename
                    report['cases'][case] = result
            filename = checkpoint.stem + '.json'
            write_json(run_dir / filename, report)
            manifest['reports'].append(dict(checkpoint=str(checkpoint), report=filename))
            write_json(run_dir / 'manifest.json', manifest)
            del agent
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        manifest['status'] = 'complete'
    except Exception as error:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_json(run_dir / 'manifest.json', manifest)
        print(f'Results: {run_dir}', flush=True)


if __name__ == '__main__':
    main()
