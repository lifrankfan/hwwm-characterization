"""Native planner replay, clean latency blocks, and separately instrumented attribution."""
import argparse
from collections import Counter
from contextlib import contextmanager
import functools
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

import profile_inference as loaders

ROOT = Path(os.environ.get('HWWM_PROFILE_ROOT', Path(__file__).resolve().parents[1]))
loaders.ROOT = ROOT


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def convergence(samples, window, median_limit=.02, p95_limit=.05):
    if len(samples) < 3 * window:
        return dict(converged=False)
    windows = [samples[-3 * window:][i * window:(i + 1) * window] for i in range(3)]
    medians = [statistics.median(w) for w in windows]
    tails = [percentile(w, .95) for w in windows]
    median_span = (max(medians) - min(medians)) / min(medians)
    tail_span = (max(tails) - min(tails)) / min(tails)
    return dict(converged=median_span <= median_limit and tail_span <= p95_limit,
                median_relative_span=median_span, p95_relative_span=tail_span)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def command(argv):
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    return dict(argv=argv, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)


def source_hashes():
    # Hash executed snapshot drivers, rather than unrelated edits to analysis/tests.
    paths = [Path(__file__).resolve(), Path(loaders.__file__).resolve()]
    for name in ['dino_wm', 'tdmpc2']:
        paths.extend((ROOT / name).rglob('*.py'))
    for hub in (ROOT / '.cache/torch/hub').glob('facebookresearch_dinov2_*'):
        paths.extend((hub / 'dinov2').rglob('*.py'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if '.git' not in p.parts}


def tensor_description(value):
    if isinstance(value, torch.Tensor):
        return dict(shape=list(value.shape), stride=list(value.stride()),
                    dtype=str(value.dtype), device=str(value.device))
    if isinstance(value, dict):
        return {k: tensor_description(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [tensor_description(v) for v in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else type(value).__name__


class Replay:
    def __init__(self, args, runtime):
        self.args, self.runtime = args, runtime
        self.previous_actions = None
        self.previous_mean = None
        self.last_plan = None
        self.encoding_cache = {}
        self.intervention_enabled = True
        if args.case == 'warm_start':
            if args.model == 'dino':
                actions, _ = runtime['planner'].plan(runtime['initial'], runtime['goal'])
                self.previous_actions = actions[:, 1:].detach().clone()
            else:
                runtime['agent'].act(runtime['observation'], t0=True, eval_mode=True)
                self.previous_mean = runtime['agent']._prev_mean.detach().clone()
        torch.cuda.synchronize()
        self.cpu_rng = torch.get_rng_state().clone()
        self.cuda_rng = torch.cuda.get_rng_state().clone()
        self.numpy_rng = np.random.get_state()
        self.python_rng = random.getstate()

    def reset(self):
        torch.set_rng_state(self.cpu_rng)
        torch.cuda.set_rng_state(self.cuda_rng)
        np.random.set_state(self.numpy_rng)
        random.setstate(self.python_rng)
        if self.args.model == 'tdmpc2':
            previous = self.runtime['agent']._prev_mean
            if self.previous_mean is None:
                previous.zero_()
            else:
                previous.copy_(self.previous_mean)

    def decision(self):
        r = self.runtime
        if self.args.model == 'dino':
            self.encoding_cache.clear()
            actions, _ = r['planner'].plan(r['initial'], r['goal'], actions=self.previous_actions)
            self.last_plan = actions
            physical = r['preprocessor'].denormalize_actions(
                actions.cpu().reshape(1, -1, r['physical_action_dim']))
            return physical[0, 0]
        return r['agent'].act(r['observation'], t0=self.args.case == 'first_step', eval_mode=True)

    def state(self):
        result = dict(cpu_rng=torch.get_rng_state().clone(), cuda_rng=torch.cuda.get_rng_state().clone())
        if self.args.model == 'tdmpc2':
            result['previous_mean'] = self.runtime['agent']._prev_mean.detach().clone().cpu()
        elif self.last_plan is not None:
            result['full_plan'] = self.last_plan.detach().clone().cpu()
        return result

    def sample(self):
        self.reset()
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = self.decision()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        loaders.finite(value)
        return elapsed, value.detach().cpu().clone()


@contextmanager
def instrument(args, runtime):
    """Nested ranges preserve native calls; exclusive spans subtract immediate children."""
    records, stack, originals = [], [], []

    def attach(owner, attribute, label):
        original = getattr(owner, attribute)
        had_local = attribute in owner.__dict__
        local = owner.__dict__.get(attribute)

        @functools.wraps(original)
        def wrapped(*values, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            record = dict(stage=label, parent=stack[-1] if stack else None,
                          inputs=tensor_description(values), kwargs=tensor_description(kwargs),
                          children=[], start=start, end=end)
            index = len(records)
            records.append(record)
            if stack:
                records[stack[-1]]['children'].append(index)
            stack.append(index)
            try:
                with torch.profiler.record_function('native/' + label):
                    start.record()
                    result = original(*values, **kwargs)
                    end.record()
                return result
            finally:
                stack.pop()
        setattr(owner, attribute, wrapped)
        originals.append((owner, attribute, had_local, local))

    try:
        model = runtime['model']
        names = ['encode_obs', 'encode_act', 'predict', 'rollout'] if args.model == 'dino' else ['encode', 'next', 'reward', 'pi', 'Q']
        for name in names:
            attach(model, name, name)
        if args.model == 'dino':
            attach(runtime['planner'], 'objective_fn', 'goal_scoring')
            attach(runtime['preprocessor'], 'transform_obs', 'preprocess')
        else:
            attach(runtime['agent'], '_estimate_value', 'trajectory_scoring')
        yield records
    finally:
        for owner, attribute, had_local, local in reversed(originals):
            if had_local:
                setattr(owner, attribute, local)
            else:
                delattr(owner, attribute)


def resolve_records(records):
    torch.cuda.synchronize()
    inclusive = [r['start'].elapsed_time(r['end']) for r in records]
    return [dict(stage=r['stage'], parent=r['parent'], inputs=r['inputs'], kwargs=r['kwargs'],
                 inclusive_stream_ms=inclusive[i],
                 exclusive_stream_ms=inclusive[i] - sum(inclusive[c] for c in r['children']))
            for i, r in enumerate(records)]


def validate_replay(replay):
    _, first = replay.sample()
    first_state = replay.state()
    _, second = replay.sample()
    second_state = replay.state()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    for key in first_state:
        torch.testing.assert_close(first_state[key], second_state[key], rtol=0, atol=0)
    return first, first_state


def prepare_intervention(replay):
    args, runtime = replay.args, replay.runtime
    started = time.perf_counter()
    graph_scores = []
    score_owner = runtime['planner'] if args.model == 'dino' else runtime['agent']
    score_attribute = 'objective_fn' if args.model == 'dino' else '_estimate_value'
    original_score = getattr(score_owner, score_attribute)

    def record_scores(destination):
        def scoring(*values, **kwargs):
            value = original_score(*values, **kwargs)
            destination.append(value)
            return value
        return scoring
    if args.execution == 'cached':
        model = runtime['model']
        original = model.encode_obs

        def cached(obs):
            is_initial = obs['visual'].shape[:2] == (args.samples, runtime['initial']['visual'].shape[1])
            if not replay.intervention_enabled or not is_initial:
                return original(obs)
            if 'initial' not in replay.encoding_cache:
                replay.encoding_cache['initial'] = original(obs)
            return replay.encoding_cache['initial']
        model.encode_obs = cached
        switch = lambda enabled: setattr(replay, 'intervention_enabled', enabled)
        prediction = 'Initial observation encoder executions decrease from iterations to one per decision; predictor calls unchanged'
    elif args.execution == 'graph':
        agent = runtime['agent']
        original = agent._plan
        static = runtime['observation'].cuda().unsqueeze(0).clone()
        t0 = args.case == 'first_step'
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                original(static, t0=t0, eval_mode=True, task=None)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        setattr(score_owner, score_attribute, record_scores(graph_scores))
        try:
            with torch.cuda.graph(graph, stream=stream):
                output = original(static, t0=t0, eval_mode=True, task=None)
        finally:
            setattr(score_owner, score_attribute, original_score)
        torch.cuda.synchronize()
        runtime['graph_score_tensors'] = graph_scores

        def graph_plan(obs, t0=t0, eval_mode=True, task=None):
            if t0 != (args.case == 'first_step') or not eval_mode or task is not None:
                raise ValueError('Graph fixture does not match planner case')
            static.copy_(obs)
            graph.replay()
            return output
        switch = lambda enabled: setattr(agent, '_plan_val', graph_plan if enabled else original)
        prediction = 'One graph replay submits the planner dependency chain; kernel arithmetic is unchanged; an extra static-input copy is included'
    else:
        return None
    # Exact equality is predeclared for these arithmetic-preserving interventions.
    original_cpu, original_cuda = replay.cpu_rng, replay.cuda_rng
    checks = []
    for seed in range(args.seed, args.seed + 5):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        replay.cpu_rng = torch.get_rng_state().clone()
        replay.cuda_rng = torch.cuda.get_rng_state().clone()
        switch(False)
        native_scores = []
        setattr(score_owner, score_attribute, record_scores(native_scores))
        try:
            _, reference = replay.sample()
        finally:
            setattr(score_owner, score_attribute, original_score)
        native_scores = [value.detach().cpu().clone() for value in native_scores]
        reference_state = replay.state()
        switch(True)
        optimized_scores = graph_scores if args.execution == 'graph' else []
        if args.execution == 'cached':
            setattr(score_owner, score_attribute, record_scores(optimized_scores))
        try:
            _, actual = replay.sample()
        finally:
            setattr(score_owner, score_attribute, original_score)
        actual_state = replay.state()
        torch.testing.assert_close(reference, actual, rtol=0, atol=0)
        for key in reference_state:
            torch.testing.assert_close(reference_state[key], actual_state[key], rtol=0, atol=0)
        if len(native_scores) != args.iterations or len(optimized_scores) != len(native_scores):
            raise AssertionError('Missing per-iteration score outputs')
        for expected, actual_scores in zip(native_scores, optimized_scores):
            torch.testing.assert_close(expected, actual_scores.detach().cpu(), rtol=0, atol=0)
        checks.append(dict(seed=seed, exact_action_and_state=True,
                           exact_iteration_scores=True, score_outputs=len(native_scores)))
    replay.cpu_rng, replay.cuda_rng = original_cpu, original_cuda
    switch(True)
    runtime['switch_intervention'] = switch
    return dict(prediction=prediction, validation=checks, rtol=0, atol=0,
                setup_and_validation_seconds=time.perf_counter() - started)


def worker(args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.runtime, args.native_only = {}, True
    started = time.perf_counter()
    _, checkpoint, workload, _ = (loaders.dino if args.model == 'dino' else loaders.tdmpc)(args)
    replay = Replay(args, args.runtime)
    setup_seconds = time.perf_counter() - started
    report = dict(schema_version=1, model=args.model, execution=args.execution, case=args.case,
        block=args.block_index, seed=args.seed, workload=workload,
        parameters={k: getattr(args, k) for k in ['samples', 'horizon', 'iterations', 'elites', 'goal_index']},
        boundary='CPU observation and goal where required to first physical CPU action; fixed replay input',
        setup_seconds=setup_seconds, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_hashes=source_hashes(), torch=torch.__version__, cuda_runtime=torch.version.cuda,
        executed_sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__), Path(loaders.__file__)]},
        gpu=torch.cuda.get_device_name(), strict_fp32=True,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        hardware=command(['nvidia-smi', '--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,power.limit', '--format=csv']),
        repository=command(['git', 'rev-parse', 'HEAD']), submodules=command(['git', 'submodule', 'status']),
        slurm_job_id=os.getenv('SLURM_JOB_ID'), status='running')
    report['packages'] = {}
    for package in ['numpy', 'torchvision', 'tensordict', 'hydra-core', 'dm-control', 'xformers']:
        try:
            report['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report['packages'][package] = None
    save(args.output, report)
    if args.execution in ['cached', 'graph']:
        report['intervention'] = prepare_intervention(replay)
    if args.validation_only:
        report['status'] = 'validation_complete'
        save(args.output, report)
        print(json.dumps(dict(output=str(args.output), status=report['status'])), flush=True)
        return
    first_call_ms, _ = replay.sample()
    report['first_call_ms'] = first_call_ms
    report['first_call_note'] = 'Includes lazy compilation for first_step; warm_start preparation may already compile t0=True'
    samples = []
    for _ in range(args.max_warmup):
        elapsed, _ = replay.sample()
        samples.append(elapsed)
        if len(samples) % args.window == 0 and convergence(samples, args.window)['converged']:
            break
    report['warmup'] = dict(samples_ms=samples, window=args.window,
        median_limit=.02, p95_limit=.05, max_calls=args.max_warmup, **convergence(samples, args.window))
    reference, reference_state = validate_replay(replay)
    report['replay_exact'] = True
    wall = [replay.sample()[0] for _ in range(args.repeats)]
    report['clean'] = dict(samples_ms=wall, median_ms=statistics.median(wall), p95_ms=percentile(wall, .95))
    if args.paired:
        switch = args.runtime['switch_intervention']
        paired = {False: [], True: []}
        for index in range(args.repeats):
            for enabled in ([False, True] if index % 2 == 0 else [True, False]):
                switch(enabled)
                elapsed, action = replay.sample()
                torch.testing.assert_close(reference, action, rtol=0, atol=0)
                paired[enabled].append(elapsed)
        switch(True)
        report['paired'] = dict(native_samples_ms=paired[False], optimized_samples_ms=paired[True],
            native_median_ms=statistics.median(paired[False]),
            optimized_median_ms=statistics.median(paired[True]),
            order='Alternating native/optimized and optimized/native pairs in one process; reset fixture before each call',
            exact_actions=True)
    # Memory is a separate pass: no allocator resets in clean latency samples.
    replay.reset()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    value = replay.decision()
    torch.cuda.synchronize()
    loaders.finite(value)
    report['memory'] = dict(baseline_allocated_bytes=resident,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    report['action'] = reference.tolist()
    save(args.output, report)
    if args.diagnostics and args.execution in ['eager', 'cached']:
        # Attribution and profiler passes are independent of clean measurement.
        instrumented_wall, resolved = [], []
        with instrument(args, args.runtime) as records:
            for _ in range(3):
                elapsed, value = replay.sample()
                instrumented_wall.append(elapsed)
                torch.testing.assert_close(reference, value, rtol=0, atol=0)
                state = replay.state()
                for key in state:
                    torch.testing.assert_close(reference_state[key], state[key], rtol=0, atol=0)
            resolved = resolve_records(records)
        report['attribution'] = dict(records=resolved, exact_action_rng_state=True,
            samples_ms=instrumented_wall,
            relative_overhead=statistics.median(instrumented_wall) / statistics.median(wall) - 1,
            note='Nested stream spans include gaps; sum exclusive ranges only; uninstrumented planner work remains')
        with instrument(args, args.runtime) as records:
            replay.reset()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
                with torch.profiler.record_function('native/decision'):
                    value = replay.decision()
                    torch.cuda.synchronize()
            torch.testing.assert_close(reference, value, rtol=0, atol=0)
            prof.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
            report['shape_census'] = [dict(operator=e.key, inputs=e.input_shapes, calls=e.count,
                self_cpu_us=e.self_cpu_time_total) for e in prof.key_averages(group_by_input_shape=True)]
            report['trace_stage_calls'] = dict(Counter(r['stage'] for r in records))
    elif args.diagnostics:
        replay.reset()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            with torch.profiler.record_function('native/decision'):
                value = replay.decision()
                torch.cuda.synchronize()
        torch.testing.assert_close(reference, value, rtol=0, atol=0)
        prof.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
        report['trace_note'] = 'Whole optimized decision; no inserted internal stage boundaries'
    report['status'] = 'complete' if report['warmup']['converged'] else 'warmup_not_converged'
    report['sources_unchanged'] = report['source_hashes'] == source_hashes()
    if not report['sources_unchanged']:
        report['status'] = 'source_changed_during_run'
    save(args.output, report)
    print(json.dumps(dict(output=str(args.output), status=report['status'],
                          median_ms=report['clean']['median_ms'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['dino', 'tdmpc2'])
    p.add_argument('--task', default='cheetah-run')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--elites', type=int, default=8)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--goal-index', type=int, default=40, help='Fixed DINO goal frame across all sweeps')
    p.add_argument('--execution', choices=['eager', 'compiled', 'graph', 'cached'], default='eager')
    p.add_argument('--case', choices=['first_step', 'warm_start', 'both'], default='both')
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--max-warmup', type=int, default=100)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--paired', action='store_true', help='Additional alternating native/intervention samples in the same process')
    p.add_argument('--validation-only', action='store_true', help='Check per-iteration scores, actions, state and RNG; omit performance collection')
    p.add_argument('--grid', action='store_true', help='Separate candidate, horizon, and iteration sweeps; first-step cases')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--block-index', type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not (args.samples >= args.elites >= 2 and args.horizon >= 3 and args.iterations > 0
            and args.window > 0 and args.max_warmup >= 3 * args.window
            and args.repeats > 0 and args.blocks > 0):
        p.error('Invalid workload or measurement counts')
    if (args.model == 'dino' and args.execution not in ['eager', 'cached']) or (args.model == 'tdmpc2' and args.execution == 'cached'):
        p.error('Execution mode is not supported for this model')
    if args.paired and args.execution not in ['cached', 'graph']:
        p.error('Paired comparisons require cached or graph execution')
    if args.validation_only and args.execution not in ['cached', 'graph']:
        p.error('Validation-only requires an intervention')
    if args.worker:
        with torch.inference_mode():
            worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(arguments=vars(args).copy(), source_hashes=source_hashes(), processes=[])
    manifest['arguments'] = {k: str(v) if isinstance(v, Path) else v for k, v in manifest['arguments'].items()}
    save(args.output / 'manifest.json', manifest)
    if args.grid:
        configurations = [('baseline', args.samples, args.horizon, args.iterations)]
        for axis, values in [('samples', [16, 64, 256] if args.model == 'dino' else [64, 256, 1024]),
                             ('horizon', [3, 5, 7]), ('iterations', [1, 3, 6])]:
            for value in values:
                if value == getattr(args, axis):
                    continue
                config = dict(samples=args.samples, horizon=args.horizon, iterations=args.iterations)
                config[axis] = value
                configurations.append((f'{axis}-{value}', config['samples'], config['horizon'], config['iterations']))
        for label, samples, horizon, iterations in configurations:
            child = [sys.executable, str(Path(__file__).resolve()), args.model,
                '--output', str(args.output / label), '--case', 'first_step',
                '--samples', str(samples), '--horizon', str(horizon), '--iterations', str(iterations)]
            for key in ['task', 'elites', 'goal_index', 'execution', 'repeats', 'window', 'max_warmup', 'seed', 'blocks']:
                child.extend(['--' + key.replace('_', '-'), str(getattr(args, key))])
            if args.checkpoint:
                child.extend(['--checkpoint', str(args.checkpoint)])
            if args.diagnostics:
                child.append('--diagnostics')
            if args.paired:
                child.append('--paired')
            if args.validation_only:
                child.append('--validation-only')
            result = subprocess.run(child, cwd=ROOT)
            manifest['processes'].append(dict(configuration=label, returncode=result.returncode, argv=child))
            save(args.output / 'manifest.json', manifest)
            if result.returncode:
                raise SystemExit(result.returncode)
        return
    for case in (['first_step', 'warm_start'] if args.case == 'both' else [args.case]):
        for block in range(args.blocks):
            child = [sys.executable, str(Path(__file__).resolve()), args.model, '--worker',
                '--case', case, '--block-index', str(block), '--output', str(args.output / f'{case}-{block}.json')]
            for key in ['task', 'samples', 'elites', 'horizon', 'iterations', 'goal_index',
                        'execution', 'repeats', 'window', 'max_warmup', 'seed']:
                child.extend(['--' + key.replace('_', '-'), str(getattr(args, key))])
            if args.checkpoint:
                child.extend(['--checkpoint', str(args.checkpoint)])
            if args.diagnostics and block == 0:
                child.append('--diagnostics')
            if args.paired:
                child.append('--paired')
            if args.validation_only:
                child.append('--validation-only')
            result = subprocess.run(child, cwd=ROOT)
            manifest['processes'].append(dict(case=case, block=block, returncode=result.returncode, argv=child))
            save(args.output / 'manifest.json', manifest)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
