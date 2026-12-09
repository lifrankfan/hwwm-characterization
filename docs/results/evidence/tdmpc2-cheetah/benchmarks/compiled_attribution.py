"""Collector for the unchanged compiled planner. Only outer NVTX ranges are added."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def launch(args, checkpoint):
    nsys = shutil.which('nsys')
    if not nsys:
        raise RuntimeError('Nsight Systems (nsys) must be available on the GPU node')
    run = args.output_dir.expanduser().resolve() / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-cheetah-run-compiled-pilot')
    run.mkdir(parents=True)
    command = [sys.executable, str(Path(__file__).with_name('profile_inference.py')),
               '--compiled-attribution-pilot', '--checkpoint', str(checkpoint),
               '--task', args.task, '--output-dir', str(run), '--seed', str(args.seed),
               '--warmup', str(args.warmup), '--repeats', str(args.repeats),
               '--pilot-decisions', str(args.pilot_decisions)]
    environment = os.environ.copy()
    environment['TORCH_COMPILE_DEBUG'] = '1'
    environment['TORCH_COMPILE_DEBUG_DIR'] = str(run / 'compiler_artifacts')
    # Both subprocesses share a fresh cache, isolating artifacts from other jobs.
    environment['TORCHINDUCTOR_CACHE_DIR'] = str(run / 'inductor_cache')
    manifest = {'kind': 'compiled_attribution_pilot', 'status': 'running',
                'checkpoint': str(checkpoint), 'nsys_version': subprocess.check_output([nsys, '--version'], text=True).strip(),
                'baseline_command': command + ['--pilot-phase', 'baseline']}
    save(run / 'pilot_manifest.json', manifest)
    print(f'Compiled attribution pilot: {run}', flush=True)
    try:
        subprocess.run(command + ['--pilot-phase', 'baseline'], env=environment, check=True)
        trace_command = [nsys, 'profile', '--trace=cuda,nvtx', '--sample=none',
                         '--cpuctxsw=none', '--cuda-graph-trace=node',
                         '--output=' + str(run / 'compiled'),
                         *command, '--pilot-phase', 'trace']
        manifest['trace_command'] = trace_command
        save(run / 'pilot_manifest.json', manifest)
        # Full-process collection retains compile/warm-up/capture evidence.
        subprocess.run(trace_command, env=environment, check=True)
        subprocess.run([nsys, 'export', '--type=sqlite', '--output=' + str(run / 'compiled.sqlite'),
                        str(run / 'compiled.nsys-rep')], check=True)
        from analyze_compiled_attribution import analyze
        analyze(run)
        manifest['status'] = 'collected'
        manifest['validation'] = 'Attribution coverage is reported separately; inspect the trace and capture_metadata before accepting mappings.'
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save(run / 'pilot_manifest.json', manifest)
        print(f'Pilot artifacts: {run}', flush=True)


def collect(args, cfg, obs, checkpoint, agent_class):
    import torch
    from profile_inference import summarize, checkpoint_hash, PINNED_COMMIT, ROOT
    # Use the upstream class/property unchanged: original _plan + reduce-overhead.
    agent = agent_class(cfg)
    agent.load(str(checkpoint))
    agent.model.eval()
    agent.cfg.compile = True
    run = args.output_dir.expanduser().resolve()
    traced = args.pilot_phase == 'trace'
    records = {}
    def label(text):
        return torch.cuda.nvtx.range(text) if traced else __import__('contextlib').nullcontext()
    with torch.no_grad():
        for case, t0 in [('first_step', True), ('warm_started', False)]:
            torch.manual_seed(args.seed)
            agent._prev_mean.zero_()
            with label('pilot:setup:' + case):
                if not t0:
                    agent.act(obs, t0=True, eval_mode=True)
                previous = agent._prev_mean.clone()
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
                for _ in range(0 if t0 else args.warmup):
                    agent._prev_mean.copy_(previous)
                    torch.set_rng_state(rng[0])
                    torch.cuda.set_rng_state(rng[1])
                    agent.act(obs, t0=t0, eval_mode=True)
                torch.cuda.synchronize()
            count = 1 if t0 else args.pilot_decisions if traced else args.repeats
            samples = []
            for index in range(count):
                agent._prev_mean.copy_(previous)
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state(rng[1])
                torch.cuda.synchronize()
                # Restoration kernels finish outside decision boundaries.
                with label(f'pilot:decision:{case}:{index}'):
                    start = time.perf_counter_ns()
                    action = agent.act(obs, t0=t0, eval_mode=True)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                if not torch.isfinite(action).all().item():
                    raise RuntimeError('Nonfinite compiled action')
                samples.append(elapsed)
            records[case] = summarize(samples)
    source = ROOT / 'tdmpc2' / 'tdmpc2.py'
    save(run / (args.pilot_phase + '.json'), {
        'kind': 'compiled_pilot_latency', 'phase': args.pilot_phase,
        'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash(checkpoint),
        'planner_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'commit': PINNED_COMMIT, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(), 'compilation': 'reduce-overhead',
        'seed': args.seed, 'warmup': args.warmup,
        'first_step_semantics': 'single cold inference; includes compilation and any compile-time GPU work',
        'planning': {key: getattr(agent.cfg, key) for key in
                     ('num_samples', 'horizon', 'iterations', 'num_pi_trajs', 'num_elites')},
        'cases': records,
    })
