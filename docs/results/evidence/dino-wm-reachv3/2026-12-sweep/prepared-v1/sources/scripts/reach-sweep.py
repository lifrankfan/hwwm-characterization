#!/usr/bin/env python3
"""Offline sweep planning by default; CUDA execution requires explicit opt-in."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
from unittest.mock import patch
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(horizon=5, samples=300, iterations=10, topk=30)
AXES = dict(samples=[100, 300, 600], iterations=[5, 10, 30])


def points(cell=None):
    result = [dict(axis='grid', cell=i * 3 + j, **{**BASE, 'samples': n, 'iterations': k})
              for i, n in enumerate(AXES['samples']) for j, k in enumerate(AXES['iterations'])]
    return result if cell is None else [result[cell]]


def estimate(args):
    # Existing instrumented Reach search: H=5, N=16, K=2, 0.582 seconds.
    # PushT fitted coefficient is only a contrasting scenario, not a Reach measurement.
    calls = 1 + args.warmup + args.repeats + 1
    rows = []
    for point in points(args.cell):
        work = point['samples'] * point['iterations']
        rows.append(dict(cell=point['cell'], samples=point['samples'], iterations=point['iterations'],
                         reach_linear_minutes=work * (.582 / 32) * calls / 60,
                         pusht_scaling_minutes=work * .0057400625379 * calls / 60))
    print(json.dumps(dict(calls_per_cell=calls, cells=rows,
                         reach_linear_gpu_hours=sum(r['reach_linear_minutes'] for r in rows) / 60,
                         pusht_scaling_gpu_hours=sum(r['pusht_scaling_minutes'] for r in rows) / 60,
                         caveat='Extrapolations, not measurements or bounds; excludes startup and profiler overhead. Large populations may OOM.'), indent=2))


def load_fixture(args, device):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / 'dino_wm'))
    from datasets.img_transforms import default_transform
    from reach_planning import load_world_model
    os.environ['TORCH_HOME'] = str(ROOT / 'data/torch')
    cache = ROOT / 'data/torch/hub'
    repo = cache / 'facebookresearch_dinov2_85a24602099d397264d5b30461ad7f3bfd726ca1'
    if not repo.is_dir():
        raise FileNotFoundError(f'Missing cached DINOv2 source: {repo}')
    original = torch.hub.load
    def offline_load(repository, name, *values, **kwargs):
        if not str(repository).startswith('facebookresearch/dinov2'):
            raise ValueError(f'Unexpected encoder repository: {repository}')
        kwargs['source'] = 'local'
        return original(str(repo), name, *values, **kwargs)
    with patch('torch.hub.load', offline_load), patch('torch.hub.download_url_to_file', side_effect=RuntimeError('Missing cached weights; offline profiling never downloads')):
        model, cfg = load_world_model(args.checkpoint, args.config)
    model.to(device)
    data = Path(cfg.env.dataset.data_path)
    files = sorted((data / 'val').glob('episode_*.npz'))
    if not files:
        raise FileNotFoundError(f'No validation episodes in {data}')
    fixture = files[0]
    with np.load(fixture, allow_pickle=False) as saved:
        indices = list(range(cfg.num_hist)) + [len(saved['visual']) - 1]
        if indices[-1] < cfg.num_hist:
            raise ValueError('Fixture is shorter than the history plus goal')
        observations = [dict(visual=saved['visual'][i].copy(), proprio=saved['proprio'][i].copy()) for i in indices]
        past = saved['action'][:cfg.num_hist - 1].copy()
    with np.load(data / 'stats.npz', allow_pickle=False) as saved:
        mean = torch.tensor(saved['proprio_mean']).float()
        std = torch.tensor(saved['proprio_std']).float()
    if not cfg.normalize_action:
        mean, std = torch.zeros_like(mean), torch.ones_like(std)
    return model, cfg, fixture, indices, observations, past, mean, std, default_transform(cfg.img_size)


def cpu_smoke(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    import numpy as np
    from reach_planning import plan_cem, transform_observations
    torch.set_num_threads(2)
    model, cfg, fixture, indices, obs, past, mean, std, transform = load_fixture(args, 'cpu')
    with torch.inference_mode():
        current = transform_observations(obs[:-1], transform, mean, std)
        goal = model.encode_obs(transform_observations(obs[-1:], transform, mean, std))
        action = plan_cem(model, current, goal, past, horizon=1, num_samples=2, iterations=1, topk=2,
                          generator=torch.Generator().manual_seed(1000))
    assert action.shape == (1, 4) and np.isfinite(action).all()
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='CPU checkpoint + real fixture + CEM passed', fixture=str(fixture),
                         action_shape=list(action.shape), cuda_initialized=False)))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def gpu_guard(enabled):
    if not enabled:
        raise ValueError('run requires --allow-gpu; plan and preflight are CPU-only')
    if not all(os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_JOB_GPUS', 'CUDA_VISIBLE_DEVICES')):
        raise ValueError('run requires an existing Slurm GPU allocation')


def preflight(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import importlib.metadata
    from omegaconf import OmegaConf
    import numpy as np
    cfg = OmegaConf.load(args.config)
    data = Path(cfg.env.dataset.data_path)
    episode = sorted((data / 'val').glob('episode_*.npz'))[0]
    with np.load(episode, allow_pickle=False) as saved:
        assert len(saved['visual']) > cfg.num_hist
        assert saved['action'].shape[1] == 4
    assert args.checkpoint.is_file()
    assert (data / 'stats.npz').is_file()
    cache = ROOT / 'data/torch/hub'
    assert list(cache.glob('facebookresearch_dinov2_85a*'))
    assert list((cache / 'checkpoints').glob('*vits14*'))
    print(json.dumps(dict(status='CPU preflight passed', checkpoint=str(args.checkpoint),
                         fixture=str(episode), history=cfg.num_hist,
                         versions={p: importlib.metadata.version(p) for p in
                                   ('torch', 'torchvision', 'hydra-core', 'numpy', 'einops')}), indent=2))


def run(args):
    gpu_guard(args.allow_gpu)  # Before importing torch or touching CUDA.
    if args.output.exists():
        raise ValueError('Choose a new output file; existing measurements are preserved')
    import numpy as np
    import torch
    from reach_planning import plan_cem, transform_observations
    from reach_timing import StageTimings
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, cfg, fixture, indices, observations, past, mean, std, transform = load_fixture(args, 'cuda')
    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()
    def call(point, seed, timings=None):
        from reach_timing import measure_stage
        with measure_stage(timings, 'preprocess_and_h2d'):
            current = {k: v.cuda() for k, v in transform_observations(observations[:-1], transform, mean, std).items()}
            goal = {k: v.cuda() for k, v in transform_observations(observations[-1:], transform, mean, std).items()}
        with measure_stage(timings, 'encode_goal'):
            goal_features = model.encode_obs(goal)
        return plan_cem(model, current, goal_features, past,
                        horizon=point['horizon'], num_samples=point['samples'],
                        iterations=point['iterations'], topk=point['topk'],
                        generator=torch.Generator(device='cuda').manual_seed(seed), timings=timings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', buffering=1) as out, torch.inference_mode():
        def emit(record):
            out.write(json.dumps(record) + '\n')
        emit(dict(kind='metadata', gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, job=os.environ['SLURM_JOB_ID'], precision='FP32, TF32 disabled',
                  checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
                  config_sha256=digest(args.config), fixture=str(fixture), fixture_sha256=digest(fixture),
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                 (Path(__file__), ROOT / 'scripts/reach_planning.py',
                                  ROOT / 'scripts/reach_timing.py', ROOT / 'dino_wm/models/visual_world_model.py')},
                  history=cfg.num_hist, goal_index=indices[-1], warmup=args.warmup, repeats=args.repeats,
                  plan=points(args.cell), budget_seconds=args.seconds,
                  cpu_threads=torch.get_num_threads(), python=sys.version,
                  repo_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  stats_sha256=digest(Path(cfg.env.dataset.data_path) / 'stats.npz'),
                  boundary='CPU observations to CPU normalized future action sequence; no simulator',
                  input_source='fixed real Reach validation episode'))
        for point in points(args.cell):
            torch.cuda.empty_cache()
            emit(dict(kind='point_start', point=point, unix_ns=time.time_ns()))
            walls, spans, peaks, reserved = [], [], [], []
            try:
                for repeat in range(1 + args.warmup + args.repeats):
                    if time.monotonic() - start >= args.seconds:
                        emit(dict(kind='stopped', reason='soft deadline', point=point))
                        raise SystemExit(124)
                    torch.cuda.reset_peak_memory_stats()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t = clock()
                    unix_start = time.time_ns()
                    cpu_start = time.process_time()
                    begin.record()
                    action = call(point, 1000 + repeat)
                    end.record()
                    elapsed = clock() - t
                    cpu_elapsed = time.process_time() - cpu_start
                    unix_end = time.time_ns()
                    assert np.isfinite(action).all()
                    phase = "first_call" if repeat == 0 else ("warmup" if repeat <= args.warmup else "measured")
                    emit(dict(kind="call", phase=phase, point=point, repeat=repeat,
                              wall_seconds=elapsed, cpu_seconds=cpu_elapsed,
                              cuda_span_seconds=begin.elapsed_time(end) / 1000,
                              start_unix_ns=unix_start, end_unix_ns=unix_end))
                    if repeat > args.warmup:
                        walls.append(elapsed)
                        spans.append(begin.elapsed_time(end) / 1000)
                        peaks.append(torch.cuda.max_memory_allocated())
                        reserved.append(torch.cuda.max_memory_reserved())
                        emit(dict(kind='sample', point=point, repeat=repeat - args.warmup - 1,
                                  wall_seconds=elapsed, cuda_span_seconds=spans[-1], peak_allocated_bytes=peaks[-1]))
                emit(dict(kind='result', point=point, median_seconds=statistics.median(walls),
                          p95_seconds=percentile(walls, .95), mean_seconds=statistics.mean(walls),
                          max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cuda_span_median_seconds=statistics.median(spans),
                          peak_allocated_bytes=max(peaks), peak_reserved_bytes=max(reserved),
                          candidate_steps_per_second=point['samples'] * point['horizon'] * point['iterations'] / statistics.median(walls)))
                if time.monotonic() - start < args.seconds:
                    timings = StageTimings(clock)
                    with timings.measure('end_to_end'):
                        call(point, 1000, timings)
                    emit(dict(kind='stages', point=point, stages=timings.report()))
                else:
                    emit(dict(kind='stopped', reason='soft deadline before stage pass', point=point))
                    raise SystemExit(124)
            except torch.cuda.OutOfMemoryError:
                emit(dict(kind='oom', point=point))
                # Stop: allocator state and capacity boundary need review before retry.
                raise SystemExit(3)
        emit(dict(kind='complete', elapsed_seconds=time.monotonic() - start))


def report(args):
    rows = []
    for line in args.output.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # A hard timeout can truncate the final line.
        if record['kind'] == 'result':
            rows.append({**record.pop('point'), **{k: v for k, v in record.items() if k != 'kind'}})
    if not rows:
        raise ValueError('No completed measurement points')
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan', 'preflight', 'cpu-smoke', 'estimate', 'run', 'report'], nargs='?', default='plan')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reach-sweep-v1/results.jsonl')
    parser.add_argument('--allow-gpu', action='store_true')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--cell', type=int, choices=range(9), help='Run one grid cell, 0 through 8')
    parser.add_argument('--seconds', type=int, default=240)
    args = parser.parse_args()
    args.config = args.config or args.checkpoint.parent.parent / 'hydra.yaml'
    if args.warmup < 1 or args.repeats < 3 or not 1 <= args.seconds <= 32040:
        parser.error('Need warmup>=1, repeats>=3, and seconds in [1,32040]')
    if args.mode == 'plan':
        print(json.dumps(dict(baseline=BASE, axes=AXES, points=points(args.cell),
                              note='samples = full population; candidates = retained elites (topk). No GPU work.'), indent=2))
    else:
        globals()[args.mode.replace('-', '_')](args)


if __name__ == '__main__':
    main()
