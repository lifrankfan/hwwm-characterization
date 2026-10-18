#!/usr/bin/env python3
"""Offline sweep planning by default; CUDA execution requires explicit opt-in."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(horizon=5, samples=300, iterations=10, topk=30)
AXES = dict(horizon=[1, 2, 3, 5, 8, 12], samples=[100, 300, 600],
            iterations=[5, 10, 30], topk=[2, 4, 8, 12, 16, 30])


def points():
    result = [dict(axis='baseline', **BASE)]
    for axis, values in AXES.items():
        for value in values:
            if value != BASE[axis]:
                result.append(dict(axis=axis, **{**BASE, axis: value}))
    random.Random(2026).shuffle(result)
    return result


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
    sys.path.insert(0, str(ROOT / 'dino_wm'))
    from datasets.img_transforms import default_transform
    from reach_planning import load_world_model, plan_cem, transform_observations
    from reach_timing import StageTimings
    os.environ['TORCH_HOME'] = str(ROOT / 'data/torch')
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, cfg = load_world_model(args.checkpoint, args.config)
    model.to('cuda')
    data = Path(cfg.env.dataset.data_path)
    fixture = sorted((data / 'val').glob('episode_*.npz'))[0]
    with np.load(fixture, allow_pickle=False) as saved:
        indices = list(range(cfg.num_hist)) + [len(saved['visual']) - 1]
        observations = [dict(visual=saved['visual'][i].copy(), proprio=saved['proprio'][i].copy()) for i in indices]
        past = saved['action'][:cfg.num_hist - 1].copy()
    with np.load(data / 'stats.npz', allow_pickle=False) as saved:
        mean = torch.tensor(saved['proprio_mean']).float()
        std = torch.tensor(saved['proprio_std']).float()
    if not cfg.normalize_action:
        mean, std = torch.zeros_like(mean), torch.ones_like(std)
    transform = default_transform(cfg.img_size)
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
                  plan=points(), budget_seconds=args.seconds))
        for point in points():
            emit(dict(kind='point_start', point=point))
            walls, spans, peaks, reserved = [], [], [], []
            try:
                for repeat in range(args.warmup + args.repeats):
                    if time.monotonic() - start >= args.seconds:
                        emit(dict(kind='stopped', reason='soft deadline', point=point))
                        return
                    torch.cuda.reset_peak_memory_stats()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t = clock()
                    begin.record()
                    action = call(point, 1000 + repeat)
                    end.record()
                    elapsed = clock() - t
                    assert np.isfinite(action).all()
                    if repeat >= args.warmup:
                        walls.append(elapsed)
                        spans.append(begin.elapsed_time(end) / 1000)
                        peaks.append(torch.cuda.max_memory_allocated())
                        reserved.append(torch.cuda.max_memory_reserved())
                        emit(dict(kind='sample', point=point, repeat=repeat - args.warmup,
                                  wall_seconds=elapsed, cuda_span_seconds=spans[-1], peak_allocated_bytes=peaks[-1]))
                emit(dict(kind='result', point=point, median_seconds=statistics.median(walls),
                          p95_seconds=percentile(walls, .95), cuda_span_median_seconds=statistics.median(spans),
                          peak_allocated_bytes=max(peaks), peak_reserved_bytes=max(reserved),
                          candidate_steps_per_second=point['samples'] * point['horizon'] * point['iterations'] / statistics.median(walls)))
                if time.monotonic() - start < args.seconds:
                    timings = StageTimings(clock)
                    with timings.measure('end_to_end'):
                        call(point, 1000, timings)
                    emit(dict(kind='stages', point=point, stages=timings.report()))
            except torch.cuda.OutOfMemoryError:
                emit(dict(kind='oom', point=point))
                # Stop: allocator state and capacity boundary need review before retry.
                return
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
    parser.add_argument('mode', choices=['plan', 'preflight', 'run', 'report'], nargs='?', default='plan')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reach-sweep-v1/results.jsonl')
    parser.add_argument('--allow-gpu', action='store_true')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seconds', type=int, default=240)
    args = parser.parse_args()
    args.config = args.config or args.checkpoint.parent.parent / 'hydra.yaml'
    if args.warmup < 1 or args.repeats < 3 or not 1 <= args.seconds <= 240:
        parser.error('Need warmup>=1, repeats>=3, and seconds in [1,240]')
    if args.mode == 'plan':
        print(json.dumps(dict(baseline=BASE, axes=AXES, points=points(),
                              note='samples = full population; candidates = retained elites (topk). No GPU work.'), indent=2))
    else:
        globals()[args.mode](args)


if __name__ == '__main__':
    main()
