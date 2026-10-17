"""Cold inference subprocesses and warmed eager-stage Nsight Compute collection."""
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from profile_inference import STAGES, summarize

METRICS = ['gpu__time_duration.sum', 'dram__bytes_read.sum', 'dram__bytes_write.sum',
           'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum',
           'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum',
           'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']


def command(args, checkpoint, output, settings):
    cmd = [sys.executable, str(Path(__file__).with_name('profile_inference.py')),
           '--task', args.task, '--checkpoint', str(checkpoint), '--preset', 'custom',
           '--model-size', str(args.model_size), '--seed', str(args.seed),
           '--warmup', str(args.warmup), '--repeats', str(args.repeats), '--output-dir', str(output)]
    for key, value in settings.items():
        cmd.extend(['--' + key.replace('_', '-'), str(value)])
    return cmd


def cold_measurements(args, settings, checkpoint, output):
    modes = ['eager', 'compiled'] if args.execution == 'both' else [args.execution]
    result = {'end_to_end': {}}
    for mode in [*modes, 'instrumented']:
        subprocess.run(command(args, checkpoint, output, settings) + ['--cold-worker', mode], check=True)
        data = json.loads((output / f'{checkpoint.stem}-cold-{mode}.json').read_text())
        if mode == 'instrumented':
            result.update(data)
        else:
            result['end_to_end'][mode] = data
    return result


def collect_worker(args, cfg, obs, checkpoint, agent_class):
    import torch
    import profile_inference as profile
    from common import math
    profile.torch, profile.math = torch, math
    agent = agent_class(cfg)
    agent.load(str(checkpoint))
    agent.model.eval()
    if args.cold_worker:
        agent.cfg.compile = args.cold_worker == 'compiled'
        with torch.no_grad():
            if args.cold_worker == 'instrumented':
                recorder = profile.StageRecorder(cfg.iterations)
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                gpu_obs = obs.to(agent.device, non_blocking=True).unsqueeze(0)
                recorder.outer[0].record()
                action = profile.instrumented_plan(agent, gpu_obs, recorder, True)
                recorder.outer[1].record()
                action = action.cpu()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                times, span = recorder.result()
                total = sum(times.values())
                result = dict(stages={s: single(v) for s, v in times.items()},
                    stage_counts=recorder.expected, stage_total=single(total),
                    instrumented_planning_span=single(span), instrumented_end_to_end=single(elapsed),
                    transfer_and_boundary_residual=single(elapsed - total))
            else:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                action = agent.act(obs, t0=True, eval_mode=True)
                torch.cuda.synchronize()
                result = single((time.perf_counter_ns() - start) / 1e6)
            profile.validate_action(action)
        (args.output_dir / f'{checkpoint.stem}-cold-{args.cold_worker}.json').write_text(json.dumps(result, indent=2))
        return
    # NVTX labels only in the counter pass, with no CUDA timing events.
    class Ranges:
        def __init__(self):
            self.enabled = False

        def stage(self, name):
            return torch.cuda.nvtx.range(name) if self.enabled else contextlib.nullcontext()
    recorder = Ranges()
    agent.cfg.compile = False
    gpu_obs = obs.to(agent.device).unsqueeze(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        checkpoint_sha256=profile.checkpoint_hash(checkpoint),
        effective_planning={key: getattr(cfg, key) for key in profile.PRESETS['upstream']},
        shapes=dict(observation=list(gpu_obs.shape),
                    candidates=[cfg.horizon, cfg.num_samples, cfg.action_dim],
                    proposal_actions=[cfg.horizon, cfg.num_pi_trajs, cfg.action_dim],
                    latent_batch=[cfg.num_samples, cfg.latent_dim],
                    elites=[cfg.horizon, cfg.num_elites, cfg.action_dim]),
        simulator_in_timing=False, tf32=False, dtype=str(next(agent.model.parameters()).dtype))
    (args.output_dir / 'workload.json').write_text(json.dumps(metadata, indent=2))
    with torch.no_grad():
        # Match latency profiling: prepare one state, then restore state and RNG.
        agent.act(obs, t0=True, eval_mode=True)
        previous_mean, rng = agent._prev_mean.clone(), profile.rng_state()
        for _ in range(args.warmup):
            profile.restore(agent, previous_mean, rng)
            profile.instrumented_plan(agent, gpu_obs, recorder, False)
        profile.restore(agent, previous_mean, rng)
        torch.cuda.synchronize()
        recorder.enabled = True
        profile.instrumented_plan(agent, gpu_obs, recorder, False)
        torch.cuda.synchronize()


def single(value):
    return dict(samples_ms=[value], median_ms=value, p95_ms=None, sample_count=1,
                semantics='one first inference, not a percentile distribution')


def parse_counters(path):
    lines = path.read_text().splitlines()
    index = next((i for i, line in enumerate(lines) if '"Metric Name"' in line and '"Metric Value"' in line), None)
    if index is None:
        raise ValueError(f'No counter CSV header in {path}; inspect Nsight diagnostics')
    kernels = {}
    for row in csv.DictReader(io.StringIO('\n'.join(lines[index:]))):
        name = row.get('Metric Name')
        if name not in METRICS:
            continue
        key = row.get('ID')
        if key is None:
            raise ValueError('Nsight CSV lacks kernel IDs')
        value = row['Metric Value'].replace(',', '')
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f'Counter {name} unavailable: {value}')
        if not math.isfinite(number) or number < 0:
            raise ValueError(f'Invalid counter {name}: {value}')
        if name == METRICS[0]:
            scale = {'nsecond': 1e-9, 'usecond': 1e-6, 'msecond': 1e-3, 'second': 1.}.get(row['Metric Unit'])
            if scale is None:
                raise ValueError('Unknown duration unit: ' + row['Metric Unit'])
            number *= scale
        kernel = kernels.setdefault(key, {})
        if name in kernel:
            raise ValueError('Repeated counter for same launch; refusing double counting')
        kernel[name] = number
    if not kernels or any(set(k) != set(METRICS) for k in kernels.values()):
        raise ValueError('Missing counters: no roofline estimate will be fabricated')
    flops = sum(k[METRICS[3]] + k[METRICS[4]] + 2 * k[METRICS[5]] for k in kernels.values())
    traffic = sum(k[METRICS[1]] + k[METRICS[2]] for k in kernels.values())
    seconds = sum(k[METRICS[0]] for k in kernels.values())
    return dict(kernel_count=len(kernels), scalar_fp32_flops=flops, dram_bytes=traffic,
                summed_kernel_seconds=seconds, arithmetic_intensity=flops / traffic if traffic else None,
                scalar_fp32_gflops_per_second=flops / seconds / 1e9 if seconds else None)


def launch(args, checkpoint):
    from profile_inference import PRESETS
    from summarize_profiles import table
    ncu = shutil.which('ncu') or '/opt/nvidia/nsight-compute/2026.1.1/ncu'
    if not Path(ncu).is_file():
        raise RuntimeError('Nsight Compute ncu is required')
    output = args.output_dir.expanduser().resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-roofline-' + args.task)
    output.mkdir(parents=True)
    manifest = dict(kind='eager_stage_roofline', status='running', checkpoint=str(checkpoint),
        axis=args.roofline_axis, values=args.roofline_values, points=[],
        simulator_in_timing=False, slurm_job_id=os.getenv('SLURM_JOB_ID'),
        definition='Warmed eager scalar FP32 instruction FLOPs / measured DRAM bytes. FMA counts as two. TF32 disabled. Kernel sums exclude launch gaps. No Tensor Core or special-function FLOPs are inferred.',
        notes='Counter replay perturbs timing. These are roofline coordinates, not compiled stage shares. Stages rich in sort/random/transcendentals are not explained fully by a scalar FP32 roofline. Add independently measured hardware ceilings for a full roofline plot.')
    def save():
        (output / 'roofline.json').write_text(json.dumps(manifest, indent=2))
    save()
    print(f'Roofline collection: {output}', flush=True)
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--calibrate', str(output)], check=True)
        for value in args.roofline_values:
            settings = PRESETS['upstream'].copy()
            settings[args.roofline_axis] = value
            for stage in STAGES:
                stem = output / f'{args.roofline_axis}{value}-{stage}'
                cmd = [ncu, '--target-processes', 'all', '--replay-mode', 'application',
                    '--cache-control', 'none', '--clock-control', 'none',
                    '--nvtx', '--nvtx-include', stage + '/', '--metrics', ','.join(METRICS),
                    '--export', str(stem), *command(args, checkpoint, output, settings),
                    '--roofline', '--roofline-stage', stage]
                with stem.with_suffix('.log').open('w') as log:
                    completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    diagnostics = stem.with_suffix('.log').read_text()
                    if 'driver resource was unavailable' in diagnostics:
                        raise RuntimeError(
                            'Nsight hardware counters unavailable even if allocation is exclusive. '
                            'Ask cluster administrators to check DCGM/concurrent profilers. '
                            f'Diagnostics: {stem.with_suffix(".log")}')
                    completed.check_returncode()
                with stem.with_suffix('.csv').open('w') as csv_file:
                    subprocess.run([ncu, '--import', str(stem) + '.ncu-rep', '--csv', '--page', 'raw'], stdout=csv_file, check=True)
                workload = json.loads((output / 'workload.json').read_text())
                (output / f'{args.roofline_axis}{value}-workload.json').write_text(json.dumps(workload, indent=2))
                point = dict(axis=args.roofline_axis, value=value, planning=settings, workload=workload, stage=stage,
                             **parse_counters(stem.with_suffix('.csv')))
                manifest['points'].append(point)
                save()
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        save()
        rows = [[p['axis'], p['value'], p['stage'], p['kernel_count'], p['scalar_fp32_flops'], p['dram_bytes'],
                 p['arithmetic_intensity'], p['scalar_fp32_gflops_per_second']] for p in manifest['points']]
        if rows:
            (output / 'roofline.txt').write_text(table(['Axis', 'Value', 'Stage', 'Kernels', 'FP32 FLOPs', 'DRAM bytes', 'FLOP/byte', 'GFLOP/s'], rows) + '\n')
            plot(output, manifest['points'])
        print(f'Roofline artifacts: {output}', flush=True)


def calibrate(output):
    """Independent, unprofiled FP32 GEMM and large streaming-add reference roofs."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('Roofline calibration requires the requested A100')
    def timed(fn):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 1000 / 20
    with torch.no_grad():
        n = 4096
        a, b = [torch.randn(n, n, device='cuda') for _ in range(2)]
        c = torch.empty_like(a)
        gemm_seconds = timed(lambda: torch.mm(a, b, out=c))
        del a, b, c
        # 3 x 128 MiB, larger than A100 L2. Assumed streaming traffic: 2 reads + 1 write.
        count = 32 * 1024 * 1024
        a, b = [torch.ones(count, device='cuda') for _ in range(2)]
        c = torch.empty_like(a)
        stream_seconds = timed(lambda: torch.add(a, b, out=c))
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        fp32_gflops_per_second=2 * n**3 / gemm_seconds / 1e9,
        dram_gbytes_per_second=3 * count * 4 / stream_seconds / 1e9,
        calibration='Empirical reference roofs: FP32 4096 GEMM, TF32 off; streaming add over 3x128 MiB. Traffic inferred from buffers; not architectural guarantees.',
        simulator_in_timing=False)
    (output / 'hardware_ceilings.json').write_text(json.dumps(result, indent=2))


def plot(output, points):
    from html import escape
    roof = json.loads((output / 'hardware_ceilings.json').read_text())
    valid = [p for p in points if p['arithmetic_intensity'] and p['scalar_fp32_gflops_per_second']]
    if not valid:
        return
    xmin = math.floor(math.log10(min(p['arithmetic_intensity'] for p in valid))) - 1
    xmax = max(xmin + 2, math.ceil(math.log10(max(p['arithmetic_intensity'] for p in valid))) + 1)
    ymin = math.floor(math.log10(min(p['scalar_fp32_gflops_per_second'] for p in valid))) - 1
    ymax = math.ceil(math.log10(max(roof['fp32_gflops_per_second'], max(p['scalar_fp32_gflops_per_second'] for p in valid)))) + 1
    def xy(x, y):
        return (90 + (math.log10(x) - xmin) / (xmax - xmin) * 650,
                470 - (math.log10(y) - ymin) / (ymax - ymin) * 390)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="570" viewBox="0 0 1100 570">',
           '<rect width="1100" height="570" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           '<text x="90" y="30" font-size="18">Warmed eager stage FP32 / DRAM roofline</text>',
           '<text x="90" y="52">Points use summed counter-pass kernel time; reference roofs use unprofiled calibration.</text>']
    for power in range(xmin, xmax + 1):
        x, _ = xy(10**power, 10**ymin)
        svg.append(f'<path d="M{x},80 V470" stroke="#ddd"/><text x="{x}" y="490">1e{power}</text>')
    for power in range(ymin, ymax + 1):
        _, y = xy(10**xmin, 10**power)
        svg.append(f'<path d="M90,{y} H740" stroke="#ddd"/><text x="25" y="{y}">1e{power}</text>')
    coords = [xy(10**(xmin + (xmax-xmin)*i/100), min(roof['fp32_gflops_per_second'], roof['dram_gbytes_per_second']*10**(xmin+(xmax-xmin)*i/100))) for i in range(101)]
    svg.append('<polyline fill="none" stroke="black" stroke-width="2" points="' + ' '.join(f'{x},{y}' for x, y in coords) + '"/>')
    colors = ['#0072B2', '#009E73', '#E69F00', '#D55E00', '#CC79A7', '#56B4E9', '#555555']
    for p in valid:
        x, y = xy(p['arithmetic_intensity'], p['scalar_fp32_gflops_per_second'])
        color = colors[STAGES.index(p['stage'])]
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"><title>{escape(p["stage"])} {escape(p["axis"])}={p["value"]}</title></circle>')
    for i, stage in enumerate(STAGES):
        svg.append(f'<text x="770" y="{100+25*i}" fill="{colors[i]}">{stage}</text>')
    svg.extend(['<text x="260" y="525">Arithmetic intensity (FP32 FLOP / DRAM byte)</text>',
                '<text x="15" y="65">GFLOP/s</text>',
                '<text x="90" y="555">Scalar arithmetic only; sort, RNG and transcendental costs require separate interpretation. Hover points for sweep values.</text>',
                '</g></svg>'])
    (output / 'roofline.svg').write_text('\n'.join(svg))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--calibrate':
        calibrate(Path(sys.argv[2]))
    else:
        raise SystemExit('Use profile_inference.py --roofline; or roofline.py --calibrate OUTPUT_DIRECTORY')
