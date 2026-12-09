#!/usr/bin/env python3
"""Prepare on CPU, then orchestrate bounded independent GPU workers."""
import argparse
import importlib.metadata
import csv
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import json
from protocol import ROOT, CONFIGS, PHASES, PLANNED_SECONDS, digest, dump, source_files, action_contract

HERE = Path(__file__).resolve().parent

def command(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return dict(argv=argv, exit_code=r.returncode, stdout=r.stdout, stderr=r.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(argv=argv, error=str(e))

def prepare(a):
    # This runs before allocation and never imports torch or initializes CUDA.
    from omegaconf import OmegaConf
    import numpy as np
    ckpt = a.checkpoint.resolve()
    config = (a.config or ckpt.parent.parent/'hydra.yaml').resolve()
    cfg = OmegaConf.load(config)
    if cfg.env.name != 'reach-v3' or cfg.frameskip != 1 or cfg.num_pred != 1:
        raise ValueError('Requires task-trained Reach-v3, frameskip=1, num_pred=1')
    data = Path(cfg.env.dataset.data_path).resolve()
    episodes = sorted((data/'val').glob('episode_*.npz'))
    if not episodes or not (ROOT/'dino_wm/models/visual_world_model.py').is_file():
        raise FileNotFoundError('Real validation episodes and populated DINO-WM submodule required')
    with np.load(episodes[0], allow_pickle=False) as x:
        if len(x['visual']) <= cfg.num_hist or x['action'].shape[-1] != 4:
            raise ValueError('Invalid replay fixture')
    cache = ROOT/'data/torch/hub/facebookresearch_dinov2_85a24602099d397264d5b30461ad7f3bfd726ca1'
    if not cache.is_dir():
        raise FileNotFoundError(f'Run existing environment/asset setup first: {cache}')
    cached_weights = list((ROOT/'data/torch/hub/checkpoints').glob('*.pth'))
    files = source_files() + [ckpt, config, data/'stats.npz'] + episodes
    files += list(cache.rglob('*.py')) + cached_weights
    metadata = data/'metadata.json'
    if not metadata.is_file():
        raise FileNotFoundError('Dataset metadata.json is required for verified camera/image settings')
    dataset_metadata = json.loads(metadata.read_text())
    action_scaling = action_contract(dataset_metadata, cfg.normalize_action)
    files.append(metadata)
    a.prepared.mkdir(parents=True, exist_ok=False)
    hashes = {str(p): digest(p) for p in files}
    snapshots = a.prepared/'sources'
    snapshots.mkdir()
    for p in source_files():
        dest = snapshots/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    shutil.copy2(config, a.prepared/'source-config.yaml')
    dump(a.prepared/'manifest.json', dict(
        schema_version=1, task='Reach-v3', model='DINO-WM', root=ROOT,
        checkpoint=ckpt, config_path=config, resolved_config=OmegaConf.to_container(cfg, resolve=True),
        data_metadata=dataset_metadata, action_contract=action_scaling, source_and_asset_sha256=hashes,
        fixture=str(episodes[0]), fixture_indices=list(range(cfg.num_hist))+[-1],
        revisions={p: command(['git', '-C', str(ROOT/p), 'rev-parse', 'HEAD']) for p in ['.', 'dino_wm']},
        packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        configs=CONFIGS, phases=PHASES, planned_phase_cap_seconds=PLANNED_SECONDS,
        normal_hard_cap_seconds=14400, reserve_seconds=3600,
        boundary='CPU observations/goal -> CPU physical first action [4]; identity action scale; full sequence also retained',
        sequence_D2H_payload_bytes='horizon * 4 * 4; analytic payload, not measured bus traffic',
        horizon_semantics='additional future controls; supplied length=history_frames-1+horizon',
        expected_predictor_calls='iterations*horizon; verified in diagnostics',
        warm_start=False, precision='FP32 storage; TF32 disabled',
        warmup=dict(window=5, windows=3, median_span=.02, p95_span=.05, max_calls=25),
        quality=dict(seeds=[41000,41001,41002], max_actions=10, success='environment info.success',
                     threshold_reference_m=.05, goal_settle_steps=1, execute_prefix=1,
                     status='pilot; no full benchmark or noninferiority claim',
                     development_overlap='not verified against all prior development trials'),
        scope='Reach-v3 on one GPU; other three plan workloads and second GPU not collected',
        tools={t: command([os.environ.get('NCU','ncu') if t=='ncu' else t, '--version']) for t in ['nsys','ncu']},
        billing={'status':'user must verify remaining site allocation before submission','charge':None},
        commands={'launch':'sbatch experiments/reach_comparison/run.sbatch',
                  'report':'python experiments/reach_comparison/report.py reach_new_results/RUN_ID'}))
    print(a.prepared)

def bounded(argv, log, seconds):
    with log.open('w') as f:
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            return 124
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise

def run(a):
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Use the one-GPU Slurm launcher')
    manifest = json.loads((a.prepared/'manifest.json').read_text())
    for name, expected in manifest['source_and_asset_sha256'].items():
        if digest(name) != expected:
            raise RuntimeError(f'Frozen source/asset changed: {name}. Prepare a new directory.')
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU required; multi-GPU budgets are not supported')
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(a.prepared, a.output/'prepared')
    started = time.monotonic()
    cap = 3600 if a.only else 14280  # outer launcher leaves allocation/setup margin
    dump(a.output/'allocation.json', dict(job=os.environ['SLURM_JOB_ID'], host=os.uname().nodename,
         start_unix=time.time(), cap_seconds=cap, gpu_count=1, mode='reserve' if a.only else 'normal',
         scheduler=command(['scontrol','show','job',os.environ['SLURM_JOB_ID']]),
         nvidia_smi=command(['nvidia-smi','-q']), billing_charge=None))
    phases = [p for p in PHASES if not a.only or p[0] == a.only]
    probe_ok = False
    outcomes = []
    for label, kind, requested, block in phases:
        remaining = cap-(time.monotonic()-started)-10
        seconds = min(requested, int(remaining))
        if seconds < 30:
            outcomes.append(dict(phase=label, status='skipped_budget'))
            continue
        out = a.output/label
        args = [sys.executable, str(HERE/'worker.py'), '--prepared', str(a.prepared),
                '--output', str(out), '--phase', kind, '--block', str(block), '--seconds', str(seconds-10)]
        prefix = []
        if kind == 'timeline':
            if shutil.which('nsys'):
                prefix = ['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none',
                          '--capture-range=cudaProfilerApi','--capture-range-end=stop',
                          '--output='+str(a.output/'timeline'), '--force-overwrite=false']
            # Worker also exports a separate torch CPU+CUDA trace if nsys absent.
            else:
                args += ['--torch-trace']
        if kind.startswith('counter'):
            ncu = os.environ.get('NCU','ncu')
            reason = None
            if not shutil.which(ncu): reason = 'Nsight Compute unavailable'
            if kind != 'counter-probe' and not probe_ok and not a.only:
                reason = 'One bounded probe failed/unavailable; no repeated permission retries'
            if reason:
                outcomes.append(dict(phase=label, status='unsupported', reason=reason))
                continue
            metrics = ','.join(['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum',
                'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum',
                'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum',
                'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum',
                'sm__warps_active.avg.pct_of_peak_sustained_active'])
            prefix = [ncu,'--target-processes','all','--profile-from-start','off',
                      '--launch-count','1' if kind=='counter-probe' else '64',
                      '--metrics',metrics,'--cache-control','all','--clock-control','none',
                      '--csv','--units','base','--page','raw','--log-file',str(a.output/(label+'-metrics.csv')),
                      '--export',str(a.output/label)]
        dump(a.output/'phase-status.json',outcomes+[dict(phase=label,status='running',requested_seconds=requested)])
        t = time.monotonic()
        rc = bounded(prefix+args, a.output/(label+'.log'), seconds)
        elapsed = time.monotonic()-t
        if kind == 'counter-probe':
            probe_ok = rc == 0 and (a.output/(label+'.ncu-rep')).exists()
        row = dict(phase=label, status='complete' if rc==0 else 'partial_or_failed', exit_code=rc,
                   requested_seconds=requested, actual_seconds=elapsed, gpu_count=1,
                   physical_gpu_hours=elapsed/3600, charge_amount=None)
        outcomes.append(row)
        dump(a.output/'phase-status.json', outcomes)
        with (a.output/'budget.csv').open('a', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(row))
            if f.tell()==0: w.writeheader()
            w.writerow(row)
        print(label, row['status'], round(elapsed), 'seconds', flush=True)
    dump(a.output/'phase-status.json', outcomes)
    changed=[p for p,h in manifest['source_and_asset_sha256'].items() if not Path(p).exists() or digest(p)!=h]
    dump(a.output/'completion.json', dict(elapsed_seconds=time.monotonic()-started,
         source_consistent=not changed, changed_files=changed,
         status='complete' if not changed and all(x['status']=='complete' for x in outcomes) else 'partial',
         note='Complete phase execution does not imply all scientific questions resolved. Run CPU report.'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare','run','plan'])
    p.add_argument('--prepared',type=Path,default=ROOT/'reach_new_results/prepared-v1')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--only',choices=[x[0] for x in PHASES],help='Explicit one-phase reserve run, <=1 additional GPU hour')
    a=p.parse_args()
    if a.mode=='prepare': prepare(a)
    elif a.mode=='plan': print(json.dumps(dict(configs=CONFIGS,phases=PHASES,phase_caps=PLANNED_SECONDS),indent=2))
    else:
        if a.output is None: p.error('--output required')
        run(a)

if __name__=='__main__': main()
