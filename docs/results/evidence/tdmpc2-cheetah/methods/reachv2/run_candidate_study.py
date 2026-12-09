"""Independent candidate-scaling captures; no cross-product parameter sweep."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--input-bank', type=Path, required=True)
    p.add_argument('--max-minutes', type=float, default=18)
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Choose a fresh output directory; existing captures are preserved.')
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + args.max_minutes * 60
    script = Path(__file__).with_name('profile_planner.py')
    base = [sys.executable, str(script), 'task=cheetah-run', 'model_size=5', 'compile=false',
            'save_video=false', 'seed=1', 'iterations=6', 'horizon=3', 'num_pi_trajs=24',
            'num_elites=64', f'checkpoint={args.checkpoint.resolve()}',
            f'+profile_input_bank={args.input_bank.resolve()}', '+profile_precision=strict_fp32',
            '+profile_warmup_calls=20', 'hydra.run.dir=.', 'hydra.output_subdir=null',
            'hydra/job_logging=disabled', 'hydra/hydra_logging=disabled']
    records = []
    def save():
        (out/'phases.json').write_text(json.dumps(records, indent=2)+'\n')
    files = sorted(Path(__file__).parent.rglob('*.py'))
    (out/'source_hashes.json').write_text(json.dumps({str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, indent=2))
    (out/'allocation.json').write_text(json.dumps({'slurm':{k:v for k,v in os.environ.items() if k.startswith('SLURM_')}, 'max_minutes':args.max_minutes, 'launch':sys.argv}, indent=2))
    def run(n, name, mode, extra=()):
        target = out/f'n{n}'/name
        target.parent.mkdir(exist_ok=True)
        cmd = base + [f'num_samples={n}', f'+profile_mode={mode}', f'+profile_output_dir={target}', *extra]
        remaining = deadline - time.monotonic()
        row = dict(num_samples=n, name=name, mode=mode, command=cmd, start_unix=time.time(), status='pending')
        records.append(row); save()
        if remaining < 30:
            row['status']='pending_budget';save();return False
        with (target.parent/(name+'.log')).open('w') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=min(240, remaining))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL);proc.wait();code=124
        row.update(returncode=code, elapsed_seconds=time.time()-row['start_unix'], status='complete' if code==0 else 'failed')
        save();print(n, name, row['status'], flush=True)
        return code==0
    # Validate each shape before measuring it. A failed equivalence blocks attribution.
    for n in (256,512,1024):
        if not run(n,'validate','validate'):
            raise SystemExit(1)
    # Rotate candidate order between independently initialized processes.
    orders = [(256,512,1024),(512,1024,256),(1024,256,512)]
    for block, order in enumerate(orders):
        for n in order:
            if not run(n,f'clean_{block}','clean',['+profile_measured_calls=100']):raise SystemExit(1)
        for n in order:
            if not run(n,f'stages_{block}','stages',['+profile_measured_calls=30']):raise SystemExit(1)
    for n in (256,512,1024):
        if not run(n,'shapes','shapes'):raise SystemExit(1)
        if not run(n,'memory','memory'):raise SystemExit(1)
        run(n,'nsys','nsys',['+profile_capture_calls=3'])
    (out/'workflow.json').write_text(json.dumps({'status':'complete' if all(r['status']=='complete' for r in records) else 'partial', 'elapsed_seconds':time.monotonic()-start}, indent=2))


if __name__ == '__main__':
    main()
