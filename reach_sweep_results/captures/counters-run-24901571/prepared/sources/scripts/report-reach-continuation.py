#!/usr/bin/env python3
"""Read existing results and Slurm accounting; never run models or submit jobs."""
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    out = ROOT / "outputs/reach-v3-continuation-v1"
    submitted = json.loads((out / "submissions.jsonl").read_text().splitlines()[-1])
    job_id = submitted["job_id"].split(';')[0]
    raw = subprocess.check_output(['sacct', '-j', job_id, '--format=JobID,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,AllocTRES', '-P'], text=True)
    lines = raw.strip().splitlines()
    job = next(dict(zip(lines[0].split('|'), row.split('|'))) for row in lines[1:]
               if row.split('|')[0] == job_id)
    terminal = job['State'] not in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED')
    allocated = job['AllocTRES']
    if allocated and 'gres/gpu=1' not in allocated:
        raise ValueError('Accounting did not show the expected single GPU')
    seconds = int(job['ElapsedRaw']) if allocated else 0
    gpu_hours = seconds / 3600
    followup = None
    followup_seconds = 0
    receipt = load(out / 'goalcheck/submissions.jsonl')
    if receipt:
        followup_id = receipt['job_id'].split(';')[0]
        followup_raw = subprocess.check_output(['sacct', '-j', followup_id,
              '--format=JobID,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,AllocTRES', '-P'], text=True)
        followup_lines = followup_raw.strip().splitlines()
        followup = next((dict(zip(followup_lines[0].split('|'), row.split('|'))) for row in followup_lines[1:]
                         if row.split('|')[0] == followup_id), None)
        if followup is None:
            followup = {'JobID': followup_id, 'State': 'ACCOUNTING_PENDING', 'AllocTRES': '', 'ElapsedRaw': '0'}
        if followup['AllocTRES']:
            if 'gres/gpu=1' not in followup['AllocTRES'].split(','):
                raise ValueError('Follow-up accounting did not show exactly one GPU')
            followup_seconds = int(followup['ElapsedRaw'])
        terminal = terminal and followup['State'] not in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'ACCOUNTING_PENDING')
        (out / 'goalcheck/scheduler-accounting.txt').write_text(followup_raw)
    combined_seconds = seconds + followup_seconds
    training = load(out / 'model/training-report.json')
    plan = load(out / 'closed-loop-eval.json')
    if plan is None:
        plan = load(out / 'closed-loop-eval-recovered.json')
    baselines = {name: load(out / (name + '-baseline.json')) for name in ('expert', 'random')}
    diagnostics = load(out / 'diagnostics-after.json')
    kernels = load(out / 'kernel-profile/predictor-kernels.json')
    workflow = load(out / 'workflow.json')
    completion = {'job_id': job_id, 'scheduler': job, 'terminal': terminal,
                  'report_generated_utc': datetime.now(timezone.utc).isoformat(),
                  'allocated_gpu_hours_so_far': combined_seconds / 3600,
                  'first_job_gpu_hours': gpu_hours, 'goalcheck_scheduler': followup,
                  'combined_allocated_gpu_seconds': combined_seconds,
                  'authorization_seconds': 600, 'within_authorization': combined_seconds <= 600,
                  'additional_gpu_minutes_cap': 10,
                  'budget_note': 'Physical allocated GPU time for this job only; not remaining semester balance or billing units.',
                  'workflow': workflow}
    lines_md = ['# ReachV3 continuation result', '',
                f"Job `{job_id}`: **{job['State']}**, exit `{job['ExitCode']}`, partition `{job['Partition']}`.", '',
                f"Allocated GPU time{' so far' if not terminal else ''}: **{seconds} seconds / {gpu_hours:.5f} GPU-hours**.",
                'One GPU with a ten-minute hard cap. No automatic repeat submission.',
                'This is not a claim about the remaining semester balance or allocation billing units.', '']
    if workflow:
        lines_md += ['| Workflow stage | Status | Wall seconds |', '|---|---|---:|']
        for stage in workflow['stages']:
            lines_md.append(f"| {stage['stage']} | {stage['status']} | {stage.get('wall_seconds', 0):.2f} |")
        lines_md += ['']
    if followup:
        lines_md += [f"Goal-margin recheck job `{followup['JobID']}`: **{followup['State']}**.", '',
                     f"**Combined additional GPU allocation: {combined_seconds} seconds / {combined_seconds / 60:.2f} minutes / {combined_seconds / 3600:.5f} GPU-hours**, against the user's 600-second allowance.",
                     f"Confirmed first-job usage plus the follow-up request cap is {receipt['combined_gpu_seconds_upper_bound']} seconds; the follow-up is not a new ten-minute allowance.", '']
    if training:
        before = training['validation_before']['horizons']
        after = training['validation_after']['horizons']
        lines_md += [f"Training performed **{training['updates_this_run']} additional updates**, reaching **{training['total_updates']} total**.", '',
                     '| Forecast horizon | Before MSE | After MSE | Persistence MSE |',
                     '|---|---:|---:|---:|']
        for horizon in ('1', '3', '5'):
            lines_md.append(f"| {horizon} | {before[horizon]['model_visual_mse']:.6f} | {after[horizon]['model_visual_mse']:.6f} | {after[horizon]['persistence_visual_mse']:.6f} |")
        lines_md += ['', 'These are 12 fixed development segments from six validation episodes, not broad statistical evidence.', '']
    if diagnostics:
        lines_md += [f"Selected best checkpoint: update **{diagnostics['step']}**. Diagnostics and reaching evaluation use that checkpoint; final training-loss validation describes the latest update.", '',
                     '## Motion and action diagnostics', '',
                     '| Horizon | Moving-quartile model MSE | Moving-quartile persistence | Other-patch model MSE | Other-patch persistence |',
                     '|---|---:|---:|---:|---:|']
        for h, m in diagnostics['means'].items():
            lines_md.append(f"| {h} | {m['moving_quartile_model_mse']:.6f} | {m['moving_quartile_persistence_mse']:.6f} | {m['other_patches_model_mse']:.6f} | {m['other_patches_persistence_mse']:.6f} |")
        lines_md += ['', 'Motion rankings use held-out future frames for offline analysis only. Action ablations measure sensitivity; they do not establish correct counterfactual dynamics. Teacher forcing uses true intermediate observations and is reported separately.', '']
    if plan:
        completed = [e for e in plan['episodes'] if not e.get('time_limited', False)]
        common = {e['seed'] for e in completed}
        for baseline in baselines.values():
            common &= {e['seed'] for e in baseline['episodes']} if baseline and baseline['max_steps'] == plan['workload']['max_steps'] else set()
        comparison = {}
        for name, episodes in [('dino_wm', completed)] + [(name, baseline['episodes']) for name, baseline in baselines.items() if baseline]:
            selected = [e for e in episodes if e['seed'] in common]
            comparison[name] = {'successes': sum(e['success'] for e in selected), 'episodes': len(selected)}
        completion['matched_controller_results'] = comparison
        lines_md += ['## Closed-loop development evaluation', '',
                     f"Full requested evaluation completed: **{plan['complete_evaluation']}**. Common completed seeds: `{sorted(common)}`.", '',
                     '| Controller | Successes | Matched episodes |', '|---|---:|---:|']
        for name, values in comparison.items():
            lines_md.append(f"| {name} | {values['successes']} | {values['episodes']} |")
        lines_md += ['', 'Incomplete trials are excluded from this matched comparison. Expert control is a task sanity check using benchmark state. DINO-WM receives current/goal RGB and measured proprioception. This paired-goal evaluation is not official MT1.', '',
                     f"Live inference: `{plan['gpu_name']}`, Torch `{plan['torch_version']}`, {plan['workload']['samples']} candidates, {plan['workload']['iterations']} CEM iterations, horizon {plan['workload']['future_horizon']}.", '',
                     '## Stage characterization', '',
                     '| Stage | Calls | Inclusive seconds | Self seconds |', '|---|---:|---:|---:|']
        totals = {}
        for episode in plan['episodes']:
            for name, values in episode['timings']['stages'].items():
                acc = totals.setdefault(name, {'calls': 0, 'total_seconds': 0, 'self_seconds': 0})
                for key in acc:
                    acc[key] += values[key]
        completion['stage_totals'] = totals
        for name, values in sorted(totals.items(), key=lambda item: item[1]['self_seconds'], reverse=True):
            lines_md.append(f"| {name} | {values['calls']} | {values['total_seconds']:.4f} | {values['self_seconds']:.4f} |")
        lines_md += ['', 'Inclusive parent and child times overlap; use self times when adding stages. CUDA boundaries synchronize and add overhead. CPU software rendering and simulation are included in control cycles; goal setup and model loading are separate.', '']
    if not plan:
        lines_md += ['A completed closed-loop evaluation report is not available. Reaching success has not been established by this continuation.', '']
    goalcheck = load(out / 'goalcheck/evaluation.json') or load(out / 'goalcheck/evaluation-progress.json')
    if goalcheck:
        completion['goal_margin_recheck'] = goalcheck
        lines_md += ['## Same-seed goal-margin recheck', '',
                     'This separate development recheck captures the goal after 20 consecutive expert-success steps instead of the first success. It is not pooled with the original protocol.', '',
                     '| Seed | Success | Actions | Deadline limited | Final benchmark distance |', '|---|---|---:|---|---:|']
        for episode in goalcheck['episodes']:
            distance = episode.get('final_benchmark_distance')
            distance_text = f'{distance:.5f}' if distance is not None else 'unavailable'
            lines_md.append(f"| {episode['seed']} | {episode['success']} | {episode['steps']} | {episode['time_limited']} | {distance_text} |")
        lines_md += ['', f"Complete requested recheck: {goalcheck['complete_evaluation']}. See `goalcheck/` and `goal-fixture-analysis.json` for its own protocol and accounting.", '']
    if kernels:
        lines_md += ['## Predictor kernels', '',
                     f"One warmed predictor call on `{kernels['gpu_name']}`, Torch `{kernels['torch_version']}`, input `{kernels['input_shape']}`.", '',
                     '| CUDA kernel | Calls | Total microseconds |', '|---|---:|---:|']
        for kernel in kernels['kernels'][:10]:
            lines_md.append(f"| `{kernel['name'].replace('|', '/')}` | {kernel['calls']} | {kernel['total_us']:.3f} |")
        if not kernels['kernels']:
            lines_md += ['', 'CUDA kernel events were not captured; the available trace/operator information is insufficient for GPU kernel timing.']
        lines_md += ['', 'The raw trace and operator/input-shape/FLOP estimates are in `kernel-profile/`. This cached predictor profile uses a different Torch version and workload shape from live CEM; do not combine their timings.', '', kernels['roofline_status'], '']
    elif (out / 'kernel-profile-error.json').exists():
        lines_md += ['Kernel profiling was unavailable; inspect `kernel-profile-error.json`. Roofline was not measured.', '']
    if not terminal:
        lines_md += ['At report generation some authorized work was still pending/running. Learning or evaluation artifacts may be absent or incomplete.', '']
    lines_md += ['The original pilot checkpoint, source dataset, and feature cache are preserved. See `workflow.json` and per-stage logs for failures or timeouts.', '']
    (out / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    (out / 'scheduler-accounting.txt').write_text(raw)
    (out / 'summary.md').write_text('\n'.join(lines_md))
    print(json.dumps({'job_id': job_id, 'state': job['State'], 'goalcheck_state': followup['State'] if followup else None,
                      'allocated_gpu_hours': combined_seconds / 3600,
                      'summary': str(out / 'summary.md')}, indent=2))


if __name__ == '__main__':
    main()
