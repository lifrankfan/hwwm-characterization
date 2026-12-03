"""Check collection gates against raw reports; scientific claim review remains manual."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

from analyze_counters import read_kernels
from export_stage_maps import expected_calls

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'results/research-progress.json'
HASHES = {}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    path = Path(path)
    if path not in HASHES:
        result = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(2**20), b''):
                result.update(chunk)
        HASHES[path] = result.hexdigest()
    return HASHES[path]


def sources(path, report):
    assert report['executed_sources'], 'Missing executed driver hashes'
    for filename, expected in report['executed_sources'].items():
        source = Path(filename)
        if not source.exists():
            candidates = [p / 'source' / source.name for p in path.parents]
            source = next(p for p in candidates if p.exists())
        assert digest(source) == expected, f'Executed source mismatch: {source}'
    for relative, expected in report['source_hashes'].items():
        if relative.startswith(('dino_wm/', 'tdmpc2/', '.cache/torch/hub/')):
            assert digest(ROOT / relative) == expected, f'Model source mismatch: {relative}'


def timed(folder, model, gpu, cases, repeats=30, strict=True):
    folder = ROOT / folder
    manifest = read(folder / 'manifest.json')
    assert manifest['arguments']['blocks'] == 3, 'Need three independent process blocks'
    assert len(manifest['processes']) == 3 * len(cases), 'Incomplete child processes'
    assert all(p['returncode'] == 0 for p in manifest['processes']), 'Failed child process'
    paths = [folder / f'{case}-{block}.json' for case in cases for block in range(3)]
    artifacts = read(ROOT / 'results/research-summary/artifacts.json')['artifacts']
    for path in paths:
        report = read(path)
        assert report['model'] == model and gpu in report['gpu'], 'Wrong model/device'
        assert report['checkpoint_sha256'] == artifacts[model + '_world_model']['sha256'], 'Wrong checkpoint'
        assert report['strict_fp32'] and report['replay_exact'], 'Arithmetic or replay gate missing'
        assert report.get('sources_unchanged') is True, 'Sources changed during capture'
        needs_stable = strict or report['case'] == 'first_step'
        assert report['status'] in (['complete'] if needs_stable else ['complete', 'warmup_not_converged']), f"{path}: {report['status']}"
        if needs_stable:
            assert report['warmup']['converged'], 'Warmup not converged'
        samples = report['clean']['samples_ms']
        assert len(samples) >= repeats and all(math.isfinite(v) and v > 0 for v in samples), 'Invalid sample count/values'
        assert all(math.isfinite(v) for v in report['action']), 'Nonfinite action'
        sources(path, report)
    return paths


def trace_map(path):
    report = read(path)
    assert report['attribution']['exact_action_rng_state'], 'Instrumentation parity missing'
    expected = expected_calls(report)
    events = read(path.with_suffix('.trace.json'))['traceEvents']
    calls = Counter(e['name'][7:] for e in events if e.get('ph') == 'X'
                    and e.get('cat') == 'user_annotation' and e.get('name', '').startswith('native/')
                    and e['name'] != 'native/decision')
    assert calls == expected == report['trace_stage_calls'], 'Raw trace dependency counts disagree'
    assert any(e.get('cat') == 'kernel' for e in events), 'Missing GPU kernels'
    assert report['shape_census'], 'Missing operator shapes'


def grid(entry, model):
    folder = ROOT / (entry.get('diagnostic_grid', entry['extended_grid'])
                     if model == 'tdmpc2' else entry['grid'])
    values = dict(samples=[64, 256, 1024] if model == 'tdmpc2' else [16, 64, 256],
                  horizon=[3, 5, 7], iterations=[1, 3, 6])
    baseline = dict(samples=64, horizon=5, iterations=3)
    configurations = [('baseline', baseline)]
    for axis, levels in values.items():
        configurations += [(f'{axis}-{value}', dict(baseline, **{axis: value}))
                           for value in levels if value != baseline[axis]]
    for label, parameters in configurations:
        paths = timed(folder / label, model, 'H200', ['first_step'], repeats=(300 if 'diagnostic_grid' in entry else 100) if model == 'tdmpc2' else 30)
        for path in paths:
            report = read(path)
            assert all(report['parameters'][k] == v for k, v in parameters.items()), 'Wrong sweep setting'
            if model == 'dino':
                assert report['workload']['goal_index'] == 40, 'Goal changed with horizon'
            else:
                assert report['workload']['num_pi_trajs'] == 24, 'Proposal count changed with candidates'
        trace_map(paths[0])
    summary = read(folder / 'grid-summary.json')
    assert not summary['incomplete'] and len(summary['rows']) == 7, 'Invalid grid summary'
    assert all(row['valid'] for row in summary['rows']), 'Failed summary gate'
    for extension in ['png', 'pdf', 'csv']:
        name = 'grid-summary.csv' if extension == 'csv' else 'scaling.' + extension
        assert (folder / name).stat().st_size > 0, f'Missing {name}'
    for extension in ['png', 'pdf']:
        assert (folder / ('memory.' + extension)).stat().st_size > 0, 'Missing memory figure'
    comparison_root = ROOT / 'results/research-summary'
    comparison = read(comparison_root / (model + '-cross-gpu.json'))
    assert len(comparison['rows']) == 3, 'Missing cross-device points'
    for row in comparison['rows']:
        a40 = [read(ROOT / row['a40_directory'] / f'first_step-{i}.json') for i in range(3)]
        h200 = [read(ROOT / row['h200_directory'] / f'first_step-{i}.json') for i in range(3)]
        for key in ['parameters', 'workload', 'torch', 'cuda_runtime', 'checkpoint_sha256']:
            assert a40[0][key] == h200[0][key], f'Cross-device mismatch: {key}'
        for device, reports in [('a40', a40), ('h200', h200)]:
            observed = statistics.mean(r['clean']['median_ms'] for r in reports)
            assert math.isclose(row[device + '_mean_block_median_ms'], observed, rel_tol=1e-12)
        assert math.isclose(row['a40_to_h200_ratio'], row['a40_mean_block_median_ms'] / row['h200_mean_block_median_ms'], rel_tol=1e-12)
    for extension in ['png', 'pdf', 'csv']:
        assert (comparison_root / (model + '-cross-gpu.' + extension)).stat().st_size > 0, 'Missing cross-device artifact'


def paired(folder, model, gpu, cases):
    for path in timed(folder, model, gpu, cases):
        report = read(path)
        paired_data = report['paired']
        assert paired_data['exact_actions'], 'Paired action parity failed'
        for key in ['native_samples_ms', 'optimized_samples_ms']:
            assert len(paired_data[key]) >= 30 and all(math.isfinite(v) and v > 0 for v in paired_data[key]), 'Invalid paired samples'
        checks = report['intervention']['validation']
        assert len(checks) == 5 and all(c['exact_action_and_state'] for c in checks), 'Intervention parity failed'
    for extension in ['png', 'pdf', 'csv']:
        figure = ROOT / 'results/research-summary' / f'{model}-{gpu.lower()}-paired.{extension}'
        assert figure.stat().st_size > 0, 'Missing paired figure/source table'


def scores(folder, model, gpu):
    for case in ['first_step', 'warm_start']:
        path = ROOT / folder / f'{case}-0.json'
        report = read(path)
        assert report['model'] == model and gpu in report['gpu'] and report['status'] == 'validation_complete'
        checks = report['intervention']['validation']
        assert len(checks) == 5 and {c['seed'] for c in checks} == {1, 2, 3, 4, 5}
        assert all(c['exact_action_and_state'] and c['exact_iteration_scores'] and c['score_outputs'] == 3 for c in checks)
        assert report['intervention']['rtol'] == report['intervention']['atol'] == 0
        sources(path, report)


def main():
    registry = read(REGISTRY)
    results = []

    def check(name, fn):
        try:
            fn()
            results.append(dict(requirement=name, passed=True))
        except (AssertionError, FileNotFoundError, KeyError, ValueError, StopIteration) as error:
            results.append(dict(requirement=name, passed=False, reason=str(error) or type(error).__name__))

    def artifacts():
        retained = read(ROOT / 'results/research-summary/artifacts.json')['artifacts']
        assert {'dino_world_model', 'dino_frozen_encoder', 'dino_configuration', 'tdmpc2_world_model',
                'dino_episode_video', 'dino_states', 'dino_relative_actions', 'dino_velocities',
                'dino_sequence_lengths'} <= retained.keys(), 'Missing weight/input artifacts'
        for artifact in retained.values():
            assert digest(ROOT / artifact['path']) == artifact['sha256']
    check('Retained weight, configuration and dataset artifacts', artifacts)
    for device in ['a40', 'h200']:
        gpu = device.upper()
        for model in ['dino', 'tdmpc2']:
            entry = registry[device][model]
            check(f'{device} {model} baselines and recorded warm-start uncertainty',
                  lambda e=entry, m=model, g=gpu: timed(e['baseline'], m, g, ['first_step', 'warm_start'], strict=False))
            check(f'{device} {model} raw native trace, shape and dependency map',
                  lambda e=entry: trace_map(ROOT / e['baseline'] / 'first_step-0.json'))
            cases = ['first_step'] if device == 'a40' else ['first_step', 'warm_start']
            check(f'{device} {model} paired causal intervention',
                  lambda e=entry, m=model, g=gpu, c=cases: paired(e['paired' if device == 'a40' else 'paired_full'], m, g, c))
            check(f'{device} {model} exact scores/actions/state/RNG for five seeds and both cases',
                  lambda e=entry, m=model, g=gpu: scores(e['score_validation'], m, g))
    for model in ['dino', 'tdmpc2']:
        check(f'{model} complete candidate, horizon and iteration grids', lambda m=model: grid(registry['h200'][m], m))
        for key in ['candidate_anchor', 'iteration_anchor']:
            check(f'A40 {model} {key}', lambda m=model, k=key: timed(registry['a40'][m][k], m, 'A40', ['first_step']))
    for probe in registry['counter_probes']:
        def counters(p=probe):
            directory = ROOT / p['directory']
            fixture = read(directory / 'fixture.json')
            assert fixture['finite']
            for key, work in [('strict_fp32_gemm', 2 * 4096**3), ('streaming_copy', 2 * 256 * 2**20)]:
                calibration = fixture['calibration'][key]
                durations = calibration['ms_per_call']
                assert len(durations) == 3 and all(math.isfinite(v) and v > 0 for v in durations)
                assert math.isclose(calibration['median_rate_per_second'], work / (statistics.median(durations) / 1000), rel_tol=1e-12)
            kernels = read_kernels(directory / 'counters.csv')
            base = read_kernels(directory / 'counters-base.csv')
            assert 0 < len(kernels) < 128, 'Capture cap reached or empty'
            summary = read(directory / 'summary.json')
            assert len(kernels) == len(base) == summary['kernel_count']
            for metric in ['seconds', 'scalar_fp32_flops', 'dram_bytes']:
                assert math.isclose(sum(k[metric] for k in kernels), sum(k[metric] for k in base), rel_tol=1e-6)
            seconds = sum(k['seconds'] for k in kernels)
            assert math.isclose(summary['scalar_tflops'], sum(k['scalar_fp32_flops'] for k in kernels) / seconds / 1e12, rel_tol=1e-12)
            assert math.isclose(summary['dram_gbs'], sum(k['dram_bytes'] for k in kernels) / seconds / 1e9, rel_tol=1e-12)
            assert all(c['relative_error'] < 1e-6 for c in read(directory / 'unit-validation.json').values())
            assert (directory / 'counters.ncu-rep').stat().st_size > 0
        check(f"Bounded counters and calibration: {probe['directory']}", counters)
    report = dict(checks=results, passed=sum(r['passed'] for r in results), total=len(results),
                  manual_review='See docs/characterization-review.md for scoped evidence, figure, citation and scheduler review; automated checks do not establish publication novelty.')
    report['scope'] = 'Original collection gates include warmup convergence, not stability of subsequent clean windows.'
    stability = ROOT / registry['h200']['tdmpc2']['diagnostic_grid'] / 'measured-stability.json'
    if stability.exists():
        diagnostic = read(stability)
        report['retrospective_measured_stability'] = {
            key: diagnostic[key] for key in ['blocks', 'warmup_passed', 'measured_window_passed', 'both_passed', 'note']}
    if 'host_stability' in registry:
        report['prospective_host_experiment'] = registry['host_stability']
        try:
            from analyze_host_policy import analyze as analyze_host_policy
            host = analyze_host_policy(ROOT / registry['host_stability']['directory'], emit=False)
            report['host_policy_validation'] = dict(
                integrity_passed=True, validated_processes=len(host['rows']),
                stable_configurations=host['stable_configurations'],
                complete_stable_grid=any(count == 7 for count in host['stable_configurations'].values()),
                status='Validated negative control result; do not reinterpret as a stable full grid.')
        except (AssertionError, FileNotFoundError, KeyError, ValueError, StopIteration) as error:
            report['host_policy_validation'] = dict(integrity_passed=False,
                complete_stable_grid=False, reason=str(error) or type(error).__name__)
    report['scientific_status'] = registry.get('scientific_status', {})
    target = ROOT / 'results/research-summary/completion-audit.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    success = report['passed'] == report['total']
    if 'host_policy_validation' in report:
        success = success and report['host_policy_validation']['integrity_passed'] and report['host_policy_validation']['complete_stable_grid']
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
