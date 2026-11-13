"""Export measured native stage shapes and verify planner dependency call counts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def expected_calls(report):
    iterations = report['workload'].get('effective_iterations', report['parameters']['iterations'])
    horizon = report['parameters']['horizon']
    if report['model'] == 'dino':
        windows = horizon - report['workload']['history'] + 1
        return dict(preprocess=2, encode_obs=iterations + 1, rollout=iterations,
                    encode_act=iterations * windows, predict=iterations * windows, goal_scoring=iterations)
    proposals = report['workload']['num_pi_trajs'] > 0
    return dict(encode=1, pi=(horizon if proposals else 0) + iterations,
                next=(horizon - 1 if proposals else 0) + iterations * horizon,
                trajectory_scoring=iterations, reward=iterations * horizon, Q=iterations)


def export(path, output):
    report = json.loads(path.read_text())
    if report['status'] != 'complete' or not report['attribution']['exact_action_rng_state']:
        raise ValueError('Native attribution validation incomplete')
    actual = report['trace_stage_calls']
    expected = expected_calls(report)
    if actual != expected:
        raise ValueError(f'Unexpected dependency counts: actual={actual}, expected={expected}')
    passes = len(report['attribution']['samples_ms'])
    counts, shape_counts = Counter(), Counter()
    for record in report['attribution']['records']:
        counts[record['stage']] += 1
        signature = json.dumps(dict(inputs=record['inputs'], kwargs=record['kwargs']), sort_keys=True)
        shape_counts[(record['stage'], signature)] += 1
    if counts != Counter({k: v * passes for k, v in expected.items()}):
        raise ValueError('Trace and attribution-pass counts disagree')
    rows = [dict(stage=stage, inputs=json.loads(signature), calls_per_decision=count / passes)
            for (stage, signature), count in sorted(shape_counts.items())]
    result = dict(source=str(path), model=report['model'], gpu=report['gpu'], case=report['case'],
                  parameters=report['parameters'], expected_calls=expected,
                  measured_calls=actual, shapes=rows,
                  matrix_shapes=[x for x in report['shape_census']
                                 if x['operator'] in ['aten::mm', 'aten::addmm', 'aten::bmm']])
    output.mkdir(parents=True, exist_ok=True)
    stem = report['model'] + '-' + ('h200' if 'H200' in report['gpu'] else 'a40') + '-' + report['case']
    (output / (stem + '-stages.json')).write_text(json.dumps(result, indent=2) + '\n')
    with (output / (stem + '-stages.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['stage', 'calls_per_decision', 'inputs'])
        writer.writeheader()
        writer.writerows(dict(stage=r['stage'], calls_per_decision=r['calls_per_decision'],
                              inputs=json.dumps(r['inputs'], sort_keys=True)) for r in rows)
    return dict(model=report['model'], gpu=report['gpu'], calls=actual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/research-summary'))
    args = parser.parse_args()
    print(json.dumps(export(args.report, args.output), indent=2))
