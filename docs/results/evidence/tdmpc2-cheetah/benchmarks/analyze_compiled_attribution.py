#!/usr/bin/env python3
"""Analyze Nsight SQLite from the compiled pilot; never guess stages from names.

Optional reviewed mapping format: {trace_sha256, assignments: [{event_ids,
stages, rationale, evidence: [{path, line, quote}]}]}. Evidence paths are relative
to the pilot directory. Supply operation/call-site and replay-node correlation
evidence, not just a kernel-name match. Unreviewed events remain unattributed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from profile_inference import STAGES
from summarize_profiles import table


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def union_ns(intervals):
    total, end = 0, None
    for start, stop in sorted(intervals):
        if end is None or start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end or stop, stop)
    return total


def read_trace(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {'StringIds', 'NVTX_EVENTS'}
        if not required <= tables:
            raise ValueError(f'Missing Nsight tables: {sorted(required - tables)}')
        strings = {row['id']: row['value'] for row in db.execute('SELECT * FROM StringIds')}
        ranges = []
        for row in db.execute('SELECT * FROM NVTX_EVENTS'):
            record = dict(row)
            label = record.get('text') or strings.get(record.get('textId'), '')
            if label.startswith('pilot:decision:') and record.get('end') is not None:
                _, _, case, index = label.split(':')
                ranges.append(dict(case=case, index=int(index), start=record['start'], end=record['end'],
                                   globalTid=record.get('globalTid')))
        ranges.sort(key=lambda row: row['start'])
        if not ranges:
            raise ValueError('No completed pilot decision ranges in trace')
        if any(a['end'] > b['start'] for a, b in zip(ranges, ranges[1:])):
            raise ValueError('Overlapping decision ranges cannot be attributed safely')
        kernel_table = next((name for name in ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL')
                             if name in tables), None)
        if not kernel_table:
            raise ValueError('No kernel activity table: confirm --cuda-graph-trace=node and CUDA tracing')
        kernels, transfers = [], []
        for kind, destination in ((kernel_table, kernels), ('CUPTI_ACTIVITY_KIND_MEMCPY', transfers)):
            if kind not in tables:
                continue
            for row in db.execute(f'SELECT rowid AS event_id, * FROM {kind}'):
                record = dict(row)
                containing = [r for r in ranges if r['start'] <= record['start'] and record['end'] <= r['end']]
                if not containing:
                    if any(record['start'] < r['end'] and record['end'] > r['start'] for r in ranges):
                        raise ValueError('GPU activity crosses a synchronized decision boundary')
                    continue
                decision = containing[0]
                record.update(case=decision['case'], decision=decision['index'],
                              duration_ns=record['end'] - record['start'], table=kind)
                if record['duration_ns'] < 0:
                    raise ValueError('Negative GPU event duration')
                if destination is kernels:
                    record['name'] = strings.get(record.get('demangledName'),
                                                  strings.get(record.get('shortName'), '<unknown>'))
                destination.append(record)
        if not kernels:
            raise ValueError('No per-kernel activities inside pilot decisions; attribution unavailable')
        return ranges, kernels, transfers


def reviewed_assignments(run, mapping_path, trace_hash, valid_ids):
    if mapping_path is None:
        return {}
    mapping = json.loads(mapping_path.read_text())
    if mapping.get('trace_sha256') != trace_hash:
        raise ValueError('Mapping belongs to a different trace')
    assignments = {}
    for item in mapping.get('assignments', []):
        stages = item.get('stages', [])
        if not stages or len(set(stages)) != len(stages) or not set(stages) <= set(STAGES):
            raise ValueError('Mapping must list valid, unique contributing stages')
        if not item.get('rationale') or not item.get('evidence'):
            raise ValueError('Mapping requires rationale and capture_metadata evidence')
        for evidence in item['evidence']:
            source = (run / evidence['path']).resolve()
            if run.resolve() not in source.parents or source.suffix not in ('.py', '.txt', '.json', '.log'):
                raise ValueError('Evidence must be a text artifact inside the pilot directory')
            lines = source.read_text().splitlines()
            line = evidence['line']
            if not isinstance(line, int) or not 1 <= line <= len(lines) or not evidence.get('quote') or evidence['quote'] not in lines[line - 1]:
                raise ValueError(f'Evidence quote does not match {source}:{line}')
        for event_id in item.get('event_ids', []):
            if event_id not in valid_ids or event_id in assignments:
                raise ValueError('Mapping contains unknown or multiply assigned kernel events')
            assignments[event_id] = item
    return assignments


def analyze(run, mapping_path=None):
    run = Path(run).resolve()
    trace = run / 'compiled.sqlite'
    trace_hash = digest(trace)
    ranges, kernels, transfers = read_trace(trace)
    assignments = reviewed_assignments(run, mapping_path, trace_hash, {r['event_id'] for r in kernels})
    artifacts = []
    for root in ('compiler_artifacts', 'inductor_cache'):
        for path in sorted((run / root).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.txt', '.json', '.log'):
                artifacts.append(dict(path=str(path.relative_to(run)), sha256=digest(path)))
    # Artifact matches are investigation leads, never attribution proof by themselves.
    candidates = {}
    for artifact in artifacts:
        if Path(artifact['path']).name != 'output_code.py':
            continue
        for line_no, line in enumerate((run / artifact['path']).read_text().splitlines(), 1):
            for kernel in {k['name'] for k in kernels}:
                if kernel != '<unknown>' and kernel in line:
                    candidates.setdefault(kernel, []).append(dict(path=artifact['path'], line=line_no, quote=line.strip()))
    records = []
    for kernel in kernels:
        assignment = assignments.get(kernel['event_id'])
        stages = assignment['stages'] if assignment else []
        kernel.update(category=stages[0] if len(stages) == 1 else 'shared' if stages else 'unattributed',
                      contributing_stages=stages, capture_metadata=assignment,
                      artifact_candidates=candidates.get(kernel['name'], []))
        records.append(kernel)
    baseline = json.loads((run / 'baseline.json').read_text())
    traced = json.loads((run / 'trace.json').read_text())
    for key in ('planner_source_sha256', 'checkpoint_sha256', 'planning', 'compilation', 'seed', 'torch', 'gpu'):
        if baseline.get(key) != traced.get(key):
            raise ValueError(f'Baseline/trace configuration mismatch: {key}')
    rows, cases = [], {}
    for case in ('first_step', 'warm_started'):
        case_kernels = [k for k in kernels if k['case'] == case]
        case_ranges = [r for r in ranges if r['case'] == case]
        expected = len(traced['cases'][case]['samples_ms'])
        if len(case_ranges) != expected or sorted(r['index'] for r in case_ranges) != list(range(expected)):
            raise ValueError(f'{case}: trace decision counts do not match collector')
        total = sum(k['duration_ns'] for k in case_kernels)
        if total <= 0:
            raise ValueError(f'{case}: no measured kernel time')
        categories = {}
        for category in (*STAGES, 'shared', 'unattributed'):
            selected = [k for k in case_kernels if k['category'] == category]
            duration = sum(k['duration_ns'] for k in selected)
            categories[category] = dict(kernel_count=len(selected), duration_ms=duration / 1e6,
                                        gpu_kernel_time_share_pct=100 * duration / total)
            rows.append([case, category, len(selected), f'{duration / 1e6:.3f}', f'{100 * duration / total:.3f}'])
        decisions = []
        for decision in case_ranges:
            selected = [k for k in case_kernels if k['decision'] == decision['index']]
            copies = [t for t in transfers if t['case'] == case and t['decision'] == decision['index']]
            busy = union_ns([(k['start'], k['end']) for k in selected])
            summed = sum(k['duration_ns'] for k in selected)
            device_intervals = [(k['start'], k['end']) for k in selected + copies]
            decisions.append(dict(index=decision['index'], kernel_count=len(selected),
                summed_kernel_ms=summed / 1e6, gpu_kernel_busy_ms=busy / 1e6,
                overlapping_kernel_ms=(summed - busy) / 1e6,
                device_busy_including_transfers_ms=union_ns(device_intervals) / 1e6,
                memcpy_ms=sum(t['duration_ns'] for t in copies) / 1e6,
                memcpy_bytes=sum(t.get('bytes', 0) for t in copies),
                profiled_wall_ms=traced['cases'][case]['samples_ms'][decision['index']],
                categories={category: sum(k['duration_ns'] for k in selected if k['category'] == category) / 1e6
                            for category in categories}))
        exclusive = sum(categories[s]['duration_ms'] for s in STAGES)
        shared = categories['shared']['duration_ms']
        cases[case] = dict(categories=categories, decisions=decisions,
            exclusive_coverage_pct=exclusive / (total / 1e6) * 100,
            supported_coverage_including_shared_pct=(exclusive + shared) / (total / 1e6) * 100,
            graph_node_kernel_count=sum(bool(k.get('graphNodeId')) for k in case_kernels),
            baseline=baseline['cases'][case], profiled=traced['cases'][case])
    result = dict(kind='compiled_kernel_attribution', trace_sha256=trace_hash, cases=cases,
                  kernel_records=records, transfer_records=transfers, compiler_artifacts=artifacts,
                  attribution_policy='Reviewed source-operation and launch/replay evidence only; no stage assignment from names alone.',
                  recommendation='Inspect capture/replay node identities and compiler capture_metadata. Extend to other checkpoints only after representative stage mappings are reviewed; missing mappings remain unattributed.')
    (run / 'compiled_attribution.json').write_text(json.dumps(result, indent=2) + '\n')
    template = dict(trace_sha256=trace_hash, assignments=[], instructions=__doc__)
    template_path = run / 'mapping_template.json'
    if not template_path.exists():
        template_path.write_text(json.dumps(template, indent=2) + '\n')
    text = ['Compiled GPU kernel-time share (summed kernel durations; not elapsed latency)',
            table(['Case', 'Category', 'Kernels', 'Total kernel ms', 'Share %'], rows), '']
    for case, values in cases.items():
        text.append(f"{case}: exclusive coverage {values['exclusive_coverage_pct']:.3f}%; supported including shared {values['supported_coverage_including_shared_pct']:.3f}%")
        text.append(f"  baseline median {values['baseline']['median_ms']:.3f} ms; profiled median {values['profiled']['median_ms']:.3f} ms")
        text.append(f"  graph-node kernels visible: {values['graph_node_kernel_count']}")
    text.extend(['', result['recommendation'],
                 'Zero for an unmapped stage means no supported attribution, not zero computation.',
                 'Node-level tracing perturbs execution; use the unprofiled baseline for latency.'])
    (run / 'compiled_summary.txt').write_text('\n'.join(text) + '\n')
    print('\n'.join(text))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--mapping', type=Path)
    args = parser.parse_args()
    try:
        analyze(args.run, args.mapping)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f'Attribution unavailable: {error}\n')
