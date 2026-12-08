#!/usr/bin/env python3
"""Regenerate runtime_layout.json: original branch path -> byte-identical evidence copy.

Maintainer tool; needs git and the measurement branches (git fetch origin).
Each harness file is located in docs/results/evidence by git blob hash, so the
materialized runtime tree is exactly the code that produced the retained data.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
EVIDENCE = 'docs/results/evidence/'
# (branch, original paths, measurement commit recorded in REFERENCES.md)
SOURCES = [
    ('architecture-lifan3', 'e12530b8f3f6', ['benchmarks', 'setup', 'SETUP.md']),
    ('tdmpc2-profiling-cyz4', '2422de32c970', ['benchmarks/tdmpc2', 'profiling/tdmpc2/cheetah/reachv2',
                                              'results/tdmpc2/cheetah/2026-11-18-cheetah-run/inputs']),
    ('tdmpc2-profiling-mjbove2', 'efa8f587858c', ['profiling/tdmpc2/reachv2']),
    ('tyler', '493d52839c0f', ['experiments', 'scripts', 'environments', 'patches']),
    ('vpal2', '985daccdb1fc', ['profiling', 'results/a40_2026-12/ncu/scripts', 'results/a40_2026-12/energy/scripts']),
]
# Prefer canonical method copies over per-run captured snapshots.
PREFERRED = ('/methods/', 'measurement-harness/', 'shared-methodology/environment/', 'component-profiling/',
             '/benchmarks/', 'energy/scripts/', 'ncu/scripts/', '/inputs/')


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def main():
    blobs = {}
    for line in git('ls-files', '-s', EVIDENCE).splitlines():
        meta, path = line.split('\t', 1)
        blobs.setdefault(meta.split()[1], []).append(path)
    entries, missing, seen = [], [], {}
    for branch, commit, paths in SOURCES:
        ref = git('rev-parse', commit).strip()
        for line in git('ls-tree', '-r', ref, '--', *paths).splitlines():
            meta, dest = line.split('\t', 1)
            mode, _, blob = meta.split()
            if '/__pycache__/' in dest or dest.endswith('.pyc'):
                continue
            candidates = sorted(blobs.get(blob, []), key=lambda p: (not any(k in p for k in PREFERRED),
                                                                    '/source' in p or '/captures/' in p, len(p)))
            if not candidates:
                missing.append(f'{branch}:{dest}')
                continue
            if dest in seen and seen[dest] != blob:
                raise SystemExit(f'conflicting destination {dest} from {branch}')
            seen[dest] = blob
            entries.append(dict(dest=dest, source=candidates[0], git_blob=blob,
                                executable=mode == '100755', origin=f'{branch}@{commit}:{dest}'))
    if missing:
        raise SystemExit('harness files absent from evidence:\n  ' + '\n  '.join(missing))
    unique = {e['dest']: e for e in entries}
    out = Path(__file__).with_name('runtime_layout.json')
    out.write_text(json.dumps(sorted(unique.values(), key=lambda e: e['dest']), indent=1) + '\n')
    print(f'{len(unique)} files -> {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
