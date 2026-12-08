#!/usr/bin/env python3
"""Lay out every measurement harness at the repository root, as in its original branch.

    python3 docs/results/evidence/shared-methodology/environment/materialize.py [--check] [--force]

Copies are byte-identical to the evidence files (verified by git blob hash), so
recorded source hashes match. launcher-paths.patch then replaces personal absolute
paths in Slurm launchers with repository-relative defaults; measurement code is
not patched. Generated paths are ignored by Git. Standard library only.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def blob_hash(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='report differences; write nothing')
    parser.add_argument('--force', action='store_true', help='overwrite locally modified runtime files')
    args = parser.parse_args()
    layout = json.loads((HERE / 'runtime_layout.json').read_text())
    patch = HERE / 'launcher-paths.patch'
    patched = set()
    if patch.exists():
        patched = {line[6:].strip() for line in patch.read_text().splitlines() if line.startswith('+++ b/')}
    written = same = 0
    problems = []
    for entry in layout:
        data = (ROOT / entry['source']).read_bytes()
        if blob_hash(data) != entry['git_blob']:
            problems.append(f"evidence copy changed: {entry['source']}")
            continue
        dest = ROOT / entry['dest']
        if dest.exists():
            current = dest.read_bytes()
            if current == data:
                same += 1
                continue
            if entry['dest'] in patched and not args.force:
                same += 1  # carries launcher-paths.patch; verified below
                continue
            if not args.force:
                problems.append(f"locally modified (use --force): {entry['dest']}")
                continue
        if args.check:
            problems.append(f"missing: {entry['dest']}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if entry['executable']:
            dest.chmod(0o755)
        written += 1
    if patch.exists() and not args.check:
        applied = subprocess.run(['git', 'apply', '--reverse', '--check', str(patch)], cwd=ROOT, capture_output=True).returncode == 0
        if not applied:
            result = subprocess.run(['git', 'apply', str(patch)], cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                problems.append('launcher-paths.patch failed: ' + result.stderr.strip())
    print(f'{written} written, {same} already current, {len(layout)} files in layout')
    if problems:
        print('\n'.join(problems), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
