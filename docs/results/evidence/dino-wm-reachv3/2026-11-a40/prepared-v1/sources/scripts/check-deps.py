#!/usr/bin/env python3
"""Check dependencies, allowing Decord's mislabeled wheel tag after importing it."""
import subprocess
import sys
result = subprocess.run([sys.executable, '-m', 'pip', 'check'], text=True, capture_output=True)
lines = result.stdout.splitlines()
known = 'decord 0.6.0 is not supported on this platform'
if result.returncode and lines == [known] and not result.stderr:
    # The published py3-none-manylinux2010 wheel embeds a cp36-cp36m WHEEL tag.
    # Actual imports/video decoding are checked separately; do not ignore other errors.
    import decord
    assert decord.__version__ == '0.6.0'
    print('Decord 0.6.0 imports; its upstream wheel contains an incorrect Python 3.6 metadata tag.')
else:
    print(result.stdout, end='')
    print(result.stderr, end='', file=sys.stderr)
    raise SystemExit(result.returncode)
