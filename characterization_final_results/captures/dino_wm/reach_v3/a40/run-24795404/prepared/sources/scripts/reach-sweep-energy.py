#!/usr/bin/env python3
"""CPU-only integration of UTC nvidia-smi power over completed measured calls."""
import argparse
import bisect
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


def integrate(samples, start, end):
    times = [t for t, _ in samples]
    if len(times) < 2 or start < times[0] or end > times[-1] or end <= start:
        raise ValueError('Telemetry does not cover the call')
    def value(t):
        i = min(bisect.bisect_right(times, t) - 1, len(times) - 2)
        a, x = samples[i]
        b, y = samples[i + 1]
        return x + (y - x) * (t - a) / (b - a)
    interior = [(t, p) for t, p in samples if start < t < end]
    window = [(start, value(start)), *interior, (end, value(end))]
    # Reject incomplete telemetry rather than interpolate across long gaps.
    left = max(0, bisect.bisect_right(times, start) - 1)
    right = bisect.bisect_left(times, end)
    if any(times[i + 1] - times[i] > 1 for i in range(left, right)):
        raise ValueError('Telemetry gap exceeds one second')
    return sum((b - a) * (x + y) / 2 for (a, x), (b, y) in zip(window, window[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('power', type=Path)
    args = parser.parse_args()
    samples = {}
    with args.power.open() as stream:
        for row in csv.reader(stream):
            try:
                t = datetime.strptime(row[0].strip(), '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
                samples[t] = float(row[1])
            except (ValueError, IndexError):
                continue
    samples = sorted(samples.items())
    records = []
    for line in args.results.read_text().splitlines():
        try:
            call = json.loads(line)
        except json.JSONDecodeError:
            continue
        if call.get('kind') != 'call' or call.get('phase') != 'measured':
            continue
        start, end = call['start_unix_ns'] / 1e9, call['end_unix_ns'] / 1e9
        result = dict(cell=call['point']['cell'], repeat=call['repeat'])
        try:
            joules = integrate(samples, start, end)
            result.update(joules=joules, mean_watts=joules / (end - start), seconds=end - start)
        except ValueError as error:
            result['unavailable'] = str(error)
        records.append(result)
    print(json.dumps(dict(scope='whole-device energy during measured calls; no idle subtraction', calls=records), indent=2))


if __name__ == '__main__':
    main()
