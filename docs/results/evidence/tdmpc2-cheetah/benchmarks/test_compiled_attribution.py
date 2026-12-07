import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from analyze_compiled_attribution import analyze, digest, union_ns


class AttributionTest(unittest.TestCase):
    def fixture(self, root):
        with sqlite3.connect(root / 'compiled.sqlite') as db:
            db.executescript('''
                CREATE TABLE StringIds (id INTEGER, value TEXT);
                CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, demangledName INTEGER, graphNodeId INTEGER, deviceId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER);
                INSERT INTO StringIds VALUES (1, 'generic_gemm');
                INSERT INTO NVTX_EVENTS VALUES (0, 100, 'pilot:decision:first_step:0');
                INSERT INTO NVTX_EVENTS VALUES (200, 300, 'pilot:decision:warm_started:0');
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10, 40, 1, 11, 0);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (30, 50, 1, 12, 0);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (210, 240, 1, 11, 0);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (230, 250, 1, 12, 0);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (400, 500, 1, 13, 0);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (60, 70, 16);
            ''')
        metric = dict(samples_ms=[.1], median_ms=.1, p95_ms=.1)
        latency = dict(cases={'first_step': metric, 'warm_started': metric})
        for phase in ('baseline', 'trace'):
            (root / (phase + '.json')).write_text(json.dumps(latency))

    def test_unmapped_and_reviewed_shared(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                report = analyze(root)
            self.assertEqual(len(report['kernel_records']), 4)
            for case in report['cases'].values():
                self.assertEqual(case['categories']['unattributed']['gpu_kernel_time_share_pct'], 100.)
                decision = case['decisions'][0]
                self.assertAlmostEqual(decision['gpu_kernel_busy_ms'], 40 / 1e6)
                self.assertAlmostEqual(decision['overlapping_kernel_ms'], 10 / 1e6)
            (root / 'evidence.txt').write_text('Reviewed node 11 source operations and replay correlation\n')
            mapping = dict(trace_sha256=digest(root / 'compiled.sqlite'), assignments=[dict(
                event_ids=[1, 3], stages=['encode_observation', 'prepare_proposals'],
                rationale='Synthetic test with mixed capture_metadata',
                evidence=[dict(path='evidence.txt', line=1, quote='Reviewed node 11')])])
            (root / 'mapping.json').write_text(json.dumps(mapping))
            with contextlib.redirect_stdout(io.StringIO()):
                report = analyze(root, root / 'mapping.json')
            for case in report['cases'].values():
                self.assertEqual(case['categories']['shared']['gpu_kernel_time_share_pct'], 60.)
                self.assertEqual(sum(c['gpu_kernel_time_share_pct'] for c in case['categories'].values()), 100.)
            mapping['assignments'].append(mapping['assignments'][0])
            (root / 'mapping.json').write_text(json.dumps(mapping))
            with self.assertRaisesRegex(ValueError, 'multiply assigned'):
                analyze(root, root / 'mapping.json')

    def test_union(self):
        self.assertEqual(union_ns([(10, 40), (30, 50), (60, 70)]), 50)


if __name__ == '__main__':
    unittest.main()
