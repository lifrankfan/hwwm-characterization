#!/usr/bin/env python3
"""CPU-only consistency checks for the published characterization audit."""
import csv
import hashlib
import importlib.util
import json
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'reach_results'
if not PACKAGE.exists():
    PACKAGE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('audit', Path(__file__).with_name('audit-reach-results.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

def rows(name):
    with (PACKAGE / 'tables' / name).open() as f:
        return list(csv.DictReader(f))

class AuditChecks(unittest.TestCase):
    def test_convolution_precedes_gemm_substring(self):
        self.assertEqual(audit.family('implicit_convolve_sgemm'), 'Convolution')
        self.assertEqual(audit.family('ampere_sgemm_128x64_nn'), 'GEMM')

    def test_useful_work_and_repetition(self):
        totals = defaultdict(int)
        for row in rows('analytic-matmul-work.csv'):
            expected = 2
            for key in ('M_gemm', 'N_gemm', 'K_gemm', 'batch', 'baseline_count'):
                expected *= int(row[key])
            self.assertEqual(int(row['baseline_analytic_matmul_FLOPs']), expected)
            repeat = 1 if row['stage'] == 'Encode goal' else 10
            self.assertEqual(int(row['baseline_count']), repeat * int(row['census_calls']))
            totals[row['stage']] += expected
        self.assertEqual(totals['Predict candidate futures'], 477739745280000)
        self.assertEqual(totals['Encode goal'], 9081391104)

    def test_stage_coverage_does_not_claim_global_coverage(self):
        coverage = {r['stage']: r for r in rows('per-stage-kernel-coverage.csv')}
        self.assertLess(float(coverage['Encode candidate histories']['global_top8_stage_time_share']), .95)
        self.assertGreater(float(coverage['Predict candidate futures']['global_top8_stage_time_share']), .95)

    def test_single_observation_has_no_tail_claim(self):
        for r in rows('summary.csv'):
            if int(r['measured_calls']) == 1:
                self.assertEqual(r['p95_seconds'], '')
                self.assertIn('diagnostic', r['measurement_context'])

    def test_inventory_checksums(self):
        for line in (PACKAGE / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            self.assertEqual(hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest(), digest, name)
        inventory = json.loads((PACKAGE / 'metadata/export-manifest.json').read_text())
        for item in inventory['artifacts']:
            self.assertEqual(audit.sha(PACKAGE / item['path']), item['packaged_sha256'], item['path'])

if __name__ == '__main__':
    unittest.main()
