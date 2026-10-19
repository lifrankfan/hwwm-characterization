#!/usr/bin/env python3
"""CPU-only tests: never load torch or contact Slurm."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name('reach-sweep.py')
spec = importlib.util.spec_from_file_location('sweep', SCRIPT)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


class SweepTests(unittest.TestCase):
    def test_unique_valid_grid_points(self):
        points = sweep.points()
        self.assertEqual(len(points), 9)
        self.assertEqual(len({tuple(p[k] for k in sweep.BASE) for p in points}), 9)
        self.assertEqual(points, sweep.points())
        self.assertEqual({(p['samples'], p['iterations']) for p in points},
                         {(n, k) for n in (100, 300, 600) for k in (5, 10, 30)})
        self.assertEqual(sweep.points(8), [points[8]])
        for point in points:
            self.assertEqual(point['horizon'], 5)
            self.assertEqual(point['topk'], 30)
            self.assertTrue(2 <= point['topk'] <= point['samples'])

    def test_default_is_offline(self):
        result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['points']), 9)
        self.assertNotIn('torch', sys.modules)

    def test_guards_fail_before_torch_import(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                sweep.gpu_guard(False)
            with self.assertRaises(ValueError):
                sweep.gpu_guard(True)
        result = subprocess.run([sys.executable, str(SCRIPT), 'run'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires --allow-gpu', result.stderr)
        shell = subprocess.run(['bash', str(SCRIPT.with_name('reach-sweep-job.sh'))], capture_output=True, text=True)
        self.assertEqual(shell.returncode, 2)
        full = subprocess.run(['bash', str(SCRIPT.with_name('reach-sweep-full-job.sh'))], capture_output=True, text=True)
        self.assertEqual(full.returncode, 2)

    def test_estimate_is_offline_and_counts_all_calls(self):
        result = subprocess.run([sys.executable, str(SCRIPT), 'estimate'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        estimate = json.loads(result.stdout)
        self.assertEqual(estimate['calls_per_cell'], 34)
        self.assertAlmostEqual(estimate['reach_linear_gpu_hours'], 7.7296875)

    def test_energy_interpolation_and_missing_coverage(self):
        spec = importlib.util.spec_from_file_location('energy', SCRIPT.with_name('reach-sweep-energy.py'))
        energy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(energy)
        self.assertAlmostEqual(energy.integrate([(0, 100), (1, 200)], .25, .75), 75)
        with self.assertRaises(ValueError):
            energy.integrate([(0, 100), (2, 100)], .5, 1.5)
        with self.assertRaises(ValueError):
            energy.integrate([(0, 100), (1, 100)], 0, 2)

    def test_report_survives_partial_last_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.jsonl'
            path.write_text(json.dumps(dict(kind='result', point=dict(axis='baseline', **sweep.BASE),
                                            median_seconds=.5)) + '\n{"kind":')
            result = subprocess.run([sys.executable, str(SCRIPT), 'report', '--output', str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('baseline,5,300,10,30,0.5', result.stdout)


if __name__ == '__main__':
    unittest.main()
