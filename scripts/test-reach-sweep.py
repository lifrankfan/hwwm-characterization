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
    def test_unique_valid_one_axis_points(self):
        points = sweep.points()
        self.assertEqual(len(points), 15)
        self.assertEqual(len({tuple(p[k] for k in sweep.BASE) for p in points}), 15)
        self.assertEqual(points, sweep.points())
        for point in points:
            self.assertLessEqual(sum(point[k] != v for k, v in sweep.BASE.items()), 1)
            self.assertTrue(2 <= point['topk'] <= point['samples'])

    def test_default_is_offline(self):
        result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['points']), 15)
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
