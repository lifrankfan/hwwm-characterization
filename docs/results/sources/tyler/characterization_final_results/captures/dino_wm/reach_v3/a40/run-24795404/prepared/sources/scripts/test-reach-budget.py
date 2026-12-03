#!/usr/bin/env python3
"""Exercise the launcher using fake Slurm executables; never contact Slurm."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        (self.path / "scripts").mkdir()
        shutil.copy(ROOT / "scripts/submit-reach-pilot.sh", self.path / "scripts/submit-reach-pilot.sh")
        python = self.path / ".venv/dino/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        bin_dir = self.path / "fake-bin"
        bin_dir.mkdir()
        sbatch = bin_dir / "sbatch"
        sbatch.write_text('#!/usr/bin/env python3\nimport json, os, sys\n'
                          'with open(os.environ["FAKE_SLURM_CALLS"], "a") as f:\n'
                          '    f.write(json.dumps(sys.argv[1:])+"\\n")\nprint("12345")\n')
        sbatch.chmod(0o755)
        queue = bin_dir / "squeue"
        queue.write_text('#!/usr/bin/env python3\nimport os, sys\n'
                         'print(os.environ.get("FAKE_SLURM_QUEUE", ""))\n'
                         'sys.exit(int(os.environ.get("FAKE_SLURM_QUEUE_ERROR", "0")))\n')
        queue.chmod(0o755)
        self.calls = self.path / "fake-calls.jsonl"
        self.env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                        FAKE_SLURM_CALLS=str(self.calls))
        self.assertEqual(shutil.which("sbatch", path=self.env["PATH"]), str(sbatch))
        self.assertEqual(shutil.which("squeue", path=self.env["PATH"]), str(queue))

    def tearDown(self):
        self.temp.cleanup()

    def run_launcher(self, *args):
        return subprocess.run(["bash", str(self.path / "scripts/submit-reach-pilot.sh"), *args],
                              env=self.env, capture_output=True, text=True)

    def test_default_is_dry_and_explicit_submit_is_one_gpu_five_minutes(self):
        dry = self.run_launcher()
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertFalse(self.calls.exists())
        submitted = self.run_launcher("--submit")
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertIn("--gpus-per-node=1", calls[0])
        self.assertIn("--time=00:05:00", calls[0])
        self.assertIn("--partition=gpuA100x4", calls[0])
        record = json.loads((self.path / "outputs/reach-v3-pilot-v1/submissions.jsonl").read_text())
        self.assertEqual(record["job_id"], "12345")
        self.assertAlmostEqual(record["nominal_gpu_hour_cap"], 5/60)

    def test_duplicate_and_queue_error_both_prevent_submission(self):
        self.env["FAKE_SLURM_QUEUE"] = "reach-pilot"
        self.assertNotEqual(self.run_launcher("--submit").returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env["FAKE_SLURM_QUEUE"] = ""
        self.env["FAKE_SLURM_QUEUE_ERROR"] = "1"
        self.assertNotEqual(self.run_launcher("--submit").returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_continuation_has_ten_minute_single_submission_cap(self):
        launcher = self.path / 'scripts/submit-reach-continuation.sh'
        shutil.copy(ROOT / 'scripts/submit-reach-continuation.sh', launcher)
        def run(*args):
            return subprocess.run(['bash', str(launcher), *args], env=self.env, capture_output=True, text=True)
        self.assertEqual(run().returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env['FAKE_SLURM_QUEUE_ERROR'] = '1'
        self.assertNotEqual(run('--submit').returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env['FAKE_SLURM_QUEUE_ERROR'] = '0'
        for name in ('reach-pilot', 'reach-continue'):
            self.env['FAKE_SLURM_QUEUE'] = name
            self.assertNotEqual(run('--submit').returncode, 0)
            self.assertFalse(self.calls.exists())
        self.env['FAKE_SLURM_QUEUE'] = ''
        submitted = run('--submit')
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        self.assertNotEqual(run('--submit').returncode, 0)
        calls = [json.loads(x) for x in self.calls.read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertIn('--gpus-per-node=1', calls[0])
        self.assertIn('--time=00:10:00', calls[0])
        record = json.loads((self.path / 'outputs/reach-v3-continuation-v1/submissions.jsonl').read_text())
        self.assertEqual(record['requested_wall_minutes'], 10)
        self.assertAlmostEqual(record['nominal_gpu_hour_cap'], 1/6)

    def test_report_excludes_time_limited_trials_from_controller_comparison(self):
        report = self.path / 'scripts/report-reach-continuation.py'
        shutil.copy(ROOT / 'scripts/report-reach-continuation.py', report)
        out = self.path / 'outputs/reach-v3-continuation-v1'
        out.mkdir(parents=True)
        (out / 'submissions.jsonl').write_text(json.dumps({'job_id': '12345'}) + '\n')
        def write(name, value):
            (out / name).write_text(json.dumps(value))
        write('closed-loop-eval.json', {
            'gpu_name': 'test_gpu', 'torch_version': 'test', 'complete_evaluation': False,
            'workload': {'max_steps': 100, 'samples': 16, 'iterations': 2, 'future_horizon': 5},
            'episodes': [{'seed': 1, 'success': False, 'time_limited': False, 'timings': {'stages': {}}},
                         {'seed': 2, 'success': True, 'time_limited': True, 'timings': {'stages': {}}}]})
        for name, success in [('expert', True), ('random', False)]:
            write(name + '-baseline.json', {'max_steps': 100,
                  'episodes': [{'seed': seed, 'success': success} for seed in (1, 2)]})
        sacct = self.path / 'fake-bin/sacct'
        sacct.write_text('#!/usr/bin/env python3\n'
                         'print("JobID|JobName|Partition|State|ExitCode|Elapsed|ElapsedRaw|AllocTRES")\n'
                         'print("12345|reach-continue|gpuA40x4|COMPLETED|0:0|00:06:00|360|cpu=4,gres/gpu=1")\n')
        sacct.chmod(0o755)
        result = subprocess.run([sys.executable, str(report)], env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        completion = json.loads((out / 'completion.json').read_text())
        comparison = completion['matched_controller_results']
        self.assertEqual(comparison['dino_wm'], {'successes': 0, 'episodes': 1})
        self.assertEqual(comparison['expert'], {'successes': 1, 'episodes': 1})
        self.assertAlmostEqual(completion['allocated_gpu_hours_so_far'], .1)
        self.assertTrue(completion['terminal'])

    def test_goalcheck_counts_previous_elapsed_time_against_same_allowance(self):
        launcher = self.path / 'scripts/submit-reach-goalcheck.py'
        shutil.copy(ROOT / 'scripts/submit-reach-goalcheck.py', launcher)
        out = self.path / 'outputs/reach-v3-continuation-v1'
        out.mkdir(parents=True)
        (out / 'submissions.jsonl').write_text(json.dumps({'job_id': '22222'}) + '\n')
        sacct = self.path / 'fake-bin/sacct'
        sacct.write_text('#!/usr/bin/env python3\nimport os\n'
                        'print("JobID|State|ElapsedRaw|AllocTRES")\n'
                        'print("22222|"+os.environ.get("FAKE_PRIOR_STATE","COMPLETED")+"|"+os.environ.get("FAKE_PRIOR_SECONDS","467")+"|cpu=4,gres/gpu=1")\n')
        sacct.chmod(0o755)
        def run(*args):
            return subprocess.run([sys.executable, str(launcher), *args], env=self.env, capture_output=True, text=True)
        self.assertEqual(run().returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env['FAKE_PRIOR_SECONDS'] = '481'
        self.assertNotEqual(run('--submit').returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env['FAKE_PRIOR_SECONDS'] = '467'
        self.env['FAKE_PRIOR_STATE'] = 'RUNNING'
        self.assertNotEqual(run('--submit').returncode, 0)
        self.assertFalse(self.calls.exists())
        self.env['FAKE_PRIOR_STATE'] = 'COMPLETED'
        result = run('--submit')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(run('--submit').returncode, 0)
        calls = [json.loads(x) for x in self.calls.read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertIn('--gpus-per-node=1', calls[0])
        self.assertIn('--time=00:02:00', calls[0])
        receipt = json.loads((out / 'goalcheck/submissions.jsonl').read_text())
        self.assertEqual(receipt['combined_gpu_seconds_upper_bound'], 587)


if __name__ == "__main__":
    unittest.main()
