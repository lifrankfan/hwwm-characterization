"""CPU-only checks of energy accounting, planner constraints, and sweep identity."""
import argparse
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from profiling.common import stats, validate_settings
from profiling.power import energy_per_call, integrate_power
from run_planner_sweep import BASELINE, make_jobs, parser, preset_configurations


class EnergyAccountingTests(unittest.TestCase):
    def test_constant_power_block_and_idle_units(self):
        samples = [{"timestamp_monotonic_ns": i * 100_000_000, "power_W": 100}
                   for i in range(101)]
        result = integrate_power(samples, 0, 10_000_000_000)
        self.assertAlmostEqual(result["energy_J"], 1000)
        per_call = energy_per_call(result["energy_J"], 20, result["duration_s"], 50)
        self.assertAlmostEqual(per_call["energy_per_call_J"], 20)
        self.assertAlmostEqual(per_call["above_idle_per_call_J"], 16)

    def test_boundary_interpolation_on_linear_power(self):
        samples = [{"timestamp_monotonic_ns": 0, "power_W": 100},
                   {"timestamp_monotonic_ns": 2_000_000_000, "power_W": 200}]
        result = integrate_power(samples, 500_000_000, 1_500_000_000, max_gap_s=3)
        self.assertAlmostEqual(result["energy_J"], 150)

    def test_missing_boundaries_and_long_gaps_are_not_extrapolated(self):
        samples = [{"timestamp_monotonic_ns": 0, "power_W": 100},
                   {"timestamp_monotonic_ns": 2_000_000_000, "power_W": 200}]
        with self.assertRaisesRegex(ValueError, "bracket"):
            integrate_power(samples, -1, 1_000_000_000)
        with self.assertRaisesRegex(ValueError, "gap"):
            integrate_power(samples, 0, 2_000_000_000)

    def test_negative_dynamic_energy_remains_visible(self):
        result = energy_per_call(100, 110, 1, 10)
        self.assertEqual(result["above_idle_per_call_J"], -1)
        self.assertEqual(result["quality_flag"], "negative_above_idle")
        with self.assertRaises(ValueError):
            energy_per_call(100, 10, 1, 0)


class SweepContractTests(unittest.TestCase):
    def test_nearest_rank_small_sample_tail(self):
        result = stats(range(1, 31))
        self.assertEqual(result["p95"], 29)
        self.assertEqual(result["p99"], 30)
        self.assertEqual(result["median"], 15.5)

    def test_no_compiled_workload_or_silent_candidate_clamping(self):
        validate_settings(BASELINE)
        for bad in [dict(BASELINE, compile=True), dict(BASELINE, compile="false"),
                    dict(BASELINE, num_samples=16, num_pi_trajs=24),
                    dict(BASELINE, num_elites=513), dict(BASELINE, horizon=0)]:
            with self.assertRaises(ValueError):
                validate_settings(bad)

    def test_main_sweeps_and_deduplication(self):
        self.assertEqual(len(preset_configurations("core")), 16)
        all_configs = preset_configurations("all")
        self.assertEqual(len(all_configs), len({tuple(sorted(cfg.items())) for cfg in all_configs}))
        for cfg in all_configs:
            self.assertIs(cfg["compile"], False)
            validate_settings(cfg)

    def test_resume_identity_tracks_precision_and_state_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            checkpoint.write_bytes(b"CPU-only path fixture, not a real checkpoint")
            argv = ["--output", str(Path(tmp) / "out"), "--checkpoint", str(checkpoint),
                    "--input-bank", str(Path(tmp) / "missing.pt"), "--modes", "clean"]
            first = make_jobs(parser().parse_args(argv))[0]
            first_step = make_jobs(parser().parse_args(argv + ["--t0"]))[0]
            tf32 = make_jobs(parser().parse_args(argv + ["--override", "profile_precision=tf32"]))[0]
            self.assertEqual(len({first["job_id"], first_step["job_id"], tf32["job_id"]}), 3)
            with self.assertRaisesRegex(ValueError, "compile=false"):
                make_jobs(parser().parse_args(argv + ["--override", "compile=true"]))
            with self.assertRaisesRegex(ValueError, "capture-stage"):
                make_jobs(parser().parse_args(argv + ["--modes", "ncu"]))

    def test_unexecuted_sweep_jobs_are_visible_to_report(self):
        from profiling.analysis import analyze
        from profiling.common import atomic_json
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "fixture.pt"
            checkpoint.write_bytes(b"path-validation-only")
            study = root / "study"
            args = parser().parse_args(["--output", str(study), "--checkpoint", str(checkpoint),
                                        "--input-bank", str(root / "missing.pt"), "--modes", "clean,memory"])
            jobs = make_jobs(args)
            atomic_json(study / "manifest.json", {"jobs": jobs, "compile": False})
            result = analyze(study, root / "report", no_figures=True)
            self.assertEqual(result["runs"], 2)


if __name__ == "__main__":
    unittest.main()
