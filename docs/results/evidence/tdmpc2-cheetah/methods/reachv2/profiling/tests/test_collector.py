"""CPU-only contracts for the clean boundary, fixtures, and safe output paths."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import profile_planner
from profiling import collector
from profiling.common import file_sha256
from profiling.runtime import ARCHITECTURE_FIELDS, validate_fixture_metadata


class FixtureContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"CPU unit fixture, not a model")
        self.bank = self.root / "bank.pt"
        self.bank.write_bytes(b"CPU unit fixture, not a real bank")
        values = {key: 5 for key in ARCHITECTURE_FIELDS}
        values.update(task="cheetah-run", obs="state", checkpoint=str(checkpoint))
        self.cfg = SimpleNamespace(**values)
        self.meta = {"schema_version": 1, "input_kind": "real_environment_trajectory",
                     "task": "cheetah-run", "obs": "state", "checkpoint_sha256": file_sha256(checkpoint),
                     "file_sha256": file_sha256(self.bank), "architecture": {k: getattr(self.cfg, k) for k in ARCHITECTURE_FIELDS},
                     "environment": {"action_dim": 4, "episode_length": 100, "obs_shape": {"state": [39]}},
                     "observation_shape": [39], "observation_dtype": "torch.float32", "count": 8}

    def tearDown(self):
        self.temp.cleanup()

    def test_compatible_fixture_dimensions_and_planner_sweep(self):
        self.cfg.horizon, self.cfg.num_samples = 10, 1024
        dims = validate_fixture_metadata(self.meta, self.cfg, self.bank)
        self.assertEqual(dims["action_dim"], 4)

    def test_modified_fixture_rejected(self):
        self.bank.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_fixture_metadata(self.meta, self.cfg, self.bank)

    def test_checkpoint_identity_is_enforced(self):
        self.meta["checkpoint_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            validate_fixture_metadata(self.meta, self.cfg, self.bank)

    def test_synthetic_fixture_cannot_masquerade_as_real(self):
        self.meta["input_kind"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "real_environment"):
            validate_fixture_metadata(self.meta, self.cfg, self.bank)


class OutputSafetyTests(unittest.TestCase):
    def test_empty_output_allowed_but_existing_results_protected(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            profile_planner._prepare_output(path, {})
            (path / "summary.json").write_text('{"status":"complete"}')
            with self.assertRaises(FileExistsError):
                profile_planner._prepare_output(path, {})
            self.assertEqual(json.loads((path / "summary.json").read_text())["status"], "complete")

    def test_compiled_override_rejected_before_runtime_build(self):
        cfg = {"compile": True, "task": "cheetah-run", "horizon": 3, "iterations": 6,
               "num_samples": 512, "num_elites": 64, "num_pi_trajs": 24}
        with patch.object(profile_planner, "build_runtime") as build:
            self.assertEqual(profile_planner.execute(cfg), 1)
            build.assert_not_called()


class CleanBoundaryTests(unittest.TestCase):
    def test_original_call_is_between_synchronizations_and_no_events(self):
        events = []

        class Tensor:
            pass

        class FakeTorch:
            @staticmethod
            def isfinite(value):
                return SimpleNamespace(all=lambda: True)

        fake = FakeTorch()
        fake.Tensor = Tensor
        fake.cuda = SimpleNamespace(synchronize=lambda: events.append("sync"),
                                    Event=lambda **kw: self.fail("Events must be absent from clean pass"))
        ticks = iter(range(1000, 100000, 1000))

        def clock():
            events.append("clock")
            return next(ticks)

        def original_call(index):
            events.append("original_act")
            return Tensor()

        with tempfile.TemporaryDirectory() as name:
            ctx = SimpleNamespace(output_dir=Path(name), observations=[1, 2], metadata={"run_id": "test", "config_id": "test"},
                                  options={"measured_calls": 3, "event_timing": False, "t0": False, "eval_mode": True},
                                  reset_measurement_state=lambda: events.append("reset_outside_timing"), call=original_call)
            with patch.dict(sys.modules, {"torch": fake}), patch.object(collector.time, "perf_counter_ns", clock):
                report = collector.run_clean(ctx)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["decision_wall_ms"]["count"], 3)
            for i, event in enumerate(events):
                if event == "original_act":
                    self.assertEqual(events[i-2:i+3], ["sync", "clock", "original_act", "sync", "clock"])
            self.assertTrue((Path(name) / "calls.csv").is_file())
            self.assertFalse((Path(name) / "cuda_event_calls.csv").exists())


if __name__ == "__main__":
    unittest.main()
