"""CPU-only command-generation checks; never invoke Nsight or CUDA."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from profiling.profilers import build_profiler_command, ProfilerUnavailable


def discovery(tool, output_dir):
    return {"executable": "/mock/" + tool,
            "help": {"stdout": "--capture-range --capture-range-end --sample --cpuctxsw cublas cudnn --profile-from-start --nvtx-include --launch-count --kernel-name --replay-mode --cache-control --clock-control", "stderr": ""},
            "sections": {"stdout": "SpeedOfLight SpeedOfLight_RooflineChart Occupancy MemoryWorkloadAnalysis ComputeWorkloadAnalysis WarpStateStats", "stderr": ""}}


class ProfilerCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    @patch("profiling.profilers.discover_profiler", side_effect=discovery)
    def test_ncu_is_gated_filtered_and_bounded(self, discovery_mock):
        command = build_profiler_command("ncu", ["python", "profile_planner.py", "compile=false"], self.output,
            {"capture_stage": "rollout_dynamics", "ncu_launch_count": 23, "ncu_kernel_regex": "gemm"})
        self.assertEqual(command[command.index("--profile-from-start") + 1], "off")
        self.assertEqual(command[command.index("--launch-count") + 1], "23")
        self.assertEqual(command[command.index("--nvtx-include") + 1], "tdmpc2.stage.rollout_dynamics/")
        self.assertEqual(command[command.index("--kernel-name") + 1], "regex:gemm")
        self.assertEqual(command.count("+profile_profiler_child=true"), 1)
        self.assertTrue((self.output / "profiler_setup.json").is_file())

    @patch("profiling.profilers.discover_profiler", side_effect=discovery)
    def test_ncu_requires_stage(self, discovery_mock):
        with self.assertRaisesRegex(ValueError, "capture_stage"):
            build_profiler_command("ncu", ["python", "profile_planner.py", "compile=false"], self.output, {})

    @patch("profiling.profilers.discover_profiler", side_effect=discovery)
    def test_nsys_excludes_initialization_and_cpu_sampling_permissions(self, discovery_mock):
        command = build_profiler_command("nsys", ["python", "profile_planner.py", "compile=false",
            "+profile_profiler_child=false"], self.output, {})
        self.assertIn("--capture-range=cudaProfilerApi", command)
        self.assertIn("--sample=none", command)
        self.assertNotIn("+profile_profiler_child=false", command)
        self.assertEqual(command.count("+profile_profiler_child=true"), 1)

    def test_compile_guard_precedes_discovery(self):
        with patch("profiling.profilers.discover_profiler") as discover:
            with self.assertRaisesRegex(ValueError, "compile=false"):
                build_profiler_command("nsys", ["python", "script.py", "compile=true"], self.output, {})
            discover.assert_not_called()

    @patch("profiling.profilers.discover_profiler")
    def test_missing_gate_is_unavailable(self, discover):
        discover.return_value = {"executable": "/mock/nsys", "help": {"stdout": "old unsupported options", "stderr": ""}}
        with self.assertRaises(ProfilerUnavailable):
            build_profiler_command("nsys", ["python", "script.py", "compile=false"], self.output, {})


if __name__ == "__main__":
    unittest.main()
