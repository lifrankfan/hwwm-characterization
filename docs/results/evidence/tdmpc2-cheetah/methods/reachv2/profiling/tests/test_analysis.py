"""Manually checkable CPU fixtures, never published as measured GPU results."""
import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from profiling.analysis import (
    aggregate_roofline, analyze, import_ncu, import_nsys, load_run,
    roofline_point, scalar_metric_template, select_kernels, stage_statistics,
    validate_eager, write_csv, write_json,
)


class AnalysisTests(unittest.TestCase):
    def test_sum_within_call_before_median_and_ignore_parent(self):
        # Independent medians would give 2; actual call totals have median 101.
        rows = []
        for call, durations in enumerate(((1, 100), (100, 1), (1, 1))):
            for stage, duration in zip(("reward", "dynamics"), durations):
                rows.append(dict(call_id=call, stage_id=stage, group_id="rollout_and_score", cuda_ms=duration, is_leaf=True))
            rows.append(dict(call_id=call, stage_id="parent", group_id="rollout_and_score", cuda_ms=500, is_leaf=False))
        result = stage_statistics(rows)
        self.assertEqual(result["groups"]["rollout_and_score"]["median"], 101)
        self.assertEqual(result["groups"]["rollout_and_score"]["mean_share_pct"], 100)
        self.assertIsNone(result["groups"]["encode_observation"]["median"])

    def test_missing_stage_invalidates_that_call_not_zero(self):
        rows = [dict(call_id=0, stage_id="reward", group_id="rollout_and_score", cuda_ms=3),
                dict(call_id=0, stage_id="dynamics", group_id="rollout_and_score", cuda_ms=""),
                dict(call_id=1, stage_id="reward", group_id="rollout_and_score", cuda_ms=5)]
        result = stage_statistics(rows)["groups"]["rollout_and_score"]
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["median"], 5)
        self.assertEqual(result["missing_or_invalid_calls"], 1)

    def test_manual_roofline_and_zero_missing_counters(self):
        point = roofline_point(600, 200, 2e-6)
        self.assertEqual(point["arithmetic_intensity_flop_byte"], 3)
        self.assertEqual(point["achieved_flop_s"], 300e6)
        self.assertEqual(point["achieved_dram_byte_s"], 100e6)
        for triple in ((600, 0, 2e-6), (None, 200, 2e-6), (600, 200, 0)):
            self.assertEqual(roofline_point(*triple)["status"], "unavailable")
        self.assertEqual(roofline_point(0, 200, 2e-6)["achieved_flop_s"], 0)

    def test_weighted_work_not_average_intensity_and_mixed_paths(self):
        def point(path, match, f, b, t):
            return dict(config_id="cfg", group_id="rollout_and_score", stage_id="rollout_dynamics",
                        precision="strict_fp32", arithmetic_path=path, matching_key=match, kernel_name=match,
                        compile=False, **roofline_point(f, b, t))
        points = [point("scalar_fp32", "a", 100, 100, 1), point("scalar_fp32", "b", 900, 300, 3),
                  point("tensor_tf32", "c", 1000, 100, 1)]
        kernels = [dict(config_id="cfg", group_id="rollout_and_score", stage_id="rollout_dynamics", precision="strict_fp32",
                        kernel_name=key, matching_key=key, occurrences=count, total_time_ns=time)
                   for key, count, time in (("a", 2, 2), ("b", 1, 3), ("c", 1, 1), ("unprofiled", 1, 4))]
        result = aggregate_roofline(points, kernels)
        self.assertEqual(len(result), 2)
        scalar = next(row for row in result if row["arithmetic_path"] == "scalar_fp32")
        self.assertEqual(scalar["flops"], 1100)
        self.assertEqual(scalar["dram_bytes"], 500)
        self.assertAlmostEqual(scalar["arithmetic_intensity_flop_byte"], 2.2)
        self.assertEqual(scalar["achieved_flop_s"], 220)
        self.assertEqual(scalar["gpu_time_coverage"], .5)
        self.assertIn("estimate", scalar["aggregation"])

    def test_ncu_fma_units_and_missing_tensor_conversion(self):
        spec = scalar_metric_template()
        rows = []
        values = [(spec["flop_metrics"][0]["metric"], "inst", "10"),
                  (spec["flop_metrics"][1]["metric"], "inst", "20"),
                  (spec["flop_metrics"][2]["metric"], "inst", "30"),
                  ("dram__bytes_read.sum", "byte", "60"), ("dram__bytes_write.sum", "byte", "30"),
                  ("gpu__time_duration.sum", "usecond", "3")]
        for metric, unit, value in values:
            rows.append({"ID": "0", "Kernel Name": "gemm", "Metric Name": metric, "Metric Unit": unit, "Metric Value": value})
        mapping = {"compile": False, "instances": {"0": {"stage_id": "rollout_dynamics", "matching_key": "a"}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            write_csv(path, rows)
            point = import_ncu(path, spec, mapping)[0]
            self.assertEqual(point["flops"], 90)
            self.assertEqual(point["arithmetic_intensity_flop_byte"], 1)
            self.assertAlmostEqual(point["achieved_flop_s"], 30e6)
            spec["flop_metrics"][2]["coefficient"] = 1
            invalid = import_ncu(path, spec, mapping)[0]
            self.assertEqual(invalid["status"], "unavailable")
            self.assertIsNone(invalid["flops"])
            self.assertIn("FMA", invalid["reason"])
            spec = scalar_metric_template()
            spec["arithmetic_path"] = "tensor_tf32"
            point = import_ncu(path, spec, mapping)[0]
            self.assertEqual(point["status"], "unavailable")
            self.assertIsNone(point["flops"])

    def test_selection_bound_reports_unmet_coverage_and_shape_distinction(self):
        rows = [dict(kernel_name="same", shape_id=str(i), stage_id="rollout_dynamics", duration_ns=time)
                for i, time in enumerate((80, 10, 10))]
        selection = select_kernels(rows, max_groups=1)
        self.assertEqual(len(selection["ranked"]), 3)
        self.assertEqual(selection["achieved_time_coverage"], .8)
        self.assertFalse(selection["target_met"])

    def test_nsys_uses_launch_correlation_not_gpu_inside_cpu_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.sqlite"
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE StringIds (id INTEGER,value TEXT)")
                db.execute("INSERT INTO StringIds VALUES (1,'gemm')")
                db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER)")
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (12,14,7,99)")
                db.execute("CREATE TABLE NVTX_EVENTS (start INTEGER,end INTEGER,globalTid INTEGER,text TEXT)")
                db.execute("INSERT INTO NVTX_EVENTS VALUES (10,20,7,'tdmpc2.stage.rollout_dynamics')")
                db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER,end INTEGER,correlationId INTEGER,demangledName INTEGER)")
                # GPU executes long after host leaf closes; correlation still valid.
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (100,120,99,1)")
                # Timestamp happens inside CPU range, but no launch correlation.
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (13,15,88,1)")
            rows = import_nsys(path, {"compile": False, "config_id": "cfg"})
            self.assertEqual(rows[0]["stage_id"], "rollout_dynamics")
            self.assertEqual(rows[1]["stage_id"], "unattributed")

    def test_compiled_and_unknown_execution_are_rejected(self):
        for metadata in ({"compile": True}, {"configuration": {"compile": True}}, {},
                         {"compile": False, "configuration": {"compile": True}}):
            with self.assertRaises(ValueError):
                validate_eager(metadata)
        validate_eager({"compile": False})

    def test_failed_and_pending_runs_survive_empty_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            for name, status in (("oom", "oom"), ("pending", "pending"), ("compiled", "complete")):
                write_json(root / name / "metadata.json", {"compile": name == "compiled", "mode": "clean"})
                write_json(root / name / "summary.json", {"status": status, "reason": name})
            result = analyze(root, Path(directory) / "report", no_figures=True)
            self.assertEqual(result["figures"], 0)
            summary = json.loads((Path(directory) / "report" / "analysis_summary.json").read_text())
            self.assertEqual({r["status"] for r in summary["runs"]}, {"oom", "pending", "excluded"})
            self.assertTrue(all(r["median_ms"] is None for r in summary["runs"]))
            self.assertEqual(summary["roofline_status"], "unavailable")

    def test_mixed_first_and_subsequent_calls_are_never_pooled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_json(path / "metadata.json", {"compile": False})
            write_csv(path / "calls.csv", [dict(call_id=0, wall_ms=100, t0=True), dict(call_id=1, wall_ms=10, t0=False)])
            run = load_run(path)
            self.assertIsNone(run["latency"]["median"])
            self.assertTrue(run["warnings"])


if __name__ == "__main__":
    unittest.main()
