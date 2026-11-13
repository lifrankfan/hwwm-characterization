"""Check that timeline attribution follows launches rather than inconsistent external IDs."""
import json
from pathlib import Path
import tempfile
import unittest

from analyze_study import trace_summary, union_duration
from analyze_grid import gemm_work


class TimelineTests(unittest.TestCase):
    def test_analytic_gemm_work_uses_rectangular_shapes_batches_and_counts(self):
        census = [dict(operator='aten::addmm', inputs=[[7], [3, 5], [5, 7]], calls=2),
                  dict(operator='aten::bmm', inputs=[[4, 3, 5], [4, 5, 7]], calls=1),
                  dict(operator='aten::matmul', inputs=[[3, 5], [5, 7]], calls=2)]
        # matmul is a parent of mm/bmm and must not be counted again.
        self.assertEqual(gemm_work(census), 420 + 840)

    def test_union_does_not_sum_overlaps(self):
        self.assertEqual(union_duration([(1, 3), (2, 5), (7, 8)]), 5)

    def test_runtime_and_driver_launches_use_correlation_and_innermost_range(self):
        events = [
            dict(ph='X', cat='user_annotation', name='native/decision', ts=0, dur=100, pid=1, tid=2),
            dict(ph='X', cat='user_annotation', name='native/predict', ts=10, dur=30, pid=1, tid=2),
            dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel', ts=12, dur=2, pid=1, tid=2, args={'correlation': 7}),
            dict(ph='X', cat='cuda_driver', name='cuLaunchKernel', ts=16, dur=2, pid=1, tid=2, args={'correlation': 8}),
            dict(ph='X', cat='kernel', name='matrix', ts=200, dur=10, args={'correlation': 7, 'External id': 999}),
            dict(ph='X', cat='kernel', name='matrix', ts=220, dur=10, args={'correlation': 8, 'External id': 888}),
            dict(ph='X', cat='kernel', name='unknown', ts=240, dur=10, args={'correlation': 9}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.json'
            path.write_text(json.dumps(dict(traceEvents=events)))
            report = trace_summary(path)
        self.assertEqual(report['unmapped_kernel_count'], 1)
        self.assertEqual(report['stages'][0], dict(stage='native/predict', calls=2, summed_ms=.02))


if __name__ == '__main__':
    unittest.main()
