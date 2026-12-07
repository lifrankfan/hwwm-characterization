"""CPU checks for statistical gates and nested attribution arithmetic."""
import unittest

from study import convergence, percentile, resolve_records


class Event:
    def __init__(self, time):
        self.time = time

    def elapsed_time(self, end):
        return end.time - self.time


class ProtocolTests(unittest.TestCase):
    def test_convergence_rejects_trend_and_tail_instability(self):
        self.assertFalse(convergence([1.] * 14, 5)['converged'])
        self.assertTrue(convergence([1.] * 15, 5)['converged'])
        self.assertFalse(convergence([1.] * 5 + [1.1] * 5 + [1.2] * 5, 5)['converged'])
        self.assertFalse(convergence([1.] * 14 + [2.], 5)['converged'])

    def test_interpolated_percentile(self):
        self.assertAlmostEqual(percentile([10, 20], .95), 19.5)

    def test_exclusive_subtraction_does_not_double_count_grandchildren(self):
        from unittest.mock import patch
        records = [
            dict(stage='root', parent=None, children=[1], start=Event(0), end=Event(10), inputs=[], kwargs={}),
            dict(stage='child', parent=0, children=[2], start=Event(2), end=Event(8), inputs=[], kwargs={}),
            dict(stage='leaf', parent=1, children=[], start=Event(3), end=Event(5), inputs=[], kwargs={}),
        ]
        with patch('study.torch.cuda.synchronize'):
            resolved = resolve_records(records)
        self.assertEqual([r['exclusive_stream_ms'] for r in resolved], [4, 4, 2])
        self.assertEqual(sum(r['exclusive_stream_ms'] for r in resolved), 10)


if __name__ == '__main__':
    unittest.main()
