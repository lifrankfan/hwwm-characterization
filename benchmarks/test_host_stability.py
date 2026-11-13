"""Check fixed scheduling and drift rejection for the prospective host study."""
import unittest

from host_stability import measured_windows, schedule


class HostStabilityTests(unittest.TestCase):
    def test_stationary_and_drifting_measurements(self):
        self.assertTrue(measured_windows([1.] * 300)['passed'])
        result = measured_windows([1.] * 100 + [1.1] * 100 + [1.2] * 100)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['median_relative_span'], .2)
        tails = measured_windows([1.] * 200 + [1.] * 94 + [1.5] * 6)
        self.assertEqual(tails['median_relative_span'], 0)
        self.assertFalse(tails['passed'])
        with self.assertRaises(ValueError):
            measured_windows([1.] * 299)
        with self.assertRaises(ValueError):
            measured_windows([1.] * 299 + [float('nan')])

    def test_schedule_is_complete_balanced_and_reproducible(self):
        plan = schedule()
        self.assertEqual(plan, schedule())
        self.assertEqual(len(plan), 42)
        identities = {(p['configuration'], p['block'], p['policy']) for p in plan}
        self.assertEqual(len(identities), 42)
        for i in range(0, len(plan), 2):
            left, right = plan[i:i + 2]
            self.assertEqual(left['configuration'], right['configuration'])
            self.assertEqual(left['block'], right['block'])
            self.assertNotEqual(left['policy'], right['policy'])
        self.assertEqual(sum(p['policy'] == 'original' for p in plan[::2]), 11)


if __name__ == '__main__':
    unittest.main()
