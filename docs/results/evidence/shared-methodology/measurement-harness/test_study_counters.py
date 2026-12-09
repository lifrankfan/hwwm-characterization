"""Unit conversions and FMA accounting for exported Nsight counters."""
import csv
from pathlib import Path
import tempfile
import unittest

from analyze_counters import base_value, read_kernels, DURATION, READ, WRITE, INSTRUCTIONS, OCCUPANCY, HIT


class CounterTests(unittest.TestCase):
    def test_decimal_scaling_and_time_conversion(self):
        self.assertEqual(base_value('1.5', 'Mbyte'), 1500000)
        self.assertAlmostEqual(base_value('2.5', 'us'), .0000025)
        with self.assertRaises(ValueError):
            base_value('1', 'ambiguous')

    def test_thread_instruction_fma_counts_twice_without_warp_multiplier(self):
        columns = ['ID', 'Kernel Name', DURATION, READ, WRITE, *INSTRUCTIONS, OCCUPANCY, HIT]
        units = ['', '', 'us', 'Kbyte', 'byte', 'inst', 'inst', 'inst', '%', '%']
        values = ['0', 'example', '2', '1', '24', '10', '20', '30', '25', '90']
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'counters.csv'
            with path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerows([columns, units, values])
            result = read_kernels(path)[0]
        self.assertEqual(result['scalar_fp32_flops'], 90)
        self.assertEqual(result['dram_bytes'], 1024)
        self.assertAlmostEqual(result['seconds'], 2e-6)


if __name__ == '__main__':
    unittest.main()
