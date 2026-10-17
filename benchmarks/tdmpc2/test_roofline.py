import json
from pathlib import Path
import tempfile
import unittest

from roofline import METRICS, parse_counters, single, plot


class RooflineTest(unittest.TestCase):
    def test_counter_math(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'counters.csv'
            rows = ['"ID","Metric Name","Metric Unit","Metric Value"']
            values = [1000, 10, 20, 4, 6, 5]
            for name, value in zip(METRICS, values):
                unit = 'nsecond' if name == METRICS[0] else 'byte' if name in METRICS[1:3] else 'inst'
                rows.append(f'"0","{name}","{unit}","{value}"')
            path.write_text('\n'.join(rows))
            point = parse_counters(path)
            self.assertEqual(point['scalar_fp32_flops'], 20)
            self.assertEqual(point['dram_bytes'], 30)
            self.assertAlmostEqual(point['arithmetic_intensity'], 2/3)
            self.assertAlmostEqual(point['scalar_fp32_gflops_per_second'], .02)
            (Path(directory) / 'hardware_ceilings.json').write_text(json.dumps(dict(
                fp32_gflops_per_second=10000, dram_gbytes_per_second=1000)))
            plot(Path(directory), [dict(stage='encode_observation', axis='num_samples', value=512, **point)])
            self.assertIn('<svg', (Path(directory) / 'roofline.svg').read_text())
            path.write_text('\n'.join(rows[:-1]))
            with self.assertRaisesRegex(ValueError, 'Missing counters'):
                parse_counters(path)

    def test_single_cold_call(self):
        data = single(42.)
        self.assertEqual(data['samples_ms'], [42.])
        self.assertIsNone(data['p95_ms'])


if __name__ == '__main__':
    unittest.main()
