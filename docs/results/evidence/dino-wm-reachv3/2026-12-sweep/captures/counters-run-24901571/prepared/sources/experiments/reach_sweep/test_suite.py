"""CPU-only tests of budget, configuration routing, capture_metadata and partial evidence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from suite import CONFIGS,PARTS,COLLECT_SECONDS,HERE,plan,available_seconds,bind_config,final_module
from report import validate_pair,energy_rows

class SweepTests(unittest.TestCase):
    def test_two_one_hour_parts_cover_every_config(self):
        for part in PARTS:
            tasks=plan(part)
            self.assertLess(sum(r['seconds'] for r in tasks),COLLECT_SECONDS)
            self.assertEqual(len(tasks),len({(r['config'],r['label']) for r in tasks}))
            for name in CONFIGS:
                phases=[r['phase'] for r in tasks if r['config']==name]
                if part=='measurements':
                    self.assertEqual(phases.count('clean'),3)
                    for phase in ['diagnostics','timeline','energy','isolated-energy']:self.assertIn(phase,phases)
                else:self.assertEqual(sum(p.startswith('counter-') for p in phases),5)

    def test_configuration_reaches_both_call_paths(self):
        common=SimpleNamespace(CONFIG={'samples':64})
        worker=SimpleNamespace(CONFIG=common.CONFIG,old=SimpleNamespace(CONFIGS={'comparison':{'samples':64}}))
        alias=common.CONFIG
        for name,expected in CONFIGS.items():
            bind_config(common,worker,name)
            self.assertEqual(worker.CONFIG,expected)
            self.assertEqual(worker.old.CONFIGS['comparison'],expected)
            self.assertIs(alias,worker.CONFIG)
            self.assertEqual(expected['iterations']*expected['horizon'],{'n64-i3':9,'n16-i3':9,'n64-i1':3,'n256-i3':9,'n64-i6':18}[name])

    def test_deadline_never_exceeds_available_time(self):
        self.assertEqual(available_seconds(200,1000,950),35)
        self.assertEqual(available_seconds(200,1000,990),0)
        self.assertEqual(available_seconds(200,1000,0),200)

    def fixture(self,root):
        for part in PARTS:
            folder=root/part;(folder/'prepared').mkdir(parents=True)
            (folder/'allocation.json').write_text(json.dumps(dict(part=part,gpu='NVIDIA A40',prepared_manifest_sha256='same')))
            (folder/'prepared/manifest.json').write_text(json.dumps(dict(collection_suite='reach_sweep',configs=CONFIGS)))
        return root/'measurements',root/'counters'

    def test_rejects_mixed_hardware_or_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            m,c=self.fixture(Path(temp));validate_pair(m,c)
            path=c/'allocation.json';original=json.loads(path.read_text())
            path.write_text(json.dumps(dict(original,gpu='NVIDIA H200')))
            with self.assertRaises(ValueError):validate_pair(m,c)
            path.write_text(json.dumps(dict(original,prepared_manifest_sha256='different')))
            with self.assertRaises(ValueError):validate_pair(m,c)

    def test_missing_data_stays_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);m,c=self.fixture(root)
            subprocess.run([sys.executable,str(HERE/'report.py'),str(m),str(c),'--output',str(root/'report')],check=True,capture_output=True)
            summary=json.loads((root/'report/summary.json').read_text())
            self.assertEqual(len(summary),5)
            for row in summary:
                self.assertEqual(row['stable_blocks'],0)
                self.assertIsNone(row['decision_joules_mean'])
                self.assertEqual(row['complete_stage_decisions'],0)
                for value in row['counter_targets'].values():self.assertFalse(value['complete_scalar_metrics'])

    def test_energy_divides_by_actual_decisions_and_clips_window(self):
        final_module('assemble')
        import common
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            (p/'power.csv').write_text('2026/01/01 00:00:00.000, 100\n2026/01/01 00:00:00.500, 200\n2026/01/01 00:00:01.000, 300\n')
            from datetime import datetime,timezone
            start=datetime(2026,1,1,tzinfo=timezone.utc).timestamp()
            (p/'energy-windows.jsonl').write_text(json.dumps(dict(target='decision',start_unix_ns=int((start+.25)*1e9),end_unix_ns=int((start+.75)*1e9),invocations=2))+'\n')
            result=energy_rows(p,common)[0]
            # Unix-nanosecond to float-second conversion has sub-microsecond rounding.
            self.assertAlmostEqual(result['joules_per_invocation'],50,delta=.001)
            self.assertEqual(result['status'],'measured')

if __name__=='__main__':unittest.main()
