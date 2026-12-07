#!/usr/bin/env python3
"""CPU-only tests for manual chunk bounds, guards and artifact merging."""
import importlib.util,json,subprocess,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('merge',ROOT/'scripts/merge-reach-interactive.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_guard_and_shell_syntax(self):
  path=ROOT/'scripts/reach-interactive.sh'
  self.assertEqual(subprocess.run(['bash','-n',str(path)]).returncode,0)
  r=subprocess.run(['bash',str(path),'A'],env={'PATH':'/usr/bin:/bin'},capture_output=True,text=True)
  self.assertNotEqual(r.returncode,0);self.assertIn('interactive GPU allocation',r.stderr)
 def test_caps_fit_one_hour(self):
  for phase_caps,outer in [([900,900,900,300],3100),([1500,1800],3400),([600,900],1600)]:
   self.assertLess(sum(phase_caps),outer);self.assertLess(outer+30,3600)
 def test_merge_preserves_sources_and_charges(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)
   for index,chunk in enumerate('ABC',1):
    p=base/str(index);p.mkdir();(p/'chunk.json').write_text(json.dumps({'chunk':chunk}))
    (p/'manifest.json').write_text(json.dumps({'source_and_asset_sha256':{'fixture':'same'}}))
    (p/f'phase-{chunk}').mkdir();(p/f'phase-{chunk}'/'calls.jsonl').write_text('{}\n')
    (p/'power.csv').write_text(f'2026/10/18 0{index}:00:00.000, 100\n')
    (p/'budget.csv').write_text('phase,requested_seconds,actual_seconds,exit_code,gpus,physical_gpu_hours\n'+f'{chunk},300,180,0,1,0.05\n')
   result=m.merge(['1','2','3'],base)
   self.assertTrue((result/'phase-A').is_symlink());self.assertEqual(len((result/'power.csv').read_text().splitlines()),3)
   self.assertEqual(len((result/'budget.csv').read_text().splitlines()),4)
   self.assertEqual(json.loads((result/'manifest.json').read_text())['chunk_jobs'],{'A':'1','B':'2','C':'3'})
   with self.assertRaises(FileExistsError):m.merge(['1','2','3'],base)
 def test_mismatch_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)
   for i,c in enumerate('ABC'):
    p=base/str(i);p.mkdir();(p/'chunk.json').write_text(json.dumps({'chunk':c}));(p/'manifest.json').write_text(json.dumps({'source_and_asset_sha256':{'fixture':str(i)}}))
   with self.assertRaises(ValueError):m.merge(['0','1','2'],base)
if __name__=='__main__':unittest.main()
