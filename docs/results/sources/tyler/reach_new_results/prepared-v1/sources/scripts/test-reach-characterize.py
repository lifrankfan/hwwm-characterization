#!/usr/bin/env python3
"""Offline guard, stage-accounting, and bounded-budget regression tests."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('characterize',ROOT/'scripts/reach-characterize.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
class Tests(unittest.TestCase):
 def test_default_offline(self):
  r=subprocess.run([sys.executable,str(ROOT/'scripts/reach-characterize.py')],capture_output=True,text=True)
  self.assertEqual(r.returncode,0,r.stderr);self.assertIn('Reach-v3',r.stdout)
 def test_no_gpu_without_optin(self):
  with patch.dict('os.environ',{},clear=True):
   with self.assertRaises(ValueError):c.sweep.gpu_guard(True)
  r=subprocess.run(['bash',str(ROOT/'scripts/reach-characterize-job.sh')],capture_output=True,text=True)
  self.assertEqual(r.returncode,2)
 def test_budget_is_not_grid(self):
  p=c.plan();self.assertLess(sum(n*s for _,n,s in c.PHASES),p['new_allocation_cap_hours']*3600)
  self.assertLessEqual(p['new_allocation_cap_hours']+p['reserve_hours_not_automatically_used']+.5,4)
 def test_exclusive_intervals_and_iteration_ids(self):
  r=c.Regions()
  with r.measure('end_to_end'):
   with r.measure('candidate_sampling'):pass
   with r.measure('candidate_rollout'):
    with r.measure('encode_actions'):pass
    with r.measure('predict_window'):pass
    with r.measure('encode_actions'):pass
  end=r.rows[-1]
  self.assertAlmostEqual(sum(x['exclusive_seconds'] for x in r.rows),end['inclusive_seconds'],places=6)
  actions=[x for x in r.rows if x['leaf_stage_id']=='encode_actions']
  self.assertEqual([x['group_id'] for x in actions],['Encode candidate histories','Predict candidate futures'])
  self.assertEqual([x['step'] for x in actions],[-1,0])
if __name__=='__main__':unittest.main()
