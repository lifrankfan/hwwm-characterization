"""CPU-only numerical and evidence-contract tests; no model or CUDA imports."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
from common import PHASES,METRICS,amdahl,integrate,dump,rows
from assemble import metrics,timeline
from collect import ncu_args
from integrate import validate

class AnalysisTests(unittest.TestCase):
 def test_budget_and_targets(self):
  self.assertEqual(sum(cap for _,cap in PHASES),7020)
  self.assertEqual(len({name for name,_ in PHASES}),len(PHASES))
  self.assertLess(sum(cap for _,cap in PHASES)+1800,9000)

 def test_amdahl(self):
  self.assertAlmostEqual(amdahl(.75,2),1.6)
  self.assertEqual(amdahl(.75),4)
  self.assertIsNone(amdahl(1))
  with self.assertRaises(ValueError):amdahl(1.01)

 def test_power_clipping_and_gaps(self):
  result=integrate([(0,100),(.5,200),(1,300)],.25,.75)
  self.assertAlmostEqual(result['gpu_joules'],100)
  self.assertEqual(result['coverage_fraction'],1)
  missing=integrate([(0,100),(1,100)],0,1)
  self.assertIsNone(missing['gpu_joules'])
  self.assertEqual(missing['coverage_fraction'],0)

 def test_counter_units_and_flop_accounting(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'metrics.csv'
   with path.open('w',newline='') as stream:
    stream.write('==PROF== log preamble\n')
    writer=csv.writer(stream,quoting=csv.QUOTE_ALL)
    writer.writerow(['ID','Kernel Name','Metric Name','Metric Unit','Metric Value'])
    for metric,unit,value in zip(METRICS,['nsecond','byte','byte','inst','inst','inst'],[1000,100,100,10,20,30]):
     writer.writerow(['0','a_kernel',metric,unit,str(value)])
   point=metrics(path)[0]
   self.assertEqual(point['scalar_fp32_flops'],90)
   self.assertAlmostEqual(point['counter_seconds'],1e-6)
   self.assertEqual(point['arithmetic_intensity_flop_per_byte'],.45)

 def test_ncu_capture_scoping(self):
  command=ncu_args('ncu',Path('out'),'counter-history_encoder')
  self.assertEqual(command[command.index('--profile-from-start')+1],'off')
  self.assertTrue(command[command.index('--export')+1].endswith('.ncu-rep'))
  self.assertIn('SpeedOfLight_RooflineChart',command)
  self.assertNotIn('--units',command)
  self.assertEqual(command[command.index('--print-units')+1],'base')

 def test_wide_counter_csv_with_units_row(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'metrics.csv'
   with path.open('w',newline='') as stream:
    stream.write('==PROF== Disconnected from process 411411\n')
    writer=csv.writer(stream,quoting=csv.QUOTE_ALL)
    writer.writerow(['ID','Kernel Name']+METRICS)
    writer.writerow(['','']+['ns','byte','byte','inst','inst','inst'])
    writer.writerow(['0','kernel<float, 4>',955904,307950720,309938816,10,20,30])
    writer.writerow(['1','kernel<float, 4>',1000,100,100,0,0,0])
   points=metrics(path)
   self.assertEqual(len(points),2)
   self.assertAlmostEqual(points[0]['counter_seconds'],.000955904)
   self.assertEqual(points[0]['dram_read_bytes'],307950720)
   self.assertEqual(points[0]['dram_write_bytes'],309938816)
   self.assertEqual(points[0]['scalar_fp32_flops'],90)
   self.assertEqual(points[1]['scalar_fp32_flops'],0)

 def test_wide_probe_does_not_invent_flops(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'probe.csv'
   with path.open('w',newline='') as stream:
    writer=csv.writer(stream,quoting=csv.QUOTE_ALL)
    writer.writerow(['ID','Kernel Name']+METRICS[:3])
    writer.writerow(['','']+['ns','byte','byte'])
    writer.writerow(['0','probe',955904,307950720,309938816])
   point=metrics(path)[0]
   self.assertIsNone(point['scalar_fp32_flops'])
   self.assertIsNone(point['arithmetic_intensity_flop_per_byte'])
   self.assertGreater(point['bandwidth_byte_per_second'],0)

 def test_launch_attribution_uses_cpu_range_not_gpu_overlap(self):
  with tempfile.TemporaryDirectory() as directory:
   run=Path(directory);out=run/'analysis';out.mkdir();(run/'timeline').mkdir()
   dump(run/'timeline/shapes.json',[
    dict(shape_id='shape-0',parent_shape_id=None,module='predict',stage='Predict candidate futures',arguments=[dict(shape=[64,3,196,404])]),
    dict(shape_id='shape-1',parent_shape_id='shape-0',module='predictor.linear',stage='GEMM linear',arguments=[dict(shape=[64,588,404])])])
   db=sqlite3.connect(out/'timeline.sqlite')
   db.executescript('''
    CREATE TABLE StringIds(id INTEGER,value TEXT);
    INSERT INTO StringIds VALUES(1,'gemm');
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId INTEGER,globalTid INTEGER,start INTEGER,end INTEGER);
    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(7,42,20,25);
    CREATE TABLE NVTX_EVENTS(text TEXT,start INTEGER,end INTEGER,globalTid INTEGER);
    INSERT INTO NVTX_EVENTS VALUES('FINAL|shape-0|Predict|predict',0,100,42);
    INSERT INTO NVTX_EVENTS VALUES('FINAL|shape-1|Linear|predictor.linear',10,30,42);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(correlationId INTEGER,demangledName INTEGER,start INTEGER,end INTEGER);
    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(7,1,200,300);
    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(8,1,400,500);
   ''');db.commit();db.close()
   result,summary=timeline(run,out,None,{})
   self.assertEqual(result[0]['shape_id'],'shape-1')
   self.assertEqual(result[0]['ancestor_shape_ids'],['shape-1','shape-0'])
   self.assertEqual(result[0]['predictor_step'],0)
   self.assertIsNone(result[1]['shape_id'])
   self.assertEqual(summary['mapped_time_fraction'],.5)

 def test_import_rejects_substituted_hardware(self):
  p=dict(schema_version=1,scope=dict(model='dino_wm',task='reach_v3',gpu='a100'),tables={})
  with self.assertRaises(ValueError):validate(p)

 def test_terminated_jsonl_preserves_completed_records(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'calls.jsonl';path.write_text('{"value":1}\n{"val')
   self.assertEqual(rows(path),[{'value':1}])
   path.write_text('{broken}\n{"value":1}\n')
   with self.assertRaises(json.JSONDecodeError):rows(path)

 def test_missing_capture_produces_incomplete_report(self):
  from assemble import main
  with tempfile.TemporaryDirectory() as directory:
   run=Path(directory)/'run-test';run.mkdir();(run/'prepared').mkdir()
   dump(run/'prepared/manifest.json',dict(root=str(run),checkpoint='checkpoint',fixture='fixture',
    source_and_asset_sha256={'checkpoint':'test-sha','fixture':'fixture-sha'}))
   dump(run/'allocation.json',dict(gpu='a40'))
   with patch('sys.argv',['assemble.py',str(run)]),redirect_stdout(io.StringIO()):
    with self.assertRaises(SystemExit) as error:main()
   self.assertEqual(error.exception.code,2)
   acceptance=json.loads((run/'analysis/acceptance.json').read_text())
   self.assertEqual(acceptance['status'],'incomplete')
   self.assertTrue(acceptance['failures'])

if __name__=='__main__':unittest.main()
