"""CPU-only tests. No torch, model, simulator, scheduler or GPU execution."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from protocol import PHASES, PLANNED_SECONDS, converged, quantile, dump, action_contract, phase_plan
from report import counters, rows, union, energy
from unittest.mock import patch
from report import analyze

class ProtocolTests(unittest.TestCase):
    def test_a40_short_budget_preserves_comparison_replication(self):
        phases=phase_plan('a40-short')
        self.assertEqual(sum(p[2] for p in phases),8280)
        self.assertLess(sum(p[2]+5 for p in phases),8880)
        self.assertEqual([p[3] for p in phases if p[1]=='comparison'],[0,1,2])
        self.assertEqual(sum(p[1]=='native' for p in phases),1)
        self.assertFalse(any(p[1]=='quality' or p[1].startswith('counter') for p in phases))
        self.assertEqual(phase_plan('full'),PHASES)

    def test_reach_identity_actions_allow_normalization_flag(self):
        for flag in [True, False]:
            result=action_contract({'action_scaling':'identity'},flag)
            self.assertEqual(result['action_scaling'],'identity')
            self.assertEqual(result['normalize_action_config'],flag)

    def test_unverified_or_nonidentity_action_scaling_rejected(self):
        for metadata in [{},{'action_scaling':'standardized'}]:
            for flag in [True,False]:
                with self.assertRaisesRegex(ValueError,'dataset metadata'):
                    action_contract(metadata,flag)

    def test_budget(self):
        self.assertEqual(PLANNED_SECONDS,13080)
        self.assertLess(PLANNED_SECONDS+5*len(PHASES),14280)
        self.assertEqual(len({x[0] for x in PHASES}),len(PHASES))
        self.assertTrue(all(x[2]<=3540 for x in PHASES))

    def test_convergence_rejects_drift_and_insufficient_samples(self):
        self.assertFalse(converged([1.]*14))
        self.assertTrue(converged([1.]*15))
        self.assertFalse(converged([1.]*5+[1.03]*5+[1.06]*5))
        self.assertFalse(converged([1.]*14+[1.2]))
        self.assertEqual(quantile(list(range(1,11)),.95),10)
        self.assertIsNone(quantile([],.5))

    def test_overlap_not_double_counted(self):
        self.assertEqual(union([(0,10),(2,4),(8,12),(15,20)]),17)
        self.assertEqual(union([]),0)

    def test_interrupted_record_and_atomic_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'partial.jsonl';p.write_text('{"status":"complete"}\n{"status":')
            self.assertEqual(rows(p),[{'status':'complete'}])
            dump(Path(d)/'state.json',{'success':None,'status':'censored_budget'})
            self.assertIsNone(json.loads((Path(d)/'state.json').read_text())['success'])
            self.assertFalse((Path(d)/'state.json.tmp').exists())

    def test_counter_unit_and_scalar_fma_accounting(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);out=run/'analysis';out.mkdir()
            with (run/'counter-probe-metrics.csv').open('w',newline='') as f:
                w=csv.writer(f,quoting=csv.QUOTE_ALL)
                w.writerow(['ID','Kernel Name','Metric Name','Metric Unit','Metric Value'])
                for metric,unit,value in [
                    ('gpu__time_duration.sum','nsecond',100),
                    ('dram__bytes_read.sum','byte',300),('dram__bytes_write.sum','byte',200),
                    ('smsp__sass_thread_inst_executed_op_fadd_pred_on.sum','inst',10),
                    ('smsp__sass_thread_inst_executed_op_fmul_pred_on.sum','inst',20),
                    ('smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','inst',30)]:
                    w.writerow([0,'stream',metric,unit,value])
            status,samples=counters(run,out)
            self.assertEqual(samples[0]['scalar_FP32_FLOPs'],90)
            self.assertEqual(samples[0]['dram_bytes'],500)
            self.assertAlmostEqual(samples[0]['seconds'],1e-7)
            self.assertAlmostEqual(status['empirical_stream_DRAM_reference_bytes_per_second'],5e9)
            self.assertIsNone(status['achieved_stage_time_coverage'])

    def test_energy_does_not_integrate_missing_gaps(self):
        from datetime import datetime,timezone
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);phase=run/'native-0';phase.mkdir()
            t=datetime(2026,1,1,tzinfo=timezone.utc).timestamp()
            (phase/'power.csv').write_text('2026/01/01 00:00:00.000, 100\n2026/01/01 00:00:00.100, 100\n2026/01/01 00:00:02.000, 100\n')
            (phase/'calls.jsonl').write_text(json.dumps(dict(kind='energy_pass',block=0,start_unix_ns=int(t*1e9),end_unix_ns=int((t+2)*1e9)))+'\n')
            result=energy(run)[0]
            self.assertAlmostEqual(result['GPU_joules'],10,places=3)
            self.assertAlmostEqual(result['coverage_fraction'],.05,places=3)
            self.assertIsNone(result['above_idle_joules'])

    def test_partial_report_keeps_censoring_and_rejects_unvalidated_latency(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); phase=run/'native-0'; phase.mkdir()
            calls=[dict(config='native',block=0,kind='measured',settings=dict(samples=300,elites=30,iterations=10,horizon=5),
                        seconds=52.,warmup_converged=True) for _ in range(10)]
            (phase/'calls.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in calls))
            quality=run/'quality';quality.mkdir()
            dump(quality/'quality-protocol.json',dict(requested=[dict(seed=41000,config='native',cached=False),dict(seed=41001,config='native',cached=False)]))
            (quality/'quality-episodes.jsonl').write_text(json.dumps(dict(seed=41000,config='native',cached=False,
                       status='censored_budget',success=None))+'\n')
            with patch('report.figures'):
                analyze(run)
            with (run/'analysis/latency.csv').open() as f: latency=list(csv.DictReader(f))
            self.assertEqual(latency[0]['acceptance'],'descriptive_only_check_validation')
            with (run/'analysis/quality-summary.csv').open() as f: qs=list(csv.DictReader(f))
            self.assertEqual(qs[0]['complete'],'0')
            self.assertEqual(qs[0]['success_rate'],'')
            self.assertEqual(len(json.loads((run/'analysis/quality-missing.json').read_text())),1)

    def test_history_cache_is_decision_local_and_restores_model(self):
        # Exercise the actual cache function without importing torch/resource.
        import ast
        from contextlib import contextmanager
        tree=ast.parse((Path(__file__).parent/'worker.py').read_text())
        function=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='reuse_history')
        namespace={'contextmanager':contextmanager}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'worker.py','exec'),namespace)
        class Tensor:
            dtype='float32'
            def __init__(self,value,batch=64): self.value=value; self.shape=(batch,3)
            def data_ptr(self): return id(self)
            def stride(self): return (3,1)
            def clone(self): return Tensor(self.value,self.shape[0])
        class Model:
            def __init__(self): self.count=0
            def encode_obs(self,obs):
                self.count+=1;return {'visual':Tensor(obs['visual'].value)}
        model=Model();obs={'visual':Tensor(7)};goal={'visual':Tensor(8,1)}
        with namespace['reuse_history'](model,64):
            a=model.encode_obs(obs);a['visual'].value=999
            self.assertEqual(model.encode_obs(obs)['visual'].value,7)
            model.encode_obs(goal);model.encode_obs(goal)
        self.assertEqual(model.count,3)
        self.assertNotIn('encode_obs',model.__dict__)
        with namespace['reuse_history'](model,64): model.encode_obs(obs)
        self.assertEqual(model.count,4)

if __name__=='__main__': unittest.main()
