"""Check counter units and explicit search-state capture against actual source."""
import csv,inspect,sys,tempfile,unittest
from pathlib import Path
import torch
from test_stages import FakeAgent
from profiling.runtime import REPO_ROOT
from profiling.stages import staged_act,staged_plan,StageRecorder,snapshot_state,restore_state
from completion_metrics import ncu_rows
from supplement_search import search_locals

class CompletionTests(unittest.TestCase):
    def test_every_iteration_elite_distribution_matches_original_source(self):
        agent=FakeAgent();function=inspect.unwrap(agent._plan);original=function.__code__
        function.__code__=original.replace(co_filename=str(REPO_ROOT/'tdmpc2/tdmpc2.py'))
        try:
            state=snapshot_state(agent);obs=torch.tensor([.4,-.1,.3,.6]);oldtrace=sys.gettrace()
            with search_locals(agent._plan) as native:agent.act(obs,t0=False,eval_mode=True)
            restore_state(agent,state)
            with search_locals(staged_plan) as staged:staged_act(agent,obs,StageRecorder(),t0=False,eval_mode=True)
            self.assertIs(sys.gettrace(),oldtrace);self.assertEqual(len(native),agent.cfg.iterations);self.assertEqual(len(staged),len(native))
            for expected,actual in zip(native,staged):
                for key in ('value','elite_idxs','elite_value','elite_actions','score','mean','std'):self.assertTrue(torch.equal(expected[key],actual[key]),key)
        finally:function.__code__=original

    def test_counter_decimal_units_fma_and_context_ordinals(self):
        metrics=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum','l1tex__t_bytes.sum','smsp__sass_thread_inst_executed_op_fadd_pred_on.sum','smsp__sass_thread_inst_executed_op_fmul_pred_on.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','smsp__sass_inst_executed_op_local_ld.sum','smsp__sass_inst_executed_op_local_st.sum']
        head=['ID','Kernel Name','Grid Size','Block Size','thread Domain:test']+metrics
        units=['','','','','','us','Kbyte','byte','Mbyte','byte','inst','Kinst','inst','inst','inst']
        row=['0','sgemm','(2, 1, 1)','(128, 1, 1)','tdmpc2.iteration.0 tdmpc2.step.0','4','2','48','0.02','32','10','0.02','30','0','0']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'raw.csv'
            with path.open('w') as f:
                w=csv.writer(f,quoting=csv.QUOTE_ALL);w.writerow(head);w.writerow(units);w.writerow(row);w.writerow(row);w.writerow([*row[:4],'tdmpc2.iteration.0 tdmpc2.step.1',*row[5:]])
            result=ncu_rows(path)
        self.assertAlmostEqual(result[0]['duration_s'],4e-6);self.assertEqual(result[0]['dram_total_bytes'],2048);self.assertEqual(result[0]['scalar_fp32_flops'],90);self.assertEqual(result[0]['l2_bytes'],20000)
        self.assertEqual([r['ordinal'] for r in result],[0,1,0]);self.assertEqual([r['capture_step'] for r in result],['0','0','1'])

if __name__=='__main__':unittest.main()
