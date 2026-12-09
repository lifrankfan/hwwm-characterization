"""Isolated stage bundles extracted from the validated native-order planner, at any N/I/H.

Parameterized copy of run_stage_energy.py (tdmpc2-profiling-cyz4). Changes: planner
size flags, any GPU (name recorded), occurrence counts follow --iterations, and the
report step is best-effort. Measurement code (run_power, fixtures, validation) is unchanged.

Each bundle replays all occurrences of one reporting group from one captured
real-input decision. It is NOT additive native decision energy.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
MODEL_ROOT = Path(os.environ.get('TDMPC2_ROOT', ROOT / 'tdmpc2')).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(MODEL_ROOT / 'tdmpc2'))
import torch
import numpy as np
from tensordict import TensorDictBase
from common import math
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict
from profiling.common import PROFILE_DEFAULTS, atomic_json, write_csv
from profiling.runtime import build_runtime
from profiling.stages import StageRecorder, staged_act, validate_equivalence, snapshot_state, restore_state, MAIN_GROUPS
from profiling.completion import run_census
from profiling.power import run_power


class StripRecorder(ast.NodeTransformer):
    def visit_With(self, node):
        if ast.unparse(node.items[0].context_expr).startswith('recorder.'):
            node.body = [n for n in node.body if not ast.unparse(n).startswith('recorder.counts')]
            self.generic_visit(node)
            return node.body
        return self.generic_visit(node)
    def visit_Return(self, node):
        return ast.Assign(targets=[ast.Name(id='_result', ctx=ast.Store())], value=node.value)


def fragments():
    tree = ast.parse(inspect.getsource(sys.modules['profiling.stages']))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    p, v = funcs['staged_plan'].body, funcs['staged_estimate_value'].body
    loop = p[7].body[0].body
    selections = [[p[4]], p[5:7], [loop[0]], v[2:4], v[4:6], loop[2:4], [p[8]]]
    result = {}
    for group, nodes in zip(MAIN_GROUPS, selections):
        module = ast.Module(body=copy.deepcopy(nodes), type_ignores=[])
        module = ast.fix_missing_locations(StripRecorder().visit(module))
        names = {n.id for n in ast.walk(module) if isinstance(n, ast.Name)}
        outputs = {n.id for n in ast.walk(module) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        result[group] = (compile(module, '<isolated ' + group + '>', 'exec'), names, outputs, ast.unparse(module))
    return result


def cloned(values):
    memo = {}
    def clone(x):
        if isinstance(x, torch.Tensor):
            if id(x) not in memo: memo[id(x)] = x.detach().clone()
            return memo[id(x)]
        if isinstance(x, (dict, TensorDictBase)): return {k: clone(v) for k,v in x.items()}
        if isinstance(x, tuple): return tuple(clone(v) for v in x)
        if isinstance(x, list): return [clone(v) for v in x]
        return x
    return clone(values)


def equal(a,b):
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(dict,TensorDictBase)): return set(a.keys())==set(b.keys()) and all(equal(a[k],b[k]) for k in a.keys())
    return a==b


@torch.no_grad()
def capture(ctx, parts):
    fixtures = {g: [] for g in MAIN_GROUPS}; active = {}; init_count = 0
    starts = {'encode':'encode_observation','sample_actions':'sample_candidates','elite_select':'update_distribution','action_select':'select_action'}
    ends = {'encode':'encode_observation','sample_actions':'sample_candidates','terminal_q':'estimate_tail','distribution_update':'update_distribution','action_select':'select_action'}
    def begin(group, frame):
        code,names,outputs,_ = parts[group]
        env = cloned({k:v for k,v in frame.f_locals.items() if k in names})
        env.update(torch=torch, math=math)
        active[group] = dict(env=env, state=snapshot_state(ctx.agent))
    def finish(group,frame):
        item = active.pop(group)
        item['expected'] = cloned({k:frame.f_locals[k] for k in parts[group][2] if k in frame.f_locals})
        item['after'] = snapshot_state(ctx.agent)
        fixtures[group].append(item)
    class Region:
        def __init__(self,name,iteration=None,step=None): self.name=name; self.step=step
        def __enter__(self):
            nonlocal init_count
            f=inspect.currentframe().f_back; name=self.name
            if name in starts: begin(starts[name],f)
            if name=='planner_init':
                init_count+=1
                if init_count==1: begin('prepare_proposals',f)
            if name=='return_accumulate' and self.step is None: begin('rollout_and_score',f)
            if name=='terminal_policy':
                finish('rollout_and_score',f); begin('estimate_tail',f)
        def __exit__(self,*exc):
            if exc[0]: return False
            f=inspect.currentframe().f_back
            if self.name in ends: finish(ends[self.name],f)
            if self.name=='planner_init' and init_count==2: finish('prepare_proposals',f)
    recorder=StageRecorder(ctx.agent.device,events=False,nvtx=False)
    recorder.range=Region
    staged_act(ctx.agent,ctx.observations[0],recorder,t0=False,eval_mode=True)
    saved=snapshot_state(ctx.agent); checks=[]
    for group,items in fixtures.items():
        if len(items)!=(1 if group in ('encode_observation','prepare_proposals','select_action') else ctx.agent.cfg.iterations):
            raise RuntimeError('Unexpected occurrence count: '+group)
        for index,item in enumerate(items):
            restore_state(ctx.agent,item['state']); env=cloned(item['env'])
            exec(parts[group][0],env)
            def output_equal(k,v):
                # Candidate slots are intentionally uninitialized until sampling.
                if group=='prepare_proposals' and k=='actions':
                    return equal(env[k][:,:ctx.agent.cfg.num_pi_trajs],v[:,:ctx.agent.cfg.num_pi_trajs])
                return equal(env[k],v)
            mismatches=[k for k,v in item['expected'].items() if not output_equal(k,v)]
            ok=not mismatches and equal(snapshot_state(ctx.agent),item['after'])
            checks.append(dict(group=group,occurrence=index,exact_outputs_and_rng_state=ok))
            if not ok: raise RuntimeError('Isolated stage equivalence failed: '+group+' outputs='+str(mismatches))
        # Restore the representative warm-start state once before each group.
        items[0]['initial_state'] = items[0]['state']
        for item in items:
            for key in ('state','after','expected'): del item[key]
    restore_state(ctx.agent,saved)
    return fixtures,checks


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--checkpoint',required=True); parser.add_argument('--input-bank',required=True); parser.add_argument('--report-output',type=Path,required=True)
    parser.add_argument('--task',default='cheetah-run'); parser.add_argument('--samples',type=int,default=512); parser.add_argument('--iterations',type=int,default=6); parser.add_argument('--horizon',type=int,default=3); parser.add_argument('--elites',type=int,default=64); parser.add_argument('--pi-trajs',type=int,default=24)
    args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    gpu_name=torch.cuda.get_device_name(); device_tag=gpu_name.replace('NVIDIA ','').split()[0].lower()
    with initialize_config_dir(config_dir=str(MODEL_ROOT/'tdmpc2'),version_base=None):
        cfg=compose(config_name='config',return_hydra_config=True,overrides=[f'task={args.task}','model_size=5','compile=false','save_video=false','seed=1',f'checkpoint={args.checkpoint}','hydra/launcher=basic',f'num_samples={args.samples}',f'iterations={args.iterations}',f'horizon={args.horizon}',f'num_elites={args.elites}',f'num_pi_trajs={args.pi_trajs}'])
    HydraConfig.instance().set_config(cfg)
    with open_dict(cfg): del cfg['hydra']
    options={**PROFILE_DEFAULTS,'mode':'stage_energy','power_enforce_duration':True,'power_max_calls':1000000,'warmup_calls':200,'input_bank':args.input_bank}
    ctx=build_runtime(cfg,out,options); ctx.warmup()
    n=ctx.agent.cfg
    if (n.num_samples,n.iterations,n.horizon,n.num_pi_trajs,n.num_elites)!=(args.samples,args.iterations,args.horizon,args.pi_trajs,args.elites):
        raise RuntimeError('Planner config did not take the requested N/I/H/proposals/elites: '+str((n.num_samples,n.iterations,n.horizon,n.num_pi_trajs,n.num_elites)))
    atomic_json(out/'planner_config.json',dict(gpu=gpu_name,task=args.task,samples=n.num_samples,iterations=n.iterations,horizon=n.horizon,num_pi_trajs=n.num_pi_trajs,num_elites=n.num_elites))
    atomic_json(out/'allocation.json',{k:v for k,v in os.environ.items() if k.startswith('SLURM_')})
    atomic_json(out/'source_hashes.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.rglob('*.py')})
    check=validate_equivalence(ctx.agent,ctx.observations[0],eval_mode=True,autocast=ctx.autocast)
    if check['status']!='complete': raise RuntimeError('Native equivalence failed')
    census=out/'shapes'; census.mkdir(); ctx.output_dir=census
    atomic_json(census/'summary.json',run_census(ctx))
    ctx.reset_measurement_state(); parts=fragments()
    atomic_json(out/'extracted_stage_sources.json',{g:p[3] for g,p in parts.items()})
    fixtures,checks=capture(ctx,parts)
    atomic_json(out/'validation.json',dict(status='complete',native=check,isolated=checks))
    rows=[]
    for group,items in fixtures.items():
        target=out/group; target.mkdir()
        restore_state(ctx.agent,items[0]['initial_state'])
        def call(index):
            with torch.no_grad():
                for item in items: exec(parts[group][0],dict(item['env']))
        for i in range(100): call(i)
        torch.cuda.synchronize()
        proxy=SimpleNamespace(agent=ctx.agent,options=options,output_dir=target,call=call)
        print('Measuring',group,flush=True)
        summary=run_power(proxy)
        atomic_json(target/'summary.json',{**summary,'measurement_kind':'isolated_component','energy_scope':'all_group_occurrences_from_one_fixed_decision','occurrences_per_bundle':len(items)})
        if summary['status']!='complete': raise RuntimeError(str(summary))
        import csv
        for block in csv.DictReader((target/'energy_blocks.csv').open()):
            rows.append(dict(device=device_tag,group_id=group,measurement_kind='isolated_component',occurrences_per_bundle=len(items),block_id=block['block_id'],energy_per_bundle_J=block['energy_per_call_J'],above_idle_per_bundle_J=block['above_idle_per_call_J'],energy_per_invocation_J=float(block['energy_per_call_J'])/len(items),average_power_W=float(block['total_energy_J'])/float(block['duration_s']),**{k:block[k] for k in ('duration_s','call_count','idle_W','sample_count','max_gap_s','status')}))
        write_csv(out/'stage_energy.csv',rows)
    atomic_json(out/'summary.json',dict(status='complete',measurement_kind='isolated_component',groups=list(fixtures),native_stage_energy_status='unresolved',limitation='Fixed input isolated stage bundles include Python exec dispatch and altered cache/reuse behavior. Bundle joules are not additive native decision energy. Three consecutive blocks per group in one process, not independent process replicates.'))
    report=subprocess.run([sys.executable, str(Path(__file__).with_name('analyze_stage_energy.py')), '--raw', str(out), '--output', str(args.report_output.resolve())])
    if report.returncode: print('Report export failed (raw data is complete):', report.returncode, flush=True)


if __name__=='__main__': main()
