"""CPU-only contracts for two separately allocated one-hour Reach jobs."""
from pathlib import Path
import importlib.util
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'reach_sweep_results'
CONFIGS = {name: dict(samples=n, elites=8, iterations=i, horizon=3)
           for name,n,i in [('n64-i3',64,3),('n16-i3',16,3),('n64-i1',64,1),
                            ('n256-i3',256,3),('n64-i6',64,6)]}
TARGETS = ['predictor_attention','predictor_gemm','history_encoder','predictor_early','predictor_late']
PARTS = ['measurements','counters']
WALL_SECONDS = 3600
COLLECT_SECONDS = 3480

def final_module(name):
    directory=ROOT/'experiments/reach_final'
    if str(directory) not in sys.path: sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location('reach_sweep_final_'+name,directory/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def bind_config(common, worker, name):
    """Both native calls and inherited named timing/parity paths use this config."""
    config=dict(CONFIGS[name]);common.CONFIG.clear();common.CONFIG.update(config)
    worker.CONFIG=common.CONFIG
    worker.old.CONFIGS['comparison']=dict(config)
    return config

def plan(part):
    if part not in PARTS: raise ValueError(part)
    result=[]
    def add(config,phase,seconds,block=0):
        result.append(dict(config=config,phase=phase,seconds=seconds,block=block,
                           label=f'{phase}-{block}' if phase=='clean' else phase))
    names=list(CONFIGS)
    if part=='measurements':
        # Rotate configurations between independent processes. Core evidence first.
        for block in range(3):
            for name,cap in zip(names,[90,45,45,260,140]):add(name,'clean',cap,block)
        for phase,caps in [('diagnostics',[60,40,40,130,80]),
                           ('timeline',[45,35,35,85,60]),
                           ('energy',[50,40,40,100,70]),
                           ('isolated-energy',[110,95,95,180,125])]:
            for name,cap in zip(names,caps):add(name,phase,cap)
    else:
        add('n64-i3','probe',100);add('n64-i3','calibrate',140)
        # Round-robin by family: every configuration gets attention/GEMM first.
        for target in TARGETS:
            for name,cap in zip(names,[110,80,90,170,120]):
                add(name,'counter-'+target,cap)
    assert sum(x['seconds'] for x in result) < COLLECT_SECONDS
    return result

def available_seconds(cap, deadline, now):
    return max(0,min(cap,math.floor(deadline-now-15)))

def config_id(config):
    return f"N{config['samples']}-E{config['elites']}-I{config['iterations']}-futureH{config['horizon']}"
