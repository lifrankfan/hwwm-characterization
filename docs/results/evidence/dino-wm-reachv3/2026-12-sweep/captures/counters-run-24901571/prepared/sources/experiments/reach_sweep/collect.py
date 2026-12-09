#!/usr/bin/env python3
"""Prepare once; run either one-hour part inside a separate allocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from contextlib import redirect_stdout
import io
from suite import ROOT,HERE,OUTPUT,CONFIGS,PARTS,COLLECT_SECONDS,WALL_SECONDS,plan,available_seconds,final_module

def prepare(a):
    original=final_module('collect')
    print('Preparing and hashing Reach assets on CPU...',flush=True)
    with redirect_stdout(io.StringIO()):original.prepare(a)
    import common
    manifest=json.loads((a.prepared/'manifest.json').read_text())
    for source in HERE.iterdir():
        if source.is_file():
            manifest['source_and_asset_sha256'][str(source.resolve())]=common.sha(source)
            dest=a.prepared/'sources/experiments/reach_sweep'/source.name
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    manifest.update(collection_suite='reach_sweep',profile='reach-sweep-two-one-hour-jobs',
        configs=CONFIGS,collection_config=None,collection_phases={p:plan(p) for p in PARTS},
        allocation_cap_seconds_per_gpu=WALL_SECONDS,normal_hard_cap_seconds=WALL_SECONDS,
        total_max_gpu_hours=2,quality_scheduled=False,paired_interventions_scheduled=False,
        commands={'measurements':'bash experiments/reach_sweep/run-part.sh measurements',
                  'counters':'bash experiments/reach_sweep/run-part.sh counters',
                  'report':'python experiments/reach_sweep/report.py MEASUREMENT_RUN COUNTER_RUN'},
        clean_protocol={'processes':3,'measured_calls_per_process':6,'max_warmup_calls':15,
                        'unconverged_policy':'descriptive only; never mark stable'},
        counter_scope='Five selected invocations per configuration; parent/child overlap; budgeted attempts')
    common.dump(a.prepared/'manifest.json',manifest)
    print('Sweep prepared. Submit the two separate one-hour jobs in README.md; no jobs submitted.')

def run(a):
    start=time.monotonic();deadline=start+COLLECT_SECONDS
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Requires a one-GPU Slurm allocation')
    helper=final_module('collect');analysis=final_module('assemble')
    import common
    manifest=json.loads((a.prepared/'manifest.json').read_text())
    if manifest.get('collection_suite')!='reach_sweep':raise ValueError('Prepare using reach_sweep/collect.py')
    for path,digest in manifest['source_and_asset_sha256'].items():
        if not Path(path).is_file() or common.sha(path)!=digest:raise ValueError('Changed source/asset; prepare fresh: '+path)
    tools=helper.discover()
    if not tools['ready']:raise RuntimeError('Nsight preflight failed: '+json.dumps(tools))
    import torch
    if torch.cuda.device_count()!=1 or 'a40' not in torch.cuda.get_device_name(0).lower():raise ValueError('Requires one A40')
    out=OUTPUT/'captures'/f"{a.part}-run-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(a.prepared,out/'prepared')
    common.dump(out/'allocation.json',dict(part=a.part,job=os.environ['SLURM_JOB_ID'],
        gpu=torch.cuda.get_device_name(0),cap_seconds=WALL_SECONDS,start_unix=time.time(),
        prepared_manifest_sha256=common.sha(a.prepared/'manifest.json'),tools=tools,
        scheduler=helper.query(['scontrol','show','job',os.environ['SLURM_JOB_ID']])))
    statuses=[];probe_passed=False
    for task in plan(a.part):
        cfg=task['config'];phase=task['phase'];label=task['label'];base=out/cfg;base.mkdir(exist_ok=True)
        seconds=available_seconds(task['seconds'],deadline,time.monotonic())
        row=dict(task)
        if seconds<25:row.update(status='skipped_budget')
        elif phase.startswith('counter-') and not probe_passed:row.update(status='blocked_probe')
        else:
            args=[sys.executable,str(HERE/'worker.py'),'--prepared',str(a.prepared),
                  '--output',str(base/label),'--config-id',cfg,'--phase',phase,
                  '--seconds',str(seconds-8),'--block',str(task['block'])]
            prefix=[]
            if phase=='probe' or phase.startswith('counter-'):
                # Only metrics needed for scalar rooflines; no expensive extra section replay.
                prefix=helper.ncu_args(tools['ncu'],base,label,probe=phase=='probe',roofline=False)
            elif phase=='timeline':
                prefix=[tools['nsys'],'profile','--trace=cuda,nvtx,osrt','--sample=none',
                    '--capture-range=cudaProfilerApi','--capture-range-end=stop',
                    '--output='+str(base/'timeline'),'--force-overwrite=false']
            common.dump(out/'phase-status.json',statuses+[dict(row,status='running',command=prefix+args)])
            before=time.monotonic();rc=helper.bounded(prefix+args,base/(label+'.log'),seconds)
            row.update(status='executed' if rc==0 else 'partial_or_failed',exit_code=rc,
                       elapsed_seconds=time.monotonic()-before,actual_cap_seconds=seconds)
            if phase=='probe':
                samples=analysis.metrics(base/'probe-metrics.csv')
                probe_passed=rc==0 and any(r['counter_seconds'] and r['dram_read_bytes'] is not None and
                    r['dram_write_bytes'] is not None for r in samples)
                row['probe_accepted']=probe_passed
                if not probe_passed:row['status']='failed_probe'
        statuses.append(row);common.dump(out/'phase-status.json',statuses)
        print(cfg,phase,row['status'],flush=True)
    changed=[p for p,h in manifest['source_and_asset_sha256'].items() if not Path(p).exists() or common.sha(p)!=h]
    common.dump(out/'completion.json',dict(status='executed' if not changed and all(r['status']=='executed' for r in statuses) else 'partial',
        elapsed_seconds=time.monotonic()-start,changed_files=changed,
        note='Process exits do not establish evidence validity; run report.py on CPU after both jobs'))
    print(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','tools','prepare','run'])
    p.add_argument('--part',choices=PARTS);p.add_argument('--prepared',type=Path,default=OUTPUT/'prepared-v1')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth')
    p.add_argument('--config',type=Path);a=p.parse_args()
    if a.mode=='plan':print(json.dumps({name:{'wall_cap_seconds':WALL_SECONDS,'phase_caps_seconds':sum(t['seconds'] for t in plan(name)),'tasks':plan(name)} for name in PARTS},indent=2))
    elif a.mode=='tools':print(json.dumps(final_module('collect').discover(),indent=2))
    elif a.mode=='prepare':prepare(a)
    elif not a.part:p.error('--part is required for run')
    else:run(a)

if __name__=='__main__':main()
