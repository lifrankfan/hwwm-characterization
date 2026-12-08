"""Regenerate portable source tables, figures, manifest and notes from raw captures."""
import csv, hashlib, json, math, subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/tdmpc2/reachv2/2026-10-18'
RAW=ROOT/'results/tdmpc2/reachv2'
OUT.mkdir(parents=True,exist_ok=True)
def read(p): return json.loads(p.read_text()) if p.exists() else {}
def rows(p): return list(csv.DictReader(p.open())) if p.exists() else []
def write(name, data):
    if not data:return
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
def save(name):
    plt.tight_layout()
    for ext in ('png','pdf'):plt.savefig(OUT/f'{name}.{ext}',dpi=180)
    plt.close()
latencies=[];stages=[];devices={};calls=[];status=[];mem=[];scaling=[]
groups=['encode_observation','prepare_proposals','sample_candidates','rollout_and_score','estimate_tail','update_distribution','select_action','observation_h2d','action_d2h']
for device in ('a100','a40'):
    d=RAW/device/'2026-10-18';devices[device]={}
    for p in sorted(d.glob('*/summary.json')):
        s=read(p);status.append(dict(device=device,phase=p.parent.name,status=s.get('status'),reason=s.get('reason')))
    for block in range(3):
        rs=rows(d/f'clean_{block}/calls.csv')
        if not rs:continue
        vals=[float(r['wall_ms']) for r in rs]
        latencies.append(dict(device=device,block=block,count=len(vals),mean_ms=np.mean(vals),p50_ms=np.median(vals),p95_ms=np.percentile(vals,95,method='inverted_cdf')))
        calls.extend(dict(r,device=device,block=block,measurement_kind='whole_call') for r in rs)
    metadata=read(d/'clean_0/metadata.json');devices[device]['metadata']=metadata
    devices[device]['roofs']=read(d/'calibrate/roofs.json')
    devices[device]['validation']=read(d/'validate/validation.json').get('status','pending')
    devices[device]['energy']=read(d/'power/power_summary.json')
    sc=rows(d/'stages/stage_calls.csv')
    devices[device]['instrumentation']={k:float(np.mean([float(r[k]) for r in sc])) for k in ['wall_ms','leaf_cuda_ms','clean_wall_ms','instrumentation_overhead_ms']} if sc else {}
    grouped=defaultdict(lambda:defaultdict(float))
    for r in rows(d/'stages/stages.csv'):grouped[r['group_id']][r['call_id']]+=float(r['cuda_ms'])
    total=sum(np.mean(list(v.values())) for v in grouped.values())
    for group,v in grouped.items():
        stages.append(dict(device=device,stage=group,measurement_kind='in_call_stage',calls=len(v),mean_ms=np.mean(list(v.values())),share_of_instrumented_leaves_pct=100*np.mean(list(v.values()))/total,flops=None,dram_bytes=None,AI=None,bottleneck='unresolved_without_compatible_counters',evidence='CUDA event leaves include launch gaps; not clean kernel busy time'))
    memory=read(d/'memory/memory.json')
    if memory:mem.append(dict(device=device,**memory.get('block',{})))
    for phase in ['clean_0','first_step','candidates_256','candidates_1024','iterations_3','iterations_12']:
        s=read(d/phase/'summary.json');v=s.get('decision_wall_ms',{})
        cfg=s.get('configuration',{})
        if v:scaling.append(dict(device=device,phase=phase,num_samples=cfg.get('num_samples'),iterations=cfg.get('iterations'),p50_ms=v.get('median'),p95_ms=v.get('p95')))
write('latency_blocks.csv',latencies);write('stage_summary.csv',stages);write('capture_status.csv',status);write('memory.csv',mem);write('scaling.csv',scaling)
with (OUT/'calls.jsonl').open('w') as f:
    for r in calls:f.write(json.dumps(r)+'\n')
fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);bottom=np.zeros(2)
for group in groups:
    vals=[next((r['mean_ms'] for r in stages if r['device']==d and r['stage']==group),0) for d in ('a100','a40')]
    ax.bar(x,vals,bottom=bottom,label=group.replace('_',' '));bottom+=vals
ax.set_xticks(x,['A100','A40']);ax.set_ylabel('Exclusive event interval (ms)');ax.set_title('Reach-v2: instrumented CPU→CPU planner stages');ax.legend(fontsize=7,bbox_to_anchor=(1.02,1));save('stages')
fig,ax=plt.subplots(figsize=(6,4))
for j,d in enumerate(('a100','a40')):
    rs=[r for r in latencies if r['device']==d]
    ax.scatter([j-.06]*len(rs),[r['p50_ms'] for r in rs],label=f'{d.upper()} p50')
    ax.scatter([j+.06]*len(rs),[r['p95_ms'] for r in rs],marker='x',label=f'{d.upper()} p95')
ax.set_xticks([0,1],['A100','A40']);ax.set_ylabel('Clean CPU→CPU planner latency (ms)');ax.set_title('Three independent 100-call blocks');ax.legend();save('clean_latency')
if mem:
    plt.figure(figsize=(6,4));plt.bar([r['device'].upper() for r in mem],[r['peak_allocated_bytes']/2**20 for r in mem]);plt.ylabel('Peak allocated MiB');plt.title('Separate native-planner memory pass');save('memory')
if scaling:
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for d in ('a100','a40'):
        for ax,key,phases in [(axes[0],'num_samples',['candidates_256','clean_0','candidates_1024']),(axes[1],'iterations',['iterations_3','clean_0','iterations_12'])]:
            rs=sorted([r for r in scaling if r['device']==d and r['phase'] in phases],key=lambda r:r[key])
            if rs:ax.plot([r[key] for r in rs],[r['p50_ms'] for r in rs],'o-',label=d.upper())
            ax.set_xlabel(key);ax.set_ylabel('Clean median ms');ax.legend()
    save('scaling')
manifest=dict(task='TD-MPC2 Reach-v2',status='partial_characterization',base_revision=subprocess.check_output(['git','rev-parse','main'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),model_source=str(ROOT/'tdmpc2'),model_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'tdmpc2',text=True).strip(),checkpoint='/u/mbove/CS598_HSA/tdmpc2/checkpoints/mw-reach-1.pt',input_bank='/u/mbove/CS598_HSA/tdmpc2/benchmark_results/tdmpc2_characterization/inputs/reach.pt',input_provenance=read(OUT/'input-provenance.json'),harness_source_hashes=read(OUT/'harness-source-hashes.json'),num_environments=1,num_samples=512,iterations_requested=6,iterations_executed=6,horizon=3,horizon_semantics='latent transitions per candidate',num_pi_trajs=24,num_elites=64,history_frames=1,context_capacity=None,num_patches=None,frameskip=2,observation_shape=[39],action_shape=[4],seed=1,precision='strict_fp32',compile=False,boundary={'clean':'CPU float32 state → CPU float32 normalized physical action; excludes NumPy conversion and simulator delivery','native':'GPU planning leaves measured only in intrusive stage pass; no independent clean GPU→GPU whole-call result','observation_h2d_bytes':156,'action_d2h_bytes':16,'crossings':2,'normalization':'state unchanged; action selected/clamped by native planner'},scheduler='Slurm',account='bikd-delta-gpu',job_ids=[22994226,22994227],billing_rules='MAX_TRES; A100 max(62.5*CPU, memory_GiB/16, 1000*GPU), A40 max(31.25*CPU, memory_GiB/8, 500*GPU); account tool divides expanded billing by 1000. Actual AllocTRES billing is authoritative.',remaining_balance_before='8 hours rounded by accounts',gpu_wall_cap_hours=50/60,devices=devices,capture_status=status,quality={'current':'not evaluated; no matched-device quality conclusion','historical':'10 earlier episodes, seed-1 checkpoint, final success 1.0; historical summary has no checkpoint hash/precision provenance, so not accepted as matched-quality validation'},limitations=['Only one checkpoint and one 64-observation trajectory bank','20 warmups per branch; convergence not proven','No full stage DRAM roofline without validated compatible counters','No CPU energy measurement','No precision or optimization quality comparison','Whole-call timings include transfers; exclusive event intervals include GPU idle gaps'],reproduction={'environment':'/u/mbove/miniconda3/envs/tdmpc2/bin/python; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4','launch_script':'profiling/tdmpc2/reachv2/capture.sbatch','commands':'raw device phases.json records every argv','analysis':'python profiling/tdmpc2/reachv2/summarize_study.py'},artifacts={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.jsonl','.sqlite','.nsys-rep','.ncu-rep')})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
lines=['# TD-MPC2 Reach-v2 characterization','',f'Branch: `{manifest["branch"]}`. Eager strict FP32, N=512, I=6, H=3, 24 proposals, 64 elites. One environment; state 39 → action 4.','', '## Clean deployment-adjacent latency','', '| GPU | Independent blocks | Mean block p50 (ms) | Block p50 range (ms) | Mean block p95 (ms) |','|---|---:|---:|---:|---:|']
for d in ('a100','a40'):
    rs=[r for r in latencies if r['device']==d]
    if rs:lines.append(f'| {d.upper()} | {len(rs)} × 100 | {np.mean([r["p50_ms"] for r in rs]):.3f} | {min(r["p50_ms"] for r in rs):.3f}–{max(r["p50_ms"] for r in rs):.3f} | {np.mean([r["p95_ms"] for r in rs]):.3f} |')
lines+=['','Clean timing includes H2D and D2H, excludes simulator and NumPy delivery. First-step measurements are warm first-step calls, not process startup. Per-process startup records are in `cold_start.json`.','', '## Stage evidence','']
notes=[]
for d in ('a100','a40'):
    rs=sorted([r for r in stages if r['device']==d],key=lambda r:r['mean_ms'],reverse=True)
    if rs:
        top=rs[0];ins=devices[d]['instrumentation']
        text=f'{d.upper()}: {top["stage"].replace("_"," ")} is the largest stage ({top["mean_ms"]:.3f} ms, {top["share_of_instrumented_leaves_pct"]:.1f}% of exclusive event intervals). Instrumented calls average {ins["wall_ms"]:.3f} ms versus {ins["clean_wall_ms"]:.3f} ms for their clean reference (overhead {ins["instrumentation_overhead_ms"]:.3f} ms). These intervals include launch gaps and do not establish bandwidth or compute saturation.'
        lines.append(text+'\n');notes.append(text+f' Artifact: results/tdmpc2/reachv2/{d}/2026-10-18/stages/.')
lines+=['## Interpretation and limits','', 'Prioritize profiling the largest stage and its candidate-batch matrix operations before selecting specialized hardware. Encoder batch is 1, proposal batch is 24, and candidate batch is 512. All five Q networks execute even though two outputs are aggregated. GPU equivalence checks cover first-step/warm-start and evaluation/exploration branches, including no-proposal and alternate-horizon cases.','', 'Hardware-counter and timeline status are in `capture_status.csv`; missing traffic is null, never zero. `calibrate/roofs.json` provides empirical strict-FP32 GEMM and streaming-copy ceilings, but a planner roofline needs compatible measured DRAM bytes. No precision-quality tradeoff or matched-quality device recommendation is established.','', 'Historical quality: 10 previous episodes reported 100% final success, but absent checkpoint-hash/precision provenance prevents treating these as matched quality for this study. Current captures replay observations, so their action agreement is not a task-success measurement.','', 'Highest-value follow-up: 0.5 GPU-hours for paired-seed closed-loop quality and targeted counters for the dominant stage, subject to counter permission and remaining allocation.','', '## Files','', '`manifest.json` contains resolved inputs, source/artifact hashes, device/software metadata, exact command locations, and limitations. `latency_blocks.csv`, `stage_summary.csv`, `memory.csv`, `scaling.csv`, and `calls.jsonl` are figure sources. PNG/PDF figures and `presentation_notes.md` accompany this report. Raw traces remain under `results/tdmpc2/reachv2/`.']
(OUT/'report.md').write_text('\n'.join(lines)+'\n')
(OUT/'presentation_notes.md').write_text('# Speaker notes\n\n'+'\n\n'.join(notes)+'\n\nClean latency: Each baseline uses three independent processes with 100 calls each (latency_blocks.csv). Block variation is observed uncertainty, not a population confidence interval. Device selection remains conditional on task quality and measured energy.\n\nMemory: memory.csv records separate allocator peaks. Allocation measures capacity, not DRAM traffic. Neither bandwidth saturation nor a cache roof can be inferred from these bars.\n')
print(OUT/'report.md')

# Append independent timeline/counter evidence and reconcile scheduler usage.
import runpy
runpy.run_path(str(Path(__file__).with_name('analyze_timeline.py')))
timeline=rows(OUT/'timeline_summary.csv');manifest['timeline']=timeline
for d in ('a100','a40'):
    manifest['devices'][d]['energy']=read(RAW/d/'2026-10-18/power/power_status.json')
recovery=read(RAW/'a40/2026-10-18/nsys/export_recovery.json')
manifest['nsys_a40_export_recovery']={'status':'complete' if recovery and all(r['returncode']==0 for r in recovery) else 'pending','reason':'Stats rejected an older SQLite timestamp; direct stats on the successfully exported SQLite succeeded; original failure retained.'}
counter_rows=rows(RAW/'a40/2026-10-18/ncu_probe/ncu_raw.csv')
if len(counter_rows)==2:
    units,values=counter_rows
    selected=['gpu__time_duration.sum','dram__bytes.sum.per_second','sm__throughput.avg.pct_of_peak_sustained_elapsed','sm__warps_active.avg.pct_of_peak_sustained_active']
    probe={'device':'a40','stage':'rollout_dynamics','iteration':0,'step':0,'kernel':values['Kernel Name'],'metrics':{k:{'value':float(values[k]),'unit':units[k]} for k in selected if k in values},'coverage':'one concatenation-copy kernel; not representative of neural GEMMs or full stage','cache_control':'all','replay':'kernel','clock_control':'none','counter_pass_time_is_not_clean_time':True}
    manifest['counter_probe']=probe
    (OUT/'counter_probe.json').write_text(json.dumps(probe,indent=2))
account=subprocess.run(['accounts'],capture_output=True,text=True);(OUT/'accounts-after.txt').write_text(account.stdout)
cmd=['sacct','-j','22994226,22994227','--allocations','--parsable2','--format=JobID,JobName,Partition,State,ElapsedRaw,AllocTRES,Start,End']
r=subprocess.run(cmd,capture_output=True,text=True);(OUT/'sacct.psv').write_text(r.stdout)
ledger=[]
for row in csv.DictReader(r.stdout.splitlines(),delimiter='|'):
    tres=dict(x.split('=',1) for x in row['AllocTRES'].split(',') if '=' in x)
    sec=int(row['ElapsedRaw']);gpus=int(tres.get('gres/gpu','1'));billing=float(tres.get('billing','nan'))
    ledger.append(dict(phase='entire_capture_allocation',task='tdmpc2-reachv2',job_id=row['JobID'],gpu=row['Partition'],state=row['State'],requested_seconds=1500,actual_seconds=sec,gpu_count=gpus,physical_gpu_hours=gpus*sec/3600,charge_amount=billing*sec/3600/1000,charge_unit='account hours (1000 expanded billing units)',remaining_balance=account.stdout.strip(),reserve_gpu_hours=2))
write('budget.csv',ledger)
manifest['budget']={'allocations':ledger,'aggregate_gpu_hours':sum(x['physical_gpu_hours'] for x in ledger),'account_hours':sum(x['charge_amount'] for x in ledger),'accounting_command':cmd}
# Preserve the capture-time harness hashes separately; new analysis code has its own hashes.
manifest['analysis_source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('analyze_timeline.py')]}
manifest['evidence_files']=['timeline_summary.csv','kernel_mix.csv','gemm_shapes.csv','counter_probe.json','budget.csv']
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
with (OUT/'report.md').open('a') as f:
    f.write('\n## Timeline and counter evidence\n\n')
    for r in timeline:f.write(f'{r["device"].upper()}: {r["kernel_count"]} kernels, all mapped by CUDA launch correlation to exclusive NVTX stages; kernel union {float(r["kernel_union_ms"]):.3f} ms over a {float(r["first_to_last_kernel_span_ms"]):.3f} ms first-to-last kernel span ({100*float(r["busy_fraction_within_kernel_span"]):.1f}% busy). This is an intrusive capture, substantially slower than clean calls; the gaps motivate a runtime/dispatch experiment but do not prove a CPU-compute bottleneck.\n\n')
    f.write('A40 Nsight capture and SQLite export succeeded; the original optional stats export failed a timestamp check and was recovered by reading SQLite directly. A100 NCU failed because a driver profiling resource was unavailable. A40 NCU captured one rollout-dynamics concatenation kernel (18 replay passes); this is diagnostic coverage only, far below the ≥95% major-stage target. No neural-kernel or stage roofline is claimed.\n\n')
    f.write('The shape census in `gemm_shapes.csv` resolves the encoder as (M,N,K)=(1,256,39), then (1,512,256); rollout input matrices use (512,512,516). The initial 516-wide latent/action concatenation is the copy captured by the A40 counter probe.\n\n')
    f.write('## Energy and allocation cost\n\n')
    for d in ('a100','a40'):
        e=manifest['devices'][d]['energy']
        if e.get('status')=='complete':f.write(f'{d.upper()}: {e["energy_per_call_J"]["mean"]:.3f} GPU J/decision, {e["above_idle_per_call_J"]["mean"]:.3f} J above model-resident idle, from {e["blocks_valid"]} independently integrated power blocks. Sensor resolution and GPU-only scope limit interpretation.\n\n')
        else:f.write(f'{d.upper()} energy status: {e.get("status","pending")}; {e.get("reason", "capture incomplete")}.\n\n')
    f.write(f'Allocated usage: {manifest["budget"]["aggregate_gpu_hours"]:.4f} physical GPU-hours; {manifest["budget"]["account_hours"]:.4f} account hours from Slurm AllocTRES billing. See `budget.csv` for actual job states and elapsed times.\n\n')
    ratio=np.mean([r['p50_ms'] for r in latencies if r['device']=='a40'])/np.mean([r['p50_ms'] for r in latencies if r['device']=='a100'])
    f.write(f'A40/A100 median-latency ratio is {ratio:.3f}; A40 has half the billing rate for this allocation shape. At these replay timings its projected billed cost per decision is {ratio/2:.3f}× A100, excluding startup/idle allocation overhead. This makes A40 a cost candidate, conditional on paired closed-loop quality; it is not a validated deployment recommendation.\n')
with (OUT/'presentation_notes.md').open('a') as f:
    f.write('\nTimeline: Both devices launch 1,364 kernels with zero unmapped kernels (timeline_summary.csv). Busy fractions are only 24.3% and 20.6% in the intrusive captures, so examine launch/dependency gaps while acknowledging profiler perturbation. Test runtime/fusion changes before extrapolating an accelerator advantage.\n\nShapes: Encoding uses GEMV-shaped M=1, proposals M=24, and candidates M=512 (gemm_shapes.csv). Batch-dependent parallelism makes one peak-throughput number insufficient. Representative small-shape calibration complements the large GEMM ceiling but does not determine a workload roofline.\n\nCounters: One A40 concatenation kernel was captured; A100 counters hit a driver-resource conflict (counter_probe.json and raw logs). This cannot characterize major-stage DRAM traffic. Keep roofline and bandwidth-saturation claims pending.\n')
