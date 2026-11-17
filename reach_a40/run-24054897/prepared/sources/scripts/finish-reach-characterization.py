#!/usr/bin/env python3
"""CPU-only plan-format handoff, figures, profiler exports and accounting; no submission."""
import argparse,ast,csv,hashlib,json,math,os,re,shutil,sqlite3,statistics as st,subprocess,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NCU='/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/12.9/Nsight_Compute/ncu'

def records(f):
    rows=[]
    if not f.exists():return rows
    for s in f.read_text().splitlines():
        try:rows.append(json.loads(s))
        except json.JSONDecodeError:pass
    return rows

def csvrows(f):return list(csv.DictReader(f.open())) if f.exists() else []
def savecsv(f,rows):
    if rows:
        with f.open('w') as out:
            w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def dump(f,x):f.write_text(json.dumps(x,indent=2,default=str)+'\n')
def command(cmd,log,timeout=300):
    try:
        r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=timeout)
        log.write_text(r.stdout+'\nSTDERR\n'+r.stderr);return r.returncode,r.stdout
    except Exception as e:log.write_text(repr(e));return -1,''
def union(intervals):
    total=0;last=None
    for a,b in sorted(intervals):
        if last is None:last=[a,b]
        elif a>last[1]:total+=last[1]-last[0];last=[a,b]
        else:last[1]=max(last[1],b)
    return total+(last[1]-last[0] if last else 0)
def family(name):
    name=name.lower()
    for label,words in [('GEMM',['gemm','gemv','cutlass']),('Attention/softmax',['softmax','attention']),('Convolution',['conv','cudnn']),('Normalization/reduction',['norm','reduce','reduction']),('Sort/selection',['sort','topk','gather']),('RNG',['rand','philox']),('Copy/elementwise',['copy','elementwise','vectorized'])]:
        if any(x in name for x in words):return label
    return 'Other/unclassified'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('job');p.add_argument('--run-root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--jobs',nargs='+');a=p.parse_args()
    run=a.run_root or ROOT/'outputs/dino-wm/reach-v3/a100'/a.job
    out=a.output or run.with_name(a.job+'-report')
    if not out.exists():
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR='/tmp/reach-matplotlib')
        subprocess.run([sys.executable,str(ROOT/'scripts/report-reach-characterization.py'),str(run),'--output',str(out),'--figures'],env=env,check=True)
    exports=out/'profiler';exports.mkdir(exist_ok=True)
    code,accounting=command(['sacct','-j',','.join(a.jobs or [a.job]),'--allocations','--parsable2','--format=JobID,State,ElapsedRaw,AllocTRES,Start,End'],out/'slurm-accounting.txt')
    accounts=[x for x in csv.DictReader(accounting.splitlines(),delimiter='|') if x['JobID'] in (a.jobs or [a.job])]
    if a.jobs and len(accounts)!=len(set(a.jobs)):raise ValueError('Missing scheduler accounting for one or more chunks')
    account=accounts[0].copy() if accounts else {}
    if len(accounts)>1:
        rates=[tuple(re.search(r'(?:^|,)'+key+r'=(\d+)(?:,|$)',x['AllocTRES']).group(1) for key in ['billing','gres/gpu']) for x in accounts]
        if len(set(rates))!=1:raise ValueError('Mixed billing/GPU rates require separate accounting')
        account.update(JobID=','.join(x['JobID'] for x in accounts),State='; '.join(x['JobID']+': '+x['State'] for x in accounts),ElapsedRaw=str(sum(int(x['ElapsedRaw']) for x in accounts)))
    command(['accounts'],out/'remaining-allocation.txt')
    manifest=json.loads((run/'manifest.json').read_text()) if (run/'manifest.json').exists() else {}
    phase_status=csvrows(run/'budget.csv');summaries=csvrows(out/'summary.csv');stages=csvrows(out/'stage_summary.csv')
    baseline=[x for x in summaries if x['block'].startswith('clean-')]
    memory=[]
    for f in sorted(run.glob('*/calls.jsonl')):
        by=defaultdict(list)
        for x in records(f):
            if x.get('kind')=='call' and x.get('phase')=='measured':by[x['samples']].append(x)
        for n,rows in by.items():
            memory.append(dict(block=f.parent.name,samples=n,iterations=rows[0]['iterations'],measured_calls=len(rows),
                peak_allocated_GiB=max(x['peak_allocated_bytes'] for x in rows)/2**30,
                peak_reserved_GiB=max(x['peak_reserved_bytes'] for x in rows)/2**30,
                peak_RSS_GiB=max(x.get('max_rss_kib',0) for x in rows)/2**20))
    savecsv(out/'memory.csv',memory)
    shapes=[]
    for x in csvrows(run/'trace/operators.csv'):
        try:
            ss=ast.literal_eval(x['input_shapes']);name=x['operator'];batch=1
            if name in ['aten::mm','aten::matmul'] and len(ss)>=2 and len(ss[0])==len(ss[1])==2:
                M,K=ss[0];K2,N=ss[1]
            elif name=='aten::bmm' and len(ss)>=2 and len(ss[0])==len(ss[1])==3:
                batch,M,K=ss[0];b2,K2,N=ss[1]
                if b2!=batch:continue
            elif name=='aten::addmm' and len(ss)>=3 and len(ss[1])==len(ss[2])==2:
                M,K=ss[1];K2,N=ss[2]
            else:continue
            if K!=K2:continue
            shapes.append(dict(operator=name,M_gemm=M,N_gemm=N,K_gemm=K,batch=batch,count=int(x['count']),
                analytic_FLOPs_per_invocation=2*batch*M*N*K,source='framework shape census; useful analytic multiply-add work, not hardware counters',
                self_device_us=x.get('self_device_us')))
        except (ValueError,SyntaxError,TypeError):continue
    savecsv(out/'gemm-shapes.csv',shapes)
    profiler_status={};rep=run/'timeline.nsys-rep'
    if rep.exists():
        reports='cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_gpu_proj_sum,nvtx_kern_sum,cuda_gpu_trace'
        code,_=command(['nsys','stats','--report',reports,'--format','csv','--output',str(exports/'nsys'),str(rep)],exports/'stats.log',600)
        profiler_status['nsys_stats_exit']=code
        sqlite=exports/'timeline.sqlite'
        code,_=command(['nsys','export','--type','sqlite','--output',str(sqlite),str(rep)],exports/'sqlite-export.log',600)
        profiler_status['nsys_export_exit']=code
    kernel_rows=[];trace_rows=[];timeline={};sqlite=exports/'timeline.sqlite'
    if sqlite.exists():
        try:
            db=sqlite3.connect(f'file:{sqlite}?mode=ro',uri=True);db.row_factory=sqlite3.Row
            tables={x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            names={x[0]:x[1] for x in db.execute('SELECT id,value FROM StringIds')} if 'StringIds' in tables else {}
            totals=defaultdict(list);intervals=[]
            for x in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL'):
                name=names.get(x['demangledName'],str(x['demangledName']));start=x['start'];end=x['end'];intervals.append((start,end));totals[name].append(end-start)
                trace_rows.append(dict(kind='kernel',start_ns=start,end_ns=end,stream=x['streamId'],name=name,family=family(name)))
            for tab,label in [('CUPTI_ACTIVITY_KIND_MEMCPY','copy'),('CUPTI_ACTIVITY_KIND_RUNTIME','CPU CUDA API')]:
                if tab in tables:
                    for x in db.execute('SELECT * FROM '+tab):
                        trace_rows.append(dict(kind=label,start_ns=x['start'],end_ns=x['end'],stream=x['streamId'] if 'streamId' in x.keys() else None,
                            name=names.get(x['nameId'],'') if 'nameId' in x.keys() else str(x['copyKind']),family=label))
            total=sum(sum(v) for v in totals.values());cumulative=0
            for name,v in sorted(totals.items(),key=lambda kv:sum(kv[1]),reverse=True):
                cumulative+=sum(v);kernel_rows.append(dict(name=name,family=family(name),invocations=len(v),total_gpu_seconds=sum(v)/1e9,
                    mean_gpu_us=st.mean(v)/1000,time_share=sum(v)/total,cumulative_share=cumulative/total))
            if intervals:
                span=max(x[1] for x in intervals)-min(x[0] for x in intervals)
                timeline=dict(kernel_invocations=len(intervals),kernel_sum_seconds=total/1e9,kernel_busy_union_seconds=union(intervals)/1e9,
                    first_to_last_kernel_span_seconds=span/1e9,busy_fraction_of_kernel_envelope=union(intervals)/span,
                    caveat='Envelope excludes planner work before first and after last kernel; concurrent kernels unioned. Not full-call occupancy or SM utilization.')
            db.close()
        except Exception as e:profiler_status['sqlite_analysis_error']=repr(e)
    savecsv(out/'kernel-ranking.csv',kernel_rows);savecsv(out/'timeline-events.csv',trace_rows);dump(out/'timeline-summary.json',timeline)
    if (run/'counters.ncu-rep').exists():
        code,raw=command([NCU,'--import',str(run/'counters.ncu-rep'),'--csv','--page','raw'],exports/'ncu-export.log',300)
        (exports/'ncu-raw.csv').write_text(raw);profiler_status['ncu_export_exit']=code
    # A one-launch sample does not imply coverage; leave unreviewed counter/roofline claims null.
    dump(out/'counter-coverage.json',dict(kernel_time_coverage=None,stage_coverage=None,reason='Initial capture selects one matching GEMM; occurrence/shape mapping and matching counter conversion require review.',profiler_status=profiler_status))
    roofs=json.loads((run/'calibrate/roofs.json').read_text()) if (run/'calibrate/roofs.json').exists() else {}
    dump(out/'roofs.json',roofs or {'status':'unavailable','reason':'calibration did not produce output'})
    elapsed=int(account.get('ElapsedRaw','0') or 0);gpu_match=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',account.get('AllocTRES',''));gpus=int(gpu_match.group(1)) if gpu_match else None
    billing_match=re.search(r'(?:^|,)billing=(\d+)(?:,|$)',account.get('AllocTRES',''));billing=int(billing_match.group(1)) if billing_match else None
    budget=dict(job_id=a.job,scheduler=account,individual_jobs=accounts,actual_elapsed_seconds=elapsed,gpu_count=gpus,physical_gpu_hours=elapsed*gpus/3600 if gpus is not None else None,
        site_charge_hours=elapsed*billing/3600/1000 if billing is not None else None,site_charge_rule='Slurm MAX_TRES; accounting billing units / 1000 = site allocation hours; derived from site accounts tool',phase_ledger=phase_status)
    dump(out/'budget.json',budget)
    final_budget=[]
    for phase in phase_status:
        seconds=int(phase['actual_seconds'])
        final_budget.append(dict(phase=phase['phase'],task='reach-v3',gpu='A100-SXM4-40GB',requested_seconds=phase['requested_seconds'],actual_seconds=seconds,gpu_count=1,physical_gpu_hours=seconds/3600,charge_amount=seconds*billing/3600/1000 if billing else None,charge_unit='site allocation hours',remaining_balance=None,exit_code=phase['exit_code']))
    if final_budget:
        overhead=max(0,elapsed-sum(x['actual_seconds'] for x in final_budget))
        final_budget.append(dict(phase='outer-job-overhead',task='reach-v3',gpu='A100-SXM4-40GB',requested_seconds=None,actual_seconds=overhead,gpu_count=gpus,physical_gpu_hours=overhead*gpus/3600 if gpus else None,charge_amount=overhead*billing/3600/1000 if billing else None,charge_unit='site allocation hours',remaining_balance=None,exit_code=None))
    savecsv(out/'budget.csv',final_budget)
    snapshots=out/'analysis-source';snapshots.mkdir(exist_ok=True)
    analysis_hashes={}
    for script in ['report-reach-characterization.py','finish-reach-characterization.py']:
        source=ROOT/'scripts'/script;shutil.copy2(source,snapshots/script);analysis_hashes[script]=hashlib.sha256(source.read_bytes()).hexdigest()
    for row in stages:row.update(gpu='A100-SXM4-40GB',num_samples=300,iterations=10,horizon=5,precision='FP32 TF32 disabled')
    savecsv(out/'stage_summary.csv',stages)
    manifest.update(analysis_source_sha256=analysis_hashes,job_id=a.job,actual_run_root=str(run),report_root=str(out),budget=budget,
        validation_status=json.loads((run/'stages/equivalence.json').read_text()) if (run/'stages/equivalence.json').exists() else {'status':'GPU equivalence unavailable'},
        available_artifacts=[str(f.relative_to(run)) for f in run.rglob('*') if f.is_file()],
        measurement_gaps=['one GPU only','closed-loop quality not measured','precision sensitivity not measured','counter-based DRAM roofline and >=95% stage coverage not established'])
    dump(out/'manifest.json',manifest)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=180)
        plt.close(fig)
    table=[['Task / planner','Reach-v3 / DINO-WM CEM'],['Boundary','CPU observations → normalized CPU [5,4] sequence'],['Baseline','N=300, I=10, H=5 future controls, E=30'],['History / prediction','3 frames; 50 predictor calls / decision'],['Precision','FP32, TF32 disabled'],['Quality / comparison','Not evaluated / one GPU only']]
    savecsv(out/'workload.csv',[dict(field=k,value=v) for k,v in table]);fig,ax=plt.subplots(figsize=(10,4));ax.axis('off');ax.table(cellText=table,colWidths=[.25,.75],loc='center',cellLoc='left').scale(1,1.8);ax.set_title('Reach-v3 / DINO-WM: workload and measurement boundary');save(fig,'01-workload')
    target=[x for x in summaries if x['block'].startswith('clean-') or x['block']=='scaling']
    if target:
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for x in target:
            axs[0].scatter(int(x['samples']),float(x['median_seconds']),label=x['block'])
            if x['median_joules']:axs[1].scatter(int(x['samples']),float(x['median_joules']))
        axs[0].set(xlabel='Samples (I=10, H=5, E=30)',ylabel='Median planning seconds');axs[1].set(xlabel='Samples (I=10, H=5, E=30)',ylabel='Median GPU joules / decision');axs[0].legend(fontsize=8);fig.suptitle('Reach-v3: candidate scaling and GPU energy');save(fig,'06-scaling-energy')
    mm=[x for x in memory if x['block'].startswith('clean-') or x['block']=='scaling']
    if mm:
        fig,ax=plt.subplots(figsize=(7,4));ax.scatter([x['samples'] for x in mm],[x['peak_allocated_GiB'] for x in mm],label='Allocated');ax.scatter([x['samples'] for x in mm],[x['peak_reserved_GiB'] for x in mm],label='Reserved');ax.set(xlabel='Samples',ylabel='Peak GiB',title='Reach-v3: allocator capacity (not DRAM traffic)');ax.legend();save(fig,'07-memory')
    if kernel_rows:
        fam=defaultdict(float)
        for x in kernel_rows:fam[x['family']]+=x['total_gpu_seconds']
        savecsv(out/'kernel-families.csv',[dict(family=k,gpu_seconds=v) for k,v in fam.items()]);fig,ax=plt.subplots(figsize=(8,4));ax.barh(list(fam),list(fam.values()));ax.set(xlabel='Summed GPU kernel seconds',title='Reach-v3: captured kernel families');save(fig,'03-kernel-families')
    if trace_rows:
        start=min(x['start_ns'] for x in trace_rows);fig,axs=plt.subplots(2,1,figsize=(12,6))
        for ax,window in zip(axs,[None,1.0]):
            for kind,y,color in [('CPU CUDA API',2,'#777777'),('kernel',1,'#4477aa'),('copy',0,'#ee7733')]:
                spans=[((x['start_ns']-start)/1e9,(x['end_ns']-x['start_ns'])/1e9) for x in trace_rows if x['kind']==kind and (window is None or x['start_ns']<start+window*1e9)]
                ax.broken_barh(spans,(y-.3,.6),facecolors=color)
            ax.set_yticks([0,1,2],['GPU copies','GPU kernels','CPU CUDA APIs']);ax.set_xlabel('Seconds from first captured event')
            if window:ax.set_xlim(0,window)
        fig.suptitle('Reach-v3 execution timeline: full capture and first-second zoom');save(fig,'04-timeline')
    lines=['# Reach-v3 / DINO-WM characterization results','',f'Job **{a.job}** — scheduler state **{account.get("State","unknown")}**. This is the Reach-only application of `characerization_plan.md`.','',
        '## Workload and correctness','', 'Baseline: one environment, 300 samples, 30 elites, 10 CEM iterations, five future controls, three history frames; FP32 with TF32 disabled. Returns a normalized CPU [5,4] action sequence; excludes simulator/rendering. Check `manifest.json` for assets, hashes and equivalence results.','',
        '## Clean latency, energy and memory','', '| Block | N | I | Calls | Median s | p95 s | Median GPU J | Above-idle J |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in summaries:lines.append(f"| {x['block']} | {x['samples']} | {x['iterations']} | {x['measured_calls']} | {float(x['median_seconds']):.4f} | {float(x['p95_seconds']):.4f} | {x['median_joules'] or 'Unavailable'} | {x['median_above_idle_joules'] or 'Unavailable'} |")
    lines+=['','Baseline inference comes from clean-* blocks only; trace/counter phases are diagnostic. Percentiles use interpolation. Small diagnostic samples do not establish tail latency. Block uncertainty is in `uncertainty.json`; memory peaks in `memory.csv`. GPU energy excludes CPU/system energy.','',
        '## Stage breakdown','', 'See `stage_summary.csv`, `stages.csv`, `stage-time.pdf` and `instrumentation-overhead.csv`. Only exclusive synchronized stage intervals are summed. Instrumented time and clean latency remain separate; unresolved rollout assembly is not falsely assigned to neural prediction.','',
        '## Shapes, timeline and kernels','', f'{len(shapes)} matrix-shape records and {len(kernel_rows)} ranked kernel names were extracted. See `gemm-shapes.csv`, `kernel-ranking.csv`, `timeline-summary.json`, and raw exports under `profiler/`. Analytic FLOPs are explicitly labeled; invocation count is not time share. NVTX projected ranges can overlap and must not be summed as exclusive GPU time.','',
        '## Roofline and hardware interpretation','', 'Empirical strict-FP32 GEMM and effective streaming-copy measurements are in `roofs.json` when calibration succeeds. Effective copy payload is not measured DRAM traffic. The initial one-launch counter probe does not establish ≥95% stage coverage or a full measured roofline; coverage stays null until kernel/shape/occurrence mapping and metric conversion are reviewed. No compute-bound/bandwidth-bound label is inferred from high utilization.','',
        '## Budget and completion','',f'Actual physical GPU-hours: **{budget["physical_gpu_hours"]}**. Site charge hours: **{budget["site_charge_hours"]}**. See `budget.json`, `slurm-accounting.txt`, and `remaining-allocation.txt`; phase failures/timeouts are retained in the ledger.','',
        '## Plan coverage and missing measurements','', '| Plan figure | Delivered evidence / status |','|---|---|',
        '| 1 Workload | 01-workload PNG/PDF and workload.csv |', '| 2 Where time goes | clean-latency and stage-time PNG/PDF; overhead CSV |',
        '| 3 Shapes | gemm-shapes.csv, module-shapes.json; kernel-family figure if capture available |',
        '| 4 GPU waits | Timeline figure/CSV when capture available; no causal CPU bottleneck claim |',
        '| 5 Roofline | Calibration and bounded counter export; full counter-based roofline unestablished |',
        '| 6 Scaling | 06-scaling-energy; only candidate dimension collected |',
        '| 7 Memory | 07-memory plus memory.csv; DRAM traffic unavailable until counters analyzed |',
        '| 8 Device comparison | Not collected: one A100 target |',
        '| 9 Quality / precision | Not collected; no quality equivalence or optimum claimed |',
        '| 10 Hardware recommendation | Evidence-limited recommendations below |','',
        '## Evidence-limited recommendation','',
        'Prioritize the largest exclusive measured stage for follow-up; use trace-correlated shapes and kernels to test whether compute, memory traffic or launch gaps limit it. Repeated candidate-history encoding is a source-level reuse opportunity, not a demonstrated speedup. Select further counter kernels from the ranked table before proposing specialized hardware; establish actual coverage and quality before recommending a deployment change.','',
        '## Presentation and reproduction','', 'Speaker notes are in `presentation_notes.md`; every figure retains CSV/JSON source. Scripts: `report-reach-characterization.py` and `finish-reach-characterization.py`. Raw measurements remain in the sibling job directory. No measured graph is fabricated for an unavailable result.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    notes=(out/'presentation_notes.md').read_text()
    notes+='\n## Timeline, shapes and budget\n\n'
    notes+=f'Observation: the captured census contains {len(shapes)} matrix-shape rows and {len(kernel_rows)} distinct ranked kernel names. Interpretation: these describe the captured baseline rather than an isolated batch-one benchmark. Hardware implication and limit: use their duration and shape coverage to select follow-up counters; do not infer a bottleneck from operator names alone.\n\n'
    notes+=f'Observation: scheduler accounting reports {elapsed} seconds and {budget["physical_gpu_hours"]} physical GPU-hours. Interpretation: this includes allocated setup, tracing, replay and idle time. Hardware implication and limit: compare cost only under the same site charging rule and task-quality requirement.\n'
    (out/'presentation_notes.md').write_text(notes)
    dump(out/'completion.json',dict(job=a.job,scheduler_state=account.get('State'),report_status='generated',results=str(out/'RESULTS.md'),missing=manifest['measurement_gaps']))
    print(out/'RESULTS.md')
if __name__=='__main__':main()
