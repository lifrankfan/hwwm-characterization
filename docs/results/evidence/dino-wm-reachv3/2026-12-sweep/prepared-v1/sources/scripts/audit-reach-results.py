#!/usr/bin/env python3
"""CPU-only recovery/audit of the published Reach package; never launches inference/jobs."""
import argparse,ast,bisect,csv,hashlib,json,math,re,shutil,sqlite3,statistics as st
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def writecsv(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def records(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def percentile(values,q):
    v=sorted(values);pos=(len(v)-1)*q;i=int(pos);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(pos-i)
def family(name):
    # Convolution implemented with SGEMM remains convolution in an operation-family chart.
    s=name.lower()
    if any(x in s for x in ['convolve','conv2d','cudnn','convolution']):return 'Convolution'
    for label,tokens in [('GEMM',['gemm','gemv','cutlass']),('Attention/softmax',['softmax','attention']),('Normalization/reduction',['norm','reduce','reduction']),('Sort/selection',['sort','topk','gather']),('RNG',['rand','philox']),('Copy/elementwise',['copy','elementwise','vectorized'])]:
        if any(x in s for x in tokens):return label
    return 'Other/unclassified'
def role(block):
    return 'primary clean baseline' if block.startswith('clean-') else {'scaling':'clean candidate sweep','stages':'paired clean reference in instrumented process','trace':'Nsight process diagnostic','counter-input':'Nsight Compute process diagnostic'}.get(block,'diagnostic')
def segment_integral(power,start,end):
    times=[x[0] for x in power]
    if start<times[0] or end>times[-1]:raise ValueError('No telemetry coverage')
    left=bisect.bisect_right(times,start)-1;right=bisect.bisect_left(times,end)
    if any(times[i+1]-times[i]>1 for i in range(left,right)):raise ValueError('Telemetry gap >1s')
    def at(t):
        i=min(bisect.bisect_right(times,t)-1,len(times)-2);a,p=power[i];b,q=power[i+1];return p+(q-p)*(t-a)/(b-a)
    v=[(start,at(start)),*[(t,p) for t,p in power if start<t<end],(end,at(end))]
    return sum((b-a)*(p+q)/2 for (a,p),(b,q) in zip(v,v[1:]))

def recover(package):
    raw=package/'raw';tables=package/'tables';meta=package/'metadata'
    raw_hashes={str(p.relative_to(package)):sha(p) for p in raw.rglob('*') if p.is_file()}
    startup=[];hardware=[];energy=[];scaling=[];telemetry=[];roles=[]
    for jobdir in sorted(raw.iterdir()):
        power=[];samples=[]
        if (jobdir/'power.csv').exists():
            for line in csv.reader((jobdir/'power.csv').read_text().splitlines()):
                t=datetime.strptime(line[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
                samples.append((t,*map(float,line[1:])));power.append((t,float(line[1])))
        for hf in sorted(jobdir.glob('*/hardware.json')):
            h=json.loads(hf.read_text());block=hf.parent.name;sm=h['nvidia_smi']['stdout']
            def capture(pattern):
                match=re.search(pattern,sm);return match.group(1).strip() if match else None
            hardware.append(dict(job=jobdir.name,block=block,measurement_context=role(block),gpu=h['gpu'],weight_bytes=h['weight_bytes'],buffer_bytes=h['buffer_bytes'],resident_tensor_bytes=h['weight_bytes']+h['buffer_bytes'],cpu_affinity=json.dumps(h['cpu_affinity']),torch=h['torch'],cuda_runtime=h['cuda'],driver_version=capture(r'Driver Version\s*:\s*([^\n]+)'),power_cap_watts=capture(r'Current Power Limit\s*:\s*([\d.]+) W'),encoder_image_size=h['encoder_image_size'],patch_size=h['patch_size'],encoder_width=h['encoder_width'],conditioning_width=h['conditioning_width']))
        for path in sorted(jobdir.glob('*/calls.jsonl')):
            data=records(path);block=path.parent.name;calls=[x for x in data if x.get('kind')=='call'];points=defaultdict(list)
            for x in calls:points[x['samples']].append(x)
            idle={x['position']:x for x in data if x.get('kind')=='idle'}
            idle_watts={}
            for k,x in idle.items():
                a=x['start_unix_ns']/1e9;b=x['end_unix_ns']/1e9
                idle_watts[k]=segment_integral(power,a,b)/(b-a)
            for n,cs in points.items():
                measured=[x for x in cs if x['phase']=='measured'];walls=[x['wall_seconds'] for x in measured]
                if not walls:continue
                warm=[x['wall_seconds'] for x in cs if x['phase']=='warmup'];first=next(x['wall_seconds'] for x in cs if x['phase']=='first');median=st.median(walls)
                startup.append(dict(job=jobdir.name,block=block,samples=n,iterations=cs[0]['iterations'],measurement_context=role(block),first_seconds=first,warmup_1_seconds=warm[0],warmup_2_seconds=warm[1],measured_calls=len(walls),median_seconds=median,p95_seconds=percentile(walls,.95) if len(walls)>1 else None,first_minus_median_seconds=first-median,last_warmup_relative_percent=100*(warm[-1]/median-1),first_half_to_second_half_percent=100*(st.median(walls[len(walls)//2:])/st.median(walls[:len(walls)//2])-1) if len(walls)>1 else None,process_elapsed_seconds=next((x['elapsed_seconds'] for x in data if x.get('kind')=='complete'),None),first_call_caveat='Not a cold process boundary; model already loaded. Stages first call follows two audit calls.'))
                joules=[segment_integral(power,x['start_unix_ns']/1e9,x['end_unix_ns']/1e9) for x in measured]
                duration=sum((x['end_unix_ns']-x['start_unix_ns'])/1e9 for x in measured)
                energy.append(dict(job=jobdir.name,block=block,samples=n,measurement_context=role(block),measured_calls=len(walls),total_joules=sum(joules),mean_joules=st.mean(joules),median_joules=st.median(joules),time_weighted_watts=sum(joules)/duration,idle_before_watts=idle_watts.get('model_resident_before'),idle_after_watts=idle_watts.get('model_resident_after'),idle_caveat=('Five-second endpoint windows; thermal/clock settling not established.' + (' Two candidate points share the same idle windows.' if block=='scaling' else '')) if idle_watts else 'Idle not recorded for this phase'))
                active=[x for x in samples if any(c['start_unix_ns']/1e9<=x[0]<=c['end_unix_ns']/1e9 for c in measured)]
                for label,index in [('power_watts',1),('gpu_utilization_percent',2),('device_memory_MiB',3),('SM_clock_MHz',4),('memory_clock_MHz',5),('temperature_C',6)]:
                    values=[x[index] for x in active];telemetry.append(dict(job=jobdir.name,block=block,samples=n,metric=label,sample_count=len(values),minimum=min(values),sample_mean=st.mean(values),maximum=max(values)))
                if block=='scaling' or block.startswith('clean-'):
                    scaling.append(dict(job=jobdir.name,block=block,samples=n,iterations=cs[0]['iterations'],horizon=cs[0]['horizon'],median_seconds=median,candidate_steps_per_second=n*cs[0]['iterations']*cs[0]['horizon']/median,ms_per_sample_iteration=1000*median/(n*cs[0]['iterations']),peak_allocated_GiB=max(c['peak_allocated_bytes'] for c in measured)/2**30,comparison_scope='150 vs 450 same node/process; N=300 is separate baseline node'))
    for name,data in [('startup-warmup.csv',startup),('hardware-state.csv',hardware),('energy-blocks.csv',energy),('telemetry-summary.csv',telemetry),('scaling-normalized.csv',scaling)]:writecsv(tables/name,data)
    # Validate native repetition counts independently from saved stage records.
    stage_records=records(raw/'22996465/stages/stages.jsonl');counts=[]
    for decision in sorted({x['decision'] for x in stage_records}):
        part=[x for x in stage_records if x['decision']==decision];c=Counter(x['leaf_stage_id'] for x in part)
        assert c['predict_window']==50 and c['encode_observation']==10 and c['encode_actions']==50
        assert {x['iteration'] for x in part if x['leaf_stage_id']=='predict_window'}==set(range(10))
        assert {x['step'] for x in part if x['leaf_stage_id']=='predict_window'}==set(range(5))
        assert abs(sum(x['exclusive_seconds'] for x in part)-next(x['inclusive_seconds'] for x in part if x['leaf_stage_id']=='end_to_end'))<1e-5
        counts.append(dict(decision=decision,iterations_executed=10,predictor_calls=50,candidate_history_encodes=10,action_encodes=50,initial_action_encodes=sum(x['leaf_stage_id']=='encode_actions' and x['step']==-1 for x in part),future_action_encodes=sum(x['leaf_stage_id']=='encode_actions' and x['step']>=0 for x in part)))
    writecsv(tables/'verified-invocation-counts.csv',counts)
    # Correct operation-family taxonomy, retaining numeric kernel durations.
    kernels=readcsv(tables/'kernel-ranking.csv')
    for x in kernels:x['family']=family(x['name'])
    writecsv(tables/'kernel-ranking.csv',kernels)
    fam=defaultdict(float)
    for x in kernels:fam[x['family']]+=float(x['total_gpu_seconds'])
    writecsv(tables/'kernel-families.csv',[dict(family=k,gpu_seconds=v) for k,v in fam.items()])
    events=readcsv(tables/'timeline-events.csv')
    for x in events:
        if x['kind']=='kernel':x['family']=family(x['name'])
    writecsv(tables/'timeline-events.csv',events)
    launches=readcsv(tables/'stage-to-launch.csv');by_stage=defaultdict(lambda:defaultdict(float));durations=defaultdict(list)
    for x in launches:
        if x['kind']=='kernel':by_stage[x['stage']][x['name']]+=int(x['duration_ns']);durations[x['stage']].append(int(x['duration_ns'])/1000)
    global8={x['name'] for x in kernels[:8]};coverage=[];ranked=[]
    for group,values in by_stage.items():
        total=sum(values.values());acc=0;threshold=None
        for rank,(name,nanos) in enumerate(sorted(values.items(),key=lambda x:x[1],reverse=True),1):
            acc+=nanos
            if threshold is None and acc>=.95*total:threshold=rank
            ranked.append(dict(stage=group,rank=rank,kernel_name=name,family=family(name),gpu_seconds=nanos/1e9,time_share=nanos/total,cumulative_share=acc/total))
        coverage.append(dict(stage=group,kernel_seconds=total/1e9,kernel_names=len(values),global_top8_stage_time_share=sum(v for k,v in values.items() if k in global8)/total,names_needed_for_stage_95_percent=threshold,counter_coverage=None,status='Timeline coverage only; counter probe failed'))
    writecsv(tables/'per-stage-kernel-coverage.csv',coverage);writecsv(tables/'per-stage-kernel-ranking.csv',ranked)
    writecsv(tables/'kernel-duration-distribution.csv',[dict(stage=k,count=len(v),min_us=min(v),median_us=st.median(v),p95_us=percentile(v,.95),max_us=max(v),scope='Kernel invocations within one traced decision; not decision tail latency') for k,v in durations.items()])
    db=sqlite3.connect(f'file:{package/"profiler/timeline.sqlite"}?mode=ro',uri=True);db.row_factory=sqlite3.Row;names=dict(db.execute('SELECT id,value FROM StringIds'))
    resources=defaultdict(list)
    fields=['gridX','gridY','gridZ','blockX','blockY','blockZ','registersPerThread','staticSharedMemory','dynamicSharedMemory','localMemoryPerThread']
    for x in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL'):
        resources[(names[x['demangledName']],*[x[k] for k in fields])].append(x['end']-x['start'])
    writecsv(tables/'kernel-launch-resources.csv',[dict(kernel_name=key[0],**dict(zip(fields,key[1:])),invocations=len(v),total_gpu_seconds=sum(v)/1e9,scope='Launch metadata, not achieved occupancy, cache/stall counters or executed spill traffic') for key,v in resources.items()])
    api=defaultdict(list)
    for x in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME'):api[names[x['nameId']]].append((x['end']-x['start'])/1e9)
    writecsv(tables/'cpu-api-summary.csv',[dict(api=k,count=len(v),total_seconds=sum(v),median_seconds=st.median(v),p95_seconds=percentile(v,.95),scope='API duration overlaps GPU execution; synchronization duration is not CPU compute time') for k,v in sorted(api.items(),key=lambda x:sum(x[1]),reverse=True)])
    # Recover exactly measured shapes; multiply only the serially repeated groups.
    work=[];work_by_stage=defaultdict(int);shapes=[]
    for x in readcsv(tables/'gemm-shapes.csv'):
        M,N,K,batch=[int(x[k]) for k in ['M_gemm','N_gemm','K_gemm','batch']]
        group='Encode goal' if M==197 and batch in [1,6] else ('Encode candidate histories' if M==177300 or batch==5400 else 'Predict candidate futures')
        multiplier=1 if group=='Encode goal' else 10
        useful=int(x['analytic_FLOPs_per_invocation'])*int(x['count'])*multiplier;work_by_stage[group]+=useful
        work.append(dict(stage=group,operator=x['operator'],M_gemm=M,N_gemm=N,K_gemm=K,batch=batch,census_calls=int(x['count']),census_iterations=1,baseline_count=int(x['count'])*multiplier,baseline_analytic_matmul_FLOPs=useful,scope='Useful dense matmul work only; excludes conv, scalar ops, bias, masking, softmax. FMA=2; not counter FLOPs.'))
    writecsv(tables/'analytic-matmul-work.csv',work)
    for x in readcsv(raw/'22997072/trace/operators.csv'):
        if x['operator'] in ['aten::_softmax','aten::masked_fill','aten::mean','aten::std','aten::topk']:
            shapes.append(dict(operator=x['operator'],input_shapes=x['input_shapes'],census_invocations=x['count'],scope='CPU operator census, one iteration at N=300 H=5; parent aliases excluded where listed'))
    writecsv(tables/'attention-reduction-shapes.csv',shapes)
    gpu={x['stage']:x for x in readcsv(tables/'gpu-stage-time.csv')};stage=readcsv(tables/'stage_summary.csv');analytic=[]
    for x in stage:
        k=x['group_id'];x['analytic_matmul_FLOPs']=work_by_stage.get(k);x['analytic_work_scope']='Partial useful matmul work reconstructed from shape census; not total stage FLOPs' if k in work_by_stage else 'Not reconstructed'
        x['trace_kernel_seconds']=gpu.get(k,{}).get('kernel_seconds');x['trace_copy_seconds']=gpu.get(k,{}).get('copy_seconds')
        if k in work_by_stage:
            secs=float(gpu[k]['kernel_seconds']);analytic.append(dict(stage=k,analytic_matmul_FLOPs=work_by_stage[k],kernel_elapsed_seconds=secs,partial_matmul_work_per_kernel_second_TFLOPs=work_by_stage[k]/secs/1e12,synchronized_stage_seconds=float(x['mean_seconds']),partial_matmul_work_per_stage_second_TFLOPs=work_by_stage[k]/float(x['mean_seconds'])/1e12,DRAM_bytes=None,AI=None,caveat='Useful matmul-work rates, not measured instruction throughput. Different captures; one-iteration counts expanded using verified repetitions.'))
    writecsv(tables/'stage_summary.csv',stage);writecsv(tables/'analytic-matmul-rates.csv',analytic)
    summary=readcsv(tables/'summary.csv')
    for x in summary:
        x['measurement_context']=role(x['block']);x['p95_status']='interpolated within-run descriptive statistic'
        if int(x['measured_calls'])<2:x['p95_seconds']='';x['p95_status']='not reported: only one diagnostic call'
    writecsv(tables/'summary.csv',summary)
    findings=json.loads((meta/'findings.json').read_text());findings['gemm_kernel_time_share']=fam['GEMM']/sum(fam.values());findings['kernel_family_rule']='Convolution has precedence over gemm substrings; dense GEMM includes attention matmuls.'
    totalstage=sum(float(x['mean_seconds']) for x in stage);enc=next(float(x['mean_seconds']) for x in stage if x['group_id']=='Encode candidate histories');pred=next(float(x['mean_seconds']) for x in stage if x['group_id']=='Predict candidate futures')
    bounds=[dict(hypothesis='Eliminate all candidate-history encoding time',stage_share=enc/totalstage,ideal_saved_seconds=enc,ideal_speedup=totalstage/(totalstage-enc),status='Upper bound only; action-dependent conditioning cannot generally be cached'),dict(hypothesis='Halve prediction-stage time',stage_share=pred/totalstage,ideal_saved_seconds=pred/2,ideal_speedup=totalstage/(totalstage-pred/2),status='Hypothetical; no validated optimization or quality comparison')]
    writecsv(tables/'optimization-bounds.csv',bounds)
    manifest=json.loads((meta/'manifest.json').read_text());manifest.update(iterations_executed=10,num_patches=196,supplied_action_length=7,verified_invocation_evidence='tables/verified-invocation-counts.csv',scope_status='Partial characterization: see PLAN_AUDIT.md',audit_date='2026-11-15')
    dump(meta/'manifest.json',manifest);dump(meta/'findings.json',findings)
    # Numbers to use consistently in the human-readable audit.
    scale=[x for x in scaling if x['block']=='scaling'];ratio=scale[1]['median_seconds']/scale[0]['median_seconds']
    result=dict(date='2026-11-15',raw_artifacts_unchanged=True,raw_artifact_count=len(raw_hashes),stage_counts_verified=len(counts),per_stage_coverage=coverage,weights_bytes=hardware[0]['weight_bytes'],buffers_bytes=hardware[0]['buffer_bytes'],scaling_450_over_150=ratio,gemm_time_share=findings['gemm_kernel_time_share'],ideal_history_speedup=bounds[0]['ideal_speedup'],ideal_prediction_2x_speedup=bounds[1]['ideal_speedup'],tests_scope='No new inference, GPU allocation or counter capture. CPU-only analysis of saved data.')
    for rel,digest in raw_hashes.items():assert sha(package/rel)==digest,rel
    dump(meta/'plan-audit.json',result)
    return result

def document(package,audit):
    tables=package/'tables';meta=package/'metadata'
    questions=[
      ('Q1','What dominates the critical path?','Answered for this configuration','Prediction 88.42%, candidate-history encoding 11.39%; separate CUDA API, kernel and copy timing; mean paired instrumentation overhead 0.047%.','stage_summary.csv; gpu-stage-time.csv; transfers.csv; cpu-api-summary.csv','Some rollout assembly remains unresolved; synchronized method times are not isolated neural-kernel times.'),
      ('Q2','Which shapes explain it?','Largely answered from saved data','N=300 predictor attention [300,16,588,588]; dense QKV M=176400,N=3072,K=404. Candidate DINO encodes 900 frames per iteration with 197 attention tokens/frame.','attention-reduction-shapes.csv; analytic-matmul-work.csv; kernel-launch-resources.csv','Shapes explain work/capacity, not achieved occupancy. Input/output assembly cannot all be assigned to individual operators in the CUDA trace.'),
      ('Q3','Which resource is limiting?','Not established','Kernel names, launch geometry, calibration and analytic matmul-work rates recovered; no usable hardware-counter capture.','analytic-matmul-rates.csv; kernel-launch-resources.csv; metadata/roofs.json; metadata/counter-coverage.json','Need compatible DRAM traffic/FLOPs and utilization/stall evidence. Static registers, copy payload and allocator bytes are not substitutes.'),
      ('Q4','Does the conclusion change with task, GPU or batch?','Partially answered: candidate count only',f'N=150 to 450 increased median latency by {audit["scaling_450_over_150"]:.4f}x for 3x samples; useful throughput nearly constant.','scaling-normalized.csv; telemetry-summary.csv; memory.csv','One task/device SKU; second device optional in this deployment. No serial-iteration, horizon, precision or cross-task experiment; N=300 baseline used another node.'),
      ('Q5','What is the cheapest useful improvement?','Hypotheses and bounds only',f'Encoding reuse and attention/copy changes are candidates. Eliminating all history-encoding time has an ideal {audit["ideal_history_speedup"]:.3f}x speedup ceiling; halving prediction time would yield {audit["ideal_prediction_2x_speedup"]:.3f}x.','optimization-bounds.csv; stage_summary.csv; per-stage-kernel-ranking.csv','No optimization implementation or before/after measurement. Action-dependent embeddings must remain correct; no cheapest improvement is demonstrated.'),
      ('Q6','Is the improvement deployable?','Not established','Baseline memory, GPU energy, allocation cost and transfers are measured. Separate historical N=16 development trials provide limited task context only.','energy-blocks.csv; memory.csv; transfers.csv; historical/README.md','No paired quality/precision study at N=300; no heterogeneous transfer/replacement experiment; no real-time or quality-equivalence claim.')]
    writecsv(tables/'plan-question-audit.csv',[dict(id=i,question=q,status=s,answer=a,evidence=e,remaining_gap=g) for i,q,s,a,e,g in questions])
    checklist=[
      ('P0','Task/checkpoint/config/input capture_metadata','Present','metadata/manifest.json','History/goal convention verified; archived plan differs from root only by added links.'),
      ('P0','Native/staged equivalence','Present with scope limit','raw/22996465/stages/equivalence.json','Audit checks costs, elite indices, mean/std, terminal predicted latents; ten paired final-action checks. Not all intermediate layers or task quality.'),
      ('P0','Requested versus executed counts','Recovered','tables/verified-invocation-counts.csv','Ten decisions each have 10 CEM iterations, 50 predictor calls, 10 history encodes, 10 initial and 40 subsequent action encodes.'),
      ('P0','Startup, warmup, block uncertainty','Recovered/partial','tables/startup-warmup.csv','First calls separately recorded; two fixed warmups appear stable. No adaptive convergence criterion or isolated model-load timestamp.'),
      ('P0','Timeline, host waits, copies, launch distributions','Present/recovered','tables/cpu-api-summary.csv; tables/kernel-duration-distribution.csv','API waits overlap device activity. No CPU instruction sampling; cannot distinguish spin-wait from CPU work using CPU time alone.'),
      ('P0','Shapes/strides/dtypes and stage mapping','Present/recovered','raw/22997072/trace/module-shapes.json; tables/attention-reduction-shapes.csv','CPU census at one iteration; separate full ten-iteration CUDA trace. Parent aliases are not summed as independent work.'),
      ('P0','Resident model memory and hardware state','Recovered/partial','tables/hardware-state.csv; tables/telemetry-summary.csv','Weights/buffers and device-memory samples available; exact live activation/workspace decomposition and CPU model absent.'),
      ('P0','Deployment boundary','Partial','tables/transfers.csv','CPU normalized [5,4] sequence already returned: 80-byte final D2H. Environment delivery and physical first-action execution not timed.'),
      ('P0','Task-quality baseline/status','Historical context only','historical/README.md','Historical N=16/I=2 censored development trials are not N=300/I=10 quality evidence.'),
      ('P1','Empirical calibration','Partial','metadata/roofs.json','Strict-FP32 GEMM and effective read+write copy payload bandwidth; no counter-validated DRAM roof. Calibration and main trace are on different nodes.'),
      ('P1','Per-major-stage >=95% kernel selection','Recovered timeline selection only','tables/per-stage-kernel-coverage.csv','Global top eight cover 84.59% of history encoding; use separate stage ranking. No counter coverage.'),
      ('P1','DRAM/cache/occupancy/stall metrics and measured roofline','Unavailable','metadata/counter-coverage.json','Driver resource unavailable. Nsight Systems launch metadata does not recover missing counter measurements.'),
      ('P1','Energy and billing','Present with baseline caveat','tables/energy-blocks.csv; metadata/budget.json','Five-second endpoint idle windows, not established steady-state idle. Baseline/process-node energy differences remain a confounder.'),
      ('P1','Precision sensitivity and paired quality','Not collected','metadata/manifest.json','Requires new experiments; action agreement from timing instrumentation is not precision/quality validation.'),
      ('P2','Candidate scaling','Present','tables/scaling-normalized.csv','Only N=150/450 within one process/node, plus separate-node N=300 baseline. No crossover established.'),
      ('P2','One serial/horizon/elite/precision follow-up dimension','Not collected','metadata/manifest.json','I=1 under Nsight Compute is a diagnostic, not a controlled iteration sweep.'),
      ('P2','Validated reuse/fusion/dispatch improvement','Not collected','tables/optimization-bounds.csv','Analytic bounds only; unchanged native implementation was characterized.'),
      ('Scope','Second GPU and other tasks','Outside selected scope / optional','metadata/manifest.json','The template permits one target GPU. User selected Reach-v3/DINO-WM, not all four tasks.'),
      ('Artifacts','Figures, source tables, scripts, notes','Present with recovered additions','README.md','No graphs invented for unavailable roofline/device/quality evidence. A PowerPoint deck was suggested, not required by the artifact list.'),
      ('Protocol','Separate passes and instrumentation details','Deviation documented','code/measurement/reach-characterize.py','Power telemetry and allocator peaks ran during clean calls; CUDA timing events were allocated per call outside the timer, not preallocated; CPU shape pass runs in Nsight process.')]
    writecsv(tables/'plan-checklist.csv',[dict(priority=p,item=i,status=s,evidence=e,limitation=l) for p,i,s,e,l in checklist])
    # Include historical records only when available; retain them in a separate scope.
    hist=package/'historical';hist.mkdir(exist_ok=True)
    source_root=Path(__file__).resolve().parents[1]/'outputs/reach-v3-continuation-v1';capture_metadata={}
    for name in ['closed-loop-eval-recovered.json','action-replay-validation.json']:
        src=source_root/name
        if src.exists():
            text=src.read_text().replace(str(source_root.parent.parent),'REPO_ROOT');(hist/name).write_text(text);capture_metadata[name]=dict(original_sha256=sha(src),packaged_sha256=sha(hist/name),scope='Separate development experiment, not this characterization')
    if capture_metadata:dump(hist/'capture-details.json',capture_metadata)
    (hist/'README.md').write_text('''# Separate historical Reach-v3 quality context

The [recovered evaluation](closed-loop-eval-recovered.json) contains two completed
trials from a three-trial, 180-second timed-out development evaluation. It used
**N=16, I=2, five future controls**, growing history (up to three frames), and
executed the first action. Seed 10000 failed after 100 actions; seed 10001
succeeded after 93. The missing third episode is not a failure or success.

The [CPU action replay](action-replay-validation.json) verifies the recorded
trajectory, not another neural-policy trial. The successful replay reached
0.049797 m, under the 0.05 m benchmark threshold; maximum proprioception replay
error was 1.68e-8. Goal-hand distance in the evaluation JSON is a different
quantity from benchmark target distance; do not substitute one for the other.

This is **not a reliable success-rate estimate**, not the official MT1 protocol,
and not quality evidence for the N=300/I=10 characterization or any optimization.
The record identifies a checkpoint path but does not establish a matched-weight,
matched-config, paired-seed quality comparison with the characterization. Do not
pool historical timings, stage percentages or energy into the current study.

See [capture-details.json](capture-details.json) for source and packaged hashes. No new
simulation, neural inference or GPU work was performed for this audit.
''')
    doc=['# Plan coverage audit — Reach-v3 / DINO-WM','', 'Audited **2026-11-15**, against the [requested plan](methodology/characterization_plan.md). This audit used the existing raw calls, power telemetry, traces, hardware records, frozen measurement code and validation tests. **No GPU jobs or new inference were run.**','',
      '## Direct answer','', '**No: the six analysis questions are not all answered.** Critical-path dominance and the recorded operation shapes are well supported; candidate scaling is partially answered. The limiting hardware resource, cheapest validated improvement, and deployability of an improvement remain unestablished. A single-GPU Reach-only scope is allowed by the template; unavailable counter evidence must not be replaced with allocator sizes or copy payloads.','',
      '| Question | Status | Evidence-backed answer | Remaining gap |','|---|---|---|---|']
    for _,q,status,answer,evidence,gap in questions:doc.append(f'| {q} | {status} | {answer} | {gap} |')
    doc+=['','The machine-readable versions are [question audit](tables/plan-question-audit.csv) and [full checklist](tables/plan-checklist.csv).','',
      '## Recovered from saved measurements','',
      '- **Warmup and startup:** [startup-warmup.csv](tables/startup-warmup.csv) separates first calls, both warmups, descriptive p95, and within-block drift. Baseline first calls were 53.4341, 52.0915 and 52.1041 seconds. These begin after model loading; their excess is not an isolated CUDA/model startup measurement. Two fixed warmups are evidence to inspect, not an adaptive convergence guarantee.',
      '- **Hardware and capacity:** [hardware-state.csv](tables/hardware-state.csv) recovers 168,717,104 weight bytes plus 8,297,856 buffer bytes, driver 595.71.05, 400 W power cap, CPU affinity, 40 MiB L2 and the actual model widths. [telemetry-summary.csv](tables/telemetry-summary.csv) reports clocks, temperature, utilization and device-reported memory during measured windows. The allocator peak does not isolate live activations/workspace. High process RSS in the stages phase includes its preceding diagnostic tensor copies and is not the clean baseline footprint.',
      '- **Actual counts and shapes:** [verified counts](tables/verified-invocation-counts.csv) independently check all ten staged decisions. There are 10 iterations and 50 predictor calls per decision, with constant 3-frame/588-token predictor context. DINO has 196 spatial patches plus a class token (197 attention tokens); its output spatial features have 196 patches. Candidate-history DINO batch is 300×3=900 frames. Predictor attention is [300,16,588,588]; scoring reduces [300,75264] visual and [300,10] proprio features, selects 30 elites from 300 costs, and refits [30,5,4]. See [operation shapes](tables/attention-reduction-shapes.csv).',
      '- **Per-stage kernel selection:** [stage coverage](tables/per-stage-kernel-coverage.csv) and [rankings](tables/per-stage-kernel-ranking.csv) locate ≥95% time selections separately. Prediction needs eight kernel names; candidate-history encoding needs seven. The globally top eight cover 96.64% of prediction but only **84.59% of history encoding**. This is selection from the timeline, not successful hardware-counter coverage.',
      '- **Launch resources and duration distributions:** [kernel-launch-resources.csv](tables/kernel-launch-resources.csv) contains actual grid/block sizes, registers/thread, static/dynamic shared memory and reported local-memory allocation. These are launch attributes, **not achieved occupancy, cache hit rates, warp stalls or executed spill traffic**. [duration distributions](tables/kernel-duration-distribution.csv) concern kernel invocations in one trace, not decision tail latency.',
      '- **Partial analytic work:** [analytic-matmul-work.csv](tables/analytic-matmul-work.csv) reconstructs useful dense matmul FLOPs with FMA=2, separating the once-per-decision goal from repeated candidate/predictor work. [rates](tables/analytic-matmul-rates.csv) separately divide this partial work by kernel elapsed and synchronized stage elapsed. Prediction has 477.740 trillion useful matmul FLOPs per baseline decision; these exclude convolution, bias, softmax, scalar operations and padding, and are **not hardware-counter FLOPs or a DRAM roofline**. Counts expand the one-iteration CPU census using verified native repetitions. Rates use different captures and do not prove a bottleneck.',
      f'- **Scaling and optimization bounds:** [normalized scaling](tables/scaling-normalized.csv) shows {audit["scaling_450_over_150"]:.4f}× latency for 3× samples on the same node. Throughput is almost constant; no crossover was located. [optimization-bounds.csv](tables/optimization-bounds.csv) makes the upper-bound assumptions explicit: eliminating the entire history-encoding group would yield at most {audit["ideal_history_speedup"]:.3f}× speedup; halving prediction would yield {audit["ideal_prediction_2x_speedup"]:.3f}×. Neither is an observed improvement, and action-dependent embeddings cannot simply be cached.',
      '- **Historical quality context:** [historical/README.md](historical/README.md) describes the separately preserved N=16/I=2 development trials. One success among two recovered trials does not establish current baseline quality, precision equivalence or deployability.','',
      '## Corrections made','',
      f'1. Classified `implicit_convolve_sgemm` as convolution rather than standalone GEMM. Its name contains “sgemm,” but it implements convolution. The corrected dense-GEMM family share is **{100*audit["gemm_time_share"]:.2f}%**, previously 73.33%. Kernel durations and the global top-eight 95.05% coverage are unchanged.',
      '2. Removed profiler diagnostics and the paired instrumented-process references from the **primary clean-latency plot**. They remain in source tables with explicit measurement-context labels. A single I=1 counter diagnostic does not establish iteration scaling.',
      '3. Stopped reporting p95 for the one-call trace/counter diagnostics; a single observation is not a tail-latency estimate. The raw calls remain unchanged.',
      '4. Qualified above-idle energy: five-second before/after model-resident windows exist, but settling was not established. Scaling N=150 and 450 shares those endpoint windows. [energy-blocks.csv](tables/energy-blocks.csv) now exposes both endpoints and time-weighted power.',
      '5. Added explicit actual-iteration/patch fields to the manifest and fixed references to a private account-balance file that was intentionally not distributed. Site charge **2.997 allocation hours** and physical use **1.498 GPU-hours** are unchanged; no current remaining balance is inferred.',
      '6. Kept calibrated effective-copy bandwidth distinct from actual DRAM traffic. Calibration ran on gpua001 and tracing on gpua021, so a matched-clock calibrated roof is not established even though both GPUs are A100-SXM4-40GB.','',
      '## What the tests establish—and what they do not','',
      '- `test-reach-characterize.py`: offline defaults, opt-in/allocation guards, planned caps, and exclusive stage/iteration bookkeeping. It does not measure GPU performance or task quality.',
      '- `test-reach-interactive.py`: one-hour caps, non-GPU refusal, manifest matching and preservation during merging. It does not validate counter availability or the scientific completeness of the report.',
      '- The saved full-baseline GPU equivalence result checks seeded costs, elite indices, distributions, final actions and terminal predicted latents. Ten paired stage runs also check final actions. This supports instrumentation equivalence for the fixture, not all intermediate layers, all seeds, an optimized policy, or successful reaching.',
      '- Code review confirms CEM and inference mode, native clamping, GPU RNG, fresh search state, no decoder and CPU output. The event objects were allocated per call outside the timed region rather than preallocated. Power sampling and allocator peak tracking were active during clean calls, and the stages process performed audit calls before its “first” reference. These are protocol limitations, not missing files that can be reconstructed.',
      '- Frozen code and raw records are preserved. New derived tables have their own audit script and checksums; no missing measurement is invented from a passing unit test.','',
      '## Remaining experiments, in priority order','',
      '| Unanswered item | Required work | Estimated additional GPU time (not authorization) |','|---|---|---|',
      '| Limiting resource / measured roofline | Resolve unavailable driver profiling resource with the site; one-kernel permission check, then trace-selected representative kernels for both prediction and history encoding; matched-node calibration and replay/cache metadata. Stop if counters are still unavailable. | 15-minute permission probe + roughly 30–60 minutes targeted capture; coverage not guaranteed |',
      '| Cheapest useful improvement | Implement one action-correct reuse or attention change, verify native equivalence, then three paired timing blocks and memory/energy comparison. | Roughly 30–60 minutes, depending on the implementation |',
      '| Deployability / precision quality | Define quality tolerance and evaluate paired seeds/configurations, success and final distance; include real deployment conversion costs. | Pilot budget 30 minutes; robust quality evidence may need substantially more |',
      '| Serial iteration/horizon sensitivity | One controlled dimension with the same fixture, precision and timing boundary; exclude profiler diagnostics. | Roughly 15–30 minutes for a small screening study |','',
      'These are planning estimates based on the existing ~52-second baseline, not guarantees. No new job or budget was requested by this audit. A second GPU remains optional; other tasks are outside the requested Reach-only scope. A presentation deck is not necessary to satisfy the plan’s figure/source/notes artifact list.']
    (package/'PLAN_AUDIT.md').write_text('\n'.join(doc)+'\n')
    report=(package/'RESULTS.md').read_text().replace('**73.33%**',f'**{100*audit["gemm_time_share"]:.2f}%**')
    # Regenerate the derived summary table with diagnostic roles and defensible precision.
    summary=readcsv(tables/'summary.csv')
    clean_table=['| Block / context | N | I | Calls | Median s | p95 s | Median GPU J | Above-idle J |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in summary:
        p95=f"{float(x['p95_seconds']):.4f}" if x['p95_seconds'] else 'Not estimated'
        j=f"{float(x['median_joules']):.2f}" if x['median_joules'] else 'Unavailable';dynamic=f"{float(x['median_above_idle_joules']):.2f}" if x['median_above_idle_joules'] else 'Unavailable'
        clean_table.append(f"| {x['block']} — {x['measurement_context']} | {x['samples']} | {x['iterations']} | {x['measured_calls']} | {float(x['median_seconds']):.4f} | {p95} | {j} | {dynamic} |")
    report=re.sub(r'\| Block(?: / context)? \| N \| I \| Calls \|.*?(?=\n\nBaseline inference)', '\n'.join(clean_table),report,flags=re.S)
    report=report.replace('and `remaining-allocation.txt`;','and the phase ledger;')
    report=report.replace('Raw measurements remain in the sibling job directory.','Raw measurements are preserved in [raw/](raw/), grouped by job ID.')
    report=report.replace('before proposing specialized hardware;', 'before proposing specialized hardware;')
    marker='<!-- PLAN AUDIT LINK -->'
    if marker not in report:report=report.replace('## Main findings',marker+'\n**2026-11-15 audit:** see [PLAN_AUDIT.md](PLAN_AUDIT.md) for answers to all six plan questions, recovered evidence, corrected classification and remaining experiments.\n\n## Main findings',1)
    (package/'RESULTS.md').write_text(report)
    readme=(package/'README.md').read_text()
    if marker not in readme:readme=readme.replace('## Main findings',marker+'\nRead the **[plan-coverage audit](PLAN_AUDIT.md)** for the six-question assessment, recovered measurements and corrections. No new GPU work was needed.\n\n## Main findings',1)
    readme=readme.replace('Scientific numeric measurements are unchanged.','Original raw numeric measurements are unchanged; derived summaries and classifications corrected by the audit are documented in PLAN_AUDIT.md.')
    readme=readme.replace('records both the original\nand packaged SHA-256 for each exported artifact.','records original/package hashes and subsequent audit revisions; newly derived files are identified separately.')
    (package/'README.md').write_text(readme)
    notes=(package/'presentation_notes.md').read_text().replace('73.33%',f'{100*audit["gemm_time_share"]:.2f}%')
    marker='<!-- RECOVERED AUDIT NOTES -->'
    if marker in notes:notes=notes[:notes.index(marker)]
    notes+=f'''\n{marker}
## Audit additions — 2026-11-15

**Shapes and work.** Observation: predictor attention is [300,16,588,588], while candidate DINO encodes 900 frames with 197 attention tokens each. Interpretation: batch-one task input still produces large batched GEMMs and materialized attention intermediates. Hardware implication/limit: use shape-specific launch evidence; analytic FLOPs do not identify compute versus bandwidth saturation. Sources: tables/attention-reduction-shapes.csv and tables/analytic-matmul-work.csv.

**Per-stage kernel selection.** Observation: global top-eight coverage is 96.64% in prediction but only 84.59% in history encoding. Interpretation: a global Pareto is insufficient for the plan's per-major-stage coverage target. Hardware implication/limit: select seven history-encoding kernel names and eight prediction names for a future representative capture, with occurrence/shape coverage verified separately. Sources: tables/per-stage-kernel-coverage.csv and tables/per-stage-kernel-ranking.csv.

**Capacity and telemetry.** Observation: model weights occupy 168,717,104 bytes and buffers 8,297,856 bytes; the baseline allocator peak is about 18.296 GiB. Interpretation: resident weights are a small part of the peak, but the remainder cannot be partitioned exactly into activations and workspace from allocator statistics. Hardware implication/limit: respect candidate-dependent capacity without treating allocated bytes as DRAM traffic. Sources: tables/hardware-state.csv, tables/memory.csv and tables/telemetry-summary.csv.

**Recommendation bounds.** Observation: completely eliminating the measured history-encoding group gives an ideal {audit['ideal_history_speedup']:.3f}× speedup ceiling; halving prediction gives {audit['ideal_prediction_2x_speedup']:.3f}×. Interpretation: prediction has the larger theoretical whole-call opportunity, while reuse still deserves correctness-preserving investigation. Hardware implication/limit: neither change is implemented or quality-validated, so no cheapest or deployable improvement is established. Source: tables/optimization-bounds.csv.

**Quality and limitations.** Observation: the separate N=16/I=2 historical evaluation recovered one success among two completed trials, with a third trial missing. Interpretation: this is censored development context, not a success-rate estimate for N=300/I=10. Hardware implication/limit: require matched paired quality before recommending precision or deployment changes. Source: historical/README.md.
'''
    (package/'presentation_notes.md').write_text(notes)

def plots(package):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tables=package/'tables';figures=package/'figures'
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(figures/(name+'.'+ext),dpi=180)
        plt.close(fig)
    summary=readcsv(tables/'summary.csv');primary=[x for x in summary if x['block'].startswith('clean-') or x['block']=='scaling']
    fig,ax=plt.subplots(figsize=(10,4.5))
    ax.bar(range(len(primary)),[float(x['median_seconds']) for x in primary],label='Clean wall median')
    ax.scatter(range(len(primary)),[float(x['p95_seconds']) for x in primary],color='black',label='Within-run p95')
    ax.set_xticks(range(len(primary)),[f"{x['block']}\nN={x['samples']}\n{'gpua001' if x['block'].startswith('clean-') else 'gpua021'}" for x in primary])
    ax.set(ylabel='Seconds / planning decision',title='Reach-v3 / DINO-WM · clean measurements only · I=10, H=5, E=30');ax.legend();save(fig,'clean-latency')
    fam=readcsv(tables/'kernel-families.csv');fig,ax=plt.subplots(figsize=(9,4.5))
    ax.barh([x['family'] for x in fam],[float(x['gpu_seconds']) for x in fam]);ax.set(xlabel='Summed GPU kernel seconds',title='Reach-v3: kernel families (convolution classified before GEMM)');save(fig,'03-kernel-families')
    coverage=readcsv(tables/'per-stage-kernel-coverage.csv');fig,ax=plt.subplots(figsize=(10,5))
    ax.barh([x['stage'] for x in coverage],[100*float(x['global_top8_stage_time_share']) for x in coverage]);ax.axvline(95,color='black',linestyle='--',label='95% per-stage target');ax.set(xlim=(0,100),xlabel='Stage kernel time covered by globally top eight names (%)',title='A global kernel Pareto does not cover every stage');ax.legend();save(fig,'03-stage-coverage')
    shape_rows=[['Goal DINO','1 frame; 197 tokens','6 heads × 64','197 × 384 → 1152 QKV'],['Candidate DINO','900 frames; 197 tokens/frame','6 heads × 64','177300 × 384 → 1152 QKV'],['Predictor','300 candidates; 588 tokens','16 heads × 64','176400 × 404 → 3072 QKV'],['Predictor scores','[300,16,588,588]','Materialized FP32','6,638,284,800 bytes / score tensor'],['Goal cost / refit','[300,75264] + [300,10]','Top 30 of 300','Mean/std over [30,5,4]']]
    fig,ax=plt.subplots(figsize=(13,4));ax.axis('off');table=ax.table(cellText=shape_rows,colLabels=['Region','Batch / context','Attention / selection','Matrix or tensor shape'],loc='center',cellLoc='left',colWidths=[.14,.26,.22,.38]);table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,2.1);ax.set_title('Reach-v3 shapes · observed one-iteration CPU census; full GPU trace uses ten');save(fig,'03-shapes')
    sc=[x for x in summary if x['block']=='scaling'];fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].plot([int(x['samples']) for x in sc],[float(x['median_seconds']) for x in sc],'o-');axs[0].set(xlabel='Samples',ylabel='Median decision seconds')
    axs[1].plot([int(x['samples']) for x in sc],[float(x['median_joules'])/1000 for x in sc],'o-');axs[1].set(xlabel='Samples',ylabel='Median GPU kJ / decision')
    fig.suptitle('Candidate scaling on gpua021 · I=10, H=5, E=30 · no quality claim');save(fig,'06-scaling-energy')
    # Add one full iteration zoom as requested, rather than treating an arbitrary first second as an iteration.
    db=sqlite3.connect(f'file:{package/"profiler/timeline.sqlite"}?mode=ro',uri=True);db.row_factory=sqlite3.Row
    starts={x['text']:x['start'] for x in db.execute("SELECT text,start FROM NVTX_EVENTS WHERE text LIKE 'candidate_sampling/%'")}
    begin=starts['candidate_sampling/iteration=0/step=-1'];end=starts['candidate_sampling/iteration=1/step=-1']
    ev=readcsv(tables/'timeline-events.csv');fig,ax=plt.subplots(figsize=(12,3.6))
    for kind,y,color in [('CPU CUDA API',2,'#888888'),('kernel',1,'#4477aa'),('copy',0,'#ee7733')]:
        intervals=[((max(int(x['start_ns']),begin)-begin)/1e9,(min(int(x['end_ns']),end)-max(int(x['start_ns']),begin))/1e9) for x in ev if x['kind']==kind and int(x['start_ns'])<end and int(x['end_ns'])>begin]
        ax.broken_barh(intervals,(y-.3,.6),facecolors=color)
    ax.set_yticks([0,1,2],['GPU copies','GPU kernels','CPU CUDA APIs']);ax.set(xlim=(0,(end-begin)/1e9),xlabel='Seconds from CEM iteration 0 sampling start',title='One complete CEM iteration · ends at next sampling start (CPU boundary)');save(fig,'04-iteration-timeline')
    rec=[['Prediction','88.42% of instrumented time','Dense GEMM + materialized attention','Attention/copy or precision investigation','Limiting resource and quality unverified'],['History encoding','11.39%; repeated 10 times','900-frame batch per iteration','Correctness-preserving reuse','Whole-group elimination ≤1.129×'],['Host / transfer','Copies occupy most kernel-only gaps','5 H2D / 11 D2H crossings','Preserve endpoint; inspect source copies','CPU API waiting is not CPU compute'],['Hardware choice','One A100, FP32 only','No valid DRAM/counter roofline','No cross-device winner selected','Requires matched device and quality evidence']]
    fig,ax=plt.subplots(figsize=(15,4));ax.axis('off');t=ax.table(cellText=rec,colLabels=['Stage','Evidence','Shape / execution','Candidate next step','Confidence / limit'],loc='center',cellLoc='left',colWidths=[.12,.22,.23,.22,.21]);t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,2.3);ax.set_title('Evidence-limited hardware / optimization recommendation · no measured speedup');save(fig,'10-recommendations')
    writecsv(tables/'hardware-recommendations.csv',[dict(stage=x[0],evidence=x[1],shape_or_execution=x[2],candidate=x[3],confidence_limit=x[4]) for x in rec])

def finalize(package):
    # Keep original export capture_metadata, adding an explicit revision trail instead of pretending rewritten tables are raw.
    manifest_path=package/'metadata/export-manifest.json';export=json.loads(manifest_path.read_text());indexed={x['path']:x for x in export['artifacts']}
    src=Path(__file__).resolve();dest=package/'code/audit/audit-reach-results.py';dest.parent.mkdir(parents=True,exist_ok=True)
    if src!=dest.resolve():shutil.copy2(src,dest)
    for p in sorted(package.rglob('*')):
        if not p.is_file() or p.name=='SHA256SUMS' or p==manifest_path:continue
        key=str(p.relative_to(package));digest=sha(p)
        if key in indexed:
            item=indexed[key]
            if item['packaged_sha256']!=digest:
                old=item['packaged_sha256'];item.setdefault('audit_revisions',[]).append(dict(date='2026-11-15',previous_packaged_sha256=old,reason='Plan audit: derived-data correction, recovered evidence or documentation update'))
                item['packaged_sha256']=digest;item['bytes']=p.stat().st_size
        else:indexed[key]=dict(path=key,kind='audit-derived-or-documentation',packaged_sha256=digest,bytes=p.stat().st_size,derivation='code/audit/audit-reach-results.py; PLAN_AUDIT.md',added_by_audit='2026-11-15')
    export['artifacts']=list(indexed.values());export['audit_note']='2026-11-15: preserved all original raw measurement files; revised derived claims/figures and recovered additional data. See audit_revisions on changed exported artifacts.'
    dump(manifest_path,export)
    files=sorted(p for p in package.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    (package/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(package))+'\n' for p in files))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',type=Path,default=Path('reach_results'));p.add_argument('--skip-plots',action='store_true');a=p.parse_args()
    audit=recover(a.package);document(a.package,audit)
    if not a.skip_plots:plots(a.package)
    finalize(a.package);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
