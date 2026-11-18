"""Offline timeline/counter conversion with explicit matching and replay semantics."""
import csv,json,re,sqlite3,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from profiling.analysis import import_nsys,read_json,write_csv
from profiling.profilers import profiler_executable
from analyze_candidates import interval_union


def timeline(path,device,n=512,iterations=6):
    kernels=import_nsys(path,read_json(path.parent/'metadata.json'))
    c=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
    strings={r['id']:r['value'] for r in c.execute('select * from StringIds')}
    symbols={(r['correlationId'],r['start']):strings.get(r['mangledName']) for r in c.execute('select correlationId,start,mangledName from CUPTI_ACTIVITY_KIND_KERNEL')}
    for k in kernels:k['kernel_mangled']=symbols.get((k['correlation_id'],k['start_ns']))
    names={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    runtime=[dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')]
    launch={r['correlationId']:r for r in runtime}
    ranges=[]
    for r in c.execute('select * from NVTX_EVENTS'):
        r=dict(r);name=r.get('text') or strings.get(r.get('textId'),'')
        if r['end'] and name.startswith('tdmpc2.call.'):ranges.append(dict(call_id=name.split('.')[-1],start=r['start'],end=r['end']))
    rows=[];events=[];gaps=[]
    for cr in ranges:
        cid=cr['call_id'];ks=[k for k in kernels if k['call_id']==cid];rt=[r for r in runtime if cr['start']<=r['start']<=cr['end']]
        copies=[]
        for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
            if table in names:
                copies += [dict(r,kind=table) for r in c.execute('select * from '+table) if r['correlationId'] in launch and cr['start']<=launch[r['correlationId']]['start']<=cr['end']]
        ints=[(k['start_ns'],k['end_ns']) for k in ks];copyints=[(r['start'],r['end']) for r in copies];span=cr['end']-cr['start']
        launches=[r for r in rt if 'Launch' in strings[r['nameId']]];sync=[r for r in rt if 'Synchronize' in strings[r['nameId']]]
        late=0;gap_sum=0;last=None
        for k in sorted(ks,key=lambda x:x['start_ns']):
            if last is not None and k['start_ns']>last:
                gap=k['start_ns']-last;lr=launch.get(k['correlation_id']);late_part=max(0,min(lr['start'],k['start_ns'])-last) if lr else None
                gap_sum+=gap;late+=late_part or 0
                gaps.append(dict(device=device,num_samples=n,iterations=iterations,call_id=cid,gap_ns=gap,preceding_kernel_end_ns=last,next_kernel_start_ns=k['start_ns'],next_launch_start_ns=lr['start'] if lr else None,gap_before_host_launch_ns=late_part,next_stage=k['stage_id'],evidence='Late host submission is temporal evidence; does not identify CPU computation as root cause. Gaps may contain copies.'))
            last=max(last or 0,k['end_ns'])
        common=dict(device=device,num_samples=n,iterations=iterations,call_id=cid)
        rows.append(dict(**common,native_nvtx_span_ms=span/1e6,kernel_count=len(ks),kernel_busy_ms=interval_union(ints)/1e6,copy_busy_ms=interval_union(copyints)/1e6,all_device_busy_ms=interval_union(ints+copyints)/1e6,kernel_busy_fraction=interval_union(ints)/span,launch_api_union_ms=interval_union([(r['start'],r['end']) for r in launches])/1e6,sync_api_union_ms=interval_union([(r['start'],r['end']) for r in sync])/1e6,gap_between_kernels_ms=gap_sum/1e6,gap_before_next_launch_ms=late/1e6,copy_bytes=sum(r.get('bytes',0) for r in copies),copy_count=sum('MEMCPY' in r['kind'] for r in copies),memset_count=sum('MEMSET' in r['kind'] for r in copies),h2d_count=sum(r.get('copyKind')==1 for r in copies),d2h_count=sum(r.get('copyKind')==2 for r in copies),h2d_bytes=sum(r.get('bytes',0) for r in copies if r.get('copyKind')==1),d2h_bytes=sum(r.get('bytes',0) for r in copies if r.get('copyKind')==2),unmapped_kernels=sum(k['group_id']=='unattributed' for k in ks),kernel_p50_us=np.median([k['duration_ns']/1000 for k in ks]),kernel_p95_us=np.percentile([k['duration_ns']/1000 for k in ks],95)))
        for k in ks:events.append(dict(**common,lane='GPU kernels',name=k['kernel_name'],group_id=k['group_id'],leaf_stage_id=k['stage_id'],iteration=k['iteration'],step=k['step'],start_ms=(k['start_ns']-cr['start'])/1e6,duration_ms=k['duration_ns']/1e6))
        for r in rt:events.append(dict(**common,lane='CPU wait' if 'Synchronize' in strings[r['nameId']] else 'CPU launch' if 'Launch' in strings[r['nameId']] else 'CPU other API',name=strings[r['nameId']],group_id=None,leaf_stage_id=None,iteration=None,step=None,start_ms=(r['start']-cr['start'])/1e6,duration_ms=(r['end']-r['start'])/1e6))
        for r in copies:events.append(dict(**common,lane='GPU copies',name=r['kind'],group_id=None,leaf_stage_id=None,iteration=None,step=None,start_ms=(r['start']-cr['start'])/1e6,duration_ms=(r['end']-r['start'])/1e6))
    c.close();return kernels,rows,events,gaps


def dimensions(s):
    return tuple(int(x) for x in re.findall(r'\d+',s))


def ncu_rows(path):
    lines=path.read_text().splitlines();start=next((i for i,l in enumerate(lines) if l.startswith('"ID"')),None)
    if start is None:return []
    reader=csv.DictReader(lines[start:]);units=next(reader);out=[];ordinal_counts=defaultdict(int)
    def number(r,k):
        raw=r.get(k,'').replace(',','')
        if raw in ('','n/a','nan'):return None
        return float(raw)
    def scaled(r,k,kind):
        v=number(r,k);unit=units.get(k,'')
        if v is None:return None
        factors={'ns':1e-9,'us':1e-6,'ms':1e-3,'s':1.,'nsecond':1e-9,'usecond':1e-6,'msecond':1e-3,'second':1.,'byte':1.,'Kbyte':1000.,'Mbyte':1e6,'Gbyte':1e9,'inst':1.,'Kinst':1000.,'Minst':1e6,'Ginst':1e9}
        if unit not in factors:raise ValueError(f'Unrecognized {kind} unit {unit!r}: {k}')
        return v*factors[unit]
    for r in reader:
        if not r.get('Kernel Name'):continue
        fa=scaled(r,'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum','instructions');fm=scaled(r,'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum','instructions');ff=scaled(r,'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','instructions')
        duration=scaled(r,'gpu__time_duration.sum','time');rb=scaled(r,'dram__bytes_read.sum','bytes');wb=scaled(r,'dram__bytes_write.sum','bytes')
        flops=fa+fm+2*ff if all(v is not None for v in (fa,fm,ff)) else None;traffic=rb+wb if rb is not None and wb is not None else None
        nvtx=next((v for k,v in r.items() if k.startswith('thread Domain:')),'')
        iteration=re.search(r'tdmpc2.iteration.(\d+)',nvtx);step=re.search(r'tdmpc2.step.(\d+)',nvtx)
        context=(iteration.group(1) if iteration else None,step.group(1) if step else None);ordinal=ordinal_counts[context];ordinal_counts[context]+=1
        out.append(dict(capture_iteration=context[0],capture_step=context[1],ordinal=ordinal,kernel_name=r['Kernel Name'],instance_id=r['ID'],grid=str(dimensions(r['Grid Size'])),block=str(dimensions(r['Block Size'])),duration_s=duration,dram_read_bytes=rb,dram_write_bytes=wb,dram_total_bytes=traffic,l2_bytes=scaled(r,'lts__t_bytes.sum','bytes'),l1_bytes=scaled(r,'l1tex__t_bytes.sum','bytes'),scalar_fp32_flops=flops,AI=flops/traffic if traffic and flops is not None else None,rate_flop_s=flops/duration if flops is not None and duration else None,bandwidth_byte_s=traffic/duration if traffic is not None and duration else None,l2_hit_pct=number(r,'lts__t_sector_hit_rate.pct'),occupancy_pct=number(r,'sm__warps_active.avg.pct_of_peak_sustained_active'),sm_throughput_pct=number(r,'sm__throughput.avg.pct_of_peak_sustained_elapsed'),dram_throughput_pct=number(r,'dram__throughput.avg.pct_of_peak_sustained_elapsed'),registers_per_thread=number(r,'launch__registers_per_thread'),long_scoreboard_pct=number(r,'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct'),local_load_instructions=scaled(r,'smsp__sass_inst_executed_op_local_ld.sum','instructions'),local_store_instructions=scaled(r,'smsp__sass_inst_executed_op_local_st.sum','instructions'),raw_path=str(path)))
    return out


def counter_symbol_rows(path):
    # NCU simplifies demangled names (drops namespaces/template casts); match the
    # original linker symbols instead. This only exports existing reports on CPU.
    target=path.with_name('ncu_mangled.csv')
    if not target.exists():
        report=path.with_name('capture.ncu-rep')
        cmd=[profiler_executable('ncu') or '/usr/local/cuda-12.9/bin/ncu','--import',str(report),'--page','raw','--csv','--print-kernel-base','mangled']
        run=subprocess.run(cmd,capture_output=True,text=True,timeout=120,check=True)
        target.write_text(run.stdout)
        target.with_suffix('.command.json').write_text(json.dumps(cmd,indent=2))
    lines=target.read_text().splitlines();start=next(i for i,l in enumerate(lines) if l.startswith('"ID"'))
    reader=csv.DictReader(lines[start:]);next(reader)
    names={r['ID']:r['Kernel Name'] for r in reader if r.get('Kernel Name')}
    rows=ncu_rows(path)
    for r in rows:r['kernel_mangled']=names[r['instance_id']]
    return rows


def counter_analysis(raw,out,kernels_by_device_n):
    counters=[];coverage=[];mapping=[];aggregate=[];later=[]
    for device in ('a100','a40'):
        for path in sorted([*(raw/device/'counters').glob('n*/*/ncu_raw.csv'),*(raw/(device+'-supplement')/'counters').glob('n*/*/ncu_raw.csv')]):
            n=int(path.parent.parent.name[1:]);leaf=path.parent.name
            if (device,n) not in kernels_by_device_n:raise ValueError(f'Counter lacks a matching timeline: {path}')
            reference_path=Path(kernels_by_device_n[(device,n)][0]['raw_path']).parent/'metadata.json'
            reference=read_json(reference_path);meta=read_json(path.parent/'metadata.json')
            for field in ('configuration','checkpoint_sha256','input_sha256','precision','source_sha256','versions','cuda_version'):
                if meta[field]!=reference[field]:raise ValueError(f'Counter/timeline {field} mismatch: {path}')
            if meta['gpu']['model']!=reference['gpu']['model']:raise ValueError(f'Counter GPU model mismatch: {path}')

            for r in counter_symbol_rows(path):counters.append(dict(device=device,num_samples=n,leaf_stage_id=leaf,**r))
        for path in sorted([*(raw/device/'counters/later').glob('*/ncu_raw.csv'),*(raw/(device+'-supplement')/'counters/later').glob('*/ncu_raw.csv')]):
            for r in counter_symbol_rows(path):later.append(dict(device=device,num_samples=512,leaf_stage_id=path.parent.name,**r))
    for (device,n),kernels in kernels_by_device_n.items():
        reps=defaultdict(list)
        for r in counters:
            if r['device']==device and r['num_samples']==n:reps[(r['leaf_stage_id'],r['capture_step'] if r['leaf_stage_id']=='return_accumulate' else None,r['ordinal'],r['kernel_mangled'],r['grid'],r['block'])].append(r)
        group=defaultdict(lambda:dict(total_ns=0,covered_ns=0,instances=0,covered_instances=0,flops=0.,bytes=0.,l2=0.,replay_s=0.))
        calls=len(set(k['call_id'] for k in kernels))
        ordinals=defaultdict(int)
        for k in kernels:
            ctx=(k['call_id'],k['iteration'],k['step'],k['stage_id']);ordinal=ordinals[ctx];ordinals[ctx]+=1
            sig=json.loads(k['launch_signature']);grid=tuple(sig['grid'+x] for x in 'XYZ');block=tuple(sig['block'+x] for x in 'XYZ')
            key=(k['stage_id'],k['step'] if k['stage_id']=='return_accumulate' else None,ordinal,k['kernel_mangled'],str(grid),str(block));rs=reps.get(key,[])
            valid=bool(rs) and all(r['scalar_fp32_flops'] is not None and r['dram_total_bytes'] is not None for r in rs)
            g=group[k['group_id']];g['total_ns']+=k['duration_ns'];g['instances']+=1
            if valid:
                g['covered_ns']+=k['duration_ns'];g['covered_instances']+=1
                for dst,src in [('flops','scalar_fp32_flops'),('bytes','dram_total_bytes'),('l2','l2_bytes'),('replay_s','duration_s')]:g[dst]+=np.mean([r[src] for r in rs])
            mapping.append(dict(device=device,num_samples=n,call_id=k['call_id'],leaf_stage_id=k['stage_id'],group_id=k['group_id'],iteration=k['iteration'],step=k['step'],ordinal=ordinal,kernel_name=k['kernel_name'],kernel_mangled=k['kernel_mangled'],grid=str(grid),block=str(block),duration_ns=k['duration_ns'],matched_representative=valid,representatives=len(rs),counter_paths=';'.join(sorted(set(r['raw_path'] for r in rs))),mapping='same device/config/precision/leaf + exact ordinal within invocation + exact mangled linker symbol/grid/block; occurrence-weighted representative, not a measurement of every invocation'))
        for name,g in group.items():
            items=6*3*(n-24)*4 if name=='sample_candidates' else 6*n if name=='update_distribution' else None
            unit='normal RNG scalar samples, plus candidate insertion' if name=='sample_candidates' else 'candidate scores examined, including elite/distribution work' if name=='update_distribution' else None
            coverage.append(dict(device=device,num_samples=n,group_id=name,kernel_time_coverage=g['covered_ns']/g['total_ns'],kernel_instances=g['instances'],covered_instances=g['covered_instances'],meets_95pct_target=g['covered_ns']/g['total_ns']>=.95))
            aggregate.append(dict(device=device,num_samples=n,group_id=name,scalar_fp32_flops_per_call=g['flops']/calls if g['covered_instances'] else None,dram_bytes_per_call=g['bytes']/calls if g['covered_instances'] else None,l2_bytes_per_call=g['l2']/calls if g['covered_instances'] else None,replay_kernel_time_s_per_call=g['replay_s']/calls if g['covered_instances'] else None,AI=g['flops']/g['bytes'] if g['bytes'] else None,replay_rate_flop_s=g['flops']/g['replay_s'] if g['replay_s'] else None,kernel_busy_ms_per_call=g['total_ns']/calls/1e6,kernel_time_coverage=g['covered_ns']/g['total_ns'],dram_rate_byte_s=g['bytes']/g['replay_s'] if g['replay_s'] else None,semantic_work_items_per_call=items,semantic_work_unit=unit,semantic_rate_items_s=items/(g['replay_s']/calls) if items and g['replay_s'] and g['covered_instances']==g['instances'] else None,method='Sum occurrence-weighted representative counters; cold-cache kernel replay time. Native kernel-busy time separate; special/integer/tensor math not counted. Coverage is time, not bytes or FLOPs.'))
    repeatability=[]
    for late in later:
        early=next((r for r in counters if r['device']==late['device'] and r['num_samples']==512 and r['leaf_stage_id']==late['leaf_stage_id'] and r['ordinal']==late['ordinal'] and r['kernel_mangled']==late['kernel_mangled'] and r['grid']==late['grid'] and r['block']==late['block']),None)
        if early:
            repeatability.append(dict(device=late['device'],leaf_stage_id=late['leaf_stage_id'],ordinal=late['ordinal'],kernel_name=late['kernel_name'],early_iteration=0,later_iteration=5,early_step=early['capture_step'],later_step=late['capture_step'],dram_ratio=late['dram_total_bytes']/early['dram_total_bytes'] if early['dram_total_bytes'] else None,flop_ratio=late['scalar_fp32_flops']/early['scalar_fp32_flops'] if early['scalar_fp32_flops'] else None,replay_time_ratio=late['duration_s']/early['duration_s'],scope='Selected later invocation vs early representative; separate replay process/clock, not a statistical repeatability estimate.'))
    write_csv(out/'counter_repeatability.csv',repeatability)
    for name,rows in [('counter_kernels',counters),('counter_later_instances',later),('counter_coverage',coverage),('stage_launch_mapping',mapping),('counter_stage_aggregates',aggregate)]:write_csv(out/(name+'.csv'),rows)
    return counters,coverage,aggregate,later
