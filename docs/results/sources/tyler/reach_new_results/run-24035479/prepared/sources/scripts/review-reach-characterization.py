#!/usr/bin/env python3
"""Evidence-based finishing pass: exclusive launch attribution, counter failure, findings."""
import argparse,csv,hashlib,json,shutil,sqlite3,statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(p):return list(csv.DictReader(p.open()))
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def save(p,data):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def union(v):
 total=0;last=None
 for a,b in sorted(v):
  if last is None:last=[a,b]
  elif a>last[1]:total+=last[1]-last[0];last=[a,b]
  else:last[1]=max(last[1],b)
 return total+(last[1]-last[0] if last else 0)
def main():
 p=argparse.ArgumentParser();p.add_argument('report',type=Path);a=p.parse_args();out=a.report;manifest=json.loads((out/'manifest.json').read_text());run=Path(manifest['actual_run_root'])
 db=sqlite3.connect(f"file:{out/'profiler/timeline.sqlite'}?mode=ro",uri=True);db.row_factory=sqlite3.Row
 names=dict(db.execute('SELECT id,value FROM StringIds'))
 runtimes={r['correlationId']:r for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
 ranges=[]
 for r in db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL'):
  text=r['text'] or names.get(r['textId'],'')
  if '/iteration=' in text:ranges.append((r['start'],r['end'],r['globalTid'],text))
 groups={'preprocess_and_h2d':'Prepare inputs','encode_goal':'Encode goal','candidate_preparation':'Initialize search','candidate_sampling':'Sample candidates','encode_observation':'Encode candidate histories','encode_proprioception':'Encode candidate histories','encode_actions':'Predict candidate futures','predict_window':'Predict candidate futures','candidate_rollout':'Rollout assembly (unresolved split)','goal_scoring':'Score and refit','elite_selection_and_distribution_update':'Score and refit','action_selection_and_return':'Return action','end_to_end':'Unattributed host/instrumentation'}
 mapped=defaultdict(lambda:dict(kernel_count=0,kernel_ns=0,copy_count=0,copy_ns=0,copy_payload_bytes=0));launches=[];intervals=[];copy_groups=defaultdict(list)
 for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','copy')]:
  for r in db.execute('SELECT * FROM '+table):
   api=runtimes.get(r['correlationId']);matches=[]
   if api is not None:matches=[x for x in ranges if x[2]==api['globalTid'] and x[0]<=api['start']<=x[1]]
   label=min(matches,key=lambda x:x[1]-x[0])[3] if matches else 'unmapped'
   leaf=label.split('/')[0];group=groups.get(leaf,'Unmapped')
   if leaf=='encode_actions' and label.endswith('step=-1'):group='Encode candidate histories'
   dt=r['end']-r['start'];mapped[group][kind+'_count']+=1;mapped[group][kind+'_ns']+=dt
   payload=r['bytes'] if kind=='copy' else 0
   if kind=='copy':mapped[group]['copy_payload_bytes']+=payload;copy_groups[r['copyKind']].append(r)
   name=names.get(r['demangledName'],'') if kind=='kernel' else str(r['copyKind'])
   launches.append(dict(kind=kind,stage=group,nvtx_range=label,correlation_id=r['correlationId'],start_ns=r['start'],end_ns=r['end'],duration_ns=dt,payload_bytes=payload,name=name));intervals.append((r['start'],r['end']))
 stage_gpu=[dict(stage=k,kernel_count=v['kernel_count'],kernel_seconds=v['kernel_ns']/1e9,copy_count=v['copy_count'],copy_seconds=v['copy_ns']/1e9,copy_payload_bytes=v['copy_payload_bytes']) for k,v in mapped.items()]
 save(out/'gpu-stage-time.csv',stage_gpu);save(out/'stage-to-launch.csv',launches)
 copies=[dict(direction={1:'Host-to-Device',2:'Device-to-Host',8:'Device-to-Device'}.get(k,str(k)),count=len(v),payload_bytes=sum(x['bytes'] for x in v),seconds=sum(x['end']-x['start'] for x in v)/1e9) for k,v in copy_groups.items()]
 save(out/'transfers.csv',copies)
 timeline=json.loads((out/'timeline-summary.json').read_text());kernel_sum=sum(x['kernel_seconds'] for x in stage_gpu)
 assert abs(kernel_sum-timeline['kernel_sum_seconds'])<1e-8
 span=max(b for a,b in intervals)-min(a for a,b in intervals)
 timeline.update(all_device_activity_union_seconds=union(intervals)/1e9,all_device_activity_envelope_seconds=span/1e9,device_busy_fraction_of_envelope=union(intervals)/span,uncovered_device_envelope_seconds=(span-union(intervals))/1e9,
  attribution_method='Correlate each GPU launch/copy to its CPU CUDA API and choose the innermost same-thread enclosing NVTX range; each event assigned exactly once.',
  unmapped_kernel_count=mapped.get('Unmapped',{}).get('kernel_count',0))
 dump(out/'timeline-summary.json',timeline)
 # Explain the actual failure rather than implying usable counter samples exist.
 log=(run/'counters.log').read_text();reason='Nsight Compute driver resource unavailable; concurrent profiling (for example DCGM) suggested by the tool, not proven.'
 assert 'driver resource was unavailable' in log
 dump(out/'counter-coverage.json',dict(status='failed',phase_exit_code=9,reason=reason,failed_kernel='implicit_convolve_sgemm',usable_counter_capture=False,kernel_time_coverage=None,stage_coverage=None,DRAM_bytes=None,hardware_FLOPs=None,source=str(run/'counters.log')))
 budget=json.loads((out/'budget.json').read_text());jobs=budget['individual_jobs'];budget['scheduler']['Start']=min(x['Start'] for x in jobs);budget['scheduler']['End']=max(x['End'] for x in jobs)
 budget['scheduler']['time_note']='Start/end span all jobs; ElapsedRaw is their summed allocated seconds, excluding queue gaps.';dump(out/'budget.json',budget)
 summary=rows(out/'summary.csv');stage=rows(out/'stage_summary.csv');kernels=rows(out/'kernel-ranking.csv');memory=rows(out/'memory.csv');overhead=rows(out/'instrumentation-overhead.csv')
 totalstage=sum(float(x['mean_seconds']) for x in stage);prediction=next(float(x['mean_seconds']) for x in stage if x['group_id']=='Predict candidate futures');encoding=next(float(x['mean_seconds']) for x in stage if x['group_id']=='Encode candidate histories')
 baseline=[x for x in summary if x['block'].startswith('clean-')];medians=[float(x['median_seconds']) for x in baseline]
 gemm=sum(float(x['total_gpu_seconds']) for x in kernels if x['family']=='GEMM');first95=next(i+1 for i,x in enumerate(kernels) if float(x['cumulative_share'])>=.95)
 finding=dict(baseline_block_median_range_seconds=[min(medians),max(medians)],prediction_stage_share=prediction/totalstage,history_encoding_stage_share=encoding/totalstage,
    mean_instrumented_seconds=totalstage,mean_paired_instrumentation_overhead_percent=100*st.mean(float(x['ratio'])-1 for x in overhead),gemm_kernel_time_share=gemm/kernel_sum,
    kernel_names_covering_95_percent=first95,kernel_time_covered_by_top_names=float(kernels[first95-1]['cumulative_share']),physical_gpu_hours=budget['physical_gpu_hours'],site_charge_hours=budget['site_charge_hours'])
 dump(out/'findings.json',finding)
 table=['| Stage | Mean exclusive seconds | Share of instrumented pass |','|---|---:|---:|']
 for x in stage:table.append(f"| {x['group_id']} | {float(x['mean_seconds']):.6f} | {100*float(x['mean_seconds'])/totalstage:.3f}% |")
 results=(out/'RESULTS.md').read_text()
 header=f'''## Main findings

- Baseline medians span **{min(medians):.4f}–{max(medians):.4f} s** across three ten-call processes. Native/staged GPU equivalence passed at N=300, I=10, H=5, including 50 predictor calls.
- Prediction consumes **{100*prediction/totalstage:.2f}%** and candidate-history encoding **{100*encoding/totalstage:.2f}%** of the separate instrumented pass. Mean paired instrumentation overhead is **{finding['mean_paired_instrumentation_overhead_percent']:.3f}%**.
- Captured matrix-multiplication kernel names account for **{100*gemm/kernel_sum:.2f}%** of summed GPU kernel time. The top **{first95} kernel names** cover **{100*finding['kernel_time_covered_by_top_names']:.2f}%** of kernel time; this is timeline coverage, not hardware-counter coverage.
- Including copies, device activity fills **{100*timeline['device_busy_fraction_of_envelope']:.3f}%** of its captured first-to-last-event envelope. Kernel-only coverage is lower because it excludes copies. Neither fraction is SM occupancy or proof of compute/bandwidth saturation.
- The counter probe **failed with exit 9**: a driver profiling resource was unavailable. The tool suggests possible concurrent profiling such as DCGM, but the responsible process is not identified. No usable counter capture was produced; hardware-counter FLOPs, DRAM traffic, occupancy/stalls and a measured DRAM roofline remain unavailable. No further GPU job was launched.

'''
 results=results.replace('## Workload and correctness',header+'## Workload and correctness',1)
 results=results.replace('## Shapes, timeline and kernels','\n'.join(table)+'\n\n## Shapes, timeline and kernels',1)
 results=results.replace('The initial one-launch counter probe does not establish ≥95% stage coverage or a full measured roofline; coverage stays null until kernel/shape/occurrence mapping and metric conversion are reviewed.', 'The counter probe failed with a driver-resource error; no usable counter sample exists. A measured DRAM roofline and hardware-counter stage coverage remain unavailable.')
 results=results.replace('| 5 Roofline | Calibration and bounded counter export; full counter-based roofline unestablished |','| 5 Roofline | Calibration succeeded; counter capture failed (driver resource unavailable), so measured DRAM roofline is unavailable |')
 results=results.replace('## Budget and completion', '''### Transfers and host work

`transfers.csv` records measured copy counts, exact payload bytes and durations. Device-copy payload is not hardware-counter DRAM read/write traffic. `stage-to-launch.csv` maps every event once through CPU API correlation and innermost NVTX containment; `gpu-stage-time.csv` avoids parent/child double counting.

The source explicitly materializes predictor attention scores of shape [300,16,588,588] and applies out-of-place masking. Large repeated device copies inside prediction are consistent with this implementation; associating every copy with a particular tensor requires finer source/operator correlation. Fused attention or reducing intermediate copies is a hypothesis to test with correctness and quality checks, not a measured optimization.

CPU CUDA API time is dominated by synchronization in this capture. API duration can overlap device execution, so it is not added to GPU time and does not prove a CPU compute bottleneck.

### Comparability and profiler limitations

Baseline runs were on gpua001; scaling, stages and traces were on gpua021. Hardware metadata is retained per phase. Do not attribute all cross-block energy/power differences to candidate count: node and clock/thermal state are confounders. Candidate scaling within chunk B uses one node. The CPU operator census used one CEM iteration at baseline batch/history/horizon; the Nsight GPU capture used all ten iterations. The framework emitted a CUPTI-subscriber warning, so no framework GPU timings are used; the independent Nsight report contains the verified 11,988 GPU kernel launches.

## Budget and completion''')
 results=results.replace('Prioritize the largest exclusive measured stage for follow-up;',f'Prediction is the largest measured stage ({100*prediction/totalstage:.2f}% of the instrumented pass), so prioritize its attention and matrix operations for follow-up;')
 (out/'RESULTS.md').write_text(results)
 manifest['budget']=budget;manifest['counter_status']=json.loads((out/'counter-coverage.json').read_text());manifest['trace_attribution']=timeline['attribution_method'];manifest['measurement_gaps'].append('Counter probe failed: unavailable driver profiling resource')
 script=Path(__file__).resolve();shutil.copy2(script,out/'analysis-source'/script.name);manifest['analysis_source_sha256'][script.name]=hashlib.sha256(script.read_bytes()).hexdigest();dump(out/'manifest.json',manifest)
 completion=json.loads((out/'completion.json').read_text());completion.update(report_status='reviewed; partial hardware characterization',counter_status='failed: unavailable driver profiling resource',gpu_allocations_released=True);dump(out/'completion.json',completion)
 with (out/'presentation_notes.md').open('a') as f:
  f.write(f'''\n## Reviewed findings for presentation\n
Observation: prediction contributes {prediction:.3f} s ({100*prediction/totalstage:.2f}%) of the instrumented decision, while history encoding contributes {encoding:.3f} s ({100*encoding/totalstage:.2f}%). Interpretation: prediction is the largest critical-path target under this configuration. Hardware implication and limit: focus on its matrix and attention work, but do not select a compute/bandwidth bottleneck without counter evidence. Source: stage_summary.csv and findings.json.

Observation: the first {first95} kernel names account for {100*finding['kernel_time_covered_by_top_names']:.2f}% of GPU kernel time. Interpretation: this is a small set for a future counter capture once the driver profiling resource is available. Hardware implication and limit: timeline coverage does not establish FLOP/byte coverage or achieved hardware ceilings. Source: kernel-ranking.csv and counters.log.

Observation: GPU kernels and copies fill {100*timeline['device_busy_fraction_of_envelope']:.3f}% of the device-activity envelope. Interpretation: most of the apparent kernel-only gaps contain copy work. Hardware implication and limit: evaluate intermediate-copy reduction before blaming host launch latency, while retaining the distinction between envelope utilization and SM occupancy. Source: timeline-summary.json and transfers.csv.

Observation: counter profiling failed with exit 9 because a driver profiling resource was unavailable. Interpretation: all counter-derived metrics and the measured DRAM roofline remain missing. Hardware implication and limit: a later bounded capture requires the resource conflict to be resolved; blindly retrying is not justified. Source: counter-coverage.json.
''')
 print(json.dumps(finding,indent=2));print('Exact copy payloads:',copies)
if __name__=='__main__':main()
