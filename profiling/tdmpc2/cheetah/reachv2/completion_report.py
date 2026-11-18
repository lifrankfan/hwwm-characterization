"""Core performance report and reproducible measurement handoff."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from profiling.analysis import read_json,read_csv,write_json,write_csv
from completion_figures import avg
from analyze_completion import DEVICES,GROUPS,LABELS


def report(out,raw,t,checks,configs,contract):
    obs_width=contract["observation_shape"][0];action_width=contract["action_shape"][0]
    lat=t['latency_blocks'];st=t['stage_blocks'];energy=t['energy'];ag=t['counter_stage_aggregates'];tl=t['timeline']
    budgets=read_csv(out/'budget.csv');old=[*read_csv(out.parent/'baseline/budget.csv'),*read_csv(out.parent/'candidate-scaling/budget.csv')]
    physical=sum(float(r['physical_gpu_hours']) for r in budgets+old);account=sum(float(r.get('account_hours',r.get('charge_amount',0))) for r in budgets+old)
    lines=['# TD-MPC2 Cheetah Run: main performance metrics','',
        'The tables report observed latency, stage shares, scaling, and profiling coverage for Cheetah Run.','',
        'Scope: TD-MPC2 Cheetah Run on A100 and A40, fixed strict FP32, N=256/512/1024 and I=3/6/12 varied separately. Precision sensitivity, task quality, and Figure 9 are deferred to match the reference scope.','',
        '## Latency and dominant stages','',
        '| GPU | I=3 p50 ms | I=6 p50 ms | I=12 p50 ms | Rollout share | Tail share | inference_mode p50 ms | Runtime reduction |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in DEVICES:
        times=[avg(lat,'p50_ms',device=d,variant='strict_fp32',iterations=i) for i in (3,6,12)]
        opt=avg(lat,'p50_ms',device=d,variant='inference_mode',iterations=6)
        shares=[avg(st,'share_pct',device=d,variant='strict_fp32',iterations=6,group_id=g) for g in ('rollout_and_score','estimate_tail')]
        lines.append(f'| {d.upper()} | {times[0]:.3f} | {times[1]:.3f} | {times[2]:.3f} | {shares[0]:.1f}% | {shares[1]:.1f}% | {opt:.3f} | {100*(times[1]-opt)/times[1]:.1f}% |')
    lines += ['', 'Latency is the mean of three independent 100-call block medians, measured from CPU state to CPU action. Stage shares use three independent 30-call event passes and divide exclusive instrumented intervals by their own sum. Stage intervals include gaps and instrumentation: they are not GPU kernel time and must not be divided by clean latency. Block p50/p95/ranges and instrumentation overhead are in `latency_blocks.csv`, `stage_blocks.csv`, and `instrumentation_overhead.csv`.','',
        '![Stages](figure02_stages.png)','', '## Candidate scaling and measured shapes','',
        '| GPU | N=256 p50 ms | N=512 p50 ms | N=1024 p50 ms |','|---|---:|---:|---:|']
    cand=read_csv(out.parent/'candidate-scaling/latency_blocks.csv')
    for d in DEVICES:
        values=[avg(cand,'p50_ms',device=d,num_samples=n) for n in (256,512,1024)]
        lines.append('| '+d.upper()+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines += ['', 'The earlier candidate sweep holds I=6, H=3, proposals=24, elites=64 and all five Q networks fixed. The new iteration sweep holds N=512. Larger candidate matrices use more GPU parallelism while iteration count repeats dependent work; this explains the different scaling trends without establishing a universal saturation point.','',
        '| Region | Matrix shapes (M × K) × (K × output width) | Ensemble batch |','|---|---|---:|',
        f'| Encoder | (1×{obs_width})×({obs_width}×256), then (1×256)×(256×512) | 1 |',
        '| Proposal actor/dynamics | M=24; K=512 or 518; output width 512 | 1 |',
        '| Candidate dynamics/reward | (N×518)×(518×512), hidden (N×512)×(512×512) | 1 |',
        '| Reward output | (N×512)×(512×101) | 1 |',
        '| Terminal Q | Same candidate widths with 101-bin output | 5 |','',
        'N is 256, 512, or 1024. Q inputs have a zero batch stride (shared latent input); weights are transposed. The detailed ATen census records actual shapes, strides, dtypes, reductions, top-k and gather sizes. `useful_gemm_work.csv` counts analytic matrix-only 2MNK work, separate from executed instructions and excluding bias/special operations. Each decision uses the native Cheetah Run state vector.','',
        '![Scaling](figure06_scaling.png)','', '## Timeline: why larger N need not increase call time','',
        '| GPU | Kernels/call | Kernel busy ms | Profiled host span ms | CUDA launch API ms | CUDA wait API ms | Gaps before next host launch ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in DEVICES:
        values=[avg(tl,k,device=d,num_samples=512,iterations=6) for k in ('kernel_count','kernel_busy_ms','native_nvtx_span_ms','launch_api_union_ms','sync_api_union_ms','gap_before_next_launch_ms')]
        lines.append('| '+d.upper()+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines += ['', 'Nsight adds substantial overhead; these spans are separate from clean timing. CPU APIs overlap GPU execution, so their durations are not additive. CUDA correlation IDs associate launches with host NVTX stages. Late host submission and repeated short kernels support investigating runtime/dispatch overhead, but do not alone prove CPU-compute saturation; some gaps contain copies.','',
        f'Native GPU planning, CPU-state→CPU-action planning, and NumPy-ready delivery are separately measured for first-step and warm-start branches in three processes. The CPU boundary has one {contract["input_bytes"]}-byte H2D transfer and one {contract["output_bytes"]}-byte D2H transfer per call. These tiny payloads make bulk transfer volume an unlikely primary bottleneck; synchronization/endpoint cost is retained in the measured boundary.','',
        '![Timeline](figure04_timeline.png)','', '## Calibrated roofs and bounded counters','',
        '| GPU | Empirical FP32 TFLOP/s | Streaming DRAM GB/s | Ridge FLOP/byte |','|---|---:|---:|---:|']
    for r in t['roofs']:
        lines.append(f'| {r["device"].upper()} | {r["compute_flop_s"]/1e12:.2f} | {r["bandwidth_byte_s"]/1e9:.1f} | {r["ridge_flop_byte"]:.2f} |')
    lines += ['', '| GPU | Group at N=512 | Kernel-time coverage | Replay scalar FP32 FLOP/DRAM byte | Replay TFLOP/s |','|---|---|---:|---:|---:|']
    for r in ag:
        if r['num_samples']!=512:continue
        ai='unavailable' if r['AI'] is None else f'{r["AI"]:.2f}'
        rate='unavailable' if r['replay_rate_flop_s'] is None else f'{r["replay_rate_flop_s"]/1e12:.3f}'
        lines.append(f'| {r["device"].upper()} | {LABELS[GROUPS.index(r["group_id"]) ]} | {100*r["kernel_time_coverage"]:.1f}% | {ai} | {rate} |')
    dominant=[r for r in ag if r['device']=='a40' and r['num_samples']==512 and r['group_id'] in ('rollout_and_score','estimate_tail') and r['AI'] is not None]
    roof=next((r for r in t['roofs'] if r['device']=='a40'),None)
    if dominant and roof:
        lines += ['', 'For the dominant A40 groups, the representative replay rates are '+ '; '.join(f'{LABELS[GROUPS.index(r["group_id"]) ]}: {r["replay_rate_flop_s"]/1e12:.2f} TFLOP/s ({100*r["replay_rate_flop_s"]/roof["compute_flop_s"]:.0f}% of calibrated compute) and {r["dram_rate_byte_s"]/1e9:.0f} GB/s ({100*r["dram_rate_byte_s"]/roof["bandwidth_byte_s"]:.0f}% of calibrated bandwidth)' for r in dominant)+'. These aggregate kernel rates are below both ceilings; they do not include host launch gaps.']
        ks=[r for r in t['counter_kernels'] if r['device']=='a40' and r['num_samples']==512]
        qgemm=[r for r in ks if r['leaf_stage_id']=='terminal_q' and 'sgemm' in r['kernel_name']]
        dyn=[r for r in ks if r['leaf_stage_id']=='rollout_dynamics' and 'sgemm' in r['kernel_name']]
        if qgemm and dyn:
            lines += ['', f'The limiting resource differs by kernel: terminal-Q GEMMs reach {max(r["rate_flop_s"] for r in qgemm)/1e12:.2f} TFLOP/s, while dynamics GEMMs reach {max(r["rate_flop_s"] for r in dyn)/1e12:.2f} TFLOP/s with roughly {np.mean([r["occupancy_pct"] for r in dyn]):.0f}% achieved occupancy and {np.mean([r["l2_hit_pct"] for r in dyn]):.0f}% L2 hit rate. Some Q elementwise kernels approach the calibrated streaming bandwidth. This is a mix of matrix, memory and dispatch costs, rather than evidence that the entire planner saturates one resource.']
    lines += ['', 'Collected counters use actual DRAM read+write bytes and FADD + FMUL + 2×FFMA thread instructions. L1/L2 traffic, occupancy, registers, local spills and long-scoreboard stalls are retained per kernel. Special/integer operations are excluded from scalar FLOPs, so bytes/s and semantic rates accompany low-FLOP groups.','',
        'Each representative is matched by device/N/precision/leaf, exact mangled linker symbol, grid/block and ordinal within its invocation; repeated occurrences come from three Nsight calls. Aggregates sum weighted work and bytes before dividing. Coverage is kernel-time coverage, not FLOP/byte coverage; unmatched launches remain in `stage_launch_mapping.csv`. The bounded capture publishes partial coverage instead of extrapolating missing traffic as zero. The later-instance table records repeatability where measured.','',
        'Counter replay uses cache-control=all and clock-control=none. Roofline rates use replay traffic with replay duration; native kernel-busy time and clean latency remain separate. Calibration uses three blocks of 4096³ GEMM, representative small GEMMs, and 256 MiB streaming copies larger than cache. Low arithmetic intensity alone does not establish bandwidth saturation, and no cache roof is inferred from L2 traffic.','',
        '![Roofline](figure05_roofline.png)','', '## Capacity, energy and validation','',
        '| GPU | Resident parameter/buffer MB | N=256 peak MB | N=512 peak MB | N=1024 peak MB | GPU J/decision |','|---|---:|---:|---:|---:|---:|']
    for d in DEVICES:
        caps=[r for r in t['capacity'] if r['device']==d]
        resident=caps[0].get('unique_parameter_buffer_bytes') if caps else None
        # Exact inventory keys are retained in capacity.csv; avoid inventing a value.
        res='see capacity.csv' if resident is None else f'{resident/1e6:.2f}'
        peaks=[avg(caps,'max_leaf_peak_bytes',num_samples=n)/1e6 for n in (256,512,1024)]
        lines.append('| '+d.upper()+' | '+res+' | '+' | '.join(f'{v:.2f}' for v in peaks)+f' | {avg(energy,"energy_per_call_J",device=d,variant="strict_fp32"):.3f} |')
    lines += ['', 'Capacity measurements separate resident tensor storage, allocated/live/temporary peaks, reserved memory and device usage. Opaque library workspace cannot be labeled individually. Energy uses three blocks with model-resident idle telemetry and excludes CPU/system power. Hardware snapshots include SKU, clocks/power cap, CPU threads/affinity and software versions.','',
        'Warmup convergence is checked for both first-step and warm-start branches using 200 calls per branch and last-three-window median (<2%) / p95 (<5%) span criteria. Completion timing uses these warmed branches. The separate older N sweep used its recorded 20-call warmup and is not relabeled as 200-call data.','',
        '`torch.inference_mode()` was already measured as a small runtime experiment: three independent 100-call blocks and exact 64-step action/planner-state/CPU-CUDA RNG equivalence per process. The table reports the measured change on the replay workload; task-quality validation is deferred. Fusion/compilation remains the next hypothesis, with no claimed unmeasured speedup.','',
        f'{sum(c["passed"] for c in checks)}/{len(checks)} analysis checks passed, alongside the CPU suite. Checks cover native/staged equivalence, every iteration’s values/elites/distribution, module counts, exclusive stages, boundaries, warmup, shapes/memory, unit/FMA conversion, timeline mapping and matched hardware configurations. See `validation.json`, `cpu-tests.txt`, and `requirements_audit.md`.','',
        f'Cumulative usage across all three studies: **{physical:.4f} physical GPU-hours** and **{account:.4f} account hours**, from the measured allocations. The A40 allocation rate is half the A100 rate for these 4-CPU/16-GiB jobs. Budget tables include setup/export/idle; projected per-decision cost excludes those allocation overheads.','',
        '## Limits and reproduction','',
        'Coverage limits are recorded per GPU and stage. Other limits include opaque workspace attribution, one checkpoint and replay trajectory, and deferred precision sensitivity and task quality.','',
        'Run `python profiling/tdmpc2/cheetah/reachv2/analyze_run.py RUN_ID` to regenerate the nine applicable PNG/PDF figures, source tables, report and speaker notes. Run `python -m unittest discover -s profiling/tests -v` from `profiling/tdmpc2/cheetah/reachv2` for CPU checks. Capture commands, manifests, hashes, scheduler jobs, and environment setup are documented in `manifest.json` and the harness README. Figure 9 is deliberately deferred.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    # Common stage table: unknown counters are null with reasons, not zero.
    summary=[]
    candidate_stages=read_csv(out.parent/'candidate-scaling/stage_blocks.csv')
    for d in DEVICES:
      for n,i in ((256,6),(512,6),(1024,6),(512,3),(512,12)):
       for g in GROUPS:
        r=next((x for x in ag if x['device']==d and x['num_samples']==n and x['group_id']==g),{}) if i==6 else {}
        duration=avg(st,'mean_ms',device=d,variant='strict_fp32',iterations=i,group_id=g) if n==512 else avg(candidate_stages,'mean_ms',device=d,num_samples=n,group_id=g)
        missing=None if r.get('AI') is not None else 'Counters collected at I=6 only' if i!=6 else 'No matched representative counter; transfer groups use timeline evidence'
        summary.append(dict(task='TD-MPC2 Cheetah Run',gpu=d,config=f'N{n}-I{i}-H3-strict_fp32',group_id=g,display_name=LABELS[GROUPS.index(g)],time_ms=duration,time_kind='intrusive exclusive CUDA-event interval',work_flops=r.get('scalar_fp32_flops_per_call'),dram_bytes=r.get('dram_bytes_per_call'),AI=r.get('AI'),achieved_rate_flop_s=r.get('replay_rate_flop_s'),rate_kind='cold replay counter duration, separate from time_ms',kernel_busy_ms=r.get('kernel_busy_ms_per_call'),coverage=r.get('kernel_time_coverage'),bottleneck='Repeated short neural operations and submission gaps; no bandwidth-saturation claim',evidence='counter_stage_aggregates.csv; timeline.csv; stage_blocks.csv; candidate study',confidence='Representative scalar-FP32 counters' if r.get('AI') is not None else 'Timing/shape only',missing_reason=missing))
    write_csv(out/'stage_summary.csv',summary)
    recipe={'flops':'FADD thread instructions + FMUL thread instructions + 2*FFMA thread instructions; scalar FP32 only. Special, integer, tensor math excluded; no tensor instruction multiplier assumed.','bytes':'dram__bytes_read.sum + dram__bytes_write.sum; Nsight decimal byte/Kbyte/Mbyte/Gbyte units multiplied by 1/1e3/1e6/1e9. L1/L2 recorded separately.','time':'gpu__time_duration.sum: ns/us/ms/s or nsecond/usecond/msecond/second converted to seconds. Counter-replay duration only for replay rates.','matching':'Exact device class/N/precision/leaf/mangled linker symbol/grid/block and ordinal within the stage invocation. Offline NCU symbol export avoids demangler simplifications; no fuzzy matching. Three Nsight call occurrence counts; representative-average counters per signature.','aggregation':'Sum weighted FLOPs / sum weighted bytes; sum weighted FLOPs / sum replay seconds. Not mean AI.','coverage':'Sum native Nsight duration of matched kernels / all duration within each stage; not FLOP or byte coverage. Unmatched rows retained.','cache_clock':'kernel replay, cache-control all, clock-control none; clocks/power telemetry saved; calibration empirical under observed conditions.','roofs':'Large GEMM analytic 2MNK and streaming-copy analytic read+write bytes; per-math-mode empirical ceilings. Small representative GEMMs shown separately.','arithmetic_limits':'Strict FP32 workload only. Special/integer operations excluded; tensor math not assumed.'}
    write_json(out/'metric_recipe.json',recipe)
    manifest=dict(
        task='TD-MPC2 Cheetah Run',
        status='measurements_complete_with_recorded_limits' if all(c['passed'] for c in checks)
        else 'validation_failures_require_review',
        num_environments=1, num_samples=[256,512,1024], iterations_requested=[3,6,12],
        horizon=3, num_pi_trajs=24, num_elites=64, precision='strict_fp32',
        compile=False, environment_contract=contract, scheduler='Slurm',
        account='bche-delta-gpu', budget=budgets,
        aggregate_all_studies_physical_gpu_hours=physical,
        aggregate_all_studies_account_hours=account,
        artifact_root=str(raw.resolve()), deferred=['precision sensitivity','task quality','Figure 9'],
        counter_coverage='counter_coverage.csv',
        device_metadata={d:next((c['metadata'] for c in configs if c['device']==d),{}) for d in DEVICES},
        validation=checks,
        analysis_source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in Path(__file__).parent.glob('*completion*.py')},
    )
    write_json(out/'manifest.json',manifest)
    notes(out,t,contract)


def notes(out,t,contract):
    obs_width=contract["observation_shape"][0];action_width=contract["action_shape"][0]
    lat=t['latency_blocks'];st=t['stage_blocks'];tl=t['timeline']
    a=avg(lat,'p50_ms',device='a100',variant='strict_fp32',iterations=6);b=avg(lat,'p50_ms',device='a40',variant='strict_fp32',iterations=6)
    share=sum(avg(st,'share_pct',device='a40',variant='strict_fp32',iterations=6,group_id=g) for g in ('rollout_and_score','estimate_tail'))
    texts=[
        f'Figure 1 (figure01_workloads.csv): Cheetah Run takes {obs_width} state values and returns {action_width} actions, with N=256/512/1024 and I=3/6/12 varied separately. This is one requested workload from the four-task template. Comparisons do not establish other tasks’ behavior.',
        f'Figure 2 (stage_blocks.csv, latency_blocks.csv): Rollout and tail take {share:.1f}% of A40 stage intervals, while clean medians are {a:.3f} ms on A100 and {b:.3f} ms on A40. These repeated neural paths dominate the measured stage breakdown. Event shares include gaps/instrumentation and are separate from clean timing.',
        'Figure 3 (figure03_kernel_mix.csv, useful_gemm_work.csv): Encoder, proposals and candidates have matrix row counts 1, 24 and 256/512/1024, with five Q networks. These shapes explain distinct matrix-utilization regimes. Hardware decisions require actual layouts and time shares rather than parameter count alone.',
        f'Figure 4 (timeline_events.csv, timeline_gaps.csv): A40 has {avg(tl,"kernel_busy_ms",device="a40",num_samples=512,iterations=6):.3f} ms kernel-busy per profiled N=512 call. Launch timing exposes gaps between repeated small operations. Runtime overhead is a candidate, but intrusive traces alone do not prove CPU-compute saturation.',
        'Figure 5 (roofs.csv, counter_stage_aggregates.csv, counter_coverage.csv): Empirical strict-FP32 ceilings accompany A40 instruction/DRAM counter points. Replay duration and traffic are paired and coverage is explicit. Coverage limits resource attribution to matched kernels.',
        f'Figure 6 (latency_blocks.csv and candidate study): A40 medians rise from {avg(lat,"p50_ms",device="a40",variant="strict_fp32",iterations=3):.3f} to {avg(lat,"p50_ms",device="a40",variant="strict_fp32",iterations=12):.3f} ms at I=3 and I=12. Iterations repeat dependent work while N scaling improves parallelism over the tested range. This is a latency result with task quality deferred.',
        'Figure 7 (capacity.csv, counter_stage_aggregates.csv): N=256/512/1024 have separate capacity and covered-traffic measurements. Allocator growth and DRAM/L2 traffic answer different questions. Reserved memory is not live tensor size, and uncovered traffic remains unknown.',
        f'Figure 8 (stage_blocks.csv, latency_blocks.csv, energy.csv): The A40/A100 clean-latency ratio is {b/a:.3f} and projected account-cost ratio is {b/a*.5:.3f}. Stage and energy measurements describe the observed GPU/host/software pairs. Cost excludes startup/idle and task quality is deferred.',
        'Figure 10 (recommendations.csv): Two GPUs and one runtime modification have direct timing evidence, retaining all five Q networks. Prioritize measured runtime and dominant-stage paths before projecting hardware benefits. Fusion/custom-device performance and task quality remain unmeasured.'
    ]
    (out/'presentation_notes.md').write_text('# Presentation notes\n\n'+'\n\n'.join(texts)+'\n\nFigure 9 is deferred at the user’s request.\n')
