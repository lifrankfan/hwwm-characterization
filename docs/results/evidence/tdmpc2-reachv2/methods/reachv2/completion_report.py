"""Core performance report and reproducible measurement handoff."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from profiling.analysis import read_json,read_csv,write_json,write_csv
from completion_figures import avg
from analyze_completion import ROOT,DEVICES,GROUPS,LABELS


def report(out,raw,t,checks,configs):
    lat=t['latency_blocks'];st=t['stage_blocks'];energy=t['energy'];ag=t['counter_stage_aggregates'];tl=t['timeline']
    budgets=read_csv(out/'budget.csv');old=[*read_csv(ROOT/'experiments/tdmpc2/reachv2/2026-10-18/budget.csv'),*read_csv(ROOT/'experiments/tdmpc2/reachv2/2026-10-18-candidates/budget.csv')]
    physical=sum(float(r['physical_gpu_hours']) for r in budgets+old);account=sum(float(r.get('account_hours',r.get('charge_amount',0))) for r in budgets+old)
    lines=['# TD-MPC2 Reach-v2: main performance metrics','',
        '**Most time is spent in repeated rollout scoring and terminal value estimation.** The workload combines small neural operations with substantial launch/submission gaps. Candidate scaling increases GPU work without much change in whole-call latency; iteration scaling adds serial work and nearly proportional latency.','',
        'Scope: TD-MPC2 Reach-v2 on A100 and A40, fixed strict FP32, N=256/512/1024 and I=3/6/12 varied separately. Per the user’s updated instruction, precision sensitivity and task quality are deferred; Figure 9 is omitted. Previously collected raw data are retained for provenance but do not support quality or precision conclusions.','',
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
    cand=read_csv(ROOT/'experiments/tdmpc2/reachv2/2026-10-18-candidates/latency_blocks.csv')
    for d in DEVICES:
        values=[avg(cand,'p50_ms',device=d,num_samples=n) for n in (256,512,1024)]
        lines.append('| '+d.upper()+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines += ['', 'The earlier candidate sweep holds I=6, H=3, proposals=24, elites=64 and all five Q networks fixed. The new iteration sweep holds N=512. Larger candidate matrices use more GPU parallelism while iteration count repeats dependent work; this explains the different scaling trends without establishing a universal saturation point.','',
        '| Region | Matrix shapes (M × K) × (K × output width) | Ensemble batch |','|---|---|---:|',
        '| Encoder | (1×39)×(39×256), then (1×256)×(256×512) | 1 |',
        '| Proposal actor/dynamics | M=24; K=512 or 516; output width 512 | 1 |',
        '| Candidate dynamics/reward | (N×516)×(516×512), hidden (N×512)×(512×512) | 1 |',
        '| Reward output | (N×512)×(512×101) | 1 |',
        '| Terminal Q | Same candidate widths with 101-bin output | 5 |','',
        'N is 256, 512, or 1024. Q inputs have a zero batch stride (shared latent input); weights are transposed. The detailed ATen census records actual shapes, strides, dtypes, reductions, top-k and gather sizes. `useful_gemm_work.csv` counts analytic matrix-only 2MNK work, separate from executed instructions and excluding bias/special operations. Observations contain two embedded 18-element state frames plus three goal coordinates; there is no growing planner context.','',
        '![Scaling](figure06_scaling.png)','', '## Timeline: why larger N need not increase call time','',
        '| GPU | Kernels/call | Kernel busy ms | Profiled host span ms | CUDA launch API ms | CUDA wait API ms | Gaps before next host launch ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in DEVICES:
        values=[avg(tl,k,device=d,num_samples=512,iterations=6) for k in ('kernel_count','kernel_busy_ms','native_nvtx_span_ms','launch_api_union_ms','sync_api_union_ms','gap_before_next_launch_ms')]
        lines.append('| '+d.upper()+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines += ['', 'Nsight adds substantial overhead; these spans are separate from clean timing. CPU APIs overlap GPU execution, so their durations are not additive. CUDA correlation IDs associate launches with host NVTX stages. Late host submission and repeated short kernels support investigating runtime/dispatch overhead, but do not alone prove CPU-compute saturation; some gaps contain copies.','',
        'Native GPU planning, CPU-state→CPU-action planning, and NumPy-ready delivery are separately measured for first-step and warm-start branches in three processes. The CPU boundary has one 156-byte H2D transfer and one 16-byte D2H transfer per call. These tiny payloads make bulk transfer volume an unlikely primary bottleneck; synchronization/endpoint cost is retained in the measured boundary.','',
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
    roof=next(r for r in t['roofs'] if r['device']=='a40')
    if dominant:
        lines += ['', 'For the dominant A40 groups, the representative replay rates are '+ '; '.join(f'{LABELS[GROUPS.index(r["group_id"]) ]}: {r["replay_rate_flop_s"]/1e12:.2f} TFLOP/s ({100*r["replay_rate_flop_s"]/roof["compute_flop_s"]:.0f}% of calibrated compute) and {r["dram_rate_byte_s"]/1e9:.0f} GB/s ({100*r["dram_rate_byte_s"]/roof["bandwidth_byte_s"]:.0f}% of calibrated bandwidth)' for r in dominant)+'. These aggregate kernel rates are below both ceilings; they do not include host launch gaps.']
        ks=[r for r in t['counter_kernels'] if r['device']=='a40' and r['num_samples']==512]
        qgemm=[r for r in ks if r['leaf_stage_id']=='terminal_q' and 'sgemm' in r['kernel_name']]
        dyn=[r for r in ks if r['leaf_stage_id']=='rollout_dynamics' and 'sgemm' in r['kernel_name']]
        if qgemm and dyn:
            lines += ['', f'The limiting resource differs by kernel: terminal-Q GEMMs reach {max(r["rate_flop_s"] for r in qgemm)/1e12:.2f} TFLOP/s, while dynamics GEMMs reach {max(r["rate_flop_s"] for r in dyn)/1e12:.2f} TFLOP/s with roughly {np.mean([r["occupancy_pct"] for r in dyn]):.0f}% achieved occupancy and {np.mean([r["l2_hit_pct"] for r in dyn]):.0f}% L2 hit rate. Some Q elementwise kernels approach the calibrated streaming bandwidth. This is a mix of matrix, memory and dispatch costs, rather than evidence that the entire planner saturates one resource.']
    lines += ['', 'A100’s neural-kernel probe failed because a driver profiling resource was unavailable; the error is preserved and was not retried. A100 clean timing, shapes, memory and timelines were available. A40 counters use actual DRAM read+write bytes and FADD + FMUL + 2×FFMA thread instructions. L1/L2 traffic, occupancy, registers, local spills and long-scoreboard stalls are retained per kernel. Special/integer operations are excluded from scalar FLOPs, so bytes/s and semantic rates accompany low-FLOP groups.','',
        'Each representative is matched by device/N/precision/leaf, exact mangled linker symbol, grid/block and ordinal within its invocation; repeated occurrences come from three Nsight calls. Aggregates sum weighted work and bytes before dividing. Coverage is kernel-time coverage, not FLOP/byte coverage; unmatched launches remain in `stage_launch_mapping.csv`. The bounded capture publishes partial coverage instead of extrapolating missing traffic as zero. Later-iteration replay checks were not reached within the counter budget; these are representative early-invocation measurements, not proof of identical traffic at every iteration.','',
        'Counter replay uses cache-control=all and clock-control=none. Roofline rates use replay traffic with replay duration; native kernel-busy time and clean latency remain separate. Calibration uses three blocks of 4096³ GEMM, representative small GEMMs, and 256 MiB streaming copies larger than cache. Low arithmetic intensity alone does not establish bandwidth saturation, and no cache roof is inferred from L2 traffic.','',
        '![Roofline](figure05_roofline.png)','', '## Capacity, energy and validation','',
        '| GPU | Resident parameter/buffer MB | N=256 peak MB | N=512 peak MB | N=1024 peak MB | GPU J/decision |','|---|---:|---:|---:|---:|---:|']
    for d in DEVICES:
        caps=[r for r in t['capacity'] if r['device']==d]
        resident=caps[0].get('unique_parameter_buffer_bytes')
        # Exact inventory keys are retained in capacity.csv; avoid inventing a value.
        res='see capacity.csv' if resident is None else f'{resident/1e6:.2f}'
        peaks=[avg(caps,'max_leaf_peak_bytes',num_samples=n)/1e6 for n in (256,512,1024)]
        lines.append('| '+d.upper()+' | '+res+' | '+' | '.join(f'{v:.2f}' for v in peaks)+f' | {avg(energy,"energy_per_call_J",device=d,variant="strict_fp32"):.3f} |')
    lines += ['', 'Capacity measurements separate resident tensor storage, allocated/live/temporary peaks, reserved memory and device usage. Opaque library workspace cannot be labeled individually. Energy uses three blocks with model-resident idle telemetry and excludes CPU/system power. Hardware snapshots include SKU, clocks/power cap, CPU threads/affinity and software versions.','',
        'Warmup convergence is checked for both first-step and warm-start branches using 200 calls per branch and last-three-window median (<2%) / p95 (<5%) span criteria. Completion timing uses these warmed branches. The separate older N sweep used its recorded 20-call warmup and is not relabeled as 200-call data.','',
        '`torch.inference_mode()` was already measured as a small runtime experiment: three independent 100-call blocks and exact 64-step action/planner-state/CPU-CUDA RNG equivalence per process. This supports a runtime improvement on the replay workload; task-quality validation is deferred. Fusion/compilation remains the next hypothesis, with no claimed unmeasured speedup.','',
        f'{sum(c["passed"] for c in checks)}/{len(checks)} analysis checks passed, alongside the 38-test CPU suite. Checks cover native/staged equivalence, every iteration’s values/elites/distribution, module counts, exclusive stages, boundaries, warmup, shapes/memory, unit/FMA conversion, timeline mapping and matched hardware configurations. See `validation.json`, `cpu-tests.txt`, and `requirements_audit.md`.','',
        f'Cumulative usage across all three studies: **{physical:.4f} physical GPU-hours** and **{account:.4f} account hours**, including stopped jobs and retained out-of-scope captures. The A40 allocation rate is half the A100 rate for these 4-CPU/16-GiB jobs. Budget tables include setup/export/idle; projected per-decision cost excludes those allocation overheads.','',
        '## Limits and reproduction','',
        'Remaining limits are A100 counter access, achieved A40 coverage, representative replay rather than every-invocation traffic, opaque workspace attribution, one checkpoint/replay trajectory, and deferred precision/task quality. The main conclusion is to prioritize the rollout/tail runtime and dispatch path before inferring a need for higher peak compute or specialized hardware. A future fusion experiment would take roughly 0.5–1 aggregate GPU-hour, with equivalence checks before performance claims.','',
        'Run `python profiling/tdmpc2/reachv2/analyze_completion.py` to regenerate the nine applicable PNG/PDF figures, source tables, report and speaker notes. Run `python -m unittest discover -s profiling/tests -v` from `profiling/tdmpc2/reachv2` for CPU checks. Capture commands, manifests, hashes, scheduler jobs, and environment setup are documented in `manifest.json` and the harness README. Figure 9 is deliberately deferred.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    # Common stage table: unknown counters are null with reasons, not zero.
    summary=[]
    candidate_stages=read_csv(ROOT/'experiments/tdmpc2/reachv2/2026-10-18-candidates/stage_blocks.csv')
    for d in DEVICES:
      for n,i in ((256,6),(512,6),(1024,6),(512,3),(512,12)):
       for g in GROUPS:
        r=next((x for x in ag if x['device']==d and x['num_samples']==n and x['group_id']==g),{}) if i==6 else {}
        duration=avg(st,'mean_ms',device=d,variant='strict_fp32',iterations=i,group_id=g) if n==512 else avg(candidate_stages,'mean_ms',device=d,num_samples=n,group_id=g)
        missing=None if r.get('AI') is not None else 'A100 driver counters unavailable' if d=='a100' else 'Counters collected at I=6 only' if i!=6 else 'No matched representative counter; transfer groups use timeline evidence'
        summary.append(dict(task='TD-MPC2 Reach-v2',gpu=d,config=f'N{n}-I{i}-H3-strict_fp32',group_id=g,display_name=LABELS[GROUPS.index(g)],time_ms=duration,time_kind='intrusive exclusive CUDA-event interval',work_flops=r.get('scalar_fp32_flops_per_call'),dram_bytes=r.get('dram_bytes_per_call'),AI=r.get('AI'),achieved_rate_flop_s=r.get('replay_rate_flop_s'),rate_kind='cold replay counter duration, separate from time_ms',kernel_busy_ms=r.get('kernel_busy_ms_per_call'),coverage=r.get('kernel_time_coverage'),bottleneck='Repeated short neural operations and submission gaps; no bandwidth-saturation claim',evidence='counter_stage_aggregates.csv; timeline.csv; stage_blocks.csv; candidate study',confidence='Representative scalar-FP32 counters' if r.get('AI') is not None else 'Timing/shape only',missing_reason=missing))
    write_csv(out/'stage_summary.csv',summary)
    recipe={'flops':'FADD thread instructions + FMUL thread instructions + 2*FFMA thread instructions; scalar FP32 only. Special, integer, tensor math excluded; no tensor instruction multiplier assumed.','bytes':'dram__bytes_read.sum + dram__bytes_write.sum; Nsight decimal byte/Kbyte/Mbyte/Gbyte units multiplied by 1/1e3/1e6/1e9. L1/L2 recorded separately.','time':'gpu__time_duration.sum: ns/us/ms/s or nsecond/usecond/msecond/second converted to seconds. Counter-replay duration only for replay rates.','matching':'Exact device class/N/precision/leaf/mangled linker symbol/grid/block and ordinal within the stage invocation. Offline NCU symbol export avoids demangler simplifications; no fuzzy matching. Three Nsight call occurrence counts; representative-average counters per signature.','aggregation':'Sum weighted FLOPs / sum weighted bytes; sum weighted FLOPs / sum replay seconds. Not mean AI.','coverage':'Sum native Nsight duration of matched kernels / all duration within each stage; not FLOP or byte coverage. Unmatched rows retained.','cache_clock':'kernel replay, cache-control all, clock-control none; clocks/power telemetry saved; calibration empirical under observed conditions.','roofs':'Large GEMM analytic 2MNK and streaming-copy analytic read+write bytes; per-math-mode empirical ceilings. Small representative GEMMs shown separately.','arithmetic_limits':'Strict FP32 workload only. Special/integer operations excluded; tensor math not assumed.'}
    write_json(out/'metric_recipe.json',recipe)
    manifest=dict(task='TD-MPC2 Reach-v2',scope='Requested task only; other three template tasks outside scope',status='measurements_complete_with_recorded_limits' if all(c['passed'] for c in checks) else 'validation_failures_require_review',num_environments=1,num_samples=[256,512,1024],iterations_requested=[3,6,12],iterations_executed=[3,6,12],horizon=3,horizon_semantics='latent transitions per candidate',num_pi_trajs=24,num_elites=64,history_frames=2,history_semantics=read_json(out/'environment_contract.json')['history_semantics'],context_capacity=None,num_patches=None,action_repeat=2,frameskip=read_json(out/'environment_contract.json')['frameskip'],environment_contract=read_json(out/'environment_contract.json'),output_action_shape=[4],observation_shape=[39],normalization='native float32 state; action clamped [-1,1]',checkpoint='/u/mbove/CS598_HSA/tdmpc2/checkpoints/mw-reach-1.pt',input_bank='/u/mbove/CS598_HSA/tdmpc2/benchmark_results/tdmpc2_characterization/inputs/reach.pt',TDMPC2_ROOT=str(ROOT/'tdmpc2'),DINO_WM_ROOT=None,source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),model_source_revision='e9f59321933cbc8e11a002b842adc7d4ffae8ff1',modified_source='per-device source_hashes.json at allocation start; per-pass source hashes in metadata.json; analysis source hashes below',scheduler='Slurm',account='bikd-delta-gpu',billing='MAX_TRES; requested 4 CPUs/16GiB/one GPU; A100 billing=1000, A40=500 expanded units; 1000 units per account hour',budget=budgets,aggregate_all_studies_physical_gpu_hours=physical,aggregate_all_studies_account_hours=account,remaining_balance=(out/'accounts-after.txt').read_text(),setup='source /u/mbove/setup_tdmpc2.sh; TDMPC2_ROOT=<repo>/tdmpc2; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; checkpoint/input arguments are parameterized',launch_script='profiling/tdmpc2/reachv2/completion_capture.sbatch',launch_commands='sbatch --partition=gpuA100x4|gpuA40x4 profiling/tdmpc2/reachv2/completion_capture.sbatch <fresh-output>; exact per-pass argv in raw phases.json',analysis_command='python profiling/tdmpc2/reachv2/analyze_completion.py',artifact_root=str(raw.resolve()),previous_studies=['experiments/tdmpc2/reachv2/2026-10-18/manifest.json','experiments/tdmpc2/reachv2/2026-10-18-candidates/manifest.json'],boundary='Native GPU planning, CPU observation-to-CPU action, NumPy delivery endpoint, are separate; closed-loop task quality deferred. CPU boundary transfers 156 B H2D and 16 B D2H once each.',quality='Deferred by user; retained partial raw captures excluded from conclusions; legacy hand-body distance is not native TCP distance', deferred=['precision sensitivity','task quality','Figure 9'],counter_limit='A100 neural-kernel probe failed: driver profiling resource unavailable; no repeated retries. A40 achieved coverage/missing families in counter_coverage.csv and stage_launch_mapping.csv.',device_metadata={d:next(c['metadata'] for c in configs if c['device']==d) for d in DEVICES},validation=checks,raw_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.rglob('*') if p.is_file()},analysis_source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'profiling/tdmpc2/reachv2').glob('*completion*.py')})
    write_json(out/'manifest.json',manifest)
    notes(out,t)


def notes(out,t):
    lat=t['latency_blocks'];st=t['stage_blocks'];tl=t['timeline']
    a=avg(lat,'p50_ms',device='a100',variant='strict_fp32',iterations=6);b=avg(lat,'p50_ms',device='a40',variant='strict_fp32',iterations=6)
    share=sum(avg(st,'share_pct',device='a40',variant='strict_fp32',iterations=6,group_id=g) for g in ('rollout_and_score','estimate_tail'))
    texts=[
        'Figure 1 (figure01_workloads.csv): Reach-v2 takes 39 state values and returns four actions, with N=256/512/1024 and I=3/6/12 varied separately. This is one requested workload from the four-task template. Comparisons do not establish other tasks’ behavior.',
        f'Figure 2 (stage_blocks.csv, latency_blocks.csv): Rollout and tail take {share:.1f}% of A40 stage intervals, while clean medians are {a:.3f} ms on A100 and {b:.3f} ms on A40. These repeated neural paths dominate the measured stage breakdown. Event shares include gaps/instrumentation and are separate from clean timing.',
        'Figure 3 (figure03_kernel_mix.csv, useful_gemm_work.csv): Encoder, proposals and candidates have matrix row counts 1, 24 and 256/512/1024, with five Q networks. These shapes explain distinct matrix-utilization regimes. Hardware decisions require actual layouts and time shares rather than parameter count alone.',
        f'Figure 4 (timeline_events.csv, timeline_gaps.csv): A40 has {avg(tl,"kernel_busy_ms",device="a40",num_samples=512,iterations=6):.3f} ms kernel-busy per profiled N=512 call. Launch timing exposes gaps between repeated small operations. Runtime overhead is a candidate, but intrusive traces alone do not prove CPU-compute saturation.',
        'Figure 5 (roofs.csv, counter_stage_aggregates.csv, counter_coverage.csv): Empirical strict-FP32 ceilings accompany A40 instruction/DRAM counter points. Replay duration and traffic are paired and coverage is explicit. Missing A100 counters and uncovered families limit resource attribution.',
        f'Figure 6 (latency_blocks.csv and candidate study): A40 medians rise from {avg(lat,"p50_ms",device="a40",variant="strict_fp32",iterations=3):.3f} to {avg(lat,"p50_ms",device="a40",variant="strict_fp32",iterations=12):.3f} ms at I=3 and I=12. Iterations repeat dependent work while N scaling improves parallelism over the tested range. This is a latency result with task quality deferred.',
        'Figure 7 (capacity.csv, counter_stage_aggregates.csv): N=256/512/1024 have separate capacity and covered-traffic measurements. Allocator growth and DRAM/L2 traffic answer different questions. Reserved memory is not live tensor size, and uncovered traffic remains unknown.',
        f'Figure 8 (stage_blocks.csv, latency_blocks.csv, energy.csv): The A40/A100 clean-latency ratio is {b/a:.3f} and projected account-cost ratio is {b/a*.5:.3f}. Stage and energy measurements describe the observed GPU/host/software pairs. Cost excludes startup/idle and task quality is deferred.',
        'Figure 10 (recommendations.csv): Two GPUs and one runtime modification have direct timing evidence, retaining all five Q networks. Prioritize measured runtime and dominant-stage paths before projecting hardware benefits. Fusion/custom-device performance and task quality remain unmeasured.'
    ]
    (out/'presentation_notes.md').write_text('# Presentation notes\n\n'+'\n\n'.join(texts)+'\n\nFigure 9 is deferred at the user’s request.\n')
