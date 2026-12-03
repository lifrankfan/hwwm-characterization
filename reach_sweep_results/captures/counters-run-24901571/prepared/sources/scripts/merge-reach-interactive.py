#!/usr/bin/env python3
"""CPU-only merge of manually run A/B/C chunks; never requests a GPU."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/dino-wm/reach-v3/a100'
def merge(jobs, base=BASE):
    inputs=[base/j for j in jobs]
    chunks=[json.loads((x/'chunk.json').read_text())['chunk'] for x in inputs]
    if len(jobs)!=3 or set(chunks)!={'A','B','C'}:raise ValueError('Supply one job for each chunk A, B and C')
    manifests=[json.loads((x/'manifest.json').read_text()) for x in inputs]
    if any(m['source_and_asset_sha256']!=manifests[0]['source_and_asset_sha256'] for m in manifests):raise ValueError('Frozen source/asset hashes differ between chunks')
    out=base/('interactive-'+'-'.join(jobs));out.mkdir(exist_ok=False)
    m=manifests[0];m['chunk_jobs']=dict(zip(chunks,jobs));m['comparison_note']='Chunks may run on different nodes; retain per-phase hardware metadata and account for node variability.'
    (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    for source in inputs:
        for f in source.iterdir():
            if f.name in ['manifest.json','budget.csv','power.csv','chunk.json','chunk-complete.json']:continue
            (out/f.name).symlink_to(f.resolve(),target_is_directory=f.is_dir())
    telemetry={}
    for source in inputs:
        if (source/'power.csv').exists():
            for line in (source/'power.csv').read_text().splitlines():
                stamp=line.split(',')[0]
                if stamp in telemetry and telemetry[stamp]!=line:raise ValueError('Overlapping telemetry timestamps; run chunks sequentially')
                telemetry[stamp]=line
    (out/'power.csv').write_text('\n'.join(telemetry[k] for k in sorted(telemetry))+'\n')
    with (out/'budget.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['phase','requested_seconds','actual_seconds','exit_code','gpus','physical_gpu_hours'])
        for source in inputs:
            for row in list(csv.reader((source/'budget.csv').read_text().splitlines()))[1:]:w.writerow(row)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jobs',nargs=3);a=p.parse_args()
    state=subprocess.run(['squeue','-h','-j',','.join(a.jobs),'-o','%A'],capture_output=True,text=True)
    if state.stdout.strip():raise ValueError('Exit all GPU allocations before merging: '+state.stdout)
    if state.returncode and 'Invalid job id' not in state.stderr:raise RuntimeError(state.stderr)
    out=merge(a.jobs);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR='/tmp/reach-matplotlib')
    subprocess.run([sys.executable,str(ROOT/'scripts/finish-reach-characterization.py'),out.name,'--jobs',*a.jobs],env=env,cwd=ROOT,check=True)
    print('Merged report:',out.with_name(out.name+'-report')/'RESULTS.md')
if __name__=='__main__':main()
