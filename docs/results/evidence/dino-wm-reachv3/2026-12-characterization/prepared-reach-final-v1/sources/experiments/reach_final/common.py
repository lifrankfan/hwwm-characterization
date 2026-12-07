"""Final Reach collection: CPU-only contracts and arithmetic."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUTPUT=ROOT/'characterization_final_results'
CONFIG=dict(samples=64,elites=8,iterations=3,horizon=3)
TARGETS={
 'history_encoder':dict(path='encode_obs',invocation=0,stage='Encode candidate histories',family='encoder'),
 'predictor_early':dict(path='predict',invocation=0,stage='Predict candidate futures',family='all_predictor_kernels'),
 'predictor_late':dict(path='predict',invocation=2,stage='Predict candidate futures',family='all_predictor_kernels'),
 'predictor_attention':dict(path='predictor.transformer.layers.0.0.forward',invocation=0,stage='Predict candidate futures',family='attention_block'),
 'predictor_gemm':dict(path='predictor.transformer.layers.0.1.net.1.forward',invocation=0,stage='Predict candidate futures',family='MLP_linear'),
}
METRICS=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum',
 'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum',
 'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum',
 'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']
PHASES=[('probe',120),('calibrate',180),('diagnostics',600),('timeline',600)]+[
 ('counter-'+name,900 if name=='history_encoder' else 600) for name in TARGETS]+[
 (f'clean-{b}',300) for b in range(3)]+[(f'paired-{b}',240) for b in range(3)]+[
 ('energy',600)]
# 7020 seconds of phase caps, leaving setup/export/timeout margin within 9000.
def dump(path,value):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(value,indent=2,default=str)+'\n',encoding='utf-8');tmp.replace(path)
def rows(path):
 if not Path(path).exists():return []
 text=Path(path).read_text(encoding='utf-8-sig');lines=text.splitlines();result=[]
 for index,line in enumerate(lines):
  if not line.strip():continue
  try:result.append(json.loads(line))
  except json.JSONDecodeError:
   # A terminated worker can leave an unfinished last record. Its missing
   # complete.json/counts still fail acceptance; never discard interior damage.
   if index!=len(lines)-1 or text.endswith('\n'):raise
 return result
def append(path,value):
 with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value,default=str)+'\n');f.flush()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def amdahl(f,s=None):
 if not 0<=f<=1:raise ValueError('Share outside [0,1]')
 if s is not None and s<1:raise ValueError('Speedup must be >=1')
 denominator=1-f+(f/s if s is not None else 0)
 return None if denominator==0 else 1/denominator
def integrate(samples,start,end,max_gap=.5):
 if end<=start:raise ValueError('Invalid energy window')
 joules=covered=0.;gaps=[]
 for (t0,p0),(t1,p1) in zip(samples,samples[1:]):
  lo=max(start,t0);hi=min(end,t1)
  if hi<=lo or t1<=t0:continue
  gaps.append(t1-t0)
  if t1-t0>max_gap:continue
  a=p0+(p1-p0)*(lo-t0)/(t1-t0);b=p0+(p1-p0)*(hi-t0)/(t1-t0)
  joules+=(hi-lo)*(a+b)/2;covered+=hi-lo
 return dict(gpu_joules=joules if covered else None,covered_seconds=covered,
  coverage_fraction=covered/(end-start),average_watts=joules/covered if covered else None,
  max_gap_seconds=max(gaps) if gaps else None)
