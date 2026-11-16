#!/usr/bin/env python3
"""Export verified Reach artifacts into a self-contained, git-visible results folder."""
import argparse,hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/dino-wm/reach-v3/a100'
JOBS=['22996001','22996465','22997072']
STUDY='interactive-'+'-'.join(JOBS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'reach_results');a=parser.parse_args();out=a.output
 out.mkdir(parents=True,exist_ok=False)
 report=BASE/(STUDY+'-report');combined=BASE/STUDY;inventory=[];mapping={};copies=[]
 def add(src,rel,kind):
  copies.append((src,Path(rel),kind));mapping[str(src)]=f'reach_results/{rel}'
 for src in sorted(report.rglob('*')):
  if not src.is_file() or src.name=='remaining-allocation.txt':continue
  rel=src.relative_to(report)
  if rel.parts[0]=='analysis-source':dest=Path('code/analysis')/src.name
  elif rel.parts[0]=='profiler':dest=Path('profiler')/src.name
  elif src.suffix in ['.png','.pdf']:dest=Path('figures')/src.name
  elif src.suffix=='.csv':dest=Path('tables')/src.name
  elif src.suffix=='.json' or src.name=='slurm-accounting.txt':dest=Path('metadata')/src.name
  else:dest=Path(src.name)
  add(src,dest,'derived-report')
 for job in JOBS:
  for src in sorted((BASE/job).rglob('*')):
   if src.is_file():add(src,Path('raw')/job/src.relative_to(BASE/job),'raw-run')
 for src in sorted((BASE/'prepared-v2/sources').glob('*')):
  if src.is_file():add(src,Path('code/measurement')/src.name,'frozen-measurement-source')
 add(BASE/'prepared-v2/resolved-source-config.yaml','metadata/model-config.yaml','model-configuration')
 add(ROOT/'characerization_plan.md','methodology/characterization_plan.md','requested-plan')
 add(ROOT/'docs/reach-interactive-manual.md','methodology/manual-runs.md','run-instructions')
 # Paths in merged metadata refer to phase symlinks. Resolve to included physical jobs.
 for src,rel,kind in copies:
  if kind=='raw-run':
   real=src.relative_to(BASE);pieces=real.parts
   if len(pieces)>1:mapping[str(combined/Path(*pieces[1:]))]=str(Path('reach_results')/rel)
 mapping.update({str(report):'reach_results',str(combined):'reach_results/raw',str(ROOT):'REPO_ROOT'})
 replacements=sorted(mapping.items(),key=lambda x:len(x[0]),reverse=True)
 def normalize(text):
  for old,new in replacements:text=text.replace(old,new)
  return text
 binary={'.png','.pdf','.sqlite','.nsys-rep'}
 for src,rel,kind in copies:
  dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  if src.suffix in binary:shutil.copyfile(src,dst);transformed=False
  else:
   original=src.read_text();text=normalize(original)
   if src.suffix=='.md':
    # Make prose references clickable after reorganizing the report.
    for _,dest,_ in copies:
     if dest.name==src.name:continue
     token='`'+dest.name+'`'
     if token in text:
      import os
      target=os.path.relpath(out/dest,dst.parent)
      text=text.replace(token,f'[{dest.name}]({target})')
   dst.write_text(text);transformed=text!=original
  inventory.append(dict(path=str(rel),kind=kind,original_repo_path=str(src.relative_to(ROOT)),original_sha256=sha(src),packaged_sha256=sha(dst),bytes=dst.stat().st_size,text_paths_normalized=transformed))
 (out/'metadata/export-manifest.json').write_text(json.dumps(dict(study=STUDY,jobs=JOBS,artifacts=inventory,
  packaging_notes=['Text path references normalized; scientific numeric measurements unchanged.','Native binary profiler artifacts preserved byte-for-byte and may retain original machine paths.','Checkpoints, datasets, private account balance output and environment directories are not distributed.','Original and packaged digests distinguish path normalization from the original measurements.']),indent=2)+'\n')
 print(out)
if __name__=='__main__':main()
