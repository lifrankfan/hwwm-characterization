#!/usr/bin/env python3
"""Import explicitly supplied evidence packages; never infer missing workloads."""
import argparse
import json
from pathlib import Path
from common import OUTPUT,dump,sha

DESTINATIONS={
 'unified_stage_shape_kernel':'01_stage_shape_kernel/unified_a40.json',
 'amdahl':'02_amdahl_interventions/stage_bounds.json',
 'interventions':'02_amdahl_interventions/paired_interventions.json',
 'roofline':'03_rooflines/measured_points.json',
 'decision_energy':'04_energy/decision_energy.json',
 'stage_energy':'04_energy/stage_energy.json',
}
WORKLOADS=[('tdmpc2','cheetah_run'),('tdmpc2','reach_v2'),('dino_wm','pusht'),('dino_wm','reach_v3')]

def validate(package):
 if package.get('schema_version')!=1:raise ValueError('Unsupported evidence package')
 scope=package['scope']
 if (scope['model'],scope['task']) not in WORKLOADS:raise ValueError('Unknown workload; verify exact task version')
 if scope['gpu'] not in ['a40','h200']:raise ValueError('A100 cannot substitute for A40/H200')
 if scope['gpu']=='h200' and (scope['model'],scope['task'])!=('dino_wm','reach_v3'):raise ValueError('H200 scope is Reach only')
 for name,rows in package['tables'].items():
  if name not in DESTINATIONS and name!='clean_calls':raise ValueError('Unknown table: '+name)
  for row in rows:
   for field in ['model','task','gpu','run_id','config_id']:
    if row.get(field)!=scope[field]:raise ValueError('Mixed identities in package: '+field)
   for field in ['status','measurement_kind','source_path']:
    if not row.get(field):raise ValueError('Missing row capture_metadata: '+field)
 return scope

def main():
 p=argparse.ArgumentParser();p.add_argument('packages',type=Path,nargs='+');a=p.parse_args()
 registry=OUTPUT/'analysis/imports.json'
 known=json.loads(registry.read_text()) if registry.exists() else {}
 packages={}
 for path in [Path(s) for s in known]+a.packages:
  path=path.resolve();package=json.loads(path.read_text(encoding='utf-8-sig'));validate(package)
  packages[str(path)]=package
  if str(path) in known and known[str(path)]!=sha(path):raise ValueError('Previously imported package changed; preserve immutable evidence: '+str(path))
 # Same run/table should not silently duplicate under multiple package paths.
 identities=set()
 for package in packages.values():
  scope=package['scope'];identity=tuple(scope[k] for k in ['model','task','gpu','run_id','config_id'])
  if identity in identities:raise ValueError('Duplicate run package: '+str(identity))
  identities.add(identity)
 evidence={name:[] for name in DESTINATIONS}
 for path,package in packages.items():
  for name in evidence:
   for row in package['tables'].get(name,[]):
    if name=='unified_stage_shape_kernel' and row['gpu']!='a40':continue
    evidence[name].append(dict(row,package_path=path,package_acceptance=package.get('acceptance',{}).get('status','not_reviewed')))
 coverage=[]
 for model,task in WORKLOADS:
  present={name:sum(r['model']==model and r['task']==task and r['gpu']=='a40' for r in values) for name,values in evidence.items()}
  coverage.append(dict(model=model,task=task,gpu='a40',row_counts=present,
   status='pending' if not any(present.values()) else 'imported_requires_review'))
 for name,destination in DESTINATIONS.items():
  dump(OUTPUT/destination,dict(schema_version=1,status='assembled_requires_review' if evidence[name] else 'pending',rows=evidence[name]))
 dump(registry,{path:sha(path) for path in packages})
 dump(OUTPUT/'analysis/integration_status.json',dict(workloads=coverage,
  four_deliverables_complete=False,
  reason='Imported rows are not proof of compatible boundaries, full-stage coverage or both intervention families. Review package acceptance and missing fields.',
  h200_reach_packages=sum(p['scope']['gpu']=='h200' for p in packages.values())))
 print('Integrated packages:',len(packages),'; see analysis/integration_status.json for remaining workloads.')

if __name__=='__main__':main()
