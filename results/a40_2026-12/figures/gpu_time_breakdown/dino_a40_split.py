import sqlite3,collections,re,sys,json
db=sys.argv[1]
c=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
S=dict(c.execute('select id,value from StringIds'))
rt={cid:(s,tid) for s,tid,cid in c.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME')}
# coarse (non-FINAL) NVTX push/pop ranges only: one exclusive level
R=[]
for s,e,t,tid_,tid in c.execute('select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null'):
    txt=t if t is not None else S.get(tid_,'')
    if txt.startswith('FINAL|') or txt.startswith(':FINAL|'): continue
    name=re.sub(r'/iteration=.*','',txt.lstrip(':'))
    R.append((s,e,name,tid))
def deepest(ts,tid):
    best=None
    for s,e,n,t in R:
        if t==tid and s<=ts<=e and (best is None or e-s<best[1]-best[0]): best=(s,e,n)
    return best[2] if best else 'unattributed'
out=collections.defaultdict(float); names=collections.Counter()
def fam(n):
    n=n.lower(); return 'C' if ('gemm' in n or 'conv' in n) else 'M'
for s,e,cid,nid in c.execute('select start,end,correlationId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
    rs=rt.get(cid); rng=deepest(*rs) if rs else 'unattributed'
    out[(rng,fam(S[nid]))]+=(e-s)/1e6; names[rng]+=1
for s,e,cid in c.execute('select start,end,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY'):
    rs=rt.get(cid); rng=deepest(*rs) if rs else 'unattributed'
    out[(rng,'M')]+=(e-s)/1e6
for s,e,cid in c.execute('select start,end,correlationId from CUPTI_ACTIVITY_KIND_MEMSET'):
    rs=rt.get(cid); rng=deepest(*rs) if rs else 'unattributed'
    out[(rng,'M')]+=(e-s)/1e6
for k,v in sorted(out.items(),key=lambda x:-x[1]): print(round(v,3),k)
print('total',sum(out.values()))
json.dump({f'{a}|{b}':v for (a,b),v in out.items()},open('dino_a40_split.json','w'),indent=1)
