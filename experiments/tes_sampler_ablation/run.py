"""Frozen-cache selector; no annotation input."""
import sys, json, hashlib, argparse, time
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
V2=ROOT.parent/'tes_sampler_v2_math'
if not (V2/'config.json').exists():
    V2=V2/'experiments/tes_sampler_v2_math'
sys.path.insert(0,str(V2.parents[1]/'src'))
from tes_sampler.math_sampling import fuse, uniform
COMBOS=dict(B1='G',B2='L',B3='C',B4='GL',B5='GC',B6='LC',B7='CGL',C2='CGR',C3='CGL')
METHODS=['A'+str(i) for i in range(7)]+list(COMBOS)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def select(frame, method, budget):
    """One cached video/query; return ordered windows and audit metadata."""
    method=CFG['aliases'].get(method,method)
    if method not in METHODS or not 0<budget<=1: raise ValueError('method/budget')
    frame=frame.sort_values('window_id')
    n=len(frame)
    ids=frame.window_id.to_numpy()
    k=max(1,int(np.floor(n*budget+.5)))
    weights={}
    constants=[]
    reason=''
    s=frame.res_critic.to_numpy()
    if method in COMBOS:
        cols=list(COMBOS[method])
        x=frame[cols].to_numpy().copy()
        if 'G' in cols and frame['query'].iloc[0]=='resting':
            x[:,cols.index('G')]=1-x[:,cols.index('G')]
        s,w,reason=fuse(x,'critic' if method=='C3' else 'equal')
        weights=dict(zip(cols,w))
        constants=[c for c,col in zip(cols,x.T) if np.ptp(col)<=1e-12]
    if method in ('A3','A5'): s=np.ones(n)
    kg=k if method=='A0' else 0 if method in ('A1','A3','A4') else (k+1)//2
    if method not in ('A0','A3','A5') and np.ptp(s)<=1e-12:
        kg=k
        reason='flat_uniform'
    picks=uniform(n,kg)
    trace=[(i,'uniform',np.nan) for i in picks]
    used=np.isin(np.arange(n),picks)
    kernel=np.maximum(0,1-abs(ids[:,None]-ids)*CFG['seconds']/CFG['radius_s'])
    best=kernel[:,picks].max(1) if picks else np.zeros(n)
    while len(trace)<k:
        rank=method in ('A1','A2')
        gain=s if rank else (np.maximum(kernel-best[:,None],0)*s[:,None]).sum(0)
        i=int(np.argmax(np.where(used,-np.inf,gain)))
        trace.append((i,'rank' if rank else 'facility',np.nan if rank else gain[i]))
        best=np.maximum(best,kernel[:,i])
        used[i]=True
    rows=[dict(window_id=int(ids[i]),start=int(ids[i])*5,end=(int(ids[i])+1)*5,rank=t,stage=st,gain=g,score=s[i]) for t,(i,st,g) in enumerate(trace,1)]
    assert len(set(z['window_id'] for z in rows))==k
    return rows,dict(weights=json.dumps(weights),constant_columns=' '.join(constants),fallback=reason)

def main():
    p=argparse.ArgumentParser()
    for name in ('video','query'): p.add_argument('--'+name)
    p.add_argument('--budget',type=float,default=.2)
    p.add_argument('--method',default='A6')
    a=p.parse_args()
    tic=time.perf_counter()
    ep=V2/'window_evidence.csv.gz'
    df=pd.read_csv(ep)
    if a.video:
        g=df[(df.video_id==a.video)&(df['query']==a.query)]
        if g.empty: p.error('unknown cached video/query')
        print(pd.DataFrame(select(g,a.method,a.budget)[0]).to_csv(index=False))
        return
    arch=pd.read_csv(V2/'selected_windows.csv.gz')
    names={'A1':'ResidualCRITIC','A2':'HalfRank','A4':'FacilityOnly','A6':'HalfFacility'}
    ref={key:g.sort_values('rank').window_id.tolist() for key,g in arch[arch.method.isin(names.values())].groupby(['video_id','query','method','budget'])}
    load_s=time.perf_counter()-tic
    allrows=[]
    timings=[]
    assert df.video_id.nunique()==7 and set(df['query'])==set(CFG['tasks']) and len(df)==5040
    for m in METHODS:
        for (v,q),g in df.groupby(['video_id','query']):
            assert np.array_equal(np.sort(g.window_id),np.arange(120))
            for b in CFG['budgets']:
                key=dict(video_id=v,query=q,method=m,budget=b)
                start=time.perf_counter()
                rows,meta=select(g,m,b)
                elapsed=time.perf_counter()-start
                if m in names: assert [r['window_id'] for r in rows]==ref[v,q,names[m],b]
                timings.append(dict(**key,seconds=elapsed,**meta))
                allrows.extend(dict(**key,**r) for r in rows)
    pd.DataFrame(allrows).to_csv(ROOT/'selected_windows.csv.gz',index=False)
    pd.DataFrame(timings).to_csv(ROOT/'decision_audit.csv',index=False)
    (ROOT/'runtime.json').write_text(json.dumps(dict(base=CFG['base'],input_sha256={f.name:sha(f) for f in (ep,V2/'selected_windows.csv.gz',V2.parents[1]/'src/tes_sampler/math_sampling.py')},cache_read_s=load_s,selection_s=sum(t['seconds'] for t in timings),verified_order_groups=len(ref)),indent=2))

if __name__=='__main__': main()
