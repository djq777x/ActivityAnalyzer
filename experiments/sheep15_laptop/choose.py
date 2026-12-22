"""Frozen V2 comparisons. No annotation project, fine prediction, or held-out labels read."""
from pathlib import Path
import json,hashlib,time
import numpy as np,pandas as pd
from masked import grid,masked
from math_sampling import norm,residual,fuse,uniform,hj,sample
D=Path(__file__).resolve().parent
O=D/'results';O.mkdir(exist_ok=True)
cfg=json.loads((D/'v2.json').read_text())
tasks=list(json.loads((D/'prompts.json').read_text()))
methods=['Uniform','Motion','CLIP','CLIP+Uniform','TES-noSub','TES-V2']
def save(name,data):
 p=O/(name+'.csv');t=p.with_suffix('.tmp')
 pd.DataFrame(data).to_csv(t,index=False,encoding='utf-8-sig',na_rep='NA');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pick(method,k,q,c0,g0,l0):
 valid=np.isfinite(g0)
 assert np.array_equal(valid,np.isfinite(c0)) and np.array_equal(valid,np.isfinite(l0))
 h=j=np.nan;w=[np.nan]*3
 if method in methods[:4]:
  kg=k if method=='Uniform' else k//2 if method=='CLIP+Uniform' else 0
  ids=uniform(120,kg) if valid.all() else grid(kg,valid)
  score=g0 if method=='Motion' else c0
  trace=[(i,'uniform',None) for i in ids]
  for i in np.argsort(-score,kind='stable'):
   if len(trace)==k:break
   if valid[i] and i not in ids:trace.append((int(i),'rank',float(score[i])))
 else:
  G,L,C=norm(g0[valid]),norm(l0[valid]),norm(c0[valid])
  R=norm(residual(G,L)[0])
  motion=1-G if q=='resting' else G
  M=1-G if q=='resting' else np.maximum(G,R)
  score,w,_=fuse(np.column_stack([C,motion,R]),'critic')
  if not valid.all():
   def scatter(a):
    x=np.zeros(120);x[valid]=a;return x
   score,C,M=map(scatter,(score,C,M))
  h,j,_=hj(score,C,M)
  rule='full' if method=='TES-V2' else 'extension'
  if valid.all():
   trace,kg,_=sample(score,k,h,j,'HJ',rule,cfg)
  else:trace,kg,_=masked(score,k,h,j,rule,cfg,valid)
 return trace,kg,h,j,w
def main():
 paths=sorted((D/'cache').glob('D*.npz'))
 assert len(paths)==15,len(paths)
 actions=[];windows=[];timing=[];features=[];plans=[]
 for path in paths:
  with np.load(path) as z:
   meta=json.loads(str(z['meta']));wins=json.loads(str(z['windows']))
   assert path.stem.split(".")[0]==meta['video'] and len(wins)==120
   timing.append(meta);windows+=wins
   ok=np.array([r['valid'] for r in wins])
   G=z['G'];L=z['L'];C=z['clip']
   assert C.shape==(120,8) and z['Z'].shape==(120,3,512) and np.allclose(np.linalg.norm(z['Z'][ok],axis=-1),1,atol=1e-4)
   assert np.array_equal(ok,np.isfinite(G))
   for i in range(120):
    features.append(dict(video=path.stem.split(".")[0],window=i,G=G[i],L=L[i],**dict(zip(tasks,C[i]))))
   for qi,q in enumerate(tasks):
    for k in [12,24,48]:
     for method in methods:
      t=time.perf_counter()
      tr,kg,h,j,w=pick(method,k,q,C[:,qi],G,L)
      dt=time.perf_counter()-t
      ids=[int(r[0]) for r in tr]
      assert len(ids)==len(set(ids))==k and min(ids)>=0 and max(ids)<120
      assert ok[ids].all()
      if method=='TES-noSub':base=(kg,ids[:kg],w,h,j)
      if method=='TES-V2':
       assert kg==base[0] and ids[:kg]==base[1] and np.allclose(base[2],w) and base[3:]==(h,j)
      key=dict(video=path.stem.split(".")[0],camera=meta['camera'],task=q,budget=k/120,method=method)
      plans.append(dict(**key,decision_ms=1000*dt,uniform_k=kg,H=h,J=j,w_clip=w[0],w_motion=w[1],w_residual=w[2],k=k,union_s=5*k,ids=' '.join(map(str,ids))))
      for step,r in enumerate(tr,1):
       i=int(r[0]);actions.append(dict(**key,step=step,window=i,start=5*i,end=5*i+5,phase=r[1],value=r[2],cumulative_seconds=5*step,stop='budget' if step==k else 'continue'))
 for name,rows in [('decisions',actions),('plans',plans),('window_check',windows),('runtime',timing),('cheap_scores',features)]:save(name,rows)
 manifest={p.name:sha(p) for p in O.glob('*.csv') if p.stem in ['decisions','plans','window_check','runtime','cheap_scores']}
 (O/'frozen.json').write_text(json.dumps(manifest,indent=2))
 print('Frozen',len(actions),len(plans),sum(x['valid'] for x in windows))
if __name__=='__main__':main()
