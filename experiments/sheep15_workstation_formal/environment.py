import functools,itertools
from scipy.optimize import linear_sum_assignment
from sample import *
jobs=['existence','count','location']
def merge(parts):
 out=[]
 for l,r in sorted(parts):
  if r<=l:continue
  if out and out[-1][1]+1e-7>=l:out[-1]=(out[-1][0],max(r,out[-1][1]))
  else:out.append((l,r))
 return tuple(out)
@functools.lru_cache(200000)
def match(p,t,iou=.1):
 if not t or not p:return 0,float(not t and not p)
 l,r=np.array(p).T;a,b=np.array(t).T
 z=np.maximum(0,np.minimum(r,b[:,None])-np.maximum(l,a[:,None]))
 u=z/(r-l+(b-a)[:,None]-z)
 tp=int((u[linear_sum_assignment(-np.where(u>=iou,len(t)+1+u,0))]>=iou).sum())
 return tp,2*tp/(len(p)+len(t))
def losses(p,t):return np.array([bool(p)!=bool(t),abs(len(p)-len(t))/8,1-match(p,t)[1]])
def assess(p,t,j):
 tp,f=match(p,t);err=len(p)-len(t)
 return dict(loss=losses(p,t)[j],success=int([bool(p)==bool(t),err==0,f>=.9][j]),actual=len(t),pred=len(p),tp=tp,tp30=match(p,t,.3)[0],tp50=match(p,t,.5)[0],occupied_error=abs(sum(b-a for a,b in p)-sum(b-a for a,b in t)),AE=abs(err),sq=err**2,miss=int(bool(t) and not p),false=int(bool(p) and not t),over=int(err>0),under=int(err<0),cancel=int(err==0 and tp<len(p)))
def evidence(pred,q):
 return tuple((p['start_s'],p['end_s'],p['class_confidence']) for p in pred if p['pred'].lower().replace('feeding','eating')==q and p['end_s']>p['start_s'])
def library(v):
 d={}
 for i in np.flatnonzero(valid(v)):
  x=json.loads((L/v/f'{i}.json').read_text());d[int(i)]=x
 return d
class Env:
 def __init__(self,v,q,data,observe):
  self.v=v;self.q=q;self.observe=observe;self.ok=valid(v)
  g,l,t=data;self.s,(self.c,self.g,self.l)=score(v,q,(g,l,t[:,tasks.index(q)]))
 def init(self,k,mode):
  if mode=='Uniform':return grid(k,self.ok)
  return [int(r[0]) for r in pick('TES-V2',k,self.q,self.c,self.g,self.l)[0]]
 def view(self,ids):
  parts=[x for i in ids for x in self.observe(i)]
  return merge([(a,b) for a,b,_ in parts]),max([c for a,b,c in parts],default=0)
 def pool(self,h,tes=True):
  un=self.ok.copy();un[list(h)]=False;u=idx[un]
  p,conf=self.view(h)
  edge=[]
  for a,b in p:
   for i in [int(a//5)-1,int(np.ceil(b/5))]:
    if 0<=i<120 and un[i]:edge.append(i)
  gap=abs(u[:,None]-np.array(h)).min(1)
  if tes:
   best=kernel[:,h].max(1)
   gain=(np.maximum(kernel[:,u]-best[:,None],0)*self.s[:,None]).sum(0)
   search=u[np.argsort(-gain,kind='stable')]
  else:search=u[np.argsort(-gap,kind='stable')]
  return tuple(map(int,list(dict.fromkeys(edge[:2]+list(search)))[:3]))
 def encode(self,h,k,j,m):
  p,confidence=self.view(h);seen=set(h);un=list(set(idx[self.ok])-seen);du=[b-a for a,b in p]
  x=[int(t==j) for t in range(3)]+[int(t==self.q) for t in cats]+[len(h)/120,(k-len(h))/120,k/120,len(p)/8,sum(du)/600,max(du,default=0)/600,confidence,bool(p),sum(i-1 not in seen for i in h)/120,sum(a%5==0 or b%5==0 for a,b in p)/8,len(un)/120,np.mean(h)/120]
  for a in [self.c,self.g,self.s]:x.extend([a[un].mean(),a[un].max(),a[un].std(),a[list(h)].mean()])
  best=kernel[:,h].max(1);acts=[]
  for i in m:
   edge=any(5*i==b or 5*i+5==a for a,b in p)
   acts.append([not edge,edge,self.c[i],self.g[i],self.l[i],self.s[i],i/120,min(abs(i-a) for a in h)/120,i-1 in seen,i+1 in seen,np.maximum(kernel[:,i]-best,0)@self.s,confidence,abs(i-h[-1])/120])
  return np.array(x,np.float32),np.array(acts,np.float32)
def tree(e,h,k,t,tes=True,multi=False):
 @functools.lru_cache(None)
 def rec(h,d):
  now=losses(e.view(h)[0],t);best=now.copy();gs=[]
  if d:
   for i in e.pool(h,tes):
    after,future,_=rec(tuple(sorted(h+(i,))),d-1)
    best=np.minimum(best,future)
    if multi:
     seq=[now-rec(tuple(sorted(h+(i,))),u)[1] for u in range(d)]
     gs.append(np.stack(seq+[np.full(3,np.nan)]*(3-d),axis=-1))
    else:gs.append(now-after)
  return now,best,gs
 r,b,g=rec(tuple(sorted(h)),min(3,k-len(h)));rec.cache_clear()
 return r,r-b,np.array(g)
def envs(v):
 data=arrays(v);lib=library(v)
 for q in cats:
  a={i:evidence(row['preds'],q) for i,row in lib.items()}
  yield Env(v,q,data,a.__getitem__),tuple(events(v,q))
def fixed():
 import ast
 df=pd.read_csv(H/'sampling.csv');folds=pd.read_csv(H/'folds.csv').set_index('test');rows=[];runtime=[];chain=[]
 for v in df.video.unique():
  lib=library(v)
  for i,d in lib.items():
   m=d['runtime'];runtime.append(dict(video=v,window=i,**m,calls=len(d['preds']),status='ok' if d['preds'] else 'short' if m['rows'] else 'no_ROI_track'))
  for e,t in envs(v):
   z=df[(df.video==v)&(df.task==e.q)]
   for k in conf['K']:
    for name in ['Full','Uniform','TES-V2','TES-noSub','validated','Motion','CLIP','CLIP+Uniform']:
     method=folds.loc[v[:3],'method'] if name=='validated' else name
     ids=list(lib) if name=='Full' else ast.literal_eval(z[(z.k==k)&(z.method==method)].ids.item())
     p,_=e.view(ids)
     for j,q in enumerate(jobs):rows.append(dict(video=v,target=e.q,k=k,policy=name,task=q,used=len(ids),**assess(p,t,j)))
     for a,b in t:
      hit=[i for i in ids if 5*i<b and 5*i+5>a]
      chain.append(dict(video=v,target=e.q,k=k,policy=name,start=a,end=b,covered=bool(hit),roi_track=any(lib[i]['runtime']['rows'] for i in hit),classified=any(lib[i]['preds'] for i in hit),target_overlap=any(a<y and b>x for x,y in p),eligible=bool(match(p,((a,b),))[0])))
 pd.DataFrame(runtime).to_csv(H/'full_scan.csv',index=False)
 pd.DataFrame(rows).to_csv(H/'recognition.csv',index=False)
 pd.DataFrame(chain).to_csv(H/'failure_cases.csv',index=False)
if __name__=='__main__':fixed()
