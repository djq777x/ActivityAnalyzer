import sys,os,json,functools,itertools,random
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
O=Path(__file__).resolve().parent
A=O.parent/'clad_sampling'
if os.getenv('VIDEO_ONLY')=='1':O=O/'video_only'
sys.path.insert(0,str(A))
from run import choose,Planner
from audit import union
classes=['eating','drinking','pouring','stirring']
tasks=['existence','count','location']
split=pd.read_csv(O/'dataset_split.csv').set_index('video')
events=pd.read_csv(A/'results/normalized_events.csv').query("rule=='majority'")
scale=int(split.query("split=='train'")[classes].max().max())
local=O/'local';local.mkdir(exist_ok=True)
def truth(v,c):return tuple(events[(events.video==v)&(events.task==c)][['start','end']].itertuples(index=False,name=None))
def sensor(gt,d):
 def observe(i):
  assert 0<=i and i*5<d
  return tuple((max(a,5*i),min(b,5*i+5,d)) for a,b in gt if max(a,5*i)<min(b,5*i+5,d))
 return observe
def merge(parts):
 out=[]
 for a,b in sorted(parts):
  if out and out[-1][1]>=a:out[-1]=(out[-1][0],max(out[-1][1],b))
  else:out.append((a,b))
 return tuple(out)
class Prior:
 def __init__(self,v,c,data):
  self.d=float(split.loc[v].duration);self.c=c
  self.g=data.G.to_numpy();self.t=data.C.to_numpy();self.n=len(data)
  assert self.n==int(self.d//5) and list(data.i)==list(range(self.n))
  self.z=(self.g+self.t)/2
  self.p=Planner(dict(seconds=self.n*5,window_s=5,radius_s=15,explore_period=4))
 def state(self,hist):
  seen={i for i,a,p in hist};u=set(range(self.n))-seen
  runs=merge([(i*5,i*5+5) for i in seen])
  pieces=merge([x for i,a,p in hist for x in p])
  ev=[]
  for a,b in pieces:
   run=next((l,h) for l,h in runs if l<=a and b<=h)
   ev.append(dict(run=run,left=a==run[0],right=b==run[1]))
  return dict(seen=seen,unseen=u,runs=runs,events=ev,parts=pieces,scores=self.z,stale={i for i,a,p in hist if a=='Expand' and not p})
 def pick(self,m,k,seed=42):
  return list(map(int,choose(m,k,self.t,self.g,seed))) if k else []
 def pool(self,s,step,total):
  assert s['seen'] and s['unseen']
  p=self.p;u=s['unseen']
  first=p.plan('P5',s,step,total)[0][:2]
  best=p.K[:,sorted(s['seen'])].max(1)
  gain=(np.maximum(p.K-best[:,None],0)*self.z[:,None]).sum(0)
  ex=sorted(u,key=lambda j:(-gain[j],j))
  neighbors=[i for i,_ in p.neighbors(s)]
  seq=[first,(ex[0],'Explore')]+[(i,'Expand') for i in neighbors[:4]]+[(i,'Explore') for i in ex]
  a={}
  for i,t in seq:
   if len(a)==6:break
   a.setdefault(i,t)
  assert len(a)==min(6,len(u)) and set(a)<=u
  return list(a.items())
 def encode(self,s,q,k,moves):
  n=self.n;d=self.d;u=sorted(s['unseen']);seen=s['seen'];parts=s['parts']
  dur=[h-l for l,h in parts]
  x=[float(t==q) for t in tasks]+[float(c==self.c) for c in classes]+[np.log1p(d),np.log1p(n),len(seen)/n,(k-len(seen))/n,k/n,len(s['runs'])/n,len(parts)/d,sum(dur)/d,max(dur,default=0)/d,sum(e['left']+e['right'] for e in s['events'])/n,len(s['stale'])/n]
  for z in [self.g,self.t,self.z]:x.extend([z[u].mean(),z[u].std(),z[u].max(),z[sorted(seen)].mean()])
  a=[]
  for i,t in moves:
   adj=[r-l for l,r in s['runs'] if r==5*i or l==5*i+5]
   a.append([t=='Explore',t=='Expand',self.g[i],self.t[i],self.z[i],5*i/d,min(abs(i-j) for j in seen)/n,len(adj),sum(adj)/d,5/d])
  return np.array(x,np.float32),np.array(a,np.float32)
def reveal(hist,move,obs):
 i,a=move;assert all(i!=j for j,_,_ in hist)
 return hist+((i,a,obs(i)),)
@functools.lru_cache(maxsize=80000)
def measure(p,gt,t=.1):
 if not p or not gt:return (0,float(not p and not gt))
 a,b=np.array(p).T;l,r=np.array(gt).T
 z=np.maximum(0,np.minimum(b,r[:,None])-np.maximum(a,l[:,None]))
 m=z/(b-a+(r-l)[:,None]-z)
 ix=linear_sum_assignment(-np.where(m>=t,len(gt)+1+m,0))
 tp=int((m[ix]>=t).sum())
 return tp,2*tp/(len(p)+len(gt))
def losses(p,gt):
 return np.array([int(bool(p)!=bool(gt)),abs(len(p)-len(gt))/scale,1-measure(p,gt)[1]])
def initial(env,k,obs,mode='E6',seed=42):
 hist=()
 for i in env.pick(mode,k,seed):hist=reveal(hist,(i,'Seed'),obs)
 return hist
def dataset():
 path=Path(os.getenv('CLAD_ROOT','C:/CLAD_Experiment'))/'oracle_features.csv'
 data=pd.read_csv(path)
 return {(v,c):Prior(v,c,g) for (v,c),g in data.groupby(['video','task'])}
def smoke():
 for v in ['video_2','video_3','video_10']:
  for c in classes:
   gt=truth(v,c);obs=sensor(gt,split.loc[v].duration)
   hist=()
   for i in range(int(np.ceil(split.loc[v].duration/5))):
    assert all(5*i<=a<b<=5*i+5 for a,b in obs(i))
    assert obs(i)==sensor([x for x in gt if x[1]>5*i and x[0]<5*i+5],split.loc[v].duration)(i)
    hist=reveal(hist,(i,'Scan'),obs)
   assert merge([p for _,_,ps in hist for p in ps])==gt
 assert merge([(0,5),(10,15)])==((0,5),(10,15))
 print('clip, causal disclosure, full reconstruction and gaps passed',scale)
if __name__=='__main__':smoke()
