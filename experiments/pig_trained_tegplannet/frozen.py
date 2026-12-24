"""Extracted from ActivityAnalyzer b018f29, sheep15_workstation_formal and teg_plannet_formal. No source data loader."""
import torch,functools
from torch import nn
from scipy.optimize import linear_sum_assignment
from math_sampling import *
C={'hidden':[128,64]}
cats=['eating','standing','walking','lying']
idx=np.arange(120)
kernel=np.maximum(0,1-abs(idx[:,None]-idx)/3)
class TEGPlanNet(nn.Module):
    def __init__(self,n,d,variant):
        super().__init__()
        self.variant=variant
        a,b=C['hidden']
        self.state=nn.Sequential(nn.Linear(n,a),nn.ReLU(),nn.Linear(a,b),nn.ReLU())
        self.risk=None if variant in ['A1','P6'] else nn.Sequential(nn.Linear(b,2),nn.Softplus())
        self.depth=1 if variant in ['A2','P6'] else 3
        self.value=None if variant=='A5' else nn.Sequential(nn.Linear(b+d,b),nn.ReLU(),nn.Linear(b,self.depth))
    def forward(self,x,a):
        if self.variant=='A3':
            x=x.clone();a=a.clone()
            x[:,:9]=0;x[:,18:20]=0;a[:,:,-2:]=0
        z=self.state(x)
        r=self.risk(z) if self.risk is not None else None
        g=self.value(torch.cat([z[:,None].expand(-1,a.shape[1],-1),a],-1)) if self.value is not None else None
        return r,g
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
class Frozen:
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
@torch.inference_mode()
def predict(net,e,h,k,j,m):
 n,d=net
 x=[(torch.from_numpy(y)[None]-mean)/sd for y,(mean,sd) in zip(e.encode(h,k,j,m),d['stats'])]
 r,g=n(*x)
 return (r[0].tolist() if r is not None else [np.nan,np.nan]),g[0,:,min(n.depth,2,k-len(h))-1].numpy() if g is not None else np.zeros(len(m))
