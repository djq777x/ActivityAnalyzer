"""Validity mask for the two missing 5s intervals. Keep original window indices and kernel."""
from math_sampling import *
def grid(k,valid):
 picks=[]
 for t in uniform(120,k):
  pool=np.setdiff1d(np.flatnonzero(valid),picks)
  picks.append(int(pool[np.argmin(abs(pool-t))]))
 return picks
def masked(s,k,h,j,rule,cfg,valid):
 n=len(s);idx=np.arange(n);e=h+(1-h)*j
 kg=max(int(np.floor(k*e+.5)),int(np.ceil(cfg['min_explore']*k)))
 if np.ptp(s[valid])<=EPS:kg=k
 picks=grid(kg,valid);tr=[(i,'uniform',None) for i in picks]
 used=~valid.copy();used[picks]=True;local=np.zeros(n,bool)
 a=np.maximum(0,1-abs(idx[:,None]-idx)*cfg['seconds']/cfg['radius_s'])
 best=a[:,picks].max(1) if picks else np.zeros(n)
 hi,lo=np.quantile(s[valid],[cfg['q_seed'],cfg['q_extend']])
 while len(picks)<k:
  score=(np.maximum(a-best[:,None],0)*s[:,None]).sum(0) if rule=='full' else s
  near=np.r_[False,local[:-1]]|np.r_[local[1:],False]
  cand=~used&((s>=hi)|(near&(s>=lo)))
  avail=cand if cand.any() else ~used
  i=int(np.argmax(np.where(avail,score,-np.inf)))
  stage=('seed' if s[i]>=hi else 'extend') if cand.any() else 'fill'
  picks.append(i);used[i]=local[i]=True;best=np.maximum(best,a[:,i])
  tr.append((i,stage,float(score[i])))
 return tr,kg,''
