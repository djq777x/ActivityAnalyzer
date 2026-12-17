from base import *
import torch.nn.functional as fn
EPS=1e-7
def rank(pred,y,tau):
 p=pred[:,:,0];t=y[:,:,0]
 valid=(t[:,:,None]-t[:,None,:])>EPS
 counts=valid.sum((1,2))
 term=fn.softplus((p[:,None,:]-p[:,:,None])/tau)
 means=(term*valid).sum((1,2))/counts.clamp_min(1)
 n=(counts>0).sum()
 return means.sum()/n.clamp_min(1),int(n)
def tests():
 t=torch.tensor([[[1.],[1.],[1.]],[[0.],[-1.],[0.]],[[1.],[0.],[-1.]]])
 p=t.clone().requires_grad_()
 l,n=rank(p,t,1.)
 assert n==2 and torch.allclose(l,(fn.softplus(torch.tensor(-1.))*5+fn.softplus(torch.tensor(-2.)))/6)
 l.backward();assert p.grad[0].abs().sum()==0
 assert rank(p[:1],t[:1]*1e-9,1.)[1]==0 and rank(p[:1],torch.tensor([[[0.],[1e-8],[0.]]]),1.)[1]==0
 assert rank(-p,t,1.)[0]>l
def inputs():
 tr=read(cache/'train.pt');va=read(cache/'validation.pt')
 stats=[];gap=[]
 for i in range(2):
  a=torch.cat([v[i].reshape(-1,v[i].shape[-1]) for v in tr.values()])
  stats.append((a.mean(0),a.std(0,unbiased=False).clamp_min(1e-5)))
 for x,a,r,y in tr.values():
  assert torch.isfinite(y).all() and (a[:,:,5].sort(1).values.diff(dim=1)>0).all()
  z=y-y.transpose(1,2);gap.extend(z[z>EPS].tolist())
 tau=float(np.median(gap))
 def normd(d):return [[(x-stats[i][0])/stats[i][1] if i<2 else x for i,x in enumerate(batch)] for batch in d.values()]
 return normd(tr),normd(va),stats,tau
def init(seed,stats):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 return TEGPlanNet(len(stats[0][0]),len(stats[1][0]),'A2')
@torch.inference_mode()
def assess(net,batches,tau):
 orig=rr=valid=n=0
 for b in batches:
  l,g=objective(net,b);u,k=rank(g,b[-1],tau)
  n+=len(g);valid+=k;orig+=float(l)*len(g);rr+=float(u)*k
 return orig/n,rr/max(valid,1),valid,n
if __name__=='__main__':
 tests()
 tr,va,stats,tau=inputs();rows=[]
 for seed in [42,43,44]:
  for phase,net in [('init',init(seed,stats)),('V1',model(seed)[0])]:
   for part,d in [('fit',tr),('val',va)]:
    l,u,k,n=assess(net.eval(),d,tau)
    rows.append(dict(seed=seed,stage=phase,part=part,tau=tau,huber=l,ranking=u,equal_weight=l/u,valid=k,total=n))
 save(rows,'loss_scale')
 print(pd.DataFrame(rows).groupby(['stage','part']).mean().to_string())

