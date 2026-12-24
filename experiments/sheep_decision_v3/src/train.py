from labels import *
import copy
from scipy.stats import rankdata
from torch import nn
torch.set_num_threads(1)
def network(m):
 n=TEGPlanNet(31,13,{'N2':'A1','N4':'A5'}.get(m,'A2'))
 if m=='N3':n.risk=nn.Sequential(nn.Linear(64,1),nn.Softplus())
 return n
def loss(n,d,m):
 x,a,r,g=d;u,v=n(x,a);l=[];hb=nn.HuberLoss(delta=.1)
 if u is not None:l+=[hb(u[:,i],r[:,i]) for i in range(u.shape[1])]
 if v is not None:l.append(hb(v[:,:,0],g))
 z=torch.stack(l).mean()
 if m=='N6':
  mask=(g[:,:,None]-g[:,None,:])>1e-7
  f=nn.functional.softplus(-(v[:,:,0,None]-v[:,None,:,0])/.1)*mask
  count=mask.sum((1,2))
  if count.any():z=z+.01*(f.sum((1,2))/count.clamp_min(1))[count>0].mean()
 return z
def standard(d,stats):
 return [(x-stats[i][0])/stats[i][1] if i<2 else x for i,x in enumerate(d)]
def get(cam,seed,m):
 if m=='N0':
  net,d=load_net(cam,seed)
  return net,d['stats']
 z=torch.load(private/f'{cam}-{seed}-{m}.pt',weights_only=True)
 n=network(m);n.load_state_dict(z['state']);return n.eval(),z['stats']
def predictor(cam,seed,m):
 n,stats=get(cam,seed,m)
 @torch.inference_mode()
 def call(x,a):
  u,v=n(*standard([torch.tensor(x)[None],torch.tensor(a)[None]],stats))
  vals=u[0].tolist() if u is not None else []
  return (*((vals+[None,None])[:2]),v[0,:,0].tolist() if v is not None else None)
 return call
def fit(cam,seed,m,d,meta,logs):
 train=folds.loc[cam].train.split();val=folds.loc[cam].val
 assert len(set([cam,val]+train))==6
 def ds(cs,three=False):return [x[(meta.video.str[:3].isin(cs)&((meta.task!='retrieval')| (not three))).values] for x in d]
 torch.manual_seed(seed);start=time.perf_counter()
 if m!='N0':
  n=network(m);tr=ds(train,m=='N1');va=ds([val],m=='N1')
  stats=[(x.mean(0),x.std(0,unbiased=False).clamp_min(1e-5)) for x in [t.flatten(0,-2) for t in tr[:2]]]
  tr,va=standard(tr,stats),standard(va,stats);opt=torch.optim.AdamW(n.parameters(),lr=.001)
  best=float('inf')
  for ep in range(100):
   n.train();ls=[]
   for ix in torch.randperm(len(tr[0])).split(128):
    opt.zero_grad();z=loss(n,[x[ix] for x in tr],m);z.backward();opt.step();ls.append(float(z.detach()))
   with torch.no_grad():score=float(loss(n.eval(),va,m))
   logs.append(dict(test=cam,seed=seed,method=m,epoch=ep+1,train=np.mean(ls),val=score))
   if score<best:best=score;epoch=ep;state0=copy.deepcopy(n.state_dict())
   if ep-epoch>=15:break
  n.load_state_dict(state0);torch.save(dict(state=state0,stats=stats),private/f'{cam}-{seed}-{m}.pt')
 else:n,stats=get(cam,seed,m)
 seconds=time.perf_counter()-start
 @torch.inference_mode()
 def evaluate(cs):
  x,a,r,g=standard(ds(cs),stats);u,v=n(x,a)
  z=np.full((len(x),3),np.nan)
  if u is not None:z[:,:u.shape[1]]=u.numpy()
  if v is not None:z[:,2]=v[:,:,0].max(1).values.numpy()
  return z,r.numpy(),g.numpy(),v[:,:,0].numpy() if v is not None else None
 z,r,g,v=evaluate([val]);choices=[(-1,-1,-1)]
 for a,b,c in itertools.product([.05,.1,.2,.4],[.01,.05,.1],[0,.02,.05]):
  stop=np.all(np.isnan(z)|(z<=[a,b,c]),1)
  if stop.any() and r[stop,1].sum()/len(r)<=.01:choices.append((a,b,c))
 th=max(choices,key=lambda t:np.all(np.isnan(z)|(z<=t),1).sum())
 if m=='N0':
  w=pd.read_csv(H/'thresholds.csv');y=json.loads(w[(w.file==f'{cam}_{seed}_A2_TES_True')&(w.rule=='S7')&(w.scope=='all')&(w.tol==.03)].thresholds.item());th=tuple(y.get(a,-1) for a in 'RIG')
 z,r,g,v=evaluate([cam]);key=dict(cam=cam,seed=seed,method=m)
 summary=dict(**key,seconds=seconds,parameters=sum(p.numel() for p in n.parameters()),threshold=th)
 rows=[]
 for ix,row in enumerate(meta[meta.video.str[:3]==cam].itertuples()):
  a=g[ix];b=v[ix] if v is not None else None;i=int(b.argmax()) if b is not None else 0
  rows.append(dict(**key,video=row.video,task=row.task,target=row.target,k=row.k,R=r[ix,0],I=r[ix,1],G=a[i],Rhat=z[ix,0],Ihat=z[ix,1],Ghat=b[i] if b is not None else None,
  Rmae=abs(z[ix,0]-r[ix,0]),Imae=abs(z[ix,1]-r[ix,1]),Gmae=np.abs(a-b).mean() if b is not None else None,
  rho=np.corrcoef(rankdata(a),rankdata(b))[0,1] if b is not None and np.ptp(a)>1e-7 and np.ptp(b)>0 else None,
  top=float(a[i]==max(a)) if np.ptp(a)>1e-7 else None,positive=float(a[i]>0) if max(a)>0 else None,regret=max(a)-a[i]))
 return summary,rows
def main():
 logs=[];perf=[];rows=[];meta=pd.read_csv(folder(5)/'labels.csv')
 for cam in cams:
  d=[torch.tensor(x,dtype=torch.float32) for x in np.load(private/(cam+'.npz')).values()]
  for m,seed in itertools.product(['N'+str(i) for i in range(7)],cfg['seeds']):
   z,r=fit(cam,seed,m,d,meta[meta.test==cam],logs);perf.append(z);rows+=r
   print(cam,m,seed,round(z['seconds'],2),flush=True)
 save(6,'training',logs);save(6,'networks',perf)
 a=pd.DataFrame(rows);a.to_csv(folder(6)/'predictions.csv.gz',index=False,float_format='%.6g')
 b=a.groupby('method')[['Rmae','Imae','Gmae','rho','top','positive','regret']].mean();save(6,'prediction_metrics',b.reset_index());print(b)
if __name__=='__main__':main()
