from train_rank import *
import time
lock=json.loads((D/'selection.json').read_text())
assert lock['weights']==weights and lock['baseline_identical']
def metrics(y,g,risk,l):
 y=np.asarray(y);g=np.asarray(g)
 mask=y[:,None]-y[None,:]>EPS
 ties=sum(y>=max(y)-EPS)
 kind='all' if not mask.any() else 'partial' if ties>1 else 'unique'
 score=((g[:,None]-g[None,:])[mask]>0).mean() if mask.any() else np.nan
 rho=np.nan
 if mask.any() and np.ptp(g)>0:
  u,v=[rankdata(t)-(len(t)+1)/2 for t in (y,g)]
  rho=u@v/np.sqrt((u@u)*(v@v))
 j=g.argmax();reg=max(y)-y[j]
 return dict(status=kind,pairs=mask.sum(),valid=int(mask.any()),pair_acc=score,value_mae=abs(g-y).mean(),rho=rho,hit=int(reg<=EPS),regret=reg,risk=risk,loss=l,risk_mae=abs(l-risk),gain=y[j],pick=j)
@torch.inference_mode()
def bench(nets,e,s,q,k,pool):
 x,a=e.encode(s,q,k,pool)
 assert len(pool)==6
 times=[]
 for (w,seed),(net,st) in nets.items():
  args=[(torch.from_numpy(b)[None]-mu)/sd for b,(mu,sd) in zip((x,a),st)]
  for _ in range(100):net(*args)
  t=[]
  for _ in range(1000):
   start=time.perf_counter_ns();net(*args);t.append((time.perf_counter_ns()-start)/1e6)
  times.append(dict(weight=w,seed=seed,mean_ms=np.mean(t),median_ms=np.median(t),p95_ms=np.percentile(t,95),params=sum(p.numel() for p in net.parameters()),device='CPU FP32',threads=torch.get_num_threads()))
 save(times,'inference')
def main():
 nets={(w,i):get(w,i) for w in weights for i in seeds}
 data=dataset();rows=[];m=[];done=False
 ref=pd.read_csv(O/'fixed_queries.csv').query("subset=='test' and policy=='P6'").set_index(['video','target','task','budget','seed'])
 for (v,c),e in data.items():
  if split.loc[v].split!='test':continue
  gt=truth(v,c)
  for q,b in itertools.product(tasks,[10,20,40]):
   key=dict(video=v,target=c,task=q,budget=b)
   k=int(split.loc[v,'K'+str(b)])
   for (w,i),net in nets.items():
    h,steps=run(e,v,c,q,b,'P6',i,net,gt)
    res=grade(h[-1],gt,q,e.d);assert res['used']==k and res['fraction']<=b/100+EPS
    if not w:
     base=ref.loc[v,c,q,b,i];assert json.loads(base.windows)==res['windows'] and abs(res['loss']-base.loss)<EPS
    rows.append(dict(**key,weight=w,seed=i,**res))
    decision_audit(e,gt,q,h,steps)
    for t,a in enumerate(steps):
     assert len(set(j for j,kind in a['pool']))==len(a['pool']) and all(j not in a['observed'] for j,kind in a['pool'])
     meta=dict(**key,step=t+1,n=a['n'])
     m.append(dict(**meta,track='rollout',weight=w,seed=i,window=a['window'],**metrics(a['gains'],a['G'],a['R'],a['before'])))
     if not w and i==42:
      s=e.state(h[t]);pool=a['pool']
      if not done and len(pool)==6:bench(nets,e,s,q,k,pool);done=True
      for (w2,j),nn in nets.items():
       (risk,_),g=select(e,s,q,k,pool,nn)
       m.append(dict(**meta,track='same',weight=w2,seed=j,window=pool[int(np.argmax(g))][0],**metrics(a['gains'],g,risk,a['before'])))
  print(v,c,len(rows),flush=True)
 assert len(rows)==len(ref)*len(weights)
 save(rows,'trajectories')
 df=pd.DataFrame(m)
 df.to_csv(cache/'steps.csv.gz',index=False)
 print(len(df),len(rows))
if __name__=='__main__':main()
