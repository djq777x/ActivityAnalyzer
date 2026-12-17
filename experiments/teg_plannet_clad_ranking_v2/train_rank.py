from ranking import *
weights=[0.,.01,.1,.5,1.]
seeds=[42,43,44]
def path(w,s):return cache/f'w{w}_{s}.pt'
def get(w,s):
 ck=read(path(w,s));net=init(s,ck['stats']);net.load_state_dict(ck['weights'])
 return net.eval(),ck['stats']
def fit(w,seed,tr,va,stats,tau):
 net=init(seed,stats);opt=torch.optim.AdamW(net.parameters(),lr=C['lr'])
 best=float('inf');history=[]
 for epoch in range(C['epochs']):
  batches=[(batch,idx) for batch in tr for idx in torch.randperm(len(batch[0])).split(128)]
  random.shuffle(batches);net.train();ls=[]
  for batch,idx in batches:
   opt.zero_grad();b=[v[idx] for v in batch];l,g=objective(net,b)
   r,_=rank(g,b[-1],tau)
   total=l+w*r if w else l
   total.backward();opt.step();ls.append(total.item())
  net.eval();h,u,_,_=assess(net,va,tau);vl=h+w*u
  history.append(dict(weight=w,seed=seed,epoch=epoch+1,train=np.mean(ls),validation=vl,val_huber=h,val_rank=u))
  if vl<best:
   best=vl;wait=0;torch.save(dict(weights=net.state_dict(),stats=stats),path(w,seed))
  else:wait+=1
  if wait>=C['patience']:break
 net,_=get(w,seed)
 if not w:
  prev,st=model(seed)
  assert all(torch.equal(prev.state_dict()[k],v) for k,v in net.state_dict().items())
  assert all(torch.equal(a,b) for x,y in zip(st,stats) for a,b in zip(x,y))
 regret=[];acc=[]
 with torch.inference_mode():
  for x,a,r,g in va:
   y=g[:,:,0];p=net(x,a)[1][:,:,0]
   valid=(y[:,:,None]-y[:,None,:])>EPS
   n=valid.sum((1,2));mask=n>0
   regret.extend((y.max(1).values-y[torch.arange(len(y)),p.argmax(1)])[mask].tolist())
   acc.extend(((((p[:,:,None]-p[:,None,:])>0)&valid).sum((1,2))[mask]/n[mask]).tolist())
 return history,dict(weight=w,seed=seed,epochs=len(history),valid=len(acc),regret=np.mean(regret),pair_accuracy=np.mean(acc),parameters=sum(p.numel() for p in net.parameters()))
if __name__=='__main__':
 tests();tr,va,stats,tau=inputs()
 history=[];scores=[]
 for w in weights:
  for seed in seeds:
   h,m=fit(w,seed,tr,va,stats,tau);history+=h;scores.append(m)
   print(w,seed,m['epochs'],round(m['regret'],5),flush=True)
   save(history,'history');save(scores,'validation')
 z=pd.DataFrame(scores).groupby('weight').mean().reset_index().sort_values(['regret','pair_accuracy','weight'],ascending=[True,False,True])
 lock=dict(tau=tau,weights=weights,seeds=seeds,selected=float(z.iloc[0].weight),challenger=float(z[z.weight>0].iloc[0].weight),tol=EPS,criterion='lowest mean validation regret on informative states; ties: higher pair accuracy, smaller weight',baseline_identical=True)
 (D/'selection.json').write_text(json.dumps(lock,indent=2))
 print(lock)

