from learn import *
from scipy.stats import rankdata
def put(rows,name):
 pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False,float_format='%.8g')
@torch.inference_mode()
def select(e,s,q,k,pool,net):
 model,st=net
 args=[(torch.from_numpy(z)[None]-mu)/sd for z,(mu,sd) in zip(e.encode(s,q,k,pool),st)]
 r,g=model(*args)
 return r[0].tolist(),g[0,:,0].tolist()
def run(e,v,c,q,b,policy,seed,net,gt):
 k=int(split.loc[v,'K'+str(b)]) if b!=100 else e.n;obs=sensor(gt,e.d);j=tasks.index(q)
 if policy=='P8':return [tuple((i,'Scan',obs(i)) for i in range(int(np.ceil(e.d/5))))],[]
 if policy in ['P0','P1','P2','P3']:return [initial(e,k,obs,{'P0':'E1','P1':'E2','P2':'E4','P3':'E6'}[policy],seed)],[]
 first=min(k,max(1,k//2));h=initial(e,first,obs)
 states=[h];steps=[]
 if first==k:return states,steps
 queue=[a[:2] for a in e.p.plan('P4',e.state(h),1,k-first)] if policy=='P4' else []
 for t in range(k-first):
  s=e.state(h);pool=e.pool(s,t+1,k-first)
  info=dict(step=t+1,pool=pool,observed=sorted(s['seen']),pieces=s['parts'],remaining=k-len(h))
  if policy=='P4':idx=next((pool.index(m) for m in queue if m in pool),0)
  elif policy=='P5':idx=0
  elif policy=='P6':
   (r,i),g=select(e,s,q,k,pool,net)
   info.update(R=r,I=i,G=g);idx=int(np.argmax(g))
  elif policy=='P7':
   # Privileged diagnostic only.
   idx=int(np.argmin([losses(e.state(reveal(h,m,obs))['parts'],gt)[j] for m in pool]))
  else:raise ValueError(policy)
  h=reveal(h,pool[idx],obs);states.append(h)
  steps.append(dict(**info,index=idx,window=pool[idx][0],action=pool[idx][1]))
 return states,steps
def observed(h):return merge([x for _,_,p in h for x in p])
def grade(h,gt,q,d):
 parts=observed(h);tp,f=measure(parts,gt)
 fp=len(parts)-tp;fn=len(gt)-tp
 used=sum(min(5,d-5*i) for i,_,_ in h)
 assert len(set(i for i,_,_ in h))==len(h)
 return dict(used=len(h),duration=d,seconds=used,fraction=used/d,windows=[i for i,_,_ in h],F10=f,F30=measure(parts,gt,.3)[1],F50=measure(parts,gt,.5)[1],tp=tp,fp=fp,fn=fn,AE=abs(fp-fn),sq=(fp-fn)**2,cancel=min(fp,fn),exact_cancel=int(fp==fn and fp>0),fragmented=sum(sum(min(b,r)>max(a,l) for l,r in parts)>1 for a,b in gt),truth=int(bool(gt)),positive=int(bool(parts)),abstain=int(not parts and used<d-1e-7),loss=losses(parts,gt)[tasks.index(q)])
def decision_audit(e,gt,q,states,steps):
 j=tasks.index(q);obs=sensor(gt,e.d)
 for t,a in enumerate(steps):
  h=states[t];l=losses(observed(h),gt)[j]
  y=np.array([l-losses(observed(reveal(h,m,obs)),gt)[j] for m in a['pool']])
  pick=a['index'];ties=int(sum(y>=max(y)-1e-7))
  a.update(before=l,after=l-y[pick],gain=y[pick],gains=y.tolist(),regret=max(y)-y[pick],best=max(y),spread=np.ptp(y),ties=ties,n=len(y),hit=int(y[pick]>=max(y)-1e-7))
  if 'G' in a:
   g=np.array(a['G'])
   a.update(value_mae=abs(g-y).mean(),risk_mae=abs(l-a['R']),rho=np.corrcoef(rankdata(g),rankdata(y))[0,1] if np.ptp(g)>1e-7 and np.ptp(y)>1e-7 else np.nan)
def truncate(steps,q,price,tol):
 for i,a in enumerate(steps):
  if a['R']<=min(C['error_limits'][q],tol):return i,'risk'
  if max(a['G'])<=price or a['I']<=price:return i,'low_gain'
 return len(steps),'budget'
def validate(d,net):
 rows=[]
 for (v,c),e in d.items():
  if split.loc[v].split!='validation':continue
  gt=truth(v,c)
  for q,b in itertools.product(tasks,[10,20,40]):
   hs,steps=run(e,v,c,q,b,'P6',0,net,gt)
   for price,tol in itertools.product(C['lambda_candidates'],C['soft_risk_limits']):
    ix,_=truncate(steps,q,price,tol)
    rows.append([v,q,b,price,tol,losses(observed(hs[ix]),gt)[tasks.index(q)],len(hs[ix])])
 z=pd.DataFrame(rows,columns=['video','task','budget','price','tol','loss','used']).groupby(['price','tol'],as_index=False)[['loss','used']].mean()
 r=z[z.loss<=z.loss.min()+C['quality_tolerance']].sort_values(['used','loss','price','tol']).iloc[0]
 return float(r.price),float(r.tol)
if __name__=='__main__':
 data=dataset();rows=[];trace=[];pending=[]
 seeds=[42,43,44];nets={i:model(i) for i in seeds}
 for (v,c),e in data.items():
  if split.loc[v].split not in ['test','bridge']:continue
  gt=truth(v,c)
  for q in tasks:
   for p in range(9):
    for b in ([100] if p==8 else [10,20,40]):
     for seed in seeds if p in [0,6] else [0]:
      key=dict(video=v,subset=split.loc[v].split,target=c,task=q,policy='P'+str(p),seed=seed,budget=b)
      hs,a=run(e,v,c,q,b,key['policy'],seed,nets.get(seed),gt)
      z=grade(hs[-1],gt,q,e.d)
      assert z['fraction']<=b/100+1e-9
      if p==8:assert z['loss']==0 and abs(z['fraction']-1)<1e-7
      if p>=4 and p<=7:
       decision_audit(e,gt,q,hs,a)
       trace.extend(dict(**key,**r) for r in a)
       if p==6:pending.append((key,hs,a,gt,z))
      rows.append(dict(**key,**z))
  print(v,c,len(rows),flush=True)
 df=pd.DataFrame(rows)
 assert df.groupby(['video','budget']).seconds.nunique().max()==1
 put(df,'fixed_queries');put(trace,'decision_trace')
 print('fixed passed',len(df),len(trace),flush=True)
 params={i:validate(data,nets[i]) for i in seeds}
 stopped=[]
 for key,hs,a,gt,z in pending:
  q=key['task'];price,tol=params[key['seed']]
  i,why=truncate(a,q,price,tol)
  r=grade(hs[i],gt,q,z['duration']);early=i<len(a)
  stopped.append(dict(**key,**r,price=price,tol=tol,reason=why,early=int(early),wrong=int(early and (r['loss']>C['error_limits'][q] or (q=='existence' and r['abstain']))),worse=int(r['loss']>z['loss']+1e-7),delta=r['loss']-z['loss']))
 put(stopped,'stopped_queries')
 print(params)
