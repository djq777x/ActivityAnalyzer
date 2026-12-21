import sys,time,pickle
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'teg_plannet_clad_ranking_v2'))
import train_rank as tr
from train_rank import *
from sklearn.linear_model import Ridge
tag='video' if D.name=='video_only' else 'subject'
out=root/'local'/tag;out.mkdir(exist_ok=True,parents=True)
def dump(x,n):
 with open(out/n,'wb') as f:pickle.dump(x,f)
def load(n):
 with open(out/n,'rb') as f:return pickle.load(f)
def baselines():
 xx=[];yy=[];xa=[];yg=[]
 for x,a,r,g in read(cache/'train.pt').values():
  xx.extend(x.numpy());yy.extend(r.numpy())
  xa.extend(np.concatenate([np.repeat(x.numpy(),a.size(1),axis=0),a.numpy().reshape(-1,10)],1));yg.extend(g.numpy().flatten())
 def group(x):return x[:3].argmax(),int(x[9]*10)
 def fitmean(x,y):
  d={}
  for i,j in zip(x,y):d.setdefault(group(i),[]).append(j)
  return {k:np.mean(v,0) for k,v in d.items()}
 r,u=fitmean(xx,yy),fitmean(xa,yg)
 from sklearn.pipeline import make_pipeline
 from sklearn.preprocessing import StandardScaler
 f,h=[make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(np.array(x,dtype=float),y) for x,y in [(xx,yy),(xa,yg)]]
 m,n=np.mean(yy,0),np.mean(yg)
 def predict(x,a):
  b=group(x)
  return [('mean',m,np.full(len(a),n)),('group',r.get(b,m),np.full(len(a),u.get(b,n))),('ridge',f.predict(x[None])[0],h.predict(np.column_stack([np.tile(x,(len(a),1)),a])))]
 return predict
def coded(q,mode):
 return tasks[(tasks.index(q)+1)%3] if mode=='shuffle' else q
def masked_fit(w,s,t,v,stats,tau):
 net=init(s,stats);opt=torch.optim.AdamW(net.parameters(),lr=C['lr'])
 best=float('inf');hist=[]
 for epoch in range(C['epochs']):
  batches=[(b,ix) for b in t for ix in torch.randperm(len(b[0])).split(128)]
  random.shuffle(batches);net.train();ls=[]
  for batch,ix in batches:
   opt.zero_grad();b=[u[ix] for u in batch];l,g=objective(net,b)
   loss=l+w*rank(g,b[-1],tau)[0] if w else l
   loss.backward();opt.step();ls.append(loss.item())
  h,u,_,_=assess(net.eval(),v,tau);vl=h+w*u
  hist.append(dict(weight=w,seed=s,epoch=epoch+1,train=np.mean(ls),validation=vl,val_huber=h,val_rank=u))
  if vl<best:
   best=vl;wait=0;state={k:y.clone() for k,y in net.state_dict().items()}
  else:wait+=1
  if wait>=C['patience']:break
 p=tr.path(w,s)
 if p.exists():
  old=read(p)['weights'];assert all(torch.equal(old[k],y) for k,y in state.items())
 else:torch.save(dict(weights=state,stats=stats),p)
 pd.DataFrame(hist).to_csv(out/f'{w}_{s}.csv',index=False)
def nets(mode):
 if mode=='mask':
  t,v,stats,tau=inputs()
  for x,a,r,g in t+v:x[:,:3]=0
  tr.path=lambda w,s:out/f'{w}_{s}.pt'
  for w,s in itertools.product([0.,.5],seeds):
   if not tr.path(w,s).exists() or os.getenv('VERIFY_MASK'):masked_fit(w,s,t,v,stats,tau)
 def getnet(w,s):
  n,st=tr.get(w,s)
  if mode=='mask':
   with torch.no_grad():n.state[0].weight[:,:3]=0
  return n,st
 return {(w,s):getnet(w,s) for w in [0.,.5] for s in seeds}
def score(meta,r,g,y):
 R,I,Y=y;g=np.asarray(g);mask=Y[:,None]-Y[None,:]>1e-7
 j=g.argmax();gap=Y.max()-Y[j];ties=sum(Y.max()-Y<=1e-7)
 return dict(**meta,R=R,I=I,r=r[0],i=r[1],g=g.max(),mae=np.abs(g-Y).mean(),mse=((g-Y)**2).mean(),pair=((g[:,None]-g[None,:])[mask]>0).mean() if mask.any() else np.nan,rho=np.corrcoef(rankdata(g),rankdata(Y))[0,1] if mask.any() and np.ptp(g)>0 else np.nan,kind='all' if not mask.any() else 'unique' if ties==1 else 'partial',hit=int(gap<=1e-7),regret=gap,sign=((g>1e-7)==(Y>1e-7)).mean(),negative=int(Y[j]<-1e-7),chosen=j)
def collect(mode):
 smoke();data=dataset();models=nets(mode);rows=[];paths=[];pred=baselines()
 ref=pd.read_csv(D/'trajectories.csv').set_index(['video','target','task','budget','weight','seed'])
 for (v,c),e in data.items():
  part=split.loc[v].split
  if part not in ['validation','test'] or mode=='shuffle' and part=='validation':continue
  gt=truth(v,c);memo={}
  for b,q in itertools.product([10,20,40],tasks):
   k=int(split.loc[v,'K'+str(b)])
   for (w,seed),net in models.items():
    key=dict(video=v,target=c,task=q,budget=b,seed=seed,weight=w,part=part,mode=mode)
    hs,a=run(e,v,c,coded(q,mode),b,'P6',seed,net,gt)
    decision_audit(e,gt,q,hs,a)
    z=[grade(h,gt,q,e.d) for h in hs]
    if mode=='normal' and part=='test':assert z[-1]['windows']==json.loads(ref.loc[v,c,q,b,w,seed].windows)
    paths.append((key,z,a))
    if mode!='normal':continue
    for j,m in enumerate(a):
     h=hs[j];idx=(k,h)
     if idx not in memo:memo[idx]=list(teach(e,gt,k,h))
     x,ac,(R,I),Y=memo[idx][tasks.index(q)]
     y=R,I,Y[:,0];assert np.allclose(y[-1],m['gains']) and -1e-7<=I<=R+1e-7
     meta=dict(video=v,target=c,task=q,budget=b,step=j,part=part,positive=int(bool(gt)),frac=z[j]['fraction'])
     name='rank' if w else 'A2'
     rows.append(score(dict(**meta,track='own',model=name,seed=seed),[m['R'],m['I']],m['G'],y))
     if not w and seed==42:
      for (ww,ss),nn in models.items():
       r,g=select(e,e.state(h),q,k,m['pool'],nn)
       rows.append(score(dict(**meta,track='common',model='rank' if ww else 'A2',seed=ss),r,g,y))
      for name,r,g in pred(x,ac):rows.append(score(dict(**meta,track='common',model=name,seed=0),r,g,y))
  print(tag,mode,v,len(paths),len(rows),flush=True)
 dump(paths,mode)
 if rows:pd.DataFrame(rows).to_pickle(out/'scores')
if __name__=='__main__':collect(sys.argv[1])
