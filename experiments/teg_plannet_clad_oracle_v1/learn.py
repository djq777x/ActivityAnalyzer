from oracle import *
import torch
os.chdir(A.parents[1])
sys.path.insert(0,str(A.parent/'teg_plannet_formal/src'))
from teg_plannet import TEGPlanNet,objective,C
torch.set_num_threads(2)
def teach(e,gt,k,hist):
 obs=sensor(gt,e.d)
 @functools.lru_cache(None)
 def descend(h,depth):
  s=e.state(h);now=losses(s['parts'],gt)
  best=now.copy();moves=[];g=[]
  if depth:
   moves=e.pool(s,len(h)-first+1,k-first)
   for m in moves:
    after,y,_,_=descend(reveal(h,m,obs),depth-1)
    best=np.minimum(best,y);g.append(now-after)
  return now,best,moves,g
 first=max(1,k//2)
 r,b,moves,g=descend(hist,min(3,k-len(hist)))
 descend.cache_clear()
 for i,q in enumerate(tasks):
  x,a=e.encode(e.state(hist),q,k,moves)
  yield x,a,[r[i],r[i]-b[i]],np.array(g)[:,i,None]
def build(data,part):
 rows=[];rng=np.random.default_rng(42)
 for (v,c),e in data.items():
  if split.loc[v].split!=part:continue
  y=truth(v,c);obs=sensor(y,e.d)
  for b in [10,20,40]:
   k=int(split.loc[v,'K'+str(b)])
   if k<2:continue
   seen=set()
   for mode in ['E6','E2','E1']:
    first=max(1,k//2);h=initial(e,first,obs,mode,int(rng.integers(1<<31)))
    for step in range(k-first):
     key=tuple(sorted(i for i,a,p in h))
     if step in [0,(k-first)//2,k-first-1] and key not in seen:
      seen.add(key);rows.extend(teach(e,y,k,h))
     pool=e.pool(e.state(h),step+1,k-first)
     h=reveal(h,pool[0 if mode=='E6' else int(rng.integers(len(pool)))],obs)
 print(part,len(rows),flush=True)
 # Group equal-length menus. No padded candidates.
 return {n:[torch.tensor(np.stack(z),dtype=torch.float32) for z in zip(*(r for r in rows if len(r[1])==n))] for n in sorted(set(len(r[1]) for r in rows))}
def fit(tr,va,seed):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 stats=[]
 for i in range(2):
  a=torch.cat([v[i].reshape(-1,v[i].shape[-1]) for v in tr.values()])
  stats.append((a.mean(0),a.std(0,unbiased=False).clamp_min(1e-5)))
 def normd(d):return [[(x-stats[i][0])/stats[i][1] if i<2 else x for i,x in enumerate(batch)] for batch in d.values()]
 train=normd(tr);val=normd(va)
 net=TEGPlanNet(len(stats[0][0]),len(stats[1][0]),'A2')
 opt=torch.optim.AdamW(net.parameters(),lr=C['lr']);best=float('inf');history=[]
 for epoch in range(C['epochs']):
  batches=[(batch,idx) for batch in train for idx in torch.randperm(len(batch[0])).split(128)]
  random.shuffle(batches);net.train();ls=[]
  for batch,idx in batches:
   opt.zero_grad();l,_=objective(net,[x[idx] for x in batch]);l.backward();opt.step();ls.append(l.item())
  net.eval()
  with torch.inference_mode():vl=np.average([objective(net,b)[0].item() for b in val],weights=[len(b[0]) for b in val])
  history.append([seed,epoch+1,np.mean(ls),vl])
  if vl<best:
   best=vl;wait=0;torch.save(dict(weights=net.state_dict(),stats=stats),local/f'{seed}.pt')
  else:wait+=1
  if wait>=C['patience']:break
 print(seed,len(history),best,sum(p.numel() for p in net.parameters()),flush=True)
 return history
def model(seed):
 saved=torch.load(local/f'{seed}.pt',map_location='cpu',weights_only=True);st=saved['stats']
 n=TEGPlanNet(len(st[0][0]),len(st[1][0]),'A2');n.load_state_dict(saved['weights'])
 return n.eval(),st
if __name__=='__main__':
 smoke();d=dataset();assert len(d)==248
 for v in list(split[split.split=='train'].index)[:3]:
  for c in classes:
   e=d[v,c];k=int(split.loc[v,'K40']);y=truth(v,c)
   if k>=2:
    h=initial(e,max(1,k//2),sensor(y,e.d))
    for x,a,r,g in teach(e,y,k,h):assert len(g)==len(a)<=6 and np.isfinite(x).all() and np.isfinite(g).all()
 print('menu smoke passed',flush=True)
 tr=build(d,'train');va=build(d,'validation')
 hist=[]
 for seed in [42,43,44]:hist.extend(fit(tr,va,seed))
 pd.DataFrame(hist,columns=['seed','epoch','training','validation']).to_csv(O/'training_history.csv',index=False)
