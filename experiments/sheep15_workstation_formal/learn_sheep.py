from environment import *
import torch
sys.path.insert(0,str(H.parent/'teg_plannet_formal/src'))
from teg_plannet import TEGPlanNet,objective,C
torch.set_num_threads(2)
def dataset_for(v):
 file=L/(v+'.multi.pt')
 if file.exists():return torch.load(file,weights_only=True)
 samples=[]
 for e,t in envs(v):
  for k,mode in itertools.product(conf['K'],['Uniform','TES']):
   h=tuple(e.init(k//2,mode))
   for step in range(k//2):
    m=e.pool(h)
    if step in [0,k//8,k//4,k//2-1]:
     r,i,g=tree(e,h,k,t,multi=True)
     for j in range(3):
      x,a=e.encode(h,k,j,m)
      samples.append((x,a,[r[j],i[j]],g[:,j,:]))
    h+= (m[(step+int(mode=='TES'))%len(m)],)
 batch=[torch.tensor(np.stack(y),dtype=torch.float32) for y in zip(*samples)]
 torch.save(batch,file);return batch
def path(cam,seed,variant):return L/f'{cam}_{seed}_{variant}.pt'
def fit(cam,seed,variant,train,val):
 file=path(cam,seed,variant)
 if file.exists():return
 torch.manual_seed(seed);net=TEGPlanNet(31,13,variant)
 stats=[]
 for x in train[:2]:
  z=x.flatten(0,-2);stats.append((z.mean(0),z.std(0,unbiased=False).clamp_min(1e-5)))
 def normalize(data):return [(x-stats[i][0])/stats[i][1] if i<2 else x for i,x in enumerate(data)]
 t,u=map(normalize,[train,val])
 opt=torch.optim.AdamW(net.parameters(),lr=.001)
 hist=[];best=np.inf
 for epoch in range(100):
  net.train();ls=[]
  for ix in torch.randperm(len(t[0])).split(128):
   opt.zero_grad();l,_=objective(net,[y[ix] for y in t]);l.backward();opt.step();ls.append(l.item())
  with torch.inference_mode():score=objective(net.eval(),u)[0].item()
  hist.append([cam,seed,variant,epoch+1,np.mean(ls),score])
  if score<best:
   best=score;ep=epoch;weights={k:v.clone() for k,v in net.state_dict().items()}
  if epoch-ep>=15:break
 pd.DataFrame(hist,columns=['test','seed','variant','epoch','train','validation']).assign(best_epoch=ep+1).to_csv(H/f'train_{file.stem}.csv',index=False)
 torch.save(dict(state=weights,stats=stats,cam=cam,seed=seed,means=[float(train[2][:,0].mean()),float(train[2][:,1].mean()),float(train[3][:,:,0].mean())]),file)
def load_net(cam,seed,variant='A2'):
 d=torch.load(path(cam,seed,variant),weights_only=True)
 assert d['cam']==cam and d['seed']==seed
 n=TEGPlanNet(31,13,variant);n.load_state_dict(d['state']);return n.eval(),d
@torch.inference_mode()
def predict(net,e,h,k,j,m):
 n,d=net
 x=[(torch.from_numpy(y)[None]-mean)/sd for y,(mean,sd) in zip(e.encode(h,k,j,m),d['stats'])]
 r,g=n(*x)
 return (r[0].tolist() if r is not None else [np.nan,np.nan]),g[0,:,min(n.depth,2,k-len(h))-1].numpy() if g is not None else np.zeros(len(m))
if __name__=='__main__':
 assert (H/'recognition.csv').exists()
 for f in pd.read_csv(H/'folds.csv').itertuples():
  def build(cs):return [torch.cat(b) for b in zip(*(dataset_for(v[:-4]) for v in sorted(videos) if v[:3] in cs))]
  assert len(set(f.train.split()+[f.test,f.val]))==6
  t=build(f.train.split());u=build([f.val])
  for seed,var in itertools.product(conf['seeds'],['A2','A1','P6','A5']):fit(f.test,seed,var,t,u)
  print(f.test,'trained',flush=True)
