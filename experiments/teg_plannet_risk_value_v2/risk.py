from pathlib import Path
import os,sys,json,random,math,functools
O=Path(__file__).resolve().parent
os.chdir(O.parents[1])
F=Path(os.environ.get('ACTIVITY_LOCAL',os.getcwd()))/'experiments/teg_plannet_formal'
os.environ['TEG_CACHE']=str(F/'local')
sys.path[:0]=[str(O.parent/'teg_plannet_llm_hybrid_v1'),str(O.parent/'teg_plannet_formal/src')]
from hybrid_decision_policy import environment,audit,settings,network
from decision_policy import *
from teg_plannet import TEGPlanNet,objective
from train import load,normalize
from scipy.stats import rankdata
torch.set_num_threads(2)
out=O/'local';out.mkdir(exist_ok=True)
folds=read(F/'loo7/folds.csv')
tasks=read(F/'data/task_dataset.csv').query("split=='train' and behavior=='Walking'")
vs=sorted(tasks.video_id.unique())
def job(v):
 z=tasks[tasks.video_id==v]
 gt=[(i,l,h) for i,(l,h) in enumerate(json.loads(z[z.task=='location'].answer.item()))]
 assert len(gt)==audit.loc[v].walking
 return gt,list(z[['task','start','end']].itertuples(index=False,name=None))
def export(rows,name):
 pd.DataFrame(rows).to_csv(O/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9g')
def missed(runs,gt,q):
 y=[(max(a,q[1]),min(b,q[2])) for _,a,b in gt if min(b,q[2])>max(a,q[1])]
 c=[sum(max(0,min(h,b)-max(l,a)) for l,h in runs) for a,b in y]
 return sum(t==0 for t in c),sum(0<t<b-a-1e-8 for t,(a,b) in zip(c,y))
@functools.lru_cache(None)
def data(v):
 path=F/'local'/v
 assert sha(path/'decision.npz')==audit.loc[v].labels
 x,a,r,g=load([v]);s=read(path/'state_features.csv')
 assert np.allclose(np.stack(s.features.map(json.loads)),x)
 assert np.allclose(read(path/'residual_error_labels.csv')[['R','I']],r)
 assert np.allclose(read(path/'action_value_labels.csv')[['G1','G2','G3']],g.reshape(-1,3),equal_nan=True)
 branches=read(path/'rollout_records.csv')
 assert len(branches)==audit.loc[v].branches
 roots=branches[branches.depth==0].set_index('root')
 gt,qs=job(v)
 m=[];part=[]
 for z in s.itertuples():
  q=(z.task,z.query_start,z.query_end);assert q in qs
  u,p=missed(json.loads(z.runs),gt,q);m.append(u);part.append(p)
  if z.task!='existence':assert roots.loc[z.root,'unseen']==u
 s['M']=m;s['partial']=part
 s['covered_unmatched_scene']=s.root.map(roots.covered_FN)
 return s,[x,a,r,g,torch.tensor(m,dtype=torch.float32)/C['count_scale']]
def balance(videos):
 masks=[]
 for v in videos:
  s=data(v)[0];mask=s.task!='existence'
  for j,(_,z) in enumerate(s[~mask].groupby('root')):mask.loc[z.index[j%len(z)]]=True
  assert mask.sum()==3*s.root.nunique()
  masks.extend(mask)
 return [torch.cat(parts)[np.array(masks)] for parts in zip(*(data(v)[1] for v in videos))]
class Aug(TEGPlanNet):
 def __init__(self):
  super().__init__(31,13,'A2')
  with torch.random.fork_rng(devices=[]):self.m=torch.nn.Sequential(torch.nn.Linear(64,1),torch.nn.Softplus())
 def forward(self,x,a):
  z=self.state(x)
  return torch.cat([self.risk(z),self.m(z)],1),self.value(torch.cat([z[:,None].expand(-1,a.shape[1],-1),a],-1))
def objective_m(model,batch):
 x,a,r,g,m=batch
 y,w=model(x,a);hub=torch.nn.HuberLoss(delta=.1)
 return hub(y[:,0],r[:,0])+hub(y[:,1],r[:,1])+hub(w[:,:,0],g[:,:,0])+hub(y[:,2],m)
def old(v,seed):
 row=settings[(settings.video_id==v)&(settings.seed==seed)&(settings.policy=='A2')].iloc[0]
 path=F/'loo7/local'/(F/'loo7/run_id.txt').read_text().strip()/f'{row.fold}_A2_{seed}/best.pt'
 assert sha(path)==row.checkpoint
 ck=torch.load(path,map_location='cpu',weights_only=True)
 n=TEGPlanNet(31,13,'A2');n.load_state_dict(ck['weights'])
 return n.eval(),ck['stats'],row.price,row.tol
def fit(v,seed):
 sets=folds[folds.fold==vs.index(v)+1]
 assert sets[sets.role=='heldout'].video_id.item()==v
 train=balance(sets[sets.role=='fit'].video_id.tolist());val=balance(sets[sets.role=='validation'].video_id.tolist())
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 stats=[(t.reshape(-1,t.shape[-1]).mean(0),t.reshape(-1,t.shape[-1]).std(0,unbiased=False).clamp_min(1e-5)) for t in train[:2]]
 tr=normalize(train,stats);va=normalize(val,stats)
 model=Aug();opt=torch.optim.AdamW(model.parameters(),lr=C['lr']);best=math.inf;hist=[]
 path=out/f'{v}_{seed}.pt'
 for epoch in range(C['epochs']):
  model.train();ls=[]
  for idx in torch.randperm(len(tr[0])).split(128):
   opt.zero_grad();z=objective_m(model,[t[idx] for t in tr]);z.backward();opt.step();ls.append(z.item())
  model.eval()
  with torch.no_grad():vl=objective_m(model,va).item()
  hist.append(dict(video=v,seed=seed,epoch=epoch+1,train=np.mean(ls),validation=vl))
  if vl<best:
   best=vl;wait=0;torch.save(dict(weights=model.state_dict(),stats=stats),path)
  else:wait+=1
  if wait>=C['patience']:break
 base=old(v,seed)[1]
 assert all(torch.equal(a,b) for pair,p in zip(stats,base) for a,b in zip(pair,p))
 return hist
def new(v,seed):
 ck=torch.load(out/f'{v}_{seed}.pt',map_location='cpu',weights_only=True)
 n=Aug();n.load_state_dict(ck['weights'])
 return n.eval(),ck['stats']
def action_stats(y,z):
 best=y.max(1);pick=z.argmax(1);reg=best-y[np.arange(len(y)),pick]
 ties=(y>=best[:,None]-1e-7).sum(1)
 a,b=[rankdata(w,axis=1)-3.5 for w in [y,z]]
 den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
 return dict(G_MAE=abs(y-z).mean(1),regret=reg,hit=(reg<=1e-7).astype(float),tops=ties,spearman=np.divide((a*b).sum(1),den,out=np.full(len(y),np.nan),where=den>0))
@torch.inference_mode()
def diagnose(v,seed,net,model):
 s,d=data(v);x,a,r,g,m=normalize(d,net[1]);y,w=net[0](x,a)
 u=s[['task','M','partial','covered_unmatched_scene']].copy()
 u['R']=r[:,0].numpy();u['pR']=y[:,0].numpy();u['R_MAE']=abs(u.R-u.pR);u['I_MAE']=abs(r[:,1]-y[:,1]).numpy()
 if model=='A2M':u['M_MAE']=abs(m-y[:,2]).numpy()*20
 for k,b in action_stats(g[:,:,0].numpy(),w[:,:,0].numpy()).items():u[k]=b
 for task,h in u.groupby('task'):
  yield dict(video=v,seed=seed,model=model,task=task,n=len(h),risk_rho=h.R.rank().corr(h.pR.rank()) if h.R.nunique()>1 and h.pR.nunique()>1 else np.nan,unique_hit=h[h.tops==1].hit.mean(),tied_hit=h[h.tops.between(2,5)].hit.mean(),informative_hit=h[h.tops<6].hit.mean(),all_tied=(h.tops==6).mean(),**h.mean(numeric_only=True).to_dict())
if __name__=='__main__':
 checks=[];diag=[];hist=[]
 for v in vs:
  s,_=data(v);s[['state_id','M','partial','covered_unmatched_scene']].to_csv(out/(v+'.csv'),index=False)
  for seed in C['train_seeds']:diag.extend(diagnose(v,seed,old(v,seed),'A2'))
  print('checked',v,len(s),flush=True)
 export(diag,'risk_diagnostics')
 for v in vs:
  for seed in C['train_seeds']:
   hist.extend(fit(v,seed));diag.extend(diagnose(v,seed,new(v,seed),'A2M'))
   export(hist,'training_history');export(diag,'risk_prediction_results')
   print('trained',v,seed,len(hist),flush=True)

