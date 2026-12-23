"""No policy calls. Reconstruct the complete three-step supervision after decisions."""
from replay import *
from scipy.stats import spearmanr
import ast
def read_batch(v):
 x,a,r,g=dataset_for(v)
 return np.column_stack([x[:,:3].argmax(1),r,g[:,:,0].mean(1)])
def verify_video(v,rows):
 out=[]
 for e,t in envs(v):
  cache={}
  for ix,r in rows[rows.target==e.q].iterrows():
   h=ast.literal_eval(r.observed);m=ast.literal_eval(r.pool)
   assert r.action in m and not set(h)&set(m) and m==e.pool(h)
   assert len(set(h))==len(h)==r.k//2+r.step
   key=r.k,tuple(sorted(h))
   if key not in cache:cache[key]=tree(e,h,r.k,t)
   R,I,Y=cache[key];j=jobs.index(r.task)
   assert abs(R[j]-r.trueR)<1e-6 and np.allclose(Y[:,j],ast.literal_eval(r.trueG))
   if np.isfinite(r.trueI):assert abs(I[j]-r.trueI)<1e-6
   y=Y[:,j];g=np.array(ast.literal_eval(r['values']));assert m[g.argmax()]==r.action
   gap=y.max()-y[g.argmax()];assert abs(gap-r.regret)<1e-6
   out.append(dict(idx=ix,i_true=I[j],distinct=np.ptp(y)>1e-7,top=int(gap<=1e-7) if np.ptp(y)>1e-7 else np.nan,
    positive=bool(t),negative_choice=y[g.argmax()]<-1e-7,forced_negative=max(y)<-1e-7))
 return pd.DataFrame(out)
def main():
 d=pd.read_csv('decision_trace.csv.gz')
 res=[]
 for v,g in d.groupby('video'):
  path=L/(v+'.audit.csv')
  if not path.exists():
   u=verify_video(v,g);u.to_csv(path,index=False)
  res.append(pd.read_csv(path));print(v,flush=True)
 z=d.join(pd.concat(res).set_index('idx'),validate='one_to_one')
 assert z.i_true.notna().all() and len(z)==22680
 z.to_csv('counterfactuals.csv.gz',index=False)
 means={}
 for f in pd.read_csv('folds.csv').itertuples():
  tr=np.concatenate([read_batch(v[:-4]) for v in sorted(videos) if v[:3] in f.train.split()])
  for j,task in enumerate(jobs):means[f.test,task]=tr[tr[:,0]==j,1:].mean(0)
 rows=[]
 for x in z.itertuples():
  for j,(p,y) in enumerate([(x.R,x.trueR),(x.I,x.i_true),(ast.literal_eval(x.values),ast.literal_eval(x.trueG))]):
   for a,b in zip(np.atleast_1d(p),np.atleast_1d(y)):
    rows.append((x.test,x.seed,x.video,x.task,x.k,x.initial,'RIG'[j],a,b,means[x.test,x.task][j],x.distinct,x.top,x.regret,x.negative_choice,x.positive and not x.nobs))
 g=pd.DataFrame(rows,columns='test seed video task k initial signal pred actual baseline distinct top regret negative missing'.split())
 for ext,name in [([], 'rig_all_steps'),(['test','seed'],'rig_by_fold_seed')]:
  keys=['task','k','initial','signal']+ext
  rec=[]
  for key,x in g.groupby(keys):
   p=x.pred;y=x.actual
   r=dict(zip(keys,key));r.update(n=len(x),mae=abs(y-p).mean(),rmse=np.sqrt(((y-p)**2).mean()),rho=spearmanr(y,p).statistic if min(p.nunique(),y.nunique())>1 else np.nan,
     task_constant_mae=abs(y-x.baseline).mean(),task_constant_rmse=np.sqrt(((y-x.baseline)**2).mean()))
   if r['signal']=='G':r.update(non_tie=x.distinct.mean(),top1=x.top.mean(),regret=x.regret.mean(),negative=x.negative.mean())
   if r['signal']=='R':r.update(missing_n=x.missing.sum(),under=(p[x.missing]<y[x.missing]-1e-7).mean(),miss_low_score=(p[x.missing]<=.1).mean())
   rec.append(r)
  pd.DataFrame(rec).to_csv(name+'.csv',index=False)
if __name__=='__main__':main()
