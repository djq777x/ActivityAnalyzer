from train import *
def one(v,q):
 e=World(v,q,v);t=gt(v,q);rows=[]
 for k,j in itertools.product(cfg['budgets'],range(4)):
  for mode in ['Full','Uniform','TES-V2','rule','neighbor','oracle','random']:
   for seed in cfg['seeds'] if mode=='random' else [42]:
    a,_=measure(e,k,j,mode,t,seed)
    for u in cfg['seeds'] if mode!='random' else [seed]:rows.append(dict(a,seed=u))
 return rows
def equal(r,h,t,e):
 p,c,b,holes=e.scene(h);j=T.index(r.task);s=assess(p,t,min(j,2))
 ok=s['success'] if j!=3 else int(reward(p,b,t) if t else not b)
 return dict(video=e.v,cam=e.v[:3],target=e.q,task=r.task,mode=r.mode,k=r.k,seed=r.seed,used=len(h),correct=int(ok and bool(p)),retrieved=reward(p,b,t),AE=s['AE'],f30=match(p,t,.3)[1])
def div(a,b):return a/b if b else np.nan
def summary(a):
 x=a[a.task=='existence'];y=a[a.task=='count'];z=a[a.task=='location'];b=a[a.task=='retrieval'];p=b[b.positive]
 tp=(x.exists&x.positive).sum()
 return dict(n=len(a),windows=a.used.mean(),fraction=a.used.mean()/120,refusal=a.refuse.mean(),all_correct=a.correct.mean(),forced3=a[a.task!='retrieval'].forced.mean(),
 evidence=div(b.retrieved.sum(),len(b)),evidence_positive=p.retrieved.mean(),precision=div(b.retrieved.sum(),b.returned.sum()),first_capped=p.first_cost.mean(),failures=p.censored.sum(),hit25=p.hit25.mean(),hit75=p.hit75.mean(),
 exist_f1=div(2*tp,x.exists.sum()+x.positive.sum()),false_alarm=x.loc[~x.positive,'exists'].mean(),true_negative=x.loc[~x.positive,'correct'].mean(),miss=1-x.loc[x.positive,'exists'].mean(),count_mae=y.AE.mean(),over=y.over.mean(),under=y.under.mean(),cancel=y.cancel.mean(),f10=z.f10.mean(),f30=z.f30.mean(),f50=z.f50.mean(),duration_error=z.dur_error.mean(),early=a.early.mean(),wrong=div((a.early&~a.correct.astype(bool)).sum(),a.early.sum()),ms=a.ms.mean())
def main():
 tmp=private/'static.csv.gz'
 if not tmp.exists():
  data=[]
  for v in vs:
   for q in cats:data.extend(one(v,q))
   print(v,flush=True)
  pd.DataFrame(data).to_csv(tmp,index=False)
 a=pd.read_csv(tmp);b=pd.read_csv(folder(6)/'trajectories.csv.gz')
 b=b[b['mode'].isin(['N0','N5','N6'])]
 df=pd.concat([a.assign(adaptive=False),b],ignore_index=True)
 df.to_csv(folder(8)/'query_detail.csv.gz',index=False)
 keys=['mode','adaptive','k']
 save(8,'summary',[dict(zip(keys,k),**summary(z)) for k,z in df.groupby(keys)])
 seed=pd.DataFrame([dict(zip(keys+['seed'],k),**summary(z)) for k,z in df.groupby(keys+['seed'])])
 save(8,'seeds',seed);seed.groupby(keys).agg(['mean','std']).to_csv(folder(8)/'seed_stats.csv')
 for col in ['cam','video','target','task']:
  save(8,'by_'+col,df.groupby(keys+[col])[['correct','used','forced','refuse','retrieved','AE','f30']].mean().reset_index())
 pairs=[];group=['video','target','seed','k','task']
 for (v,q),d in df.groupby(['video','target']):
  e=World(v,q,v);t=gt(v,q)
  for key,z in d.groupby(group):
   n=int(z[(z['mode']=='N5')&z.adaptive].used.item())
   for r in z[~z.adaptive].itertuples():
    if r.mode=='Full':continue
    h=tuple(ast.literal_eval(r.ids))[:n]
    if r.mode in ['Uniform','TES-V2']:h=ids(v,q,n,r.mode)
    pairs.append(equal(r,h,t,e))
 w=pd.DataFrame(pairs);w.to_csv(folder(8)/'paired_raw.csv.gz',index=False)
 save(8,'same_cost',w.groupby(['mode','k','task'])[['correct','used','retrieved','AE','f30']].mean().reset_index())
 ci=[];rng=np.random.default_rng(42)
 for kind,d in [('fixed',df[~df.adaptive]),('same_cost',w)]:
  for k,z in d.groupby('k'):
   for metric,j in [('correct',None),('retrieved','retrieval'),('f30','location'),('AE','count')]:
    y=z if j is None else z[z.task==j]
    x=y.groupby(['cam','mode'])[metric].mean().unstack()
    for m in ['N0','N5','N6']:
     for ref in ['rule','Uniform','TES-V2']:
      diff=(x[m]-x[ref]).values
      lo,hi=np.quantile(rng.choice(diff,(5000,len(diff))).mean(1),[.025,.975])
      ci.append(dict(kind=kind,k=k,metric=metric,model=m,reference=ref,delta=diff.mean(),lo=lo,hi=hi))
 save(8,'paired_ci',ci)
if __name__=='__main__':main()
