from stop import *
x=pd.read_pickle(out/'stops')
x['saved']=x.fixed-x.frac
x['start_fraction']=x.start*x.fixed/x.maxK.replace(0,1)
x['confirmed']=x.safe & x.tsr
x['reported']=x.tsr & ~x.refuse
x['wrong_safe']=x.safe & ~x.tsr
keys=['mode','weight','scope','tol','rule','task','budget']
x['scopeQ']='all'
y=pd.concat([x,x.assign(scopeQ=np.where(x.truth,'pos','neg'))])
keys+=['scopeQ']
cols=list(x.select_dtypes(include='number').columns)+list(x.select_dtypes(include='bool').columns)
cols=[c for c in cols if c not in keys+['seed']]
def agg(y,k):
 a=y.groupby(k)[cols].mean();a['n']=y.groupby(k).size()
 return a
def derived(a):
 a=a.copy()
 a['premature']=a.wrong/a.early;a['relative_save']=a.saved/a.fixed
 a['precision']=a.TP/a.positive;a['recall']=a.TP/a.truth;a['F1']=2*a.TP/(a.positive+a.truth);a['RMSE']=np.sqrt(a.sq)
 for t,cs in [('existence','precision recall F1 TP positive'),('count','AE RMSE sq le1 exact_cancel cancel'),('location','F10 F30 F50 loc80 loc100')]:
  a.loc[a.index.get_level_values('task')!=t,cs.split()]=np.nan
 return a.reset_index()
v=agg(y,keys+['video']);s=agg(y,keys+['seed'])
m=v.groupby(level=keys).mean();m['videos']=v.groupby(level=keys).size();m['queries']=v.n.groupby(level=keys).sum()/3
for c in ['loss','frac','tsr','delta']:m[c+'_seed_sd']=s[c].groupby(level=keys).std()
rng=np.random.default_rng(42)
for k,g in v.groupby(level=keys):
 a=g[['delta','saved']].values
 lo,hi=np.percentile(a[rng.integers(len(a),size=(1000,len(a)))].mean(1),[2.5,97.5],axis=0)
 m.loc[k,['loss_lo','save_lo','loss_hi','save_hi']]=[*lo,*hi]
save(derived(m),'stop_policy_comparison')
for a,f in [(v,'per_video_results'),(s,'per_seed_results')]:save(derived(a[a.index.get_level_values('tol')==.03]),f)
z=x[(x.tol==.03)&(x.scope=='shared')&x.rule.isin(['S7','S0'])]
save(z,'task_trajectories')
id=['video','target','weight','seed','budget','mode','rule']
p=z.pivot(index=id,columns='task',values='steps').reset_index()
for t,u in itertools.combinations(tasks,2):
 def diff(row):
  a,b=[row[f].split(',') if row[f] else [] for f in [t,u]]
  return float(any(i!=j for i,j in zip(a,b))) if min(len(a),len(b)) else np.nan
 p[t+'_'+u]=p.apply(diff,axis=1)
save(p,'task_actions')
save(z[z.wrong|z.exact_cancel.astype(bool)&(z.task=='count')],'failure_cases')
save(derived(m[m.index.get_level_values('rule').isin(['S0','S7']) & (m.index.get_level_values('tol')==.03)]),'task_condition_comparison')
print(tag,len(m))
