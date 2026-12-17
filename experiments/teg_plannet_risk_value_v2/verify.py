from risk import *
z=read(O/'risk_diagnostics.csv')
for name,k in [('risk','R_MAE'),('value','G_MAE')]:
 a=read(F/'loo7'/(name+'.csv')).query("policy=='A2'").rename(columns={'video_id':'video'})
 a=a[a.target=='risk'] if name=='risk' else a[a.horizon==1]
 b=a.merge(z,on=['video','seed','task'])
 assert len(b)==63
 print(name,max(abs(b.mae-b[k])))
 assert np.allclose(b.mae,b[k],atol=1e-6)
rows=[]
for v in vs:
 train=folds[(folds.fold==vs.index(v)+1)&(folds.role=='fit')].video_id.tolist()
 def frame(v):
  return read(out/(v+'.csv')).assign(task=read(F/'local'/v/'state_features.csv').task)
 fit_states=pd.concat([frame(a) for a in train])
 for t,g in frame(v).groupby('task'):
  median=fit_states[fit_states.task==t].M.median()
  rows.append(dict(video=v,task=t,median=median,baseline_MAE=abs(g.M-median).mean(),M_MAE=read(O/'risk_prediction_results.csv').query("video==@v and task==@t and model=='A2M'").M_MAE.mean()))
export(rows,'M_reference')
print(pd.DataFrame(rows).groupby('task').mean(numeric_only=True))

