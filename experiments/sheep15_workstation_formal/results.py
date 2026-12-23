from replay import *
from scipy.stats import spearmanr
def summary(x):
 d=dict(n=len(x),windows=x.used.mean(),tsr=x.success.mean(),loss=x.loss.mean())
 j=x.task.iloc[0]
 if j=='existence':
  tp=sum((x.actual>0)&(x.pred>0));fp=x.false.sum();fn=x.miss.sum()
  d.update(accuracy=x.success.mean(),fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,coverage=(x.pred>0).mean())
 if j=='count':d.update(mae=x.AE.mean(),rmse=np.sqrt(x.sq.mean()),pos_mae=x[x.actual>0].AE.mean(),over=x.over.sum(),under=x.under.sum(),cancel=x.cancel.sum())
 if j=='location':
  for m in ['tp','tp30','tp50']:
   a=x[m].sum();b=x.pred.sum();c=x.actual.sum()
   d.update({m+'_p':a/b if b else None,m+'_r':a/c if c else None,m+'_f':2*a/(b+c) if b+c else None})
  d['occupancy_mae']=x.occupied_error.mean()
 if 'early' in x:
  for col in ['early','first','refuse','extra','rescued','both_wrong','delta','conservative_loss']:d[col]=x[col].mean()
  d['early_wrong']=(1-x[x.early].success.mean())
  d['answered_success']=x[~x.refuse].success.mean()
 return pd.Series(d)
def table(z,key,name):
 rows=[dict(**dict(zip(key,idx)),**summary(g).to_dict()) for idx,g in z.groupby(key)]
 pd.DataFrame(rows).to_csv(H/(name+'.csv'),index=False,float_format='%.7g')
def main():
 rows=[];cfgs=[];metrics=[];traces=[]
 for f in sorted(L.glob('D*_*.gz')):
  with gzip.open(f,'rb') as src:data,params,paths,bridge=pickle.load(src)
  rows+=data
  for (rule,scope,tol),p in params.items():cfgs.append(dict(file=f.stem,rule=rule,scope=scope,tol=tol,thresholds=json.dumps(p),bridge=bridge))
  if not f.stem.endswith('A2_TES_True'):continue
  net,d=load_net(data[0]['test'],data[0]['seed'])
  for key,(h,a,b) in paths:
   for i,r in enumerate(a):
    y=np.array(r['trueG']);g=np.array(r['values']);nt=np.ptp(y)>1e-7
    info=dict(**key,step=i,initial=i==0,observed=h[:len(a)+i],**r)
    traces.append(info)
    for l,u in enumerate('RIG'):
     if 'true'+u not in r:continue
     for pred,actual in zip(np.atleast_1d(r['values'] if u=='G' else r[u]),np.atleast_1d(r['true'+u])):
      metrics.append(dict(task=key['task'],k=key['k'],initial=i==0,signal=u,pred=pred,actual=actual,constant=d['means'][l],regret=r['regret'],distinct=nt,hit=float(r['regret']<=1e-7) if nt else np.nan,missed_positive=b[i]['actual']>0 and not b[i]['pred']))
 z=pd.DataFrame(rows);assert z.test.eq(z.video.str[:3]).all() and (z.used<=z.k).all()
 pd.DataFrame(cfgs).to_csv(H/'thresholds.csv',index=False)
 pd.DataFrame(traces).to_csv(H/'decision_trace.csv.gz',index=False)
 def rig(x):
  a=x.actual;p=x.pred
  return pd.Series(dict(n=len(x),mae=abs(a-p).mean(),rmse=np.sqrt(((a-p)**2).mean()),rho=spearmanr(a,p).statistic if a.nunique()>1 and p.nunique()>1 else np.nan,baseline_mae=abs(a-x.constant).mean(),baseline_rmse=np.sqrt(((a-x.constant)**2).mean()),under_missed=(p[x.missed_positive]<a[x.missed_positive]).mean(),distinct=x.distinct.mean(),hit=x.hit.mean(),regret=x.regret.mean()))
 pd.DataFrame(metrics).groupby(['task','k','initial','signal']).apply(rig).reset_index().to_csv(H/'rig_metrics.csv',index=False)
 z[['extra','rescued']]=z[['extra','rescued']].astype(bool)
 z.to_csv(H/'raw_replay.csv.gz',index=False,float_format='%.7g')
 key=['variant','init','tes','k','task','rule']
 table(z,key+['scope','tol'],'stop_ablation')
 m=z[(z.scope=='all')&(z.tol==.03)]
 for name,group in [('fold_seed_results',['test','seed']),('per_video',['video']),('per_class',['target'])]:table(m,key+group,name)
 for name in ['recognition','simple']:
  x=pd.read_csv(H/(name+'.csv'));table(x,(['policy'] if name=='recognition' else ['init','rule'])+['k','task'],name+'_summary')
if __name__=='__main__':main()
