from collect import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
def save(z,name):
 z.to_csv(out/(name+'.csv'),index=False,float_format='%.7g')
if __name__=='__main__':
 d=pd.read_pickle(out/'scores');x=d[d.part=='test'].copy()
 for a,b in [('r','R'),('i','I')]:
  x[a+'bias']=x[a]-x[b];x[a+'mae']=abs(x[a]-x[b]);x[a+'sq']=(x[a]-x[b])**2
 x['under']=x.rbias< -1e-7;x['severe']=x.rbias<-.1;x['safe_loss']=x.R.where(x.r<=.1);x['safe_error']=(x.R>0).where(x.r<=.1)
 x['over']=x.i>x.r
 for t in [1e-7,.05,.1]:
  x['rec'+str(t)]=(x.i>t).where(x.I>t);x['spec'+str(t)]=(x.i<=t).where(x.I<=t)
 x['unique']=x.hit.where(x.kind=='unique');x['partial']=x.hit.where(x.kind=='partial');x['tied']=x.kind=='all'
 keys=['track','task','model']
 def macro(y,extra):
  k=keys+extra;cols=list(y.columns[y.columns.get_loc('mae'):])
  cols=[c for c in cols if c not in k+['kind','chosen','bin']]
  a=y.groupby(k+['video']+([] if 'seed' in k else ['seed']))
  u=a[cols+['r','R','i','I']].mean()
  for p in ['r','i']:
   ranks=a[[p,p.upper()]].rank()
   v=ranks-ranks.groupby([y[c] for c in a.size().index.names]).transform('mean')
   g=[y[c] for c in a.size().index.names]
   u[p+'rho']=v.prod(axis=1).groupby(g).sum()/np.sqrt((v*v).groupby(g).sum().prod(axis=1))
  res=u.groupby(k+['video']).mean().groupby(k).mean()
  for c in ['rsq','isq','mse']:res[c]=np.sqrt(res[c])
  res['videos']=y.groupby(k).video.nunique();res['rows']=y.groupby(k).size()
  return res.reset_index().assign(group=extra[0] if extra else 'all').rename(columns={extra[0]:'level'} if extra else {})
 z=[macro(x,[])]
 for col in ['budget','positive','seed','kind','coverage','risk']:
  y=x.copy()
  if col in ['coverage','risk']:y['bin']=pd.cut(y.frac if col=='coverage' else y.R,[-1,.1,.2,1] if col=='coverage' else [-1,.1,.5,100]).astype(str)
  a=macro(y,[col if col in y else 'bin']);a['group']=col;z.append(a)
 m=pd.concat(z);prefix=keys+['group','level','videos','rows']
 for name,cols in [('risk_prediction_metrics','R r rmae rsq rrho rbias under severe safe_loss safe_error'),('improvability_metrics','I i imae isq irho over '+' '.join(c for c in m if c.startswith(('rec','spec')))),('action_gain_metrics','mae mse pair rho hit unique partial tied regret sign negative')]:
  save(m[prefix+cols.split()],name)
 bins=[];perf=[]
 for key,y in x.groupby(keys+['seed']):
  md=dict(zip(keys+['seed'],key));v=d[d.part=='validation']
  for k,t in md.items():v=v[v[k]==t]
  pred={'raw':y.r.to_numpy()}
  if key[1]=='existence':
   pred['clip']=y.r.clip(0,1).to_numpy()
   if v.R.nunique()==2:pred['platt']=LogisticRegression().fit(v[['r']],v.R).predict_proba(y[['r']])[:,1]
  for method,s in pred.items():
   yy=y.assign(score=s,ok=y.R<=(.1 if key[1]=='location' else 0))
   ece=0
   for j,h in yy.groupby(np.digitize(s,[.05,.1,.2,.4,.6,.8,1.000001])):
    bins.append(dict(**md,method=method,bin=j,states=len(h),videos=h.video.nunique(),score=h.score.mean(),actual=h.R.mean(),success=h.ok.mean()))
    ece+=len(h)*abs(h.score.mean()-h.R.mean())/len(y)
   if key[1]=='existence':
    perf.append(dict(**md,method=method,brier=np.mean((s-y.R)**2) if method!='raw' else np.nan,ece=ece if method!='raw' else np.nan,auc=roc_auc_score(y.R,s),auprc=average_precision_score(y.R,s)))
 save(pd.DataFrame(bins),'risk_calibration');save(pd.DataFrame(perf),'reliability')

