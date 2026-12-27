from common import *
import gzip
def data():
 return pd.concat([pd.read_csv(D/f'scores{x}.csv.gz') for x in [20,10,40,'pool']],ignore_index=True)
def grouped(g,c):
 return g.groupby('uid')[c].mean().mean()
def mf(g,column):
 z=[]
 for i in [-1,0,1]:
  y=g.truth==i;x=g[column]==i
  den=x.sum()+y.sum()
  z.append(2*(x&y).sum()/den if den else 0)
 return np.mean(z)
def camera(df):
 rows=[]
 for (b,m,r,c),g in df.groupby(['b','m','rule','cam']):
  g=g.assign(still=0)
  assert (g.groupby('uid').size()==3).all()
  x={k:grouped(g,k) for k in 'B Bneg returned calls frames seconds k index_s saved saved_calls early avoidable enabled'.split()}
  x.update(bal=(1+x['B']-x['Bneg'])/2,posN=g[g.pos].uid.nunique(),negN=g[~g.pos].uid.nunique(),trials=len(g),stopped=int(g.early.sum()),failed=int(g.avoidable.sum()),llm_calls=g.llm_calls.sum(),back=g.back.sum(),errors=g.errors.sum(),tokens=g.tokens.sum(),llm_s=g.llm_s.sum())
  if r=='full' and m not in cfg['joint']:
   x.update({k:grouped(g,k) for k in 'A recall abstain C Closs bias cover D flat peak false_peak trend trend_coverage'.split()})
   x.update(denied=g.negative.sum(),macro=mf(g,'pred'),unchanged_macro=mf(g,'still'),still_acc=(g.truth==0).mean(),peakN=g[g.flat==0].uid.nunique(),C_trials=g.C.count())
  rows.append(dict(b=b,m=m,rule=r,cam=c,**x))
 return pd.DataFrame(rows)
def summarize(c):
 rows=[]
 for subset in ['all','noD01']:
  for (b,m,r),a in c[(c.cam!='D01')|(subset=='all')].groupby(['b','m','rule']):
   x=a.drop(columns=['b','m','rule','cam']).mean().to_dict()
   for k in ['posN','negN','trials','stopped','failed','llm_calls','back','errors','tokens','llm_s','denied','peakN','C_trials']:
    x[k]=a[k].sum(min_count=1)
   x['failure_per_stop']=x['failed']/x['stopped'] if x['stopped'] else None
   x['failure_per_all']=x['failed']/x['trials']
   x['C_cams']=a.C.count()
   rows.append(dict(scope=subset,b=b,m=m,rule=r,**x))
 return pd.DataFrame(rows)
def selection(c):
 rows=[]
 for b,d in c[(c.rule=='full')&c.m.isin(cfg['priority'])].groupby('b'):
  for cam in sorted(d.cam.unique()):
   train=d[d.cam!=cam].groupby('m').mean(numeric_only=True).loc[cfg['priority']]
   for col in ['A','B','bal','Closs','D']:
    v=train[col]*(-1 if col=='Closs' else 1)
    win=next(x for x in cfg['priority'] if v[x]>=v.max()-1e-10)
    z=d[(d.cam==cam)&(d.m==win)].iloc[0]
    rows.append(dict(b=b,cam=cam,criterion=col,choice=win,score=z[col],**z[['B','Bneg','bal','calls','frames','Closs','D','A']].to_dict()))
 s=pd.DataFrame(rows);save(s,'selection_by_camera')
 save(s.groupby(['b','criterion']).mean(numeric_only=True).reset_index(),'selection')
 return s
def check(c,a,s):
 ref=pd.read_csv(os.environ['CHECK_CSV'],encoding='utf-8-sig')
 results=[]
 for b,scope,m,hit,err,bal,calls,sel,rev in ref.itertuples(index=False,name=None):
  assert rev=='b760919'
  if '留出' in scope:
   v=s[(s.b==b)&(s.criterion==('B' if sel.startswith('阳性') else 'bal'))]
   assert len(v)==6 and all(x.cam+'='+x.choice in sel for x in v.itertuples())
  elif scope.startswith('D'):v=c[(c.b==b)&(c.cam==scope)&(c.m==m)&(c.rule=='full')]
  else:v=a[(a.b==b)&(a.m==m)&(a.rule=='full')&(a.scope==('all' if scope.startswith('6') else 'noD01'))]
  assert len(v)>0
  e=np.abs(v[['B','Bneg','bal','calls']].mean().values*[100,100,100,1]-[hit,err,bal,calls])
  results.append([b,scope,m,*e])
 z=pd.DataFrame(results,columns=['b','scope','m','hit','neg','balanced','calls'])
 z.to_csv(D/'check_diff.csv',index=False)
 print('reference rows',len(z),z.max(numeric_only=True))
 assert len(z)==174 and (z[['hit','neg','balanced']]<=.000051).all().all() and z.calls.max()<=.0051
 save(z.groupby('b').agg(rows=('hit','size'),max_B=('hit','max'),max_false=('neg','max'),max_bal=('balanced','max'),max_calls=('calls','max')).reset_index(),'reference_check')
def paired(c,f):
 rows=[];detail=[]
 def add(metric,x,y,d,b,rule):
  d=d.dropna()
  if not len(d):return
  key=dict(b=b,metric=metric,x=x,y=y,rule=rule)
  for cam,val in d.items():detail.append(dict(**key,cam=cam,delta=val))
  for scope in ['all','noD01']:
   v=d if scope=='all' else d.drop('D01',errors='ignore')
   if not len(v):continue
   z=np.random.default_rng(42).choice(v.values,(5000,len(v))).mean(1)
   direction=-1 if metric in ('Bneg','C','calls','frames','Closs','index_s','abstain','false_peak') else 1
   rows.append(dict(**key,scope=scope,n=len(v),delta=v.mean(),lo=np.quantile(z,.025),hi=np.quantile(z,.975),win=sum(direction*v>1e-8),tie=sum(abs(v)<=1e-8),loss=sum(direction*v< -1e-8)))
 for b,g in c.groupby('b'):
  h=g[g.rule=='full'].set_index(['m','cam']);st=g[g.rule=='stop'].set_index(['m','cam'])
  for x in g.m.unique():
   for y in ['Uadd','L']:
    if x==y:continue
    for metric in ['B','Bneg','bal','calls','frames','index_s','A','recall','abstain','D','peak','false_peak','macro','Closs']:
     add(metric,x,y,h.loc[x][metric]-h.loc[y][metric],b,'full')
    if x not in cfg['joint']:
     z=f[(f.b==b)&(f.rule=='full')&f.m.isin([x,y])].pivot(index=['cam','uid','seed'],columns='m',values='C')
     add('C',x,y,(z[x]-z[y]).dropna().groupby(level=[0,1]).mean().groupby(level=0).mean(),b,'common')
   for metric in ['B','Bneg','bal','calls','frames','k']:
    add(metric,x,x,st.loc[x][metric]-h.loc[x][metric],b,'stop-full')
 save(pd.DataFrame(rows),'paired');save(pd.DataFrame(detail),'paired_cam')
def poolcheck():
 with gzip.open(D/'pathspool.pkl.gz','rb') as f:pool=pickle.load(f)
 with gzip.open(D/'paths20.pkl.gz','rb') as f:base=pickle.load(f)
 log=[]
 for (u,s,m),path in pool.items():
  if m=='Lfirst':assert [r['i'] for r in path]==[r['i'] for r in base[u,s,'L']]
  for z in path:
   if 'candidates' in z:
    assert z['i'] in z['candidates'] and len(set(z['options']))==len(z['candidates'])
    log.append(dict(method=m,n=len(z['candidates']),picked_L=z['i']==z['options'][2]))
 save(pd.DataFrame(log).groupby('method').agg(decisions=('n','size'),mean_n=('n','mean'),L_fraction=('picked_L','mean')).reset_index(),'pool_check')
def main():
 f=data();c=camera(f);a=summarize(c)
 save(c,'by_camera');save(a,'results')
 s=selection(c);check(c,a,s);paired(c,f);poolcheck()
 t=f[(f.rule=='full')&~f.m.isin(cfg['joint'])].copy()
 t['all_answered']=t.groupby(['b','uid','seed']).C.transform('count')==7
 z=t[t.all_answered].groupby(['b','m','cam','uid']).C.mean().groupby(level=[0,1,2]).mean()
 save(z.groupby(level=[0,1]).agg(['mean','count']).join(t[t.all_answered].groupby(['b','m']).size().rename('trials')).reset_index(),'common')
 save(t.groupby(['b','m','cam','q'])[['C','bias','cover','B','Bneg','calls']].mean().reset_index(),'class_camera')
 print('checks passed')
if __name__=='__main__':main()
