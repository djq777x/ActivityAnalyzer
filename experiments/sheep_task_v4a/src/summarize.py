from reference import *
from itertools import combinations
def load4(name):
 return pd.concat([pd.read_csv(D/f'{name}{b}.csv.gz') for b in cfg['percent']],ignore_index=True)
def agg(d,keys,cols):
 a=d.groupby(keys+['cam','uid'])[cols].mean().reset_index()
 c=a.groupby(keys+['cam'])[cols].mean()
 return c,c.groupby(level=keys).mean()
def interval(a):
 a=a.dropna().values
 if not len(a):return [np.nan]*3
 r=np.random.default_rng(42).choice(a,(5000,len(a))).mean(axis=1)
 return [a.mean(),*np.quantile(r,[.025,.975])]
def pairs(d,design):
 rows=[];detail=[]
 for b,g in d.groupby('b'):
  methods=cfg['methods']
  for v in ['A','B','C','D','peak','trend','Closs','cover','bias','seconds','frames','calls']:
   t=g.pivot(index=['cam','uid','seed'],columns='m',values=v).astype(float)
   for x,y in ([('Select',m) for m in methods] if design else [(m,'Uadd') for m in methods if m!='Uadd']+[(x,y) for x,y in combinations(['L','P','Tadd'],2)]+[('T','U')]):
    if design and v not in ['A','B','C','D','Closs']:continue
    diff=(t[x]-t[y]).dropna()
    u=diff.groupby(level=['cam','uid']).mean();a=u.groupby(level='cam').mean()
    est,lo,hi=interval(a);tag=dict(b=b,metric=v,x=x,y=y)
    rows.append(dict(**tag,delta=est,lo=lo,hi=hi,cameras=len(a),groups=len(u),positive=(a>eps).sum(),negative=(a< -eps).sum(),equal=(a.abs()<=eps).sum()))
    detail.extend(dict(**tag,cam=cam,diff=value) for cam,value in a.items())
 for data,name in [(rows,'paired'),(detail,'camera_diff')]:save(pd.DataFrame(data),('choice_' if design else '')+name)
def main():
 d=load4('fixed')
 d['no_answer']=1-d.answered
 d['cover']=d.cover.astype(float)
 cols=[c for c in d.columns if c not in ['uid','cam','q','seed','m','b','direction']]
 cam,a=agg(d,['b','m'],cols)
 cam['F1']=2*cam.tp/(2*cam.tp+cam.fp+cam.miss)
 a['F1']=cam.F1.groupby(level=['b','m']).mean()
 cam['answered_F1']=2*cam.tp/(2*cam.tp+cam.fp+cam.fn)
 a['answered_F1']=cam.answered_F1.groupby(level=['b','m']).mean()
 save(cam.reset_index(),'by_camera')
 for name,key in [('by_class','q'),('trend_class','direction')]:
  _,z=agg(d,['b','m',key],cols)
  save(z.join(d.groupby(['b','m',key]).uid.nunique().rename('groups')).reset_index(),name)
 n=d.groupby(['b','m'])
 a=a.join(n.uid.nunique().rename('groups')).join(n.size().rename('trials'))
 for key in ['peak','false_peak','C','A','B','offset','answer_acc','false_no','false_yes']:
  a[key+'_trials']=n[key].count();a[key+'_cams']=cam[key].groupby(level=['b','m']).count()
 save(a.reset_index(),'comparison')
 pairs(d,False)
 # Compare signed biases on identical answerable seed-query pairs.
 t=d.merge(load4('initial')[['uid','b','seed','begin','start_mae','start_coverage']],on=['uid','b','seed'])
 t['bias_change']=t.bias-t.begin;t['mae_change']=t.C-t.start_mae
 common=t.groupby(['uid','seed','b']).C.transform('count')==7
 for name,z in [('common',t[common]),('with_initial',t[t.C.notna()&t.begin.notna()]),('start',t)]:
  _,s=agg(z,['b','m'],['begin','start_mae','bias','C','bias_change','mae_change','start_coverage','cover'])
  save(s.join(z.groupby(['b','m']).size().rename('trials')).reset_index(),name)
 f=load4('first');_,s=agg(f,['b','m','n'],['found']);save(s.reset_index(),'cumulative')
 stops=load4('stop')
 for name,x in [('all',stops),('calibrated',stops[stops.enabled])]:
  x=x.copy();x['under_early']=x.avoidable.where(x.early)
  x['worse_early']=x.harm.where(x.early)
  _,s=agg(x,['b','m','task'],['enabled','early','saved','loss','full','extra','harm','avoidable','delta_pp','under_early','worse_early'])
  g=x.groupby(['b','m','task'])
  save(s.join(g.agg(total=('uid','size'),early_n=('early','sum'),worse_n=('harm','sum'),avoidable_n=('avoidable','sum'),groups=('uid','nunique'),cams=('cam','nunique'))).reset_index(),'stop_'+name)
 inp,_=read('inputs');choices=[];choice=[]
 for (b,cam),test in d.groupby(['b','cam']):
  val=inp[test.uid.iloc[0]]['val'];dev=d[(d.cam==val)&(d.b==b)]
  out=test[test.m=='Uadd'].copy()
  for task,col in zip('ABCD',['A','B','Closs','D']):
   x=dev.groupby('m')[col].mean()
   if col!='Closs':x=1-x
   priority=['Uadd','Tadd','L','P','U','T','V3U']
   m=next((m for m in priority if x[m]<=x.min()+eps),'Uadd')
   choices.append(dict(b=b,cam=cam,val=val,task=task,chosen=m,loss=x[m]))
   for k in ([col,'C'] if task=='C' else [col]):
    out[k]=test[test.m==m].set_index(['uid','seed'])[k].reindex(pd.MultiIndex.from_frame(out[['uid','seed']])).values
  out['m']='Select';choice.append(out)
 ch=pd.concat(choice);save(pd.DataFrame(choices),'validation_selection')
 pairs(pd.concat([ch,d]),True)
 _,s=agg(ch,['b','m'],['A','B','Closs','C','D']);save(s.reset_index(),'selected')
 # Identical groups for preferences. Ties never count as evidence of reversal.
 r=[];detail=[]
 for b,z in d[d.positive].groupby('b'):
  for x,y in combinations(['L','P','Uadd','Tadd'],2):
   t=z[z.m==x].set_index(['cam','uid','seed'])[['B','C','D']]-z[z.m==y].set_index(['cam','uid','seed'])[['B','C','D']]
   for j in ['C','D']:
    v=t[['B',j]].dropna().groupby(level=['cam','uid']).mean()
    for (cam,uid),a in v.iterrows():
     pref=a[j]*(-1 if j=='C' else 1)
     detail.append(dict(b=b,x=x,y=y,j=j,cam=cam,uid=uid,B=a.B,other=pref,outcome='opposite' if pref*a.B< -eps else 'same' if pref*a.B>eps else 'tie'))
 a=pd.DataFrame(detail);a.to_csv(D/'preferences.csv',index=False)
 save(a.groupby(['b','x','y','j','outcome']).size().unstack(fill_value=0).reset_index(),'preferences')
 cases=a[(a.b==20)&(a.x=='L')&(a.y=='Uadd')].sort_values(['j','cam','uid']).groupby(['j','outcome']).head(1)
 cases.to_csv(D/'cases.csv',index=False)
 d[(d.B==0)|(d.D==0)|(d.fp==1)|d.C.isna()].to_csv(D/'failures.csv.gz',index=False)
 # State dependence: two seeds for same question with disjoint optimal actions
 import ast
 p=load4('pools');s=[]
 for keys,g in p[p.pool=='all'].groupby(['b','mode','task']):
  flags=[]
  for uid,z in g.groupby('uid'):
   sets=[set(ast.literal_eval(a)) for a in z.opt]
   flags.append(any(not (x&y) for x,y in combinations(sets,2)))
  s.append(dict(b=keys[0],mode=keys[1],task=keys[2],groups=len(flags),disjoint_seeds=sum(flags)))
 save(pd.DataFrame(s),'state_changes')
 print('summary done',len(d))
if __name__=='__main__':main()
