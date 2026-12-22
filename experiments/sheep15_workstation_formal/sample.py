from vision import *
sys.path.insert(0,str(H.parent/'sheep15_laptop'))
from choose import *
from masked import grid
conf=json.loads((H/'protocol.json').read_text())
cams=conf['cameras'];cats=conf['classes']
bad='D15_20260912184209'
def valid(v):
 ok=np.ones(120,bool)
 if v==bad:ok[90:92]=False
 return ok
def events(v,q):
 key=videos[v+'.mp4']['id']
 return [(e['start'],e['end']) for e in project['events'] if e['video']==key and e['class']==q and not(v==bad and e['start']<460 and e['end']>450)]
def score(v,q,arrays):
 g,l,c=[a.copy().astype(float) for a in arrays];ok=valid(v)
 for a in g,l,c:a[~ok]=np.nan
 G,L,C=[norm(a[ok]) for a in (g,l,c)]
 r=norm(residual(G,L)[0]);s=np.zeros(120);s[ok]=fuse(np.column_stack([C,1-G if q=='resting' else G,r]),'critic')[0]
 return s,(c,g,l)
idx=np.arange(120);kernel=np.maximum(0,1-abs(idx[:,None]-idx)/3)
def select(v,s,k,kg,method,seed=42):
 ok=valid(v);ids=grid(kg,ok);rng=np.random.default_rng(seed)
 hi,lo=np.quantile(s[ok],[.9,.6]);used=~ok;used[ids]=True
 local=np.zeros(120,bool);best=kernel[:,ids].max(1) if ids else np.zeros(120)
 candidates=set(ids)
 while len(ids)<k:
  near=np.r_[False,local[:-1]]|np.r_[local[1:],False]
  cand=~used&((s>=hi)|(near&(s>=lo)))
  avail=np.flatnonzero(cand if cand.any() else ~used);candidates.update(avail)
  val=(np.maximum(kernel[:,avail]-best[:,None],0)*s[:,None]).sum(0) if method=='sub' else s[avail]
  j=int(rng.choice(avail) if method=='random' else avail[val.argmax()])
  ids.append(j);used[j]=local[j]=True;best=np.maximum(best,kernel[:,j])
 return ids,sorted(candidates)
def secs(a,b,ids):
 return sum(max(0,min(b,5*i+5)-max(a,5*i)) for i in ids)
def arrays(v):
 with np.load(L/(v+'.npz')) as z:return z['G'],z['L'],z['clip']
def main(old=False):
 rows=[];test=pd.read_csv(O/'cheap_scores.csv')
 for v,x in test.groupby('video'):
  assert x.window.tolist()==list(range(120))
  if not old:G,B,T=arrays(v)
  for j,q in enumerate(tasks):
   s,args=score(v,q,(x.G.values,x.L.values,x[q].values) if old else (G,B,T[:,j]))
   for k in conf['K']:
    for m in methods:
     tr,n,*_=pick(m,k,q,*args);ids=[int(a[0]) for a in tr]
     key=dict(video=v,camera=v[:3],task=q,k=k)
     if m=='TES-V2':base=n
     if m.startswith('TES'):
      expected,pool=select(v,s,k,n,'sub' if m=='TES-V2' else 'top')
      assert expected==ids
     else:pool=ids if m=='Uniform' else np.flatnonzero(valid(v)).tolist()
     rows.append(dict(**key,method=m,kg=n,ids=ids,pool=pool,seed=0))
    if old:continue
    for r in conf['ratios'][:-2]+['dynamic']:
     n=base if r=='dynamic' else int(k*r+.5)
     for m in ['sub','top','random']:
      if r=='dynamic' and m!='random':continue
      for seed in conf['seeds'] if m=='random' else [0]:
       ids,pool=select(v,s,k,n,m,seed)
       rows.append(dict(**key,method=f'{m}_{r}',kg=n,ids=ids,pool=pool,seed=seed))
 for row in rows:
  assert len(set(row['ids']))==row['k'] and valid(row['video'])[row['ids']].all()
 pd.DataFrame(rows).to_csv(L/('migration.csv' if old else 'plans.csv'),index=False)
 mounts=[]
 for row in rows:
  v,q,ids,n=row['video'],row['task'],row['ids'],row['kg']
  gt=events(v,q);du=np.array([b-a for a,b in gt]);cov=np.array([secs(a,b,ids) for a,b in gt])/du
  seedhits=sum(secs(a,b,ids[:n])>0 for a,b in gt)
  if q=='mounting':
   for a,b in gt:mounts.append(dict(**{k:y for k,y in row.items() if k not in ('ids','pool')},start=a,end=b,candidate_s=secs(a,b,row['pool']),observed_s=secs(a,b,ids)))
  row.update(events=len(gt),hit=sum(cov>0),short=sum(du<=5),short_hit=sum((du<=5)&(cov>0)),coverage=cov.sum(),p10=sum(cov>=.1),p30=sum(cov>=.3),p50=sum(cov>=.5),candidate=sum(secs(a,b,row['pool'])>0 for a,b in gt),added=sum(cov>0)-seedhits,extras=len(ids)-n,adjacent=sum(np.diff(sorted(ids))==1),supported=q in cats)
  row.pop('pool')
 d=pd.DataFrame(rows);cols='events hit short short_hit coverage p10 p30 p50 candidate added extras adjacent kg'.split()
 def agg(z,group):
  a=z.groupby(['k','method','seed']+group)[cols].sum().reset_index()
  return a.assign(recall=a.hit/a.events,short_recall=a.short_hit/a.short,gain=a.added/a.extras)
 print(agg(d,[]).query('k==24 and method in @methods')[['method','events','hit']])
 if old:return
 d.to_csv(H/'sampling.csv',index=False);pd.DataFrame(mounts).to_csv(H/'mounting_cases.csv',index=False)
 for z,n in [(d,'ratio_ablation'),(d[d.supported],'supported'),(d[d.video!=bad],'intact')]:agg(z,[]).to_csv(H/(n+'.csv'),index=False)
 for col in ['camera','task']:agg(d,[col]).to_csv(H/('sampling_'+col+'.csv'),index=False)
 folds=[]
 for i,cam in enumerate(cams):
  va=cams[(i+1)%6];z=d[(d.camera==va)&d.supported]
  opts=['TES-V2','Uniform']+['sub_'+str(r) for r in conf['ratios'][:-2]]
  def metric(m):
   a=z[z.method==m].groupby('task')[cols].sum()
   return ((a.hit/a.events).mean(),(a.short_hit/a.short).fillna(0).mean(),-abs(a.kg.sum()-z[z.method=='TES-V2'].kg.sum()))
  method=max(opts,key=metric) if z.events.sum() else opts[0]
  folds.append(dict(test=cam,val=va,train=' '.join(sorted(set(cams)-{cam,va})),method=method))
 pd.DataFrame(folds).to_csv(H/'folds.csv',index=False)
if __name__=='__main__':main('old' in sys.argv)
