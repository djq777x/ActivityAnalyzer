import sys
from pathlib import Path
# Spawn inherits the agent search path, which also contains a vision package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn_sheep import *
import pickle,gzip
from collections import defaultdict
rules={'S0':'','S1':'N','S2':'R','S3':'I','S4':'G','S5':'RI','S6':'RG','S7':'RIG'}
grid_values={**conf,'N':[1,2,3]}
def trigger(vals,t):
 return all(vals[a]>=b if a=='N' else vals[a]<=b for a,b in t.items()) if t else False
def walk(e,k,j,mode,net,tes=True,threshold=None):
 h=tuple(e.init(k//2,mode));trace=[];prev=0;n=0
 while len(h)<k:
  p,c=e.view(h);n=n+1 if trace and len(p)<=prev else 0;prev=len(p)
  m=e.pool(h,tes);(r,i),g=predict(net,e,h,k,j,m)
  d=dict(R=r,I=i,G=float(max(g)),N=n,confidence=c,nobs=len(p),pool=m,values=g.tolist(),action=m[int(g.argmax())])
  trace.append(d)
  if threshold and trigger(d,threshold):break
  h+=(d['action'],)
 return h,trace
def stitch(p,h,limit):
 a=[]
 for l,r in p:
  if a and 0<l-a[-1][1]<=limit and not any(i*5<l and i*5+5>a[-1][1] for i in h):a[-1]=(a[-1][0],r)
  else:a.append((l,r))
 return tuple(a)
def sequence(e,t,k,j,mode,net,tes,diagnose):
 h,tr=walk(e,k,j,mode,net,tes);out=[]
 for i in range(len(tr)+1):
  ids=h[:k//2+i];p,c=e.view(ids);z=assess(p,t,j)
  for limit in [5,10]:z['bridge'+str(limit)]=assess(stitch(p,ids,limit),t,j)['loss']
  out.append(z)
  if i<len(tr) and diagnose:
   m=e.pool(ids,tes);assert m==tr[i]['pool']
   if i==0 or i==len(tr)-1:
    R,I,Y=tree(e,ids,k,t,tes);tr[i]['trueI']=I[j];y=Y[:,j]
   else:y=np.array([z['loss']-losses(e.view(ids+(u,))[0],t)[j] for u in m])
   tr[i].update(trueR=z['loss'],trueG=y.tolist(),regret=max(y)-y[m.index(tr[i]['action'])])
 return h,tr,out
def tune(paths,rule,scope,tol):
 data=[p for key,p in paths if scope=='all' or key['task']==scope]
 letters=rules[rule];n=len(data);x=np.full((n,25,4),np.inf);loss=np.zeros((n,25));end=[];ii=np.arange(n)
 for j,(h,a,b) in enumerate(data):
  end.append(len(a));loss[j,:len(b)]=[d['loss'] for d in b]
  x[j,:len(a)]=[[d[l] for l in 'RIGN'] for d in a]
 base=loss[ii,end].mean();choices=[]
 for vals in itertools.product(*(grid_values[l] for l in letters)):
  t=dict(zip(letters,vals));ok=np.ones((n,25),bool)
  for l,v in t.items():
   y=x[:,:,'RIGN'.index(l)];ok&=y>=v if l=='N' else y<=v
  ok[ii,end]=True;ix=ok.argmax(1);delta=loss[ii,ix].mean()-base
  if delta<=tol+1e-9:choices.append((ix.mean(),delta,t))
 return min(choices,key=lambda a:a[:2])[2] if choices else {}
def make(f,seed,var,mode,tes):
 net=load_net(f.test,seed,var)
 def gather(cam):
  rows=[]
  for v in sorted(videos):
   if v[:3]!=cam:continue
   for e,t in envs(v[:-4]):
    for k,j in itertools.product(conf['K'],range(3)):
     key=dict(test=f.test,seed=seed,variant=var,init=mode,tes=tes,video=e.v,target=e.q,k=k,task=jobs[j])
     p=sequence(e,t,k,j,mode,net,tes,cam==f.test and var=='A2' and tes and mode=='TES')
     rows.append((key,p))
  return rows
 va=gather(f.val)
 configs={};main=var=='A2' and tes and mode=='TES'
 for r in (list(rules)[1:] if main else ['S7'] if var=='A2' else ['S4'] if var in ('A1','P6') else ['S5']):
  for scope,tol in itertools.product(['all']+jobs if main else ['all'],[.01,.03,.05] if main else [.03]):
   configs[r,scope,tol]=tune(va,r,scope,tol)
 bridge=min(['loss','bridge5','bridge10'],key=lambda col:np.mean([p[-1][-1][col] for key,p in va]))
 test=gather(f.test);results=[]
 for key,(h,a,b) in test:
  end=len(a)
  def record(rule,scope,tol,idx,t):
   x=b[idx];early=idx<end;row=a[idx] if early else {}
   why='budget' if not early else 'positive' if row['confidence']>=.8 and key['task']=='existence' else 'risk' if row['R']<=t.get('R',.1) and x['pred'] else 'limited' if rule in ('S3','S4','S5','S6','S7') else 'insufficient'
   results.append(dict(**key,rule=rule,scope=scope,tol=tol,used=end+idx,early=early,first=idx==0,why=why,refuse=why in ('limited','insufficient') or (key['task']=='existence' and not x['pred']),extra=early and b[-1]['success'] and not x['success'],rescued=early and not b[-1]['success'] and x['success'],both_wrong=not b[-1]['success'] and not x['success'],delta=x['loss']-b[-1]['loss'],conservative_loss=x[bridge],**x))
  record('S0','all',.03,end,{})
  if var=='A2':record('Half','all',.03,0,{})
  for (rule,scope,tol),t in configs.items():
   if scope not in ('all',key['task']):continue
   j=next((i for i,r in enumerate(a) if trigger(r,t)),end)
   record(rule,scope,tol,j,t)
   if rule=='S7' and scope=='all' and tol==.03:
    guard=next((i for i,r in enumerate(a) if trigger(r,t) and (r['confidence']>=.8 if r['nobs'] else i>=end/2)),end)
    record('guard','all',.03,guard,t)
    if main:
     for i,r in enumerate(a):r['before_stop']=i<j
 return results,configs,test,bridge
def simple():
 rows=[]
 for v in sorted(videos):
  for e,t in envs(v[:-4]):
   for k,mode in itertools.product(conf['K'],['TES','Uniform']):
    h=tuple(e.init(k//2,mode))
    while len(h)<k:h+=(e.pool(h,False)[0],)
    for j in range(3):
     for n in [k//2,k]:rows.append(dict(video=e.v,task=jobs[j],target=e.q,k=k,init=mode,rule='Half' if n<k else 'simple',used=n,**assess(e.view(h[:n])[0],t,j)))
    if mode=='Uniform':
     u=e.init(k,mode);n=next((i for i in range(1,k+1) if e.view(u[:i])[1]>=.8),k)
     rows.append(dict(video=e.v,task=jobs[0],target=e.q,k=k,init=mode,rule='positive',used=n,**assess(e.view(u[:n])[0],t,0)))
 pd.DataFrame(rows).to_csv(H/'simple.csv',index=False)
def execute(f,seed):
 for var,mode,tes in [('A2','TES',True),('A2','Uniform',True),('A2','TES',False),('A1','TES',True),('P6','TES',True),('A5','TES',True)]:
  name=f'{f.test}_{seed}_{var}_{mode}_{tes}'
  file=L/(name+'.gz')
  if file.exists():continue
  data=make(f,seed,var,mode,tes)
  with gzip.open(file.with_suffix('.tmp'),'wb') as z:pickle.dump(data,z)
  file.with_suffix('.tmp').replace(file);print(name,flush=True)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=3) as ex:
  from types import SimpleNamespace
  futures=[ex.submit(execute,SimpleNamespace(**f),s) for f in pd.read_csv(H/'folds.csv').to_dict('records') for s in conf['seeds']]
  for future in futures:future.result()
 simple()
