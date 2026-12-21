from predict import *
from collections import defaultdict
rules={'S0':'','S1':'N','S2':'R','S3':'I','S4':'G','S5':'RI','S6':'RG','S7':'RIG','legacy':'PC','positive':''}
grid=dict(R=[.01,.05,.1,.2,.4],I=[.001,.01,.05,.1,.2],G=[0,.002,.01,.05,.1],N=[1,2,3],P=C['lambda_candidates'],C=C['soft_risk_limits'])
def values(z,a):
 stale=0;rows=[]
 for j,m in enumerate(a):
  if j:stale=stale+1 if z[j]['tp']+z[j]['fp']<=z[j-1]['tp']+z[j-1]['fp'] else 0
  rows.append([m['R'],m['I'],max(m['G']),stale,z[j]['positive']])
 return rows
def decide(rule,t,x,q):
 r,i,g,n,p=x
 if rule=='S0':return False
 if rule=='positive':return q=='existence' and p
 if rule=='legacy':return r<=min(C['error_limits'][q],t['C']) or min(i,g)<=t['P']
 return all((n>=t[k] if k=='N' else dict(R=r,I=i,G=g)[k]<=t[k]) for k in rules[rule])
def search(data,mode,w):
 rows=[];best={}
 for scope in ['unified']+tasks:
  d=[(k,z,a) for k,z,a in data if k['part']=='validation' and k['weight']==w and (scope=='unified' or k['task']==scope)]
  L=max(len(z) for _,z,a in d);N=len(d)
  X=np.full((N,L,5),np.inf);loss=np.zeros((N,L));frac=loss.copy();used=loss.copy();end=[];cap=[]
  for j,(k,z,a) in enumerate(d):
   if a:X[j,:len(a)]=values(z,a)
   for l,u in enumerate(z):loss[j,l]=u['loss'];frac[j,l]=u['fraction'];used[j,l]=u['used']
   end.append(len(a));cap.append(C['error_limits'][k['task']])
  idx=np.arange(N);r,i,g,n,p=X.transpose(2,0,1);base=loss[idx,end].mean()
  for rule,letters in rules.items():
   if mode=='mask' and rule!='S7' or rule=='positive':continue
   candidates=[]
   for v in itertools.product(*(grid[l] for l in letters)):
    t=dict(zip(letters,v));ok=np.ones_like(r,dtype=bool)
    if rule=='legacy':ok=(r<=np.minimum(cap,t['C'])[:,None])|(np.minimum(i,g)<=t['P'])
    elif rule=='S0':ok[:]=False
    else:
     for l in letters:ok&=n>=t[l] if l=='N' else dict(R=r,I=i,G=g)[l]<=t[l]
    ok[idx,end]=True;j=ok.argmax(1)
    u=loss[idx,j].mean();cost=frac[idx,j].mean()
    row=dict(mode=mode,weight=w,scope=scope,rule=rule,**t,loss=u,cost=cost,delta=u-base)
    rows.append(row);candidates.append((cost,u,t,row,used[idx,j].mean()))
   for tol in [.01,.03,.05]:
    feasible=[a for a in candidates if a[1]<=base+tol+1e-10]
    if rule=='legacy':
     feasible=[a for a in candidates if a[1]<=min(b[1] for b in candidates)+C['quality_tolerance']]
     feasible.sort(key=lambda a:(a[4],a[1]))
    else:feasible.sort(key=lambda a:a[:2])
    if feasible:
     c,u,t,row,_=feasible[0];row[str(tol)]=1;best[scope,rule,tol]=t
 return rows,best
def success(u,q):
 return u['F10']>=.9 if q=='location' else u['loss']==0
def result(k,z,a,j,rule,t):
 u=z[j];q=k['task'];early=j<len(a);good=[success(y,q) for y in z];ok=good[j]
 stable=1+max([-1]+[i for i,b in enumerate(good) if not b])
 safe=early and a[j]['R']<=t.get('R',.1) and bool(u['positive'])
 if rule=='positive':safe=early
 low=early and not safe
 return dict(**k,rule=rule,used=u['used'],frac=u['fraction'],start=z[0]['used'],maxK=z[-1]['used'],fixed=z[-1]['fraction'],rounds=j,loss=u['loss'],delta=u['loss']-z[-1]['loss'],tsr=ok,early=early,safe=safe,limited=low,budget_end=not early,wrong=early and not ok,fixable=early and not ok and any(good[j+1:]),better=early and not ok and min(y['loss'] for y in z[j:])<u['loss'],refuse=low or (q=='existence' and not u['positive']),never=not any(good),unstable=stable==len(z),redundant=max(0,j-stable) if stable<len(z) else np.nan,regret=np.mean([m['regret'] for m in a[:j]]) if j else np.nan,stop_R=a[j]['R'] if early else np.nan,le1=u['AE']<=1,loc80=u['F10']>=.8,loc100=u['F10']>=1,TP=u['truth']*u['positive'],steps=','.join(str(v) for v in u['windows']),**{l:u[l] for l in ['truth','positive','F10','F30','F50','AE','sq','exact_cancel','cancel']})
def main():
 searchrows=[];rows=[];trace=[];opts={};checks=0;env=dataset();nn=nets('normal')
 for mode in ['normal','mask','shuffle']:
  data=load(mode)
  for w in [0.,.5]:
   if mode!='shuffle':
    a,opts[mode,w]=search(data,mode,w);searchrows+=a
  for k,z,a in data:
   if k['part']!='test':continue
   w=k['weight'];q=k['task'];vals=values(z,a)
   if mode=='normal':
    for j,m in enumerate(a):trace.append(dict(**k,step=j,seen=z[j]['windows'],R=m['R'],I=m['I'],G=max(m['G']),pool=m['pool'],scores=m['G'],gains=m['gains'],window=m['window'],action=m['action'],loss=m['before'],regret=m['regret']))
   for rule in (rules if mode=='normal' else ['S0','S7']):
    if rule=='positive' and q!='existence':continue
    for scope in (['unified'] if rule in ['S0','positive','legacy'] else ['unified',q]):
     for tol in ([.03] if rule in ['S0','positive','legacy'] or mode!='normal' else [.01,.03,.05]):
      t={} if rule in ['positive','S0'] else opts['normal' if mode=='shuffle' else mode,w].get((scope,rule,tol))
      if t is None:continue
      j=next((j for j,x in enumerate(vals) if decide(rule,t,x,q)),len(a))
      if mode=='normal' and k['seed']==42 and tol==.03 and scope=='unified' and a:
       v,c=k['video'],k['target'];e=env[v,c];obs=sensor(truth(v,c),e.d);h=initial(e,z[0]['used'],obs);stale=0
       for l in range(len(a)):
        s=e.state(h);pool=e.pool(s,l+1,len(a));(r,i),g=select(e,s,q,z[-1]['used'],pool,nn[w,42])
        if decide(rule,t,[r,i,max(g),stale,bool(s['parts'])],q):break
        h=reveal(h,pool[np.argmax(g)],obs);stale=stale+1 if len(observed(h))<=len(s['parts']) else 0
       assert [p[0] for p in h]==z[j]['windows'];checks+=1
      rows.append(dict(scope='shared' if scope=='unified' else 'task',tol=tol,**result(k,z,a,j,rule,t)))
 save(pd.DataFrame(searchrows),'threshold_search');save(pd.DataFrame(trace),'decision_trajectories')
 pd.DataFrame(rows).to_pickle(out/'stops')
 print(tag,len(rows),checks)
if __name__=='__main__':main()
