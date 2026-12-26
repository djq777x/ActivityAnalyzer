"""Only low cost priors and revealed evidence enter the policy."""
from pathlib import Path
import json,random,sys,pickle,math,time
import numpy as np
D=Path('private')
cfg=json.loads(Path('locked.json').read_text())
eps=1e-8
def read(name):return pickle.loads((D/(name+'.pkl')).read_bytes())
def write(name,v):(D/(name+'.pkl')).write_bytes(pickle.dumps(v))
def peaks(x):
 if None in x:return None
 if max(x)-min(x)<.10-eps:return ()
 return tuple(j for j,z in enumerate(x) if z>=max(x)-eps)
def trend(a,b):
 if a is None or b is None:return None
 return 0 if abs(a-b)<.10-eps else (1 if b>a else -1)
def length(parts,l,r):
 return sum(max(0,min(r,b)-max(a,l)) for a,b in parts if b>l and a<r)
def stretch(atom,runs):
 l,r,c=atom
 x,y=next((x,y) for x,y in runs if x<=l+eps and r<=y+eps)
 left=max(x,min(l,y-5))
 return (left,min(y,left+5),c)
def best(atoms):
 return max(atoms,key=lambda z:(z[2],-z[0],-z[1]),default=())
def view(seen,rule,details=False):
 # Reimplement V3 rebuild including hysteresis; split envelope on every hole.
 _,gap,hyst=rule
 atoms=[z for v in seen.values() for z in v[0]]
 env=[];runs=[];kept=[]
 for l,r,c in sorted(atoms,key=lambda z:(z[0],-z[2])):
  join=env and l-env[-1][1]<=gap+1e-7 and all(x in seen for x in range(int(env[-1][1]//5),int(l//5)))
  if hyst and c<(.45 if join else .70):continue
  kept.append((l,r,c))
  if join:env[-1]=(env[-1][0],max(env[-1][1],r))
  else:env.append((l,r))
  if runs and l<=runs[-1][1]+eps:runs[-1]=(runs[-1][0],max(runs[-1][1],r))
  else:runs.append((l,r))
 top=best(kept);clip=stretch(top,runs) if top else ()
 n=[0]*5;half=[0,0]
 for i,data in seen.items():
  if data[1]:n[i//24]+=5;half[i//60]+=5
 bins=[length(runs,i*120,(i+1)*120)/k if k else None for i,k in enumerate(n)]
 halves=[length(runs,i*300,(i+1)*300)/k if k else None for i,k in enumerate(half)]
 z=dict(ret=clip,old=best(atoms),bins=bins,seconds=n,occ=sum(bins)/5 if None not in bins else None,peak=peaks(bins),trend=trend(*halves),
   yes=True if clip else False if sum(n)==600 else None,frames=sum(r[2] for r in seen.values()),calls=sum(r[3] for r in seen.values()))
 if details:z.update(runs=runs,env=env,kept=kept)
 return z
def stratify(ok,k,rng,start=()):
 left=sorted(set(ok)-set(start));h=list(start);out=[]
 while len(h)<k:
  if not left:break
  ns=[sum(j//24==b for j in h) for b in range(5)]
  avail=sorted({j//24 for j in left})
  bs=[b for b in avail if ns[b]==min(ns[a] for a in avail)]
  b=rng.choice(bs);u=[i for i in left if i//24==b];i=rng.choice(u)
  out.append((i,1/(len(bs)*len(u)),'strata'));left.remove(i);h.append(i)
 return out
def tes(d,h,u,ker):
 best0=ker[:,list(h)].max(1)
 gains=(np.maximum(ker[:,u]-best0[:,None],0)*d['score'][:,None]).sum(0)
 return [u[i] for i in np.argsort(-gains,kind='stable')]
def choose(m,d,seen,rng,ker):
 u=sorted(set(d['ok'])-set(seen));assert u
 if m=='Tadd':return tes(d,seen,u,ker)[0],1,'tes'
 if m=='L':
  w=[]
  for i,r in seen.items():
   for a,b,c in r[0]:
    for j,edge in [(i-1,a<=5*i+.1),(i+1,b>=5*i+4.9)]:
     if j in u:w.append((c+.5*(abs(c-.70)<=.1+eps)+edge,-j))
  if w:return -max(w)[1],1,'edge'
  return tes(d,seen,u,ker)[0],1,'fallback'
 assert m=='P'
 v=view(seen,d['rule'],True);leader=max((x or 0) for x in v['bins'])
 def priority(b):
  a=[length(v['runs'],i*5,i*5+5)/5 for i in seen if i//24==b and seen[i][1]]
  return (-len(a),float(np.var(a))+.01/(.01+abs(leader-np.mean(a))) if a else 0,-b)
 b=max({i//24 for i in u},key=priority);w=[i for i in u if i//24==b]
 return rng.choice(w),1/len(w),'recheck'
def initnum(k):return min(k,max(5,k//2))
def plan(d,m,b,seed,ker,ask):
 rng=random.Random(seed);k=len(d['ok'])*b//100;n=initnum(k)
 initial=stratify(d['ok'],n,rng)
 if m in ('V3U','T'):plan0=[(i,1,m) for i in d['orders'][b][m]]
 elif m=='U':plan0=stratify(d['ok'],k,random.Random(seed+10000))
 elif m=='Uadd':plan0=initial+stratify(d['ok'],k,random.Random(seed+20000),[x[0] for x in initial])
 else:plan0=initial
 h={};path=[]
 for j in range(k):
  i,pr,why=plan0[j] if j<len(plan0) else choose(m,d,h,rng,ker)
  assert i not in h and i in d['ok']
  h[i]=ask(i)
  z=view(h,d['rule'])
  path.append(dict(i=i,p=pr,why=why,**z))
 assert len(h)==k
 return path
def run(b):
 inputs,ker=read('inputs');bank=read('observed');paths={};started=time.perf_counter()
 for uid,d in inputs.items():
  for seed in cfg['seeds']:
   for m in cfg['methods']:
    paths[uid,seed,m]=plan(d,m,b,seed,ker,bank[uid].__getitem__)
   n=initnum(len(paths[uid,seed,'L']))
   assert len({tuple(r['i'] for r in paths[uid,seed,m][:n]) for m in cfg['methods'][3:]})==1
 write('paths%d'%b,paths)
 print('policy',b,len(paths),round(time.perf_counter()-started,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
