from base import *
rng=random.Random(42)
g=gold();items=[]
def pick(x,t,method):
 v=x['v'];i=x['i'];ix=len(items)+1
 n=f'{v[:3]}-{ix:02d}';start=(i-1)*5 if v.startswith('D16') else 5*i
 items.append(dict(code=n,kind=t,method=method,start=start,end=min(600,(i+2)*5 if v.startswith('D16') else 5*i+5),**x))
def enrich(v,i):
 z=atoms(v,i)
 return dict(v=v,**(max(z,key=lambda x:x['c']) if z else dict(i=i,q='',id=None,a=i*5,b=i*5+5,c=None)))
a=pd.read_csv(R.parent.parent/'experiments/sheep_v4a_real/summary/audit.csv')
def sample(cam,cause,n,t):
 ls=[]
 for v in vids():
  if not v.startswith(cam):continue
  for i in range(120):
   s=read(v,i);r=s['runtime']
   w='OK' if s['preds'] else 'A' if not r['tracker_calls'] else 'B' if not r['rows'] else 'C' if r['rows']<6 else 'D'
   if w==cause or cause=='empty' and w!='OK':ls.append((v,i))
 rng.shuffle(ls);chosen=[]
 while ls and len(chosen)<n:
  v,i=max(ls,key=lambda m:min([abs(m[1]-j) for f,j in chosen if f==m[0]]+[200]))
  ls.remove((v,i));chosen.append((v,i))
  pick(enrich(v,i),t,'spread')
for t in ['A','B','C','D','OK']:sample('D01',t,5,t)
for v in [v for v in vids() if v.startswith('D16')]:
 cand={t:[] for t in ['LY','ST','HC','MATCH']};used=[]
 for i in range(1,119):
  xx=atoms(v,i)
  for x in xx:
   q=x['q'];a=x['a'];b=x['b']
   if b-a<.5:continue
   ov=sum(overlap(a,b,u,r) for u,r in g[v][q])
   if ov==0:
    if q in ('lying','standing'):cand['LY' if q=='lying' else 'ST'].append(dict(v=v,**x))
    if x['c']>=.9:cand['HC'].append(dict(v=v,**x))
   if ov>=b-a-1e-7:
    t=(a+b)/2
    ref={j for j in names if any(u<=t<r for u,r in g[v][j])}
    pred={w['q'] for w in xx if w['a']<=t<w['b']}
    cand['MATCH'].append(dict(v=v,exact=ref==pred,**x))
 for method in ['high','mid','random','mid','high']:
  for k,z in cand.items():
   if not z:continue
   avail=[w for w in z if w['i'] not in used]
   if not avail:continue
   if k=='MATCH' and any(w['exact'] for w in avail):avail=[w for w in avail if w['exact']]
   for gap in (4,3,2,1):
    mx=[w for w in avail if all(abs(w['i']-j)>=gap for j in used)]
    if mx:break
   if k=='MATCH' and any(w['exact'] for w in mx):mx=[w for w in mx if w['exact']]
   use='high' if k=='HC' and method=='mid' else method
   w=rng.choice(mx) if use=='random' else max(mx,key=lambda w:w['c'] if use=='high' else -abs(w['c']-.65))
   used.append(w['i']);pick(w,k,use)
sample('D03','empty',5,'MISS')
sample('D02','OK',5,'OK')
jwrite(D/'cases.json',items)
print(pd.DataFrame(items).groupby(['kind','v']).size())
print('checks',len(items),len({(x['v'],i) for x in items for i in range(x['start']//5,x['end']//5)}))
