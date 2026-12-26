import sys
sys.path.insert(0,'src')
from actions import *
import hashlib
def check():
 inputs,k=read('inputs')
 import os
 # Import legacy only in this verification process.
 sys.path.insert(0,str(Path('../sheep_decision_v3/src').resolve()))
 from sim import World
 qs={x['group']:x for x in map(json.loads,(D/'queries.jsonl').read_text(encoding='utf8').splitlines())}
 checks=[];hcases=[]
 for b in cfg['percent']:
  p=read('paths%d'%b);bank=read('observed')
  n=m=0
  for (u,s,j),path in p.items():
   d=inputs[u];seen=[r['i'] for r in path]
   assert len(set(seen))==len(d['ok'])*b//100
   assert sum(bank[u][i][2] for i in seen)==path[-1]['frames']
   assert sum(bank[u][i][3] for i in seen)==path[-1]['calls']
   if j!='L':continue
   h=tuple(seen[:initnum(len(seen))])
   v=qs[u]['video'];w=World(v,d['q'],v)
   legacy=w.poolx(h,s)
   ours=pools(d,{i:bank[u][i] for i in h},k,s)
   n+=int(set(legacy[0])==set(ours['base']))
   m+=int(set(legacy[2])==set(ours['extended']))
   if set(legacy[2])!=set(ours['extended']):hcases.append((u,s,b,legacy[2],ours['extended']))
  print(b,n,m,len(p))
  checks.append(dict(b=b,common_starts=180,base_equal=n,extended_equal=m,paths=len(p),windows=sum(len(z) for z in p.values())))
 save(pd.DataFrame(checks),'verified')
 print(hcases[:2])
if __name__=='__main__':check()
