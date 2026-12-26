"""Offline counterfactual evaluator. Never imported by policy."""
from reference import *
from itertools import combinations
def pools(d,h,k,seed):
 u=sorted(set(d['ok'])-set(h));v=view(h,d['rule'],True);p=v['env']
 edge=[j for a,b in p for j in [int(a//5)-1,math.ceil(b/5)] if j in u]
 order=tes(d,h,u,k)
 base=list(dict.fromkeys(edge[:2]+order))[:3]
 def first(xs):return next((x for x in xs if x in u),None)
 opts=[int(np.random.default_rng(seed+sum(h)).choice(u)),max(u,key=lambda x:min(abs(x-i) for i in h)),max(u,key=lambda x:d['clip'][x]),order[0],
 first(int(a//5)-1 for a,b in p),first(math.ceil(b/5) for a,b in p),first(int((b+c)//10) for (_,b),(c,_) in zip(p,p[1:]) if c>b),
 first(y for _,x in sorted((c,i) for i in h for a,b,c in h[i][0] if c<.7) for y in [x-1,x+1])]
 return dict(base=base,extended=list(dict.fromkeys(base+[i for i in opts if i!=None])),all=u)
def analyze(b):
 inputs,ker=read('inputs');paths=read('paths%d'%b)
 rows=[];pair=[];diag=[];raw=[];two=[]
 for mode in ['observed','ideal']:
  bank=read(mode)
  for uid,y in gold().items():
   if y['excluded']:continue
   d=inputs[uid].copy()
   if mode=='ideal':d['rule']=(1,0,0)
   for seed in cfg['seeds']:
    path=paths[uid,seed,'L'];n=initnum(len(path));assert n<len(path)
    h={z['i']:bank[uid][z['i']] for z in path[:n]}
    ps=pools(d,h,ker,seed);actions=ps['all']
    def error(*ids):return losses(view({**h,**{i:bank[uid][i] for i in ids}},d['rule']),y)
    pre=error();after={i:error(i) for i in actions}
    key=dict(uid=uid,cam=d['cam'],seed=seed,mode=mode,b=b)
    gains={j:{i:x-after[i][j] for i in actions} for j,x in pre.items() if j!='A' and x!=None}
    for i in actions:raw.append(dict(**key,i=i,base=i in ps['base'],extended=i in ps['extended'],**{j:g[i] for j,g in gains.items()}))
    for pool,ids in ps.items():
     opts={}
     for j,g in gains.items():
      high=max(g[i] for i in ids);opts[j]={i for i in ids if high-g[i]<eps}
      rows.append(dict(**key,pool=pool,task=j,n=len(ids),positive=high>eps,flat=max(abs(g[i]) for i in ids)<eps,tied=len(opts[j])>1,best=high,pre=pre[j],opt=sorted(opts[j])))
      if pool=='all' and high<=eps:
       pairs=[(i,i+1) for i in ids if i+1 in ids][:4]
       val=[pre[j]-error(*p)[j] for p in pairs]
       if val:two.append(dict(**key,task=j,pairs=pairs,values=val,improved=max(val)>eps))
     for j,l in combinations(opts,2):
      a,c=opts[j],opts[l]
      pair.append(dict(**key,pool=pool,pair=j+l,jaccard=len(a&c)/len(a|c),disjoint=not a&c,loss_first=max(gains[j][i] for i in ids)-np.mean([gains[j][i] for i in c]),loss_second=max(gains[l][i] for i in ids)-np.mean([gains[l][i] for i in a])))
 print('actions',b,len(raw))
 for name,data,groups in [('gains',raw,[]),('pools',rows,['pool','task']),('cross',pair,['pool','pair']),('depth',two,['task'])]:
  f=pd.DataFrame(data);f.to_csv(D/f'{name}{b}.csv.gz',index=False)
  if groups:
   grp=['mode']+groups
   a=f.drop(columns='seed').groupby(grp+['cam','uid']).mean(numeric_only=True).reset_index()
   v=a.groupby(grp+['cam']).mean(numeric_only=True)
   save(v.groupby(grp).mean().join(a.groupby(grp).size().rename('groups')).join(f.groupby(grp).size().rename('replays')).reset_index(),name+str(b))
if __name__=='__main__':analyze(int(sys.argv[1]))
