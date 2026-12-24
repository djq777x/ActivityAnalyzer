from compare import *
def main():
 d=pd.read_csv(folder(8)/'query_detail.csv.gz')
 rows=[];cases=[]
 for v,q in itertools.product(vs,cats):
  t=gt(v,q);a=d[(d.video==v)&(d.target==q)&(d.task=='retrieval')]
  cache={}
  for r in a.itertuples():
   h=tuple(ast.literal_eval(r.ids))
   if h not in cache:
    best=0;first=None;first0=None;raw=[];ret=();outer=()
    for n,i in enumerate(h,1):
     raw.extend(unit(v,q,i))
     if not raw:continue
     l,u,c=max(raw,key=lambda z:z[2])
     if first0==None and reward((),(l,u),t):first0=n
     # Extend the highest confidence prediction only along touching positives.
     merged=merge([(x,y) for x,y,z in raw])
     x,y=next((a,b) for a,b in merged if a<=l and u<=b)
     left=max(x,min(l,y-5))
     ret=(left,min(y,left+5));outer=(l,u)
     if first==None and reward((),ret,t):first=n
    cache[h]=dict(hit=reward((),ret,t),returned=bool(ret),first=first or len(h),failed=first==None,oldfail=first0==None,raw=reward((),outer,t),positive=bool(t))
   rows.append(dict(video=v,target=q,cam=v[:3],method=r.mode,seed=r.seed,k=r.k,auto=r.adaptive,**cache[h]))
  for m in ['Uniform','TES-V2','Full']:
   h=ids(v,q,24,m);intervals,holes=build(v,q,h,frozen(v,q))
   pending=[(b,c) for (_,b),(c,_) in zip(intervals,intervals[1:]) if any(i not in h or not lib(v)[i]['preds'] for i in range(int(b//5),int(np.ceil(c/5))))]
   cases.append(dict(video=v,target=q,mode=m,unknown=sum(1 for i in range(120) if i not in h or not lib(v)[i]['preds']),pending=pending))
 a=pd.DataFrame(rows)
 s=[]
 for key,z in a.groupby(['k','method','auto']):
  p=z[z.positive]
  s.append(dict(k=key[0],method=key[1],auto=key[2],positive=len(p),returned=z.returned.sum(),old=p.raw.mean(),new=p.hit.mean(),precision=div(z.hit.sum(),z.returned.sum()),capped=p['first'].mean(),fail=p.failed.sum(),oldfail=p.oldfail.sum()))
 save(8,'sensitivity',s);save(2,'pending',cases)
 # Fixed labels, no tuning. Determine whether the original clip length could satisfy the rule.
 n=0;possible=0;total=0
 for v,q in itertools.product(vs,cats):
  pos=[x for i in lib(v) for x in source(v,q).observe(i)]
  n+=len(pos)
  for a,b in gt(v,q):
   total+=1;possible+=any(reward((),(x,y),[(a,b)]) for x,y,c in pos)
 note(8,f'原始预测共 {n} 条。全库 {total} 条真值中仅 {possible} 条存在达标的原子片段。sensitivity 是事后固定轨迹复评，将最高置信度片段在连续已观察阳性内延长至最多 5 秒，不改阈值或网络。首次成功按各轮实际返回结果重新判断，未成功按窗口上限或早停点删失。重复种子不增加独立样本。')
 print(pd.DataFrame(s).query('k==24').to_string(index=False))
if __name__=='__main__':main()
