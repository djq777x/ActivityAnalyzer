from sim import *
def policy(e,k,j,mode,seed=42,model=None,th=None,t=None,budget=None):
 start=time.perf_counter();tr=[]
 rng=np.random.default_rng(seed)
 if mode in ['Full','Uniform','TES-V2']:h=ids(e.v,e.q,k,mode)
 else:
  h=tuple(e.init(k//2,'TES'))
  while len(h)<(budget if budget is not None else k):
   m=e.pool(h);stop=False;r=i=g=None
   if mode=='oracle':
    assert t is not None
    y=[state(e,h+(a,),t)[j] for a in m];a=m[int(np.argmin(y))]
   elif mode=='random':a=int(rng.choice(m))
   elif mode=='neighbor':a=min(m,key=lambda z:min(abs(z-u) for u in h))
   elif mode=='rule':a=m[0]
   else:
    x,b=e.encode4(h,k,j,m);pred=model(x,b);r,i,g=pred
    a=m[int(np.argmax(g))] if g is not None else m[0]
    if th:stop=all(val<=cut for val,cut in zip([r,i,max(g) if g is not None else None],th) if val is not None)
   tr.append(dict(seen=h,pool=m,action=-1 if stop else a,R=r,I=i,G=g))
   if stop:break
   h+=(a,)
 p,c,b,gaps=e.scene(h)
 return h,p,c,b,gaps,tr,1000*(time.perf_counter()-start)
def measure(e,k,j,mode,t,seed=42,model=None,th=None,budget=None):
 h,p,c,b,gaps,tr,ms=policy(e,k,j,mode,seed,model,th,t if mode=='oracle' else None,budget)
 r=reward(p,b,t);refuse=not p and len(h)<sum(e.ok) or not p and e.v==bad
 a=assess(p,t,min(j,2));ok=a['success'] if j!=3 else int(r if t else not b)
 first=None
 if j==3 and t:
  for n,u in enumerate(h,1):
   if any(reward(p,(l,m),t) for l,m,_ in e.ask(u)):first=n;break
 return dict(video=e.v,cam=e.v[:3],target=e.q,task=T[j],seed=seed,k=k,mode=mode,ideal=e.ideal,used=len(h),ids=h,ms=ms,
  early=len(h)<k and mode!='Full',refuse=refuse,forced=ok,correct=int(ok and not refuse),exists=bool(p),positive=bool(t),retrieved=r,returned=bool(b),
  hit25=reward(p,b,t,.25),hit75=reward(p,b,t,.75),first=first,censored=first is None,first_cost=first or len(h),f10=match(p,t)[1],f30=match(p,t,.3)[1],f50=match(p,t,.5)[1],
  dur_error=abs(sum(y-x for x,y in p)-sum(y-x for x,y in gaps)-sum(y-x for x,y in t)),**a),tr
def gap():
 rows=[]
 for v,q in itertools.product(vs,cats):
  for ideal in [False,True]:
   e=World(v,q,v,ideal);t=gt(v,q)
   for k,j,m in itertools.product(cfg['budgets'],range(4),['rule','oracle']):
    rows.append(measure(e,k,j,m,t)[0])
 a=pd.DataFrame(rows);save(4,'replay',a);save(4,'by_class',a.groupby(['target','ideal','task','mode','k'])[['AE','f30','correct','retrieved']].mean().reset_index())
 note(4,'两环境使用相同 TES 初始化与动态三候选生成逻辑。理想感知严格裁剪到已选窗口，仅返回交集，置信度用常量 1，不返回身份。Oracle 为有真值的单步诊断。理想观察也受未选间隔影响。')
if __name__=='__main__':gap()
