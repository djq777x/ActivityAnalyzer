from reconstruct import *
T=cfg['tasks']
def reward(p,clip,t,frac=.5):
 if not clip:return False
 x,y=clip
 return any(min(b,y)-max(a,x)>=frac*max(min(b-a,5),y-x) for a,b in t)
def answer(p,clip,t):
 return np.r_[losses(p,t),float(not reward(p,clip,t)) if t else float(bool(clip))]
class World(Env):
 def __init__(self,v,q,fold,ideal=False,reader=None,data=None):
  super().__init__(v,q,arrays(v) if data is None else data,reader)
  self.rule=frozen(fold,q)
  self.ideal=ideal
  self.memo={};self.read=reader
 def ask(self,i):
  assert self.ok[i]
  if i not in self.memo:
   if self.read:self.memo[i]=self.read(i)
   elif self.ideal:self.memo[i]=tuple((max(a,i*5),min(b,i*5+5),1.) for a,b in gt(self.v,self.q) if a<i*5+5 and b>i*5)
   else:self.memo[i]=unit(self.v,self.q,i)
  return self.memo[i]
 def scene(self,h):
  parts=[z for i in h for z in self.ask(i)]
  p,holes=rebuild(parts,h,(1,0,0) if self.ideal else self.rule)
  best=max(parts,key=lambda z:z[2],default=None)
  clip=(best[0],min(best[1],best[0]+5)) if best else ()
  return p,best[2] if best else 0,clip,holes
 def view(self,h):return self.scene(h)[:2]
 def poolx(self,h,seed=42):
  base=self.pool(h);u=np.setdiff1d(np.where(self.ok)[0],h);p,c=self.view(h)
  def first(seq):return next((int(i) for i in seq if i in u),None)
  gaps=np.abs(u[:,None]-np.array(h)).min(1);best=kernel[:,h].max(1)
  gain=np.maximum(kernel[:,u]-best[:,None],0).T@self.s
  opt={'random':int(np.random.default_rng(seed+sum(h)).choice(u)),'gap':int(u[gaps.argmax()]),'clip':int(u[self.c[u].argmax()]),'tes':int(u[gain.argmax()]),
  'left':first(int(a//5)-1 for a,b in p),'right':first(int(np.ceil(b/5)) for a,b in p),
  'between':first(int((b+d)//10) for (_,b),(d,_) in zip(p,p[1:]) if d>b),
  'uncertain':first(y for _,x in sorted((c,i) for i in h for a,b,c in self.ask(i) if c<.7) for y in [x-1,x+1])}
  return base,opt,tuple(dict.fromkeys(list(base)+[i for i in opt.values() if i!=None])),tuple(map(int,u))
 def encode4(self,h,k,j,m):
  x,a=self.encode(h,k,min(j,2),m)
  if j==3:x[:3]=0
  return x,a
def state(e,h,t):
 p,c,b,g=e.scene(h)
 return answer(p,b,t)
def tree3(e,h,k,t,mode='base'):
 # Original pool exact to depth 3. Wider pools use ranked beams with stop.
 y=state(e,h,t);beam=[h];best=y;levels=[]
 for d in range(min(k-len(h),3)):
  nexts={}
  for z in beam:
   actions=e.pool(z) if mode=='base' else e.poolx(z)[2 if mode=='extended' else 3]
   for i in actions:
    nh=tuple(sorted(z+(i,)))
    if nh not in nexts:nexts[nh]=state(e,nh,t)
  best=np.minimum(best,np.min(list(nexts.values()),axis=0));levels.append(y-best)
  beam=list(nexts) if mode=='base' else sorted(nexts,key=lambda x:nexts[x].sum())[:2]
 return levels
def historical():
 f=pd.read_csv(H/'counterfactuals.csv.gz');f=f[f.k==24]
 rows=[];states=[];actions=[];depth=[]
 for (v,q),d in f.groupby(['video','target']):
  e=World(v,q,v);t=gt(v,q);memo={}
  for z in d.itertuples():
   j=T.index(z.task);h=ast.literal_eval(z.observed);key=dict(video=v,target=q,task=z.task,seed=z.seed,step=z.step,initial=z.initial)
   if h not in memo:
    base,opt,ext,allw=e.poolx(h);p,c,b,holes=e.scene(h);r=answer(p,b,t)
    gains={i:r-state(e,h+(i,),t) for i in allw}
    memo[h]=base,opt,ext,allw,r,gains,len(states)
    states.append(dict(sid=len(states),video=v,target=q,h=h,remaining=24-len(h),confidence=c,intervals=p,holes=holes,options=opt))
    for i,a in gains.items():actions.append((len(states)-1,i,*a))
    if z.initial:
     for name in ['base','extended','all']:
      for n,y in enumerate(tree3(e,h,24,t,name)):
       depth.append(dict(video=v,target=q,pool=name,depth=n+1,**dict(zip(T,y))))
   base,opt,ext,allw,r,gains,sid=memo[h]
   for name,m in [('legacy',ast.literal_eval(z.pool)),('base',base),('extended',ext),('all',allw)]:
    g=np.array(ast.literal_eval(z.trueG)) if name=='legacy' else np.array([gains[i][j] for i in m])
    y=z.trueR if name=='legacy' else r[j]
    rows.append(dict(**key,sid=sid,pool=name,R=y,n=len(m),positive=max(g)>1e-8,negative=max(g)<-1e-8,zero=max(abs(g))<1e-8,distinct=np.ptp(g)>1e-8,var=g.var(),oracle=max(g),stop=0,rule=g[0],random=g.mean(),corrected=int(((g==y)&(y>0)).sum()),new_error=int(((g<0)&(y==0)).sum())))
  print(v,q,len(memo),flush=True)
 a=pd.DataFrame(rows);s=folder(3)
 for x,n in [(a,'states'),(pd.DataFrame(states),'observations'),(pd.DataFrame(actions,columns=['sid','window']+T),'all_gains')]:x.to_csv(s/(n+'.csv.gz'),index=False,float_format='%.7g')
 save(3,'depth',depth)
 for by,n in [(['pool','task'],'overall'),(['pool','task','initial'],'rounds')]:
  b=a.groupby(by).agg(states=('sid','size'),positive=('positive','sum'),negative=('negative','sum'),flat=('zero','sum'),distinct=('distinct','sum'),variance=('var','mean'),best=('oracle','mean'),rule=('rule','mean'),random=('random','mean')).reset_index();save(3,n,b)
 print(b)
 note(3,'20% 原轨迹按状态去重复用反事实，汇总保留种子。legacy 使用原 trueG，其他行在同一已选窗集合按 E5 重建。STOP 和不追加均为零收益。all_gains 每次成本一窗。首轮原三候选逐步穷举，扩展与全部池每层按四损失之和保留两条，允许停止，非全局最优。候选来自已揭示证据与全局低成本先验，标签只用于评分。')
if __name__=='__main__':historical()
