from risk import *
import gzip
history=read(F/'loo7/local'/(F/'loo7/run_id.txt').read_text().strip()/'heldout.csv')
history=history[history.policy=='A2'].set_index(['video_id','seed','cap','task','start','mode'])
@torch.inference_mode()
def trace(env,k,q,net):
 b=env.seed('P3',k//2,k)
 model,stats=net[:2];seq=[]
 while b.s['remaining']:
  s=b.s;pool=br.options(s)[0];assert len(set(j for j,t in pool))==6
  args=[(torch.from_numpy(z)[None]-mu)/sd for z,(mu,sd) in zip(encode(env,s,q,pool),stats)]
  r,g=model(*args);p=r[0].tolist();values=g[0,:,0];idx=int(values.argmax())
  seq.append((b,dict(R=p[0],I=p[1],M=p[2]*20 if len(p)>2 else None,G=values.tolist(),idx=idx,pool=pool)))
  b=b.child(pool[idx])
 return seq+[(b,None)]
def stop(seq,q,mode,price,tol):
 for i,(b,a) in enumerate(seq[:-1]):
  low=a['R']<=min(tol,C['error_limits'][q[0]])
  cheap=max(a['G'])<=price
  little=a['I']<=price
  if mode=='joint':
   # Half an event is the rounding boundary in original event units.
   low=low and a['M']<=.5
   if low and cheap:return i,'sufficient'
   if cheap and little:return i,'low_gain' if not low else 'sufficient'
  elif mode=='original':
   if low:return i,'sufficient'
   if cheap or little:return i,'low_gain'
 return len(seq)-1,'budget'
def metrics(s,q,gt):
 z=match(s,gt);u,p=missed(s['runs'],gt,q)
 frag=sum(sum(min(h,e['end'])>max(l,e['start']) for e in s['events'])>1 for _,l,h in gt)
 ans=positive(s,q);complete=sum(max(0,min(q[2],h)-max(q[1],l)) for l,h in s['runs'])>=q[2]-q[1]
 return dict(**z,loss=loss(s,z,q,gt),missed=u,partial=p,fragmented=frag,cancel=min(z['FP'],z['FN']),truth=exists(gt,q),answer=ans,abstain=int(not ans and not complete),used=s['used'])
def key(v,seed,k,q,policy):
 return dict(video=v,seed=seed,cap=k,task=q[0],start=q[1],policy=policy)
def baseline(env,k,q,m,gt):
 if m not in ('P4','P5'):b=env.seed(m,k,k)
 else:
  b=env.seed('P3',k//2,k)
  schedule=br.rule(b.s,True) if m=='P4' else []
  while b.s['remaining']:
   pool=br.options(b.s)[0]
   if m=='P5':move=br.rule(b.s)[0]
   else:move=next((a for a in schedule if a in pool),pool[0])
   assert move in pool
   b=b.child(move)
 return b
def fixed():
 rows=[];traces=[];paths=[];checks=[];acts=[]
 for v in vs:
  gt,qs=job(v);env=environment(v);br.scores=env.scores
  env.seed=functools.lru_cache(None)(env.seed)
  for m in ['P0','P1','P3','P4','P5','P8']:
   for k in ([120] if m=='P8' else C['limits']):
    b=baseline(env,k,qs[0],m,gt)
    for q in qs:rows.append(dict(**key(v,0,k,q,m),**metrics(b.s,q,gt),windows=[j for a,j in b.s['history']]))
  for seed in C['train_seeds']:
   for name,net in [('A2',old(v,seed)),('A2M',new(v,seed))]:
    for k in C['limits']:
     for q in qs:
      info=key(v,seed,k,q,name)
      seq=trace(env,k,q,net)
      # Only after policy decisions are frozen are the truth and sibling branches scored.
      ys=[metrics(b.s,q,gt) for b,_ in seq]
      b=seq[-1][0]
      rows.append(dict(**info,**ys[-1],windows=[j for a,j in b.s['history']]))
      if name=='A2':
       h=history.loc[(v,seed,k,q[0],q[1],'fixed')]
       assert json.loads(h.predicted_intervals)==[[e['start'],e['end']] for e in b.s['events']] and abs(h.loss-ys[-1]['loss'])<1e-7
      compact=[]
      for t,(branch,a) in enumerate(seq[:-1]):
       s=branch.s;idx=a['idx'];move=a['pool'][idx]
       gains=[ys[t]['loss']-loss(y,match(y,gt),q,gt) for y in [branch.child(m).s for m in a['pool']]]
       assert abs(gains[idx]-(ys[t]['loss']-ys[t+1]['loss']))<1e-7
       traces.append(dict(**info,step=t+1,used=s['used'],events=len(s['events']),after_events=ys[t+1]['predictions'],window=move[0],action=move[1],**a,gains=gains,gain=gains[idx],regret=max(gains)-gains[idx],net_gain=max(a['G'])-old_price[(v,seed)],loss_before=ys[t]['loss'],loss_after=ys[t+1]['loss']))
       compact.append((None,a))
      paths.append((info,compact+[(None,None)],ys))
  print(v,len(rows),len(traces),flush=True)
 export(rows,'fixed_queries')
 df=pd.DataFrame(traces)
 assert len(df)>0
 df.to_csv(O/'decision_trace.csv.gz',index=False,float_format='%.8g',compression='gzip')
 st=action_stats(np.stack(df.gains),np.stack(df.G))
 for n,z in st.items():df[n]=z
 df['unique_hit']=df.hit.where(df.tops==1);df['tie_hit']=df.hit.where(df.tops.between(2,5));df['all_tied']=(df.tops==6).astype(int)
 df['negative']=(df.gain<0).astype(int)
 export(df.groupby(['video','seed','cap','task','policy'])[['G_MAE','spearman','hit','unique_hit','tie_hit','all_tied','regret','negative','gain']].mean().reset_index(),'action_value_results')
 import pickle
 with (out/'prefixes.pkl').open('wb') as f:pickle.dump(paths,f)
def adaptive():
 import pickle
 with (out/'prefixes.pkl').open('rb') as f:paths=pickle.load(f)
 rows=[]
 for info,seq,ys in paths:
  v,seed,k,t,l,policy=info.values();q=(t,l,l+60 if t=='existence' else 600)
  for mode in (['fixed','original','joint'] if policy=='A2M' else ['fixed','original']):
   p,tol=threshold[(v,seed)]
   i,reason=stop(seq,q,mode,p,tol)
   y=ys[i];early=i<len(seq)-1
   if policy=='A2' and mode=='original':
    h=history.loc[(v,seed,k,t,l,'adaptive')]
    assert h.observed==y['used'] and abs(h.loss-y['loss'])<1e-7
   wrong=early and (y['loss']>C['error_limits'][t] or (t=='existence' and y['abstain']))
   rows.append(dict(**info,**y,price=p,tol=tol,mode=mode,reason=reason,early=int(early),wrong=int(wrong),sufficient=int(reason=='sufficient'),low_gain=int(reason=='low_gain'),budget=int(not early),worse=int(y['loss']>ys[-1]['loss']+1e-8),success=int(reason=='sufficient' and not wrong)))
 export(rows,'stop_queries')
threshold={(r.video_id,r.seed):(r.price,r.tol) for r in settings[settings.policy=='A2'].itertuples()}
old_price={k:z[0] for k,z in threshold.items()}
if __name__=='__main__':
 if '--stop' in sys.argv:adaptive()
 else:fixed()

