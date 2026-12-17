from hybrid_decision_policy import *
from types import SimpleNamespace
def correct(u,p):
 if not re.search('行走|走动|走路',u) or re.search('奔跑|发情|跟随|爬跨|卧躺',u):return 'unsupported'
 if re.search('何时|起止',u):return 'location'
 if re.search('多少次|次数',u):return 'count'
 if re.search('有没有|是否',u):return 'existence'
 return p['task_type']
def run(env,k,q,method,llm,observer=None):
 v=env.v
 m={'H4':'A2','H6':'A2','H6stop':'A2','noRisk':'P6','multi':'P7','noTask':'A3'}.get(method)
 net=network(v,m) if m else None
 br.scores=env.scores
 low=SimpleNamespace(g=env.g,c=env.c,scores=env.scores)
 t0=clock()
 seed=env.select({'H0':'P0','H7':'P8'}.get(method,'P3'),k if method in ['H0','H1','H7'] else k//2)
 b=env.root(k)
 if observer:b.env._Replay__cache={}
 def reveal(b,move):
  if observer:
   i=move[0]
   b.env._Replay__cache[i]=observer(i)
  return b.child(move)
 for i in seed:b=reveal(b,(i,'Seed'))
 sched=br.rule(b.s,True) if method=='H2' else []
 trace=[]
 while b.s['remaining']:
  s=b.s;t=clock();meta={};halt=False
  if method in ['H2','H3']:
   move=sched.pop(0) if method=='H2' else br.rule(s)[0]
  else:
   moves=br.options(s)[0];rank=list(range(6))
   meta.update(pool=moves)
   if method!='H4':
    start=clock()
    rank,msg,errs=propose(llm,s,moves,low,q)
    meta.update(rank=rank,reason=msg['reason'] if msg else '',logits=[a['logit'] for a in msg['choices']] if msg else [],errors=errs,fallback=int(msg is None),llm_ms=(clock()-start)*1000)
    rank=rank[:3] if msg else list(range(6))
   if net:
    j,halt,info=choose(net,low,s,q,moves,rank,method=='H6stop')
    meta.update(info)
   else:j=rank[0]
   move=moves[j]
   meta.update(pick=j)
  meta.update(step=len(trace)+1,remaining=s['remaining'],events=len(s['events']),action='STOP' if halt else move[1],window=None if halt else move[0],plan_ms=(clock()-t)*1000)
  trace.append(meta)
  if halt:break
  assert move[0] in s['unseen']
  b=reveal(b,move)
 elapsed=clock()-t0
 start=clock()
 ans=answer(llm,b.s,q) if method in ['H5','H6','multi','noRisk','noTask','H6stop'] else ''
 return dict(video=v,budget=k,task=q[0],policy=method,seed_windows=seed,trace=trace,answer=ans,answer_s=clock()-start if ans else 0,rollout_s=elapsed)
if __name__=='__main__':
 llm=Qwen();parses=[];jobs=[]
 for v,t,l,h,u in tests(llm,audit.index):
  start=clock();p=parse(llm,u);final=correct(u,p)
  ok=p['camera']==u[:3] and (p['start_time'],p['end_time'])==(l,h)
  parses.append(dict(video=v,text=u,reference=t,**p,validated=final,raw_ok=int(ok and t==p['raw_intent']),guarded_ok=int(ok and t==p['task_type']),corrected=int(final!=p['task_type']),final_ok=int(ok and final==t),seconds=clock()-start))
  if v!='extra':
   assert ok and final==t
   jobs.append((v,(final,l,h)))
 pd.DataFrame(parses).to_csv(O/'task_parsing_results.csv',index=False,encoding='utf-8-sig')
 path=O/'private.jsonl'
 done=set()
 if path.exists():
  for line in path.read_text(encoding='utf8').splitlines():
   d=json.loads(line);done.add(tuple(d[x] for x in ['video','task','budget','policy']))
 for group in [['H0','H1','H2','H3','H4','H5','H6','H7'],['noRisk','multi','noTask','H6stop']]:
  for v in audit.index:
   env=environment(v)
   for vid,q in jobs:
    if v!=vid:continue
    for k in [12,24,48,120]:
     for method in group:
      if (k==120)!=(method=='H7') or (v,q[0],k,method) in done:continue
      d=run(env,k,q,method,llm)
      with path.open('a',encoding='utf8') as f:print(json.dumps(d,ensure_ascii=False),file=f)
   print(group[0],v,llm.calls,time.strftime('%H:%M:%S'),flush=True)

