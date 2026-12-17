"""Post-hoc controls only. No LLM in these two deterministic controls."""
from agent_rollout import *
def write(df,name):df.to_csv(O/(name+'.csv'),index=False)
out=[]
raw=[json.loads(x) for x in (O/'private.jsonl').read_text(encoding='utf8').splitlines()]
tasks=read(F/'data/task_dataset.csv')
for v in audit.index:
 env=environment(v)
 gt=[(i,l,h) for i,(l,h) in enumerate(json.loads(tasks[(tasks.video_id==v)&(tasks.task=='location')&(tasks.behavior=='Walking')].answer.item()))]
 net=network(v,'A2')
 for d in raw:
  if d['video']!=v or d['policy'] not in ('H5','H6'):continue
  k=d['budget'];q=(d['task'],0,600)
  b=env.seed('P3',k//2,k)
  same=[];different=0
  for a in d['trace']:
   moves=br.options(b.s)[0]
   j=4 if d['policy']=='H5' else choose(net,env,b.s,q,moves,[4,5,3],False)[0]
   same.append(moves[j]==(a['window'],a['action']))
   different+=int(set(a['rank'][:3])!={3,4,5})
   b=b.child(moves[j])
  z=match(b.s,gt)
  out.append(dict(video=v,policy=d['policy'],budget=k,task=q[0],all_actions_equal=int(all(same)),changed_sets=different,rounds=len(same),F10=z['F1_10'],AE=z['count_error']))
df=pd.DataFrame(out)
write(df,'position_control')
print(df.groupby('policy')[['all_actions_equal','changed_sets','rounds']].sum())

