from llm_task_parser import *
def propose(llm,s,moves,env,q):
 assert len(moves)==6 and len(set(i for i,a in moves))==6 and s['remaining']>0
 assert all(i in s['unseen'] and 0<=i<120 and a in ('Explore','Expand') for i,a in moves)
 events=[[round(e['start'],2),round(e['end'],2),round(e['mean_p'],2),int(e['left']),int(e['right'])] for e in s['events']]
 opts=[f'{c} {a} {i} {env.g[i]:.2f} {env.c[i]:.2f}' for c,(i,a) in zip('ABCDEF',moves)]
 prompt=f'羊行走任务{q}，剩余{s["remaining"]}窗。Explore探索新区域，Expand延长边界，固定预算禁止STOP。每窗5秒，已看窗{sorted(s["seen"])}，已见事件[起止秒,置信度,左右截断]{events}。选最能减少任务误差的动作。合法选项为动作、窗号、运动及语义分数：'+','.join(opts)
 errors=[]
 for _ in range(2):
  try:
   rank,z=llm.score(prompt,'ABCDEF','{"best":"')
   choices=[dict(id=moves[j][0],action=moves[j][1],logit=z[j]) for j in rank]
   msg=json.loads(json.dumps(dict(choices=choices,reason='探索未观测证据' if choices[0]['action']=='Explore' else '补充边界证据'),allow_nan=False))
   assert sorted(rank)==list(range(6)) and [(a['id'],a['action']) for a in msg['choices']]==[moves[j] for j in rank]
   reasons=['优先发现新的行走片段','优先补足场景片段边界','优先核验运动或语义线索']
   ri,_=llm.score(prompt+'。首选'+ 'ABCDEF'[rank[0]]+'。选择理由：A发现新片段 B补足边界 C核验运动或语义线索','ABC','{"reason":"')
   msg['reason']=reasons[ri[0]]
   return rank,msg,errors
  except (ValueError,AssertionError,IndexError) as e:errors.append(type(e).__name__)
 return list(range(6)),None,errors
def answer(llm,s,q):
 ev=[(round(x['start'],3),round(x['end'],3)) for x in s['events']]
 facts='、'.join(f'{a}–{b}秒' for a,b in ev) if q[0]=='location' and ev else f'检测到{len(ev)}个场景行走片段' if ev else '未检测到行走'
 if q[0]=='existence' and ev:facts='检测到行走'
 suffix='。未观察区域无法判断。' if s['unseen'] else '。'
 options=['已观察范围内，'+facts+suffix,'根据本次观察，'+facts+suffix]
 rank,_=llm.score(str(q)+'，根据证据选一个准确答复。A '+options[0]+' B '+options[1],'AB','{"answer":"')
 return options[rank[0]]

