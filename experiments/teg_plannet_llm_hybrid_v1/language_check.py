"""Additional rotation probe and constrained evidence verbalization after replay."""
from agent_rollout import *
llm=Qwen()
records=[json.loads(line) for line in (O/'private.jsonl').read_text(encoding='utf8').splitlines()]
d=next(x for x in records if x['policy']=='H6' and x['task']=='count' and x['video']==D01 and x['budget']==12)
env=environment(D01);b=env.seed('P3',6,12);q=('count',0,600)
tests=[]
for a in d['trace']:
 moves=br.options(b.s)[0]
 for shift in range(6):
  rotated=moves[shift:]+moves[:shift]
  order,msg,err=propose(llm,b.s,rotated,env,q)
  tests.append(dict(step=a['step'],rotation=shift,top_slot=order[0]+1,top_window=rotated[order[0]][0],kept_windows=str([rotated[j][0] for j in order[:3]]),fallback=int(msg is None)))
 b=b.child((a['window'],a['action']))
pd.DataFrame(tests).to_csv(O/'rotation.csv',index=False)
t=llm.t;t.padding_side='left'
if t.pad_token_id is None:t.pad_token=t.eos_token
rows=[]
ds=[x for x in records if x['policy'] in ['H5','H6']]
for start in range(0,len(ds),8):
 group=ds[start:start+8]
 prompts=[]
 for x in group:
  prompt='用一句话回答羊只行走查询。只根据以下已观测事实，不能推断未观察区域，不要改变数字，不能统计羊只数量。'+x['answer']
  prompts.append(t.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True))
 ti=clock()
 batch=t(prompts,padding=True,return_tensors='pt').to('cuda')
 with torch.inference_mode():
  gen=llm.m.generate(**batch,max_new_tokens=64,do_sample=False,pad_token_id=t.pad_token_id)
 answers=t.batch_decode(gen[:,batch.input_ids.shape[1]:],skip_special_tokens=True)
 seconds=clock()-ti
 for x,y in zip(group,answers):
  numbers=lambda text:re.findall(r'\d+(?:\.\d+)?',text)
  ok=numbers(y)==numbers(x['answer']) and '行走' in y and '未观察' in y and '只羊' not in y
  rows.append(dict(video=x['video'],task=x['task'],budget=x['budget'],policy=x['policy'],batch_s=seconds,batch_size=len(group),passed_basic_check=int(ok),draft=y,verified_facts=x['answer']))
pd.DataFrame(rows).to_csv(O/'answer_audit_local.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(rows).groupby(['task','policy']).passed_basic_check.agg(['sum','count','mean']).to_csv(O/'answer_quality.csv')
print(pd.DataFrame(tests).top_slot.value_counts(),pd.DataFrame(rows).passed_basic_check.mean())

