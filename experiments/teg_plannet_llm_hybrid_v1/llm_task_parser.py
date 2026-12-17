from pathlib import Path
import os,json,re,time,torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
O=Path(__file__).resolve().parent
cfg=json.loads((O/'experiment_config.json').read_text())
clock=time.perf_counter
class Qwen:
 def __init__(self):
  p=Path(os.getenv('QWEN_DIR',os.environ['TEMP']+'/tegq05'))
  self.t=AutoTokenizer.from_pretrained(p,local_files_only=True)
  self.m=AutoModelForCausalLM.from_pretrained(p,dtype=torch.float16,local_files_only=True).cuda().eval()
  self.calls=0
 @torch.inference_mode()
 def score(self,text,labels,prefix):
  prompt=self.t.apply_chat_template([{'role':'system','content':'按要求仅返回JSON，选择最合理的选项。'},{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)+prefix
  inp=self.t(prompt,return_tensors='pt').to('cuda')
  ids=[self.t.encode(x,add_special_tokens=False) for x in labels]
  assert all(len(x)==1 for x in ids)
  self.calls+=1
  z=self.m(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in ids]].float().tolist()
  if not all(map(__import__('math').isfinite,z)):raise ValueError('nonfinite')
  return sorted(range(len(z)),key=lambda j:-z[j]),z
types=['existence','count','location','unsupported']
def parse(llm,text):
 # Camera and relative bounds are literal slots, never hallucinated.
 cam=re.search(r'D\d\d',text)
 bounds=re.search(r'(\d+)到(\d+)秒',text)
 l,h=map(int,bounds.groups()) if bounds else (0,600 if '前10分钟' in text or '前600秒' in text else 0)
 prompt='判断用户意图。A 有没有走动、是否行走。B 行走次数、数量。C 起止时间、何时行走。D 其他行为。用户：'+text
 prompt='请模仿示例做意图分类，选项A存在性，B计数，C时间定位，D不支持。示例：羊有没有行走？→A；行走多少次？→B；行走起止时间？→C；有没有奔跑？→D；是否在走路？→A；走动次数？→B；什么时候行走？→C。待分类：'+text
 order,z=llm.score(prompt,'ABCD','{"intent":"')
 task=types[order[0]]
 if not cam or not 0<=l<h<=600 or not re.search('走动|行走|走路',text) or re.search('奔跑|发情|爬跨|跟随|卧躺',text):task='unsupported'
 return dict(camera=cam[0] if cam else None,target_behavior='Walking' if task!='unsupported' else None,task_type=task,start_time=l,end_time=h,raw_intent=types[order[0]])
def tests(llm,videos):
 for v in videos:
  for task,u in zip(types[:3],['有没有行走行为？','行走事件有多少次？','列出行走的起止时间。']):
   yield v,task,0,600,v[:3]+'前10分钟'+u
 for t,u in [('existence','是否有羊走动'),('count','走路次数'),('location','何时出现行走'),('unsupported','是否发情'),('unsupported','奔跑次数'),('unsupported','何时爬跨')]:
  yield 'extra',t,60,180,'D03在60到180秒'+u

