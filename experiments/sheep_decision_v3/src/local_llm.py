"""Loopback-only Ollama JSON adapter. Never contacts an external host."""
from roll import *
import urllib.request
api=urllib.request.build_opener(urllib.request.ProxyHandler({}))
prompt='Choose one legal window or stop. Output JSON only with window_id integer, stop boolean, evidence_status string and action_type string. Do not claim absence from unknown intervals.'
def request(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:11434/api/'+path,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
 return json.load(api.open(req,timeout=60))
def choose(model,e,h,j,k,structured,stop,log):
 m=e.pool(h);x,a=e.encode4(h,k,j,m)
 data=dict(state=x.tolist(),actions=a.tolist(),legal=list(m),allow_stop=stop)
 if structured:data.update(task=T[j],target=e.q,remaining=k-len(h),seen=h,events=e.view(h)[0])
 for attempt in range(2):
  tic=time.perf_counter();r={};error=''
  try:
   r=request('generate',dict(model=model,prompt=prompt+json.dumps(data),format='json',stream=False,options=dict(temperature=0,seed=42,num_ctx=4096)))
   d=json.loads(r['response']);s=d['stop'];w=d['window_id']
   if type(s)!=bool or type(w)!=int or not ((s and stop and w==-1) or (not s and w in m)):raise ValueError('illegal')
  except Exception as ex:error=str(ex)
  log.append(dict(input=data,model=model,reply=r.get('response'),tokens=r.get('eval_count'),latency=time.perf_counter()-tic,error=error,retry=attempt,fallback=bool(error and attempt)))
  if not error:return w
 return m[0]
if __name__=='__main__':
 try:status=request('tags')
 except Exception as ex:status=dict(error=str(ex))
 save(7,'probe.json',json.dumps(dict(status=status,prompt=prompt,temperature=0,ctx=4096,seed=42)))
 note(7,'本机未定位到 Ollama、可加载的本地 Qwen 指令权重或原 tegq05 目录，回环服务探测结果见 probe.json。提供两种输入适配器。结构化版额外给出任务、目标、剩余预算、已选窗和场景段。未调用付费接口或外发数据，B8 缺测，不生成对照图。')
