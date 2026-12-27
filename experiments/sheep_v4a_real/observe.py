"""Real branch. No reference answers or scoring imports."""
from common import *
import http.client,gzip,re
prompt='给定问题、已观察预测、各箱观察数、剩余窗数和候选窗。选一个最可能获得可回看证据的合法候选。无分类表示未知。只返回一个整数窗口编号。'
def local(port,endpoint,data=None):
 conn=http.client.HTTPConnection('127.0.0.1',port,timeout=3 if data is None else 90)
 try:
  conn.request('GET' if data is None else 'POST',endpoint,None if data is None else json.dumps(data),{'Content-Type':'application/json'})
  response=conn.getresponse()
  if response.status!=200:raise ValueError(response.status)
  return json.loads(response.read())
 finally:conn.close()
def probe():
 log=[]
 for port,url in [(11434,'/api/tags'),(1234,'/v1/models'),(8080,'/v1/models'),(8000,'/v1/models')]:
  try:
   z=local(port,url);names=[x.get('id',x.get('name')) for x in z.get('models',z.get('data',[]))]
   log.append(dict(port=port,available=len(names)))
   allowed=os.environ.get('AUTHORIZED_LOCAL_MODEL','')
   if allowed and allowed in names:
    (D/'model_probe.json').write_text(json.dumps(log));return (port,allowed)
  except Exception as e:log.append(dict(port=port,error=type(e).__name__))
 (D/'model_probe.json').write_text(json.dumps(log))
 print('local services',log)
 return None
def llm(model,context,fallback):
 port,name=model
 calls=[]
 for _ in range(2):
  start=time.perf_counter();r={}
  try:
   msg=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(context,ensure_ascii=False))]
   body=dict(model=name,messages=msg,stream=False,temperature=0,max_tokens=12)
   z=local(port,'/v1/chat/completions',body)
   answer=z['choices'][0]['message']['content'].strip()
   r.update(answer=answer,tokens=z.get('usage',{}).get('total_tokens'))
   if not re.fullmatch('[0-9]+',answer) or int(answer) not in context['candidates']:raise ValueError('invalid')
   return int(answer),calls,False
  except Exception as e:r['error']=type(e).__name__
  finally:r['elapsed']=time.perf_counter()-start;calls.append(r)
 return fallback,calls,True
def pool(d,m,b,s,kernel,ask,model,text):
 budget=len(d['ok'])*b//100;n=p.initnum(budget)
 a=random.Random(s);initial=p.stratify(d['ok'],n,a)
 uniform=random.Random(s+20000);shuffle=random.Random(s+30100);pick=random.Random(s+40200)
 h={};path=[]
 for j in range(budget):
  log={}
  if j<n:i=initial[j][0]
  else:
   u=p.stratify(d['ok'],j+1,uniform,list(h))[0][0]
   options=[u]+[p.choose(method,d,h,a if method=='P' else random.Random(s),kernel)[0] for method in ['Tadd','L','P']]
   candidates=list(dict.fromkeys(options));shuffle.shuffle(candidates)
   log=dict(options=options,candidates=candidates)
   if m=='RandomPool':i=pick.choice(candidates)
   elif m=='Lfirst':i=options[2]
   else:
    context=dict(question=text,remaining=budget-j,candidates=candidates,seconds_per_window=5,bins=[sum(x//24==j for x in h) for j in range(5)],
     observed=[(x,known,p.best(atoms)) for x,(atoms,known,*_) in h.items()])
    i,calls,back=llm(model,context,u);log.update(calls_llm=calls,fallback=back)
   assert i in candidates
  assert i in d['ok'] and i not in h
  h[i]=ask(i);path.append(dict(i=i,**log,**p.view(h,d['rule'])))
 return path
def main(b,extra):
 inputs,k=get('inputs');bank=get('observed');qs=questions()
 model=probe() if extra else None
 methods=cfg['joint'][:3 if model else 2] if extra else p.cfg['methods']
 data={};checks=0
 if extra:assert b==20
 for u,d in inputs.items():
  for s in cfg['seeds']:
   init=[i for i,_,_ in p.stratify(d['ok'],p.initnum(len(d['ok'])*b//100),random.Random(s))]
   for m in methods:
    def simulate(source):
     ids=[]
     def read(i):
      assert i not in ids and i in d['ok']
      ids.append(i);return source[i][:4]
     z=pool(d,m,b,s,k,read,model,qs[u]['text']) if extra else p.plan(d,m,b,s,k,read)
     assert len(ids)==len(d['ok'])*b//100 and ids==[r['i'] for r in z]
     if extra or m in cfg['priority']:assert ids[:len(init)]==init
     return z
    path=simulate(bank[u])
    if b==20 and s==42 and m!='LLM':
     cut=len(init);orig=[z['i'] for z in path]
     unseen=sorted(set(d['ok'])-set(orig[:cut]));shuffled=unseen.copy();random.Random(42).shuffle(shuffled)
     source={**bank[u],**{x:bank[u][y] for x,y in zip(unseen,shuffled)}}
     # replay only to next decision, then abort before consuming perturbed predictions
     class End(Exception):pass
     def restricted(i):
      i0=orig[len(collected)]
      assert i==i0
      if len(collected)==cut:raise End()
      collected.append(i);return source[i][:4]
     collected=[]
     try:
      if extra:pool(d,m,b,s,k,restricted,model,qs[u]['text'])
      else:p.plan(d,m,b,s,k,restricted)
     except End:checks+=1
     else:raise AssertionError('no next action')
    data[u,s,m]=path
 if extra or b==20:assert checks==60*len([m for m in methods if m!='LLM'])
 name='pool' if extra else str(b)
 with gzip.open(D/f'paths{name}.pkl.gz','wb') as f:pickle.dump(data,f)
 print(name,len(data),sum(map(len,data.values())),checks,'pass')
if __name__=='__main__':main(int(sys.argv[1]),len(sys.argv)>2)
