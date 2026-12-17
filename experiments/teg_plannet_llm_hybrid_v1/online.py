from agent_rollout import *
import tempfile
home=Path(os.environ['TEG_AGENT'])
sys.path.insert(0,str(home))
from live_tool import Visual
c=json.loads((home/'config/teg.json').read_text(encoding='utf8'))
v=Path(os.environ['TEG_D01'])
assert v.stem==D01
f=F/'local'/D01
assert json.loads((f/'input.json').read_text())==dict(bytes=v.stat().st_size,mtime=v.stat().st_mtime_ns)
low=read(f/'evidence.csv')
assert sha(f/'evidence.csv')==audit.loc[D01].evidence
env=Environment.__new__(Environment)
env.v=D01;env.g=low.G.to_numpy();env.c=low.C.to_numpy()
env.scores=(env.g+env.c)/2;env.cache={}
os.environ['TEG_FFMPEG']=c['ffmpeg']
t=clock()
llm=Qwen()
u='D01前10分钟行走事件有多少次？'
task=parse(llm,u)
assert correct(u,task)=='count'
network(D01,'A2')
with tempfile.TemporaryDirectory() as tmp:
 visual=Visual(c,v,Path(tmp))
 init=clock()-t
 stats=[]
 def observe(i):
  pred,rt=visual.observe(i)
  stats.append(dict(window=i,**rt))
  print(i,rt['frames'],clock()-t,flush=True)
  return [SimpleNamespace(**a) for a in pred]
 d=run(env,12,('count',0,600),'H6',llm,observe)
 d.update(init_s=init,total_s=clock()-t,stats=stats,prior_s=float(low.source_seconds.iloc[0]),parsed=task)
 (O/'online_result.json').write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding='utf8')
 pd.DataFrame(stats).assign(task_total_s=d['total_s'],init_s=init).to_csv(O/'online_windows.csv',index=False)

