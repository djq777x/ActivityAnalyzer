import os,sys,ast
from pathlib import Path
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ['SHEEP_SRC'])
from replay import *
from scipy.optimize import linear_sum_assignment
cfg=json.loads((P/'configs/locked.json').read_text())
dirs=['00_audit','01_event_reconstruction','02_sampling_perception','03_action_space','04_perception_gap','05_supervision','06_lightweight_network','07_llm_planner','08_final_comparison']
def folder(i):
 d=P/dirs[i];d.mkdir(exist_ok=True);return d
def save(i,n,z):
 f=folder(i)/n
 if isinstance(z,str):f.write_text(z,encoding='utf8');return
 d=pd.DataFrame(z);d.to_csv(str(f)+'.csv',index=False,float_format='%.7g')
def note(i,msg):
 save(i,'report.md','# '+dirs[i]+'\n\n'+msg+'\n')
 (P/'PROGRESS.md').write_text('\n'.join(d+' 完成阶段计算' for d in dirs if (P/d/'report.md').exists()),encoding='utf8')
folds=pd.read_csv(H/'folds.csv').set_index('test')
vs=sorted(n[:-4] for n in videos)
@functools.lru_cache(None)
def lib(v):return library(v)
@functools.lru_cache(None)
def source(v,q):
 return Env(v,q,arrays(v),lambda i:evidence(lib(v)[i]['preds'],q))
def gt(v,q):return merge(events(v,q))
def ids(v,q,k,m):
 e=source(v,q)
 return tuple(np.flatnonzero(e.ok).tolist() if m=='Full' else [int(a[0]) for a in pick(m,k,q,e.c,e.g,e.l)[0]])
def base():
 df=pd.read_csv(H/'raw_replay.csv.gz')
 return df[(df.variant=='A2')&(df.init=='TES')&df.tes&(df.scope=='all')&(df.tol==.03)&df.rule.isin(['S0','S2','S7'])]
def run0():
 from checks import fingerprint
 from audit import audit
 import platform,importlib.metadata as md
 assert fingerprint()==json.loads((H/'fingerprint.json').read_text())
 meta=[];ann=[];rows=[]
 m=pd.read_csv(H/'source_mapping.csv').set_index('video')
 for v in vs:
  d=audit(v+'.mp4');p=V/(v+'.mp4');t=pts(p)
  rem=json.loads(subprocess.check_output([str(Path(ff).with_name('ffprobe.exe')),'-v','error','-select_streams','v:0','-show_entries','packet=pts_time','-of','json',str(p)]))
  a=np.sort([float(x['pts_time']) for x in rem['packets']]);d['packets']=len(a)
  if v==bad:
   a=np.array([float(x['best_effort_timestamp_time']) for x in json.loads(subprocess.check_output([str(Path(ff).with_name('ffprobe.exe')),'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]))['frames']])
  assert np.allclose(a-a[0],t,atol=1e-6,rtol=0)
  with np.load(L/(v+'.npz')) as z:assert np.array_equal(z['raw'],t) and d['sha256']==m.loc[v].sha256==json.loads(str(z['meta']))['fingerprint']
  files=lib(v)
  for i,r in files.items():
   assert r['runtime']['frames']==sum((t>=5*i)&(t<5*i+5))
   assert all(x['window_id']==i and 5*i-1e-6<=x['start_s']<x['end_s']<=5*i+5.000001 for x in r['preds'])
  meta.append(dict(**d,valid=len(files),invalid=str(np.where(~valid(v))[0].tolist()),no_class=sum(not x['preds'] for x in files.values()),cache=sha(L/(v+'.npz'))))
  for q in tasks:
   ev=[x for x in project['events'] if x['video']==videos[v+'.mp4']['id'] and x['class']==q]
   a=events(v,q);g=gt(v,q)
   ann.append(dict(video=v,target=q,raw=len(ev),valid=len(a),union=len(g),dup=len(a)-len(set(a)),excluded=len(ev)-len(a),left=sum(x['left'] for x in ev),right=sum(x['right'] for x in ev),supported=q in cats))
   if q not in cats:continue
   for method in ['Full','Uniform','TES-V2']:
    for k in ([120] if method=='Full' else cfg['budgets']):
     h=ids(v,q,k,method);p,_=source(v,q).view(h)
     for j in range(3):rows.append(dict(video=v,target=q,task=jobs[j],method=method,k=k,**assess(p,tuple(a),j)))
  print(v,flush=True)
 save(0,'videos',meta);save(0,'annotations',ann);save(0,'fixed',rows)
 save(0,'runtime.json',json.dumps(dict(python=platform.python_version(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).decode().strip(),deps={s:md.version(s) for s in ['numpy','scipy','torch','pandas','matplotlib','opencv-python']},hashes=fingerprint()),indent=2))
 print(pd.DataFrame(ann).groupby('target').sum(numeric_only=True))
 b=base();print(b.groupby(['rule','k']).size())
 TH={(r.file[:3],int(r.file.split('_')[1]),r.rule):json.loads(r.thresholds) for r in pd.read_csv(H/'thresholds.csv').itertuples() if r.file.endswith('A2_TES_True') and r.scope=='all' and r.tol==.03}
 TH.update({(v[:3],s,'S0'):{} for v in vs for s in cfg['seeds']})
 out=[]
 for (v,q,k,seed),s in b.groupby(['video','target','k','seed']):
  e=source(v,q);net=load_net(v[:3],seed);t=tuple(events(v,q))
  for j in range(3):
   h,tr=walk(e,k,j,'TES',net)
   for r in s[s.task==jobs[j]].itertuples():
    th=json.loads(r.thresholds) if hasattr(r,'thresholds') else TH[v[:3],seed,r.rule]
    u=next((k//2+i for i,d in enumerate(tr) if trigger(d,th)),k)
    assert u==r.used,(r.rule,k,th,u,r.used)
    p,_=e.view(h[:u]);z=assess(p,t,j)
    out.append(dict(video=v,target=q,k=k,seed=seed,task=r.task,rule=r.rule,used=r.used,agree=int(r.pred==len(p) and r.success==z['success']),refuse=r.refuse,answered=z['success']*(not r.refuse),**z))
 a=pd.DataFrame(out);save(0,'baseline',a);b=a.groupby(['rule','k','task'])[['agree','AE','success','refuse','answered']].mean().reset_index();save(0,'summary',b);print(b.to_string(index=False))
if __name__=='__main__':run0()
