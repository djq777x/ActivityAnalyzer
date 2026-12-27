"""On-demand GPU check. No fine cache used in inference."""
from common import *
import ast,subprocess,re,tempfile,cv2,torch
tick=time.perf_counter
c=json.loads((A/'config/teg.json').read_text(encoding='utf-8-sig'))
ff=c['ffmpeg'];os.environ['TEG_FFMPEG']=ff
sys.path.insert(0,str(A))
roi=json.loads((D/'geometry.json').read_text())
def pts(v):return np.load(L/(v.stem+'.npy'))
def extract(src,names,ns):
 tree=ast.parse(src.read_text(encoding='utf-8-sig'))
 funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(funcs)==len(names)
 exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'),ns)
def prescan(v):
 base=SRC.parent/'sheep15_laptop';weights=Path(os.path.expandvars(c['clip']))
 sys.path[:0]=[str(base),str(weights.parent/'deps')]
 from global_activity import make_roi,compute_global
 from local_activity import compute_local
 from PIL import Image
 import clip
 ref=json.loads(Path('../sheep_decision_v3/00_audit/runtime.json').read_text())['hashes']
 assert digest(SRC/'cheap.py')==ref['cheap.py']
 ns=dict(globals(),**locals())
 ns.update(C=D,R=D,device='cuda',sync=torch.cuda.synchronize,clock=tick,sha=digest,cfg=json.loads((base/'motion.json').read_text()),prompts=json.loads((base/'prompts.json').read_text()))
 extract(SRC/'cheap.py',['setup','norm','features'],ns)
 t=tick();model=ns['setup']();setup=tick()-t
 meta=ns['features'](dict(source_id=v.stem,polygon_normalized=json.dumps(roi[v.name[:3]]),camera=v.name[:3]),dict(path=str(v),video_start=0),600,False,*model,digest(v))
 with np.load(D/(v.stem+'.npz')) as new,np.load(L/(v.stem+'.npz')) as old:
  err={key:float(np.nanmax(np.abs(new[key]-old[key]))) for key in ['clip','G','L']}
  assert max(err.values())<1e-5,err
 res=dict(setup=setup,index=meta['total_s'],motion=meta['motion_s'],clip=meta['clip_s'],max_delta=max(err.values()))
 (D/'prescan.json').write_text(json.dumps(res));print(res)
def tool(v):
 sys.path.insert(0,str(Path(c['research'])/'experiments/teg_plannet_formal/src'))
 import live_tool,mapped_video
 mapped_video.mapped_pts=pts
 extract(SRC/'online.py',['reader'],globals())
 live_tool.reader=reader
 a=live_tool.Visual(c,v,D)
 a.ns['roi'].write_text(json.dumps({'points':np.rint(np.array(roi[v.name[:3]])*[2560,1440]).astype(int).tolist()}))
 return a
def sample(v,ids):
 a=tool(v)
 for i in ids:
  pred,stats=a.observe(i);torch.cuda.synchronize()
  df=a.ns['df'];tracks=df.track_id.value_counts().tolist() if len(df) else []
  r=dict(i=i,video=v.stem,tracks=tracks,rows=len(df),pred=pred,**stats)
  (D/f'check_{v.stem}_{i}.json').write_text(json.dumps(r,default=float))
  print(v.stem,i,len(df),len(pred),stats['tracker_calls'])
def timed(v,m):
 inputs,ker=get('inputs')
 uid=next(k for k,x in questions().items() if x['video']==v.stem and x['behavior']=='walking')
 d=inputs[uid];seq=[];stats=[];start=tick()
 a=tool(v);torch.cuda.synchronize();loaded=tick()
 def ask(i):
  pred,s=a.observe(i);torch.cuda.synchronize()
  seq.append(i);stats.append(s)
  first=a.times[np.searchsorted(a.times,i*5)]
  atoms=tuple((i*5 if abs(x['start_s']-first)<1e-6 else x['start_s'],x['end_s'],x['class_confidence']) for x in pred if x['pred']=='Walking' and x['end_s']>x['start_s'])
  return atoms,bool(pred),s['frames'],s['behavior_calls']
 path=p.plan(d,m,10,42,ker,ask)
 end=tick();tot=pd.DataFrame(stats).sum().to_dict()
 charged=m=='Tadd' or any(z['why']=='fallback' for z in path)
 res=dict(method=m,init=loaded-start,wall=end-start,overhead=end-loaded-tot['seek_s']-tot['vision_wall_s'],need_index=charged,**tot)
 (D/f'online_{m}.json').write_text(json.dumps(dict(path=path,r=res),default=float))
 print(res)
if __name__=='__main__':
 task=sys.argv[1];v=V/(sys.argv[2]+'.mp4')
 if task=='index':prescan(v)
 elif task=='sample':sample(v,list(map(int,sys.argv[3:])))
 else:timed(v,task)
