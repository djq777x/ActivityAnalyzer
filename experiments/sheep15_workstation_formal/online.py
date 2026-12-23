from replay import *
import vision,cheap,tempfile,re
def reader(a,w):
 l,r=map(int,np.searchsorted(a.times,[5*w,5*w+5]))
 start=time.perf_counter()
 cmd=[ff,'-hide_banner','-nostats','-nostdin','-threads','3','-ss',str(5*w),'-i',str(a.video),'-map','0:v','-vf','showinfo=checksum=0','-frames:v',str(r-l),'-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
 with tempfile.TemporaryFile() as log,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as p:
  frames=[np.frombuffer(p.stdout.read(2560*1440*3),np.uint8).reshape(1440,2560,3) for _ in range(l,r)]
  assert p.wait()==0
  log.seek(0)
  tt=np.array([int(x)/90000 for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',log.read())][:r-l])+5*w
  assert np.allclose(tt,a.times[l:r],atol=.00002,rtol=0),(w,tt[:3],a.times[l:l+3])
 return frames,l,r,dict(seek_s=time.perf_counter()-start)
def single(v,q,j,k,method):
 t=time.perf_counter;start=t();path=V/(v+'.mp4')
 cheap_time=0;threshold={};net=None;scan_s=0;torch.cuda.reset_peak_memory_stats()
 if method.startswith('TES'):
  with tempfile.TemporaryDirectory() as work:
   cheap.C=cheap.R=Path(work)
   model=cheap.setup();meta=cheap.scan(path,model);scan_s=meta['total_s']
   with np.load(Path(work)/(v+'.npz')) as src:data=src['G'],src['L'],src['clip']
  cheap_time=t()-start
  if 'A2' in method:
   net=load_net(v[:3],42)
   if method.endswith('RIG'):
    z=pd.read_csv(H/'thresholds.csv')
    threshold=json.loads(z[(z.file==f'{v[:3]}_42_A2_TES_True')&(z.rule=='S7')&(z.scope=='all')&(z.tol==.03)].thresholds.item())
 init=t();a=vision.load(path)
 import live_tool
 live_tool.reader=reader
 torch.cuda.synchronize();startup=t()-init
 obs={};counters=[];seq=[];lat=0
 def query(w):
  nonlocal lat
  if w not in obs:
   now=t();a.probs.clear()
   pred,m=a.observe(int(w));torch.cuda.synchronize();lat+=t()-now
   counters.append(m);seq.append(int(w));obs[w]=evidence(pred,q)
  return obs[w]
 trace=[];planning=t()
 if method.startswith('TES'):
  e=Env(v,q,data,query)
  if net:h,trace=walk(e,k,j,'TES',net,True,threshold)
  else:h=e.init(k,'TES')
 else:h=grid(k,valid(v)) if method=='Uniform' else np.flatnonzero(valid(v))
 p=merge([(a,b) for i in h for a,b,_ in query(i)])
 assert list(h)==seq
 answer_start=t();answer=[bool(p),len(p),p][j];torch.cuda.synchronize();wall=t()-start
 row=dict(video=v,target=q,task=jobs[j],k=k,method=method,used=len(h),windows=seq,answer=answer,wall=wall,load_s=startup,cheap_s=cheap_time,visual_s=lat,other_s=wall-cheap_time-lat-startup,peak_mb=torch.cuda.max_memory_allocated()/2**20,**pd.DataFrame(counters).sum().to_dict())
 row.update(answer_s=t()-answer_start,plan_s=answer_start-planning-lat,scan_s=scan_s,first_window_s=counters[0]["vision_wall_s"],observed_s=len(h)*5)
 # Compare only after answer and wall clock are frozen
 lib=library(v);ref=merge([(a,b) for i in h for a,b,_ in evidence(lib[i]['preds'],q)])
 row.update(equal_intervals=p==ref,**assess(p,tuple(events(v,q)),j))
 if net:
  e.observe=lambda i:evidence(lib[i]['preds'],q)
  row['equal_path']=walk(e,k,j,'TES',net,True,threshold)[0]==h
 return row
if __name__=='__main__':
 if len(sys.argv)>2:
  name,v,q,j,k,method=sys.argv[1:];row=single(v,q,int(j),int(k),method)
  (L/name).write_text(json.dumps(row,default=float))
 else:
  first=[next(n[:-4] for n in sorted(videos) if n.startswith(cam)) for cam in cams]
  subset=[(v,'walking',0) for v in first]
  qs=subset+[x for x in itertools.product([n[:-4] for n in videos],cats,range(3)) if x not in subset]
  for k in [24,12,48]:
   for v,q,j in qs:
    if '--pilot' in sys.argv and (k!=24 or (v,q,j) not in subset):continue
    for method in ['Uniform','TES','TES-A2-fixed','TES-A2-RIG','Full']:
     name=f'online_{v}_{q}_{j}_{k}_{method}.json'
     if (L/name).exists():continue
     subprocess.run([sys.executable,'-B','-X','utf8',__file__,name,v,q,str(j),str(k),method],check=True)
     pd.DataFrame([json.loads(p.read_text()) for p in L.glob('online_*.json')]).to_csv(H/'online_timing.csv',index=False)
