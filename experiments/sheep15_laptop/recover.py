"""Only consumes label-free input manifests. FFmpeg decodes sequentially from the first source video frame."""
import os,sys,time,re,hashlib,json,csv,subprocess,traceback
from pathlib import Path
import av,cv2,numpy as np,torch,clip
from PIL import Image
from global_activity import make_roi,compute_global
from local_activity import compute_local
D=Path(__file__).resolve().parent
C=D/'cache';C.mkdir(exist_ok=True)
R=D/'roi_local';R.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((D/'local_checks'/name).open(encoding='utf-8-sig')))
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,obj):
 t=p.with_suffix('.part')
 t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
clock=time.perf_counter
cfg=json.loads((D/'motion.json').read_text())
prompts=json.loads((D/'prompts.json').read_text())
ff=Path(os.environ['FFBIN'])/'ffmpeg.exe'
device='cuda' if torch.cuda.is_available() else 'cpu'
def sync():
 if device=='cuda':torch.cuda.synchronize()
def norm(x):return torch.nn.functional.normalize(x.float(),dim=-1)
def features(r,s,limit,hw,model,prep,text,fp):
 v=r['source_id'];N=limit//5;name=v+".recovered" if limit==600 else 'smoke'
 ptsfile=C/(name+'.stderr')
 ptsfile.parent.mkdir(exist_ok=True)
 poly=json.loads(r['polygon_normalized'])
 mask=make_roi((360,640),{'roi':poly})
 ptsxy=np.asarray(poly)*[639,359];xy=np.rint(ptsxy).astype(np.int32)
 err=float(np.abs(xy/[639,359]-poly).max())
 assert err<=.5/359+1e-8
 x,y,w,ht=cv2.boundingRect(xy)
 counts=mask.reshape(8,45,8,80).sum((1,3))
 filt="setpts=PTS-STARTPTS,trim=end=%d,showinfo=checksum=0,select='isnan(prev_t)+gt(floor(t*10+0.00001),floor(prev_t*10+0.00001))',"%limit
 filt+=("scale_cuda=640:360:interp_algo=bilinear,hwdownload,format=nv12" if hw else "scale=640:360:flags=area")+",format=bgr24"
 cmd=[str(ff),'-nostdin','-hide_banner','-nostats','-threads','3','-filter_threads','2']
 if hw:cmd+=['-hwaccel','cuda','-hwaccel_output_format','cuda']
 cmd+=['-i',s['path'],'-an','-sn','-dn','-map','0:v:0','-vf',filt,'-fps_mode','passthrough','-enc_time_base','1:90000','-c:v','rawvideo','-threads:v','1','-f','nut','pipe:1']
 start=clock()
 prev=None;mt=ct=0.;times=[];target=(np.arange(N)[:,None]*5+[.5,2.5,4.5]).flatten()
 usable=np.setdiff1d(np.arange(N),[90,91]);target=target.reshape(N,3)[usable].ravel()
 mtimes=[];ctimes=[];gm=[];lm=[];batch=[];zs=[];bs=24
 if device=='cuda':torch.cuda.reset_peak_memory_stats()
 def flush():
  nonlocal bs
  while batch:
   try:
    with torch.inference_mode():
     z=norm(model.encode_image(torch.stack(batch[:bs]).to(device))).cpu().numpy()
    zs.extend(z);del batch[:bs]
   except torch.cuda.OutOfMemoryError:
    if bs<=1:raise
    torch.cuda.empty_cache();bs//=2
 with ptsfile.open('wb') as log:
  proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log)
  try:
   class Pipe:
    def read(self,n):return proc.stdout.read(n)
   with av.open(Pipe(),format='nut') as stream:
    for f in stream.decode(video=0):
     u=float(f.pts*f.time_base);times.append(u)
     if not 0<=u<limit:raise ValueError('timestamp '+str(u))
     ig=round(u*100000)//20000
     if len(times)>1 and u<=times[-2]:raise ValueError('nonmonotonic')
     motion=not mtimes or ig>round(mtimes[-1]*100000)//20000
     visual=len(ctimes)<len(target) and u+1e-6>=target[len(ctimes)]
     if not (motion or visual):continue
     img=f.to_ndarray(format='bgr24')
     if len(times)==1:
      sample=img.copy()
      cv2.polylines(sample,[xy],True,(30,255,240),2)
      path=R/(r['camera']+'.jpg')
      if not path.exists():cv2.imencode('.jpg',sample)[1].tofile(str(path))
     if motion:
      t=clock()
      gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
      gray[~mask]=0
      gray=cv2.GaussianBlur(gray,(5,5),0)
      if prev is not None:
       signed=gray.astype(np.int16)-prev
       offset=np.median(signed[mask])
       active=(abs(signed.astype(np.float32)-offset)>15)&mask
       hits=active.reshape(8,45,8,80).sum((1,3))
       gm.append(hits.sum()/counts.sum())
       lm.append(np.sort(hits[counts>0]/counts[counts>0])[-3:].mean())
       if len(gm)==1:
        a,b,c=compute_global(prev,gray,mask,cfg)
        assert np.isclose(a['global_score'],gm[-1]) and np.isclose(compute_local(b,c,mask,cfg)['local_topk'],lm[-1])
      prev=gray;mtimes.append(u);mt+=clock()-t
     if visual:
      t=clock()
      img[~mask]=[104,117,123]
      roi=Image.fromarray(img[y:y+ht,x:x+w,::-1])
      side=max(w,ht)
      sq=Image.new('RGB',(side,side),(123,117,104));sq.paste(roi,((side-w)//2,(side-ht)//2))
      batch.append(prep(sq));ctimes.append(u)
      if len(batch)>=bs:flush()
      ct+=clock()-t
   if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
 t=clock();flush();sync();ct+=clock()-t
 log=ptsfile.read_text(encoding='utf8',errors='replace')
 raw=np.array([int(v)/90000 for v in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',log)])
 if not len(raw) or raw[0]!=0 or np.any(np.diff(raw)<=0):raise ValueError('invalid raw PTS')
 assert np.allclose(raw[np.r_[True,np.diff(np.floor(raw*10+.00001))>0]],times,atol=.001)
 assert len(target)==len(ctimes) and np.all((np.array(ctimes)-target)<.2)
 ti=np.array(mtimes[1:]);features=np.column_stack((gm,lm))
 motion=np.array([features[(ti>=i*5)&(ti<i*5+5)].mean(0) for i in range(N)])
 Z=np.full((N,3,512),np.nan,dtype=np.float32)
 Z[usable]=np.stack(zs).reshape(len(usable),3,-1)
 motion[[90,91]]=np.nan
 assert np.any((raw>450)&(raw<451)) and 6.7<np.diff(raw).max()<6.9
 scores=(Z@text.T).mean(1)
 assert np.isfinite(motion[usable]).all() and np.isfinite(scores[usable]).all()
 windows=[]
 for i in range(N):
  a=i*5;b=a+5;ts=raw[(raw>=a)&(raw<b)]
  gap=float(np.diff(np.r_[a,ts,b]).max())
  num=int(((ti>=a)&(ti<b)).sum())
  windows.append(dict(video=v,window=i,start=a,end=b,frames=len(ts),first=float(ts[0]),last=float(ts[-1]),gap=gap,motion_samples=num,valid=bool(num>=20 and gap<=.2+1e-6)))
 meta=dict(video=v,camera=r['camera'],fingerprint=fp,hw=hw,pts_origin=float(s['video_start']),nframes=len(raw),first=float(raw[0]),last=float(raw[-1]),max_gap=float(np.diff(raw).max()),valid=sum(w['valid'] for w in windows),motion_s=mt,clip_s=ct,total_s=clock()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0,roi_fraction=float(mask.mean()),roi_reverse_error=err,clip_batch=bs,images=len(zs))
 path=C/(name+'.npz');tmp=path.with_suffix('.part')
 with tmp.open('wb') as out:np.savez_compressed(out,raw=raw,mtimes=mtimes,ctimes=ctimes,G=motion[:,0],L=motion[:,1],clip=scores,Z=Z,text=text,meta=json.dumps(meta),windows=json.dumps(windows))
 tmp.replace(path)
 print(meta,flush=True)
 return meta
def main():
 cv2.setNumThreads(1);torch.set_num_threads(2)
 weights=Path(os.environ['CLIP_WEIGHT'])
 sha=h(weights);assert sha=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
 t=clock()
 model,prep=clip.load(str(weights),device=device,jit=False)
 model.eval()
 with torch.inference_mode():text=norm(model.encode_text(clip.tokenize(list(prompts.values())).to(device))).cpu().numpy()
 sync()
 setup=dict(setup_s=clock()-t,device=device,torch=torch.__version__,cuda=torch.version.cuda,weight=sha,clip_code=h(Path(clip.__file__).parent/'clip.py'),ffmpeg=h(ff),code=h(Path(__file__)),motion=h(D/'motion.json'),prompts=prompts)
 if not (C/'setup.json').exists():atomic(C/'setup.json',setup)
 print(setup,flush=True)
 sources={x['video_id']:x for x in read('source_check_local.csv')}
 rows=read('roi_manifest.csv')
 for r in rows:
  if r['source_id']!='D15_20260912184209':continue
  limit=10 if r is rows[0] and 'tested' not in locals() else 600
  tested=True
  s=sources[r['video_id']];v=r['source_id']
  assert s['status']=='ok' and Path(s['path']).stat().st_size==int(r['expected_bytes'])
  fp=hashlib.sha256(str((r,limit,Path(s['path']).stat().st_mtime_ns,{k:val for k,val in setup.items() if k!='setup_s'})).encode()).hexdigest()
  path=C/(v+'.recovered.npz')
  if path.exists():
   with np.load(path) as z:
    if json.loads(str(z['meta']))['fingerprint']==fp:print('resume',v);continue
  for hw in [False]:
   try:
    meta=features(r,s,limit,hw,model,prep,text,fp)
    if limit==10:assert meta['valid']==2
    break
   except Exception as e:
    traceback.print_exc()
    if not hw:
     atomic(C/(v+'.failure.json'),dict(video=v,error=repr(e)))
     raise
if __name__=='__main__':main()

