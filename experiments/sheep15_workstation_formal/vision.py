from pathlib import Path
import os,sys,json,hashlib,subprocess,time,cv2,numpy as np,pandas as pd
H=Path(__file__).resolve().parent
L=H/'local';L.mkdir(exist_ok=True)
V=Path(os.environ['SHEEP_DATA']);A=Path(os.environ['SHEEP_AGENT'])
c=json.loads((A/'config/teg.json').read_text('utf-8-sig'))
ff=c['ffmpeg'];os.environ['TEG_FFMPEG']=ff
sys.path.insert(0,str(A))
J=next(V.glob('sheep_project*.json'))
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(J)=='a31881422523cd24efc3757e841f8474fbfe624c664f0d05beb37dfbffbf584a',sha(J)
project=json.loads(J.read_text('utf-8-sig'))
videos={v['filename']:v for v in project['videos']}
assert set(videos)=={v.name for v in V.glob('*.mp4')} and len(videos)==15
def poly(v):
 r,=[r for r in project['rois'] if r['camera']==v.name[:3]]
 return np.rint(np.array(r['points'])*[2560,1440]).astype('int32')
def pts(v):
 p=L/(v.stem+'.npy')
 if not p.exists():
  a=json.loads(subprocess.check_output([str(Path(ff).with_name('ffprobe.exe')),'-v','error','-select_streams','v:0','-show_entries','packet=pts_time:stream=width,height,codec_name','-of','json',str(v)]))
  s=a['streams'][0];assert [s['width'],s['height'],s['codec_name']]==[2560,1440,'hevc']
  t=np.sort([float(x['pts_time']) for x in a['packets']]);assert np.diff(t).min()>0
  np.save(p,t-t[0])
 return np.load(p)
def load(v):
 import live_tool,mapped_video,torch
 mapped_video.mapped_pts=pts
 a=live_tool.Visual(c,v,L)
 a.ns['roi'].write_text(json.dumps({'points':poly(v).tolist()}))
 old=a.ns['inference'];a.probs=[]
 def classify(*args):
  p=old(*args);a.probs.append(p.tolist());return p
 a.ns['inference']=classify
 print(torch.cuda.get_device_name(),sys.modules['ultralytics'].__file__,flush=True)
 return a
def run(name,smoke=False):
 directory=L/Path(name).stem;directory.mkdir(exist_ok=True)
 if (directory/'done').exists():return
 v=V/name;t=pts(v);a=load(v)
 process=subprocess.Popen([ff,'-nostdin','-threads','3','-v','error']+([] if v.stem=='D15_20260912184209' else ['-xerror'])+['-i',str(v),'-map','0:v','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE)
 import live_tool,torch
 def reader(obj,w):
  l,r=np.searchsorted(t,[5*w,5*w+5]);tic=time.perf_counter()
  frames=[np.frombuffer(process.stdout.read(2560*1440*3),np.uint8).reshape(1440,2560,3) for _ in range(l,r)]
  return frames,int(l),int(r),dict(read_s=time.perf_counter()-tic)
 live_tool.reader=reader
 try:
  for i in range(120):
   a.probs.clear();start=time.perf_counter()
   if i in [90,91] and v.stem=='D15_20260912184209':reader(a,i);continue
   f=directory/f'{i}.json'
   if f.exists():reader(a,i);continue
   pr,m=a.observe(i);torch.cuda.synchronize()
   assert len(pr)==len(a.probs)
   for p,b in zip(pr,a.probs):p['prob']=b
   df=a.ns['df'];m.update(rows=len(df),total=time.perf_counter()-start)
   m.update(tracks=int(df.track_id.nunique()) if len(df) else 0)
   tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(runtime=m,preds=pr),default=float));tmp.replace(f)
   print(v.stem,i,m,len(pr),flush=True)
   if smoke and pr:break
  if not smoke:
   assert not process.stdout.read(1) and process.wait()==0
   (directory/'done').touch()
 finally:process.kill();process.wait()
if __name__=='__main__':
 import subprocess
 if len(sys.argv)>1:run(sys.argv[1])
 else:
  for v in sorted(videos):
   subprocess.run([sys.executable,'-B','-X','utf8',__file__,v],check=True)
