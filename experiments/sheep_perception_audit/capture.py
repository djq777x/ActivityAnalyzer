"""Instrument only the frozen invocation in an isolated process. Keep exact PTS and track provenance."""
from base import *
import cv2
if len(sys.argv)>1:
 import gpu
def worker(v):
 import gpu,torch
 a=gpu.tool(src(v));ns=a.ns
 roi=json.loads((D/'geometry.json').read_text())[v[:3]]
 poly=np.rint(np.array(roi)*[2560,1440]).astype(np.int32)
 X,Y,W,H0=cv2.boundingRect(poly)
 frame=[];orig=ns['Detector'].track;update=ns['BYTETracker'].update
 def log_track(**kw):
  assert kw['source'].shape[:2]==(H0,W)
  frame.append([])
  return orig(**kw)
 def log_update(self,dets,*args,**kw):
  for xy,c in zip(dets.xyxy,dets.conf):
   frame[-1].append([*map(float,xy+[X,Y,X,Y]),float(c)])
  return update(self,dets,*args,**kw)
 ns['Detector'].track=staticmethod(log_track)
 ns['BYTETracker'].update=log_update
 ids=list(dict.fromkeys(i for x in cases() if v==x['v'] for i in range(x['start']//5,x['end']//5)))
 if len(sys.argv)>2 and sys.argv[2]=='missing_lying':
  ids=[i for i in range(120) if i not in ids and any(w['q']=='lying' for w in atoms(v,i))]
 if len(sys.argv)>2 and sys.argv[2]=='other_d16':
  ids=[i for i in range(120) if i not in ids and not any(w['q']=='lying' for w in atoms(v,i))]
 if len(sys.argv)>2 and sys.argv[2]=='D01_tracks':
  ids=[i for i in range(120) if i not in ids and read(v,i)['runtime']['tracker_calls']>0 and not read(v,i)['preds']]
 for j,i in enumerate(ids):
  out=boxes(v,i)
  if out.exists():continue
  frame.clear();start=time.perf_counter()
  pr,m=a.observe(i);torch.cuda.synchronize()
  ref=read(v,i);old=ref['runtime'];df=ns['df']
  assert len(frame)==old['frames']==m['frames'] and len(df)==old['rows'] and len(pr)==len(ref['preds'])
  assert sum(bool(x) for x in frame)==old['tracker_calls']==m['tracker_calls']
  assert all(x['track_uid']==y['track_uid'] and x['pred']==y['pred'] and max(abs(x[k]-y[k]) for k in ('start_s','end_s','class_confidence'))<1e-5 for x,y in zip(pr,ref['preds']))
  tr=[[] for _ in frame]
  for r in df.itertuples():
   tr[int(r.frame_id)].append([r.x1,r.y1,r.x2,r.y2,r.confidence,int(r.track_id)])
  with gzip.open(out.with_suffix('.tmp'),'wt') as f:json.dump(dict(det=frame,track=tr,seconds=time.perf_counter()-start),f)
  out.with_suffix('.tmp').rename(out)
  print(v,j+1,len(ids),i,len(df),len(pr),round(time.perf_counter()-start,2),flush=True)
def raw():
 import gpu,torch
 sys.path.insert(0,str(root))
 from ultralytics import RTDETR
 model=RTDETR(str(root/cfg['det']))
 for x in cases():
  if x['kind']!='A':continue
  out=D/'roi'/(x['code']+'.json')
  if out.exists():continue
  class Stub:pass
  st=Stub();v=x['v'];i=x['i'];st.times=pts(v);st.video=src(v)
  gpu.extract(H/'online.py',['reader'],gpu.__dict__)
  frames,*_=gpu.reader(st,i);records=[]
  for im in frames:
   result=model.predict(source=im,imgsz=640,conf=.30,iou=.50,device=0,verbose=False)[0]
   records.append(result.boxes.data.cpu().numpy().tolist())
  del frames
  jwrite(out,records);print('full ROI comparison',x['code'],sum(map(len,records)))
if __name__=='__main__':
 if len(sys.argv)>1:
  if sys.argv[1]=='raw':raw()
  else:worker(sys.argv[1])
 else:
  for c in ['D01','D16','D03','D02']:
   for v in sorted(set(x['v'] for x in cases() if x['v'].startswith(c))):
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,v],check=True)
   if c=='D01':subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'raw'],check=True)
