from vision import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
def audit(v):
 p=V/v;u=videos[v];assert u['offset']==u['start']==0 and u['end']==600
 t=pts(p);assert 599.7<t[-1]<600.2
 roi,=[r for r in project['rois'] if r['camera']==v[:3]]
 rev=[r['class'] for r in project['reviews'] if r['video']==u['id'] and r['roi']==roi['id']]
 assert len(set(rev))==len(rev)==8
 for r in project['events']:
  if r['video']==u['id']:assert r['roi']==roi['id'] and r['class'] in rev and r['reviewed']
 with p.open('rb') as f:
  h=hashlib.sha256()
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return dict(video=p.stem,camera=v[:3],bytes=p.stat().st_size,sha256=h.hexdigest(),pts_count=len(t),last=t[-1],max_gap=np.diff(t).max(),reviews=len(rev))
if __name__=='__main__':
 ims=[];windows=[]
 for v in sorted(videos):
  p=V/v;t=pts(p)
  for i in range(120):
   ts=t[(t>=i*5)&(t<i*5+5)];gap=np.diff(np.r_[5*i,ts,5*i+5]).max()
   windows.append(dict(video=p.stem,window=i,frames=len(ts),gap=gap,valid=gap<=.200001))
  cap=cv2.VideoCapture(str(p));ok,img=cap.read();assert ok
  cv2.polylines(img,[poly(p)],True,(0,255,255),4);im=cv2.resize(img,(320,180));cv2.putText(im,p.stem[:3],(8,25),0,.7,(0,255,0),1);ims.append(im)
  for s in [300,598]:
   cap.set(0,s*1000);assert cap.read()[0]
  cap.release()
 cv2.imwrite(str(L/'check.jpg'),np.vstack([np.hstack(ims[i:i+3]) for i in range(0,15,3)]))
 z=pd.DataFrame(windows);print(z[~z.valid],flush=True);z.to_csv(H/'windows.csv',index=False)
 pd.DataFrame(map(audit,sorted(videos))).to_csv(H/'source_mapping.csv',index=False)
