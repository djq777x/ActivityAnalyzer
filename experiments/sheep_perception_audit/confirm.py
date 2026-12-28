"""Additional association check. Scores and spatial inputs are the replayed detector outputs."""
from base import *
from types import SimpleNamespace
import cv2 as cv
sys.path.insert(0,str(root))
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace,yaml_load
args=IterableSimpleNamespace(**yaml_load(str(root/'ultralytics/cfg/trackers/bytetrack.yaml')))
geo=json.loads((D/'geometry.json').read_text())
r=[]
for w in pd.read_csv(D/'d01_details.csv').itertuples():
 if w.stage!='B':continue
 tracker=BYTETracker(args=args,frame_rate=30)
 v=vids()[int(w.video[1:])-1];i=w.window
 x,y,_,_=cv.boundingRect(np.rint(np.array(geo['D01'])*[2560,1440]).astype('int32'))
 seen=set();pending=set();activated=set();removed=set()
 for j,f in enumerate(readbox(v,i)['det']):
  if not f:continue
  a=np.array(f,np.float32)
  # Class is unavailable in the box dump and unused for ByteTrack association.
  out=tracker.update(SimpleNamespace(conf=a[:,4],xyxy=a[:,:4]-np.float32([x,y,x,y]),cls=np.full(len(f),np.nan)))
  assert len(out)==0
  for k in tracker.tracked_stracks:
   seen.add(k.track_id)
   if k.is_activated:activated.add(k.track_id)
   else:pending.add(k.track_id)
  removed.update(k.track_id for k in tracker.removed_stracks)
 assert tracker.frame_id==w.updates
 r.append(dict(video=w.video,window=i,eligible=w.eligible,initialized=len(seen),pending_seen=len(pending),removed=len(removed),activated=len(activated),end_pending=len(pending-removed)))
a=pd.DataFrame(r)
assert len(a)==45
a.to_csv(D/'association.csv',index=False)
print(a[a.eligible>0].to_string(index=False))
save(a.groupby(['video','eligible','initialized','pending_seen','removed','activated','end_pending']).size().rename('windows').reset_index(),'association')
