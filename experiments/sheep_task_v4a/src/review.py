from reference import *
import cv2,os
qs={x['group']:x for x in map(json.loads,(D/'queries.jsonl').read_text(encoding='utf8').splitlines())}
def review():
 g=gold();paths=read('paths20');rows=[];sheets=[]
 for uid in ['Q06','Q47','Q22','Q45']:
  x=qs[uid];p=paths[uid,42,'L'][-1]['ret']
  if not p:continue
  l,r,c=p
  v=cv2.VideoCapture(str(Path(os.environ['SHEEP_DATA'])/(x['video']+'.mp4')))
  ims=[]
  for t in np.linspace(l+.1*(r-l),r-.1*(r-l),3):
   v.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=v.read();assert ok
   ims.append(cv2.resize(im,(416,234)))
  v.release()
  sheets.append(np.hstack(ims))
  rows.append(dict(uid=uid,target=x['behavior'],l=l,r=r,conf=c,match=hit(p,g[uid]['events'])))
 cv2.imwrite(str(D/'review.jpg'),np.vstack(sheets));print(pd.DataFrame(rows))
 pd.DataFrame(rows).to_csv(D/'review.csv',index=False)
def extra():
 z=Path(os.environ.get('SHEEP_HISTORY',str(Path(os.environ['SHEEP_DATA']).parent/'9月')))
 if not (z/'annotation_progress.csv').exists():print('no supplemental data');return
 h=pd.read_csv(z/'annotation_progress.csv');d=pd.read_csv(z/'events.csv');out=[]
 for uid,x in qs.items():
  v=x['video'];q=x['behavior'];y=gold()[uid]
  if y['excluded'] or q not in ['walking','eating']:continue
  for r in h.itertuples():
   if r.video_id[:3]!=v[:3] or r.video_id[4:12]==v[4:12] or r.video_id[12:14]!=v[12:14] or not (6<=int(v[12:14])<10 or 17<=int(v[12:14])<22):continue
   if json.loads(r.reviewed_intervals)!=[[0,600]] or json.loads(r.unassessable_intervals):continue
   a=d[(d.video_id==r.video_id)&(d.event_class==q)].sort_values('start_time')
   if not len(a):continue
   intervals=[]
   for i in a.itertuples():
    if intervals and i.start_time<=intervals[-1][1]:intervals[-1]=(intervals[-1][0],max(intervals[-1][1],i.end_time))
    else:intervals.append((i.start_time,i.end_time))
   out.append(dict(camera=x['camera'],hour=v[12:14],behavior=q,source1=y['occ'],source2=length(intervals,0,600)/600,roi_equivalence='unknown'))
 print(out)
 if out:save(pd.DataFrame(out),'supplement')
if __name__=='__main__':review();extra()
