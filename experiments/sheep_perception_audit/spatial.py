from metrics import *
import cv2 as cv
from collections import Counter
def describe():
 data=[];proxy=[];roi=json.loads((D/'geometry.json').read_text());proj=json.loads(next(V.glob('sheep_project*.json')).read_text(encoding='utf-8-sig'))
 for j,v in enumerate(vids(),1):
  u=next(m for m in proj['videos'] if m['filename']==v+'.mp4')
  a=u['proxy_chunks']['0'];proxy.append(dict(video='V%02d'%j,cam=v[:3],seek_s=a['seek_s'],start_s=a['source_start_s'],proxy_duration=a['decoded_duration_s'],video_minus_format=a['source_video_start_time']-a['source_format_start_time'],review_classes=len({r['class'] for r in proj['reviews'] if r['video']==u['id']})))
 save(pd.DataFrame(proxy),'proxy_origins')
 for x in cases():
  if x['v'].startswith('D16'):continue
  v=x['v'];i=x['i'];b=readbox(v,i)
  det=[w for f in b['det'] for w in f];cnt=Counter(w[5] for f in b['track'] for w in f)
  row=dict(case=x['code'],stage=x['kind'],frames=len(b['det']),updates=sum(map(bool,b['det'])),inputs=len(det),max_det=max((w[4] for w in det),default=None),can_start=sum(w[4]>=.6 for w in det),tracks=len(cnt),max_rows=max(cnt.values(),default=0),rows=sum(cnt.values()),outputs=len(atoms(v,i)))
  if x['kind']=='A':
   poly=np.rint(np.array(roi[v[:3]])*[2560,1440]).astype('int32')
   full=json.loads((D/'roi'/(x['code']+'.json')).read_text())
   assert len(full)==len(b['det'])
   allbox=[s for f in full for s in f]
   def inside(r):return sum(cv.pointPolygonTest(poly,((a+c)/2,b*(1-r)+d*r),False)>=0 for a,b,c,d,*_ in allbox)
   row.update(unmasked_frames=sum(map(bool,full)),unmasked=len(allbox),center_in=inside(.5),foot_in=inside(1),median_width=np.median([w[2]-w[0] for w in allbox]) if allbox else None,median_height=np.median([w[3]-w[1] for w in allbox]) if allbox else None)
  data.append(row)
 save(pd.DataFrame(data),'replay_sample')
def spatial():
 rows=[];tot=[];u,_=get('inputs');b=get('observed')
 for j,v in enumerate(vids(),1):
  if not v.startswith('D16'):continue
  video='V%02d'%j;tt=pts(v)
  idx={x['behavior']:k for k,x in questions().items() if x['video']==v}
  remain={q:Counter(p.view(b[k],u[k]['rule'],True)['kept']) for q,k in idx.items()}
  for i in range(120):
   tr=readbox(v,i)['track'];t=tt[(tt>=i*5)&(tt<i*5+5)]
   assert len(t)==len(tr)
   by={}
   for sec,f in zip(t,tr):
    for l,h,r,y,c,k in f:by.setdefault(k,[]).append([sec,(l+r)/2,(h+y)/2,r-l,y-h,c])
   for a in sorted(atoms(v,i),key=lambda w:(w['a'],-w['c'])):
    q=a['q'];key=(a['a'],a['b'],a['c'])
    if remain[q][key]<=0:continue
    remain[q][key]-=1
    m=np.array(by[a['id']]);m=m[(m[:,0]>=a['a']-1e-6)&(m[:,0]<a['b'])]
    assert len(m)
    _,x,y,w,h,c=np.median(m,axis=0)
    zone='board' if y>=1320 and 240<=x<=500 else 'text' if y>=1320 and 1700<=x<=2180 else 'other'
    dif=np.linalg.norm(np.diff(m[:,1:3],axis=0),axis=1)
    rows.append(dict(video=video,zone=zone,x=x,y=y,width=w,height=h,det=c,frames=len(m),max_shift=max(dif,default=0),**a))
  assert all(not sum(c.values()) for c in remain.values())
 df=pd.DataFrame(rows);df.to_csv(D/'d16_e5_locations.csv',index=False)
 for video,t in [('both',df),*df.groupby('video')]:
  for q,z in t.groupby('q'):
   def seconds(g):return sum(union(zip(a.a,a.b)) for _,a in g.groupby('video'))
   s=seconds(z);other=seconds(z[z.zone=='other'])
   for label,g in [('all',z),*z.groupby('zone')]:
    tot.append(dict(video=video,q=q,zone=label,segments=len(g),local_ids=len(g.drop_duplicates(['video','i','id'])),windows=len(g.drop_duplicates(['video','i'])),seconds=seconds(g),total_s=s,exclusive_fixed_s=s-other,exclusive_share=ratio(s-other,s),med_conf=g.c.median(),med_det=g.det.median(),med_w=g.width.median(),med_h=g.height.median(),high=(g.c>=.9).sum(),jump_gt100px=(g.max_shift>100).sum()))
 out=pd.DataFrame(tot);save(out,'d16_spatial')
 print(out[(out.video=='both')&out.q.isin(['standing','lying'])].round(3).to_string(index=False))
if __name__=='__main__':describe();spatial()
