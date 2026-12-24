from compare import *
def main():
 rows=[];support=[];examples=[]
 for v,q in itertools.product(vs,cats):
  h=ids(v,q,120,'Full');t=gt(v,q);r=frozen(v,q)
  p,g=rebuild([z for i in h for z in source(v,q).observe(i)],h,(0,*r[1:]))
  rows.append(dict(video=v,target=q,**stats(p,t,g)))
  for i in h:
   x=lib(v)[i];d=x['runtime']
   support.append(dict(video=v,target=q,window=i,frames=d['frames'],detector=d['detector_calls'],track_frames=d['tracker_calls'],roi_rows=d['rows'],tracks=d['tracks'],classifications=len(x['preds']),positive=len(unit(v,q,i)),unknown=not x['preds']))
  if (v,q)==('D02_20260910185824','eating') or (q=='walking' and t and v==vs[1]):
   for l,u in t[:1]:
    cap=cv2.VideoCapture(str(V/(v+'.mp4')))
    stack=[]
    for sec in np.linspace(l,u,5):
     ix=int(np.searchsorted(pts(V/(v+'.mp4')),sec));cap.set(1,ix);ok,img=cap.read()
     if not ok:continue
     cv2.polylines(img,[poly(V/(v+'.mp4'))],True,(0,255,255),3)
     z=cv2.resize(img,(768,432),interpolation=cv2.INTER_AREA);cv2.putText(z,f'{v[:3]} {sec:.2f}',(10,20),0,.55,(0,255,255),1);stack.append(z)
    cap.release()
    if stack:cv2.imwrite(str(private/(q+'.jpg')),np.vstack(stack[:3]))
 save(1,'minus_seam',rows)
 pd.DataFrame(support).to_csv(folder(1)/'window_chain.csv.gz',index=False)
 a=pd.read_csv(folder(6)/'trajectories.csv.gz')
 grouped=a.groupby(['mode','k','adaptive','task','seed'])[['early','wrong','avoidable','AE','f30','used','correct','ms']].mean().reset_index()
 save(6,'by_seed',grouped)
 b=pd.read_csv(folder(6)/'predictions.csv.gz')
 save(6,'prediction_by_task',b.groupby(['method','task'])[['Rmae','Imae','Gmae','top','regret','rho','positive']].mean().reset_index())
 d=pd.read_csv(folder(8)/'query_detail.csv.gz')
 x=d[(d.task=='retrieval')&d.positive].groupby(['mode','adaptive','k'])[['censored','first_cost','hit25','hit75']].mean().reset_index()
 save(8,'censoring',x)
 for r in d[d.task=='retrieval'].itertuples():
  assert len(set(ast.literal_eval(r.ids)))==r.used
  assert r.used<=r.k or r.mode=='Full'
 print('checks passed',len(d),len(a))
if __name__=='__main__':main()
