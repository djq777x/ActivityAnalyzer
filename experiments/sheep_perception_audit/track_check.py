from base import *
import ast
tree=ast.parse((root/'02_build_multimodal_features.py').read_text(encoding='utf-8-sig'))
ops=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ['split_track_into_segments','downsample_segment']]
assert len(ops)==2
TARGET_FPS=5;MAX_SEGMENT_GAP_SECONDS=.8
exec(compile(ast.Module(body=ops,type_ignores=[]),'frozen_features','exec'))
rows=[]
for j,v in enumerate(vids()[:2],1):
 tt=pts(v)
 for i in range(120):
  r=read(v,i);m=r['runtime']
  if r['preds'] or not m['tracker_calls']:continue
  b=readbox(v,i);d=[box[4] for f in b['det'] for box in f];t=tt[(tt>=i*5)&(tt<i*5+5)]
  tracks={}
  for k,f in enumerate(b['track']):
   for z in f:tracks.setdefault(z[5],[]).append(k)
  assert sum(map(len,tracks.values()))==m['rows']
  max_n=max_span=0;level=0
  for ids in tracks.values():
   for seg in split_track_into_segments(pd.DataFrame(dict(frame_id=ids,time_sec=t[ids])),25):
    a=downsample_segment(seg,25);max_n=max(max_n,len(a));l=a.time_sec.iloc[0];h=a.time_sec.iloc[-1];max_span=max(max_span,h-l)
    if len(a)<6:continue
    level=max(level,1)
    if h-l<1.8:continue
    level=max(level,2)
    while l+2<=h+.2:
     w=a[(a.time_sec>=l)&(a.time_sec<l+2)]
     if len(w)>=6:
      level=max(level,3);assert np.diff(w.frame_id.to_numpy()).max()>20
     l+=1
  stage='B' if not tracks else 'C' if m['rows']<6 else 'D'
  why=('below_new_track' if max(d)<.6 else 'threshold_reached_no_valid_rows') if not tracks else ['under6_after_sampling','duration_under1.8','window_under6','gap_over20frames'][level]
  rows.append(dict(video='V%02d'%j,window=i,stage=stage,why=why,updates=m['tracker_calls'],max_det=max(d),inputs=len(d),eligible=sum(x>=.60 for x in d),tracks=len(tracks),rows=m['rows'],max_sampled=max_n,max_span=max_span))
a=pd.DataFrame(rows);assert len(a)==63
a.to_csv(D/'d01_details.csv',index=False)
z=a.groupby(['video','stage','why']).agg(windows=('why','size'),max_det=('max_det','max'),eligible=('eligible','sum'),inputs=('inputs','sum')).reset_index()
save(z,'d01_track_diagnosis');print(z.to_string(index=False))
