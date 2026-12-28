from metrics import *
a=pd.read_csv(D/'d16_e5_locations.csv')
r=[]
for video,z in [('both',a),*a.groupby('video')]:
 for q in ['standing','lying']:
  t=z[z.q==q];feed=z[z.q=='eating'];p0=0;n=0
  hx={(v,i,k):list(zip(s.a,s.b)) for (v,i,k),s in feed.groupby(['video','i','id'])}
  for w in t.itertuples():
   y=hx.get((w.video,w.i,w.id),[])
   n+=bool(y);p0+=any(overlap(l,h,w.a,w.b)>1e-8 for l,h in y)
  narrow=t[((t.x-358).abs()<=12)&((t.y-1400).abs()<=10)|((t.x-1943).abs()<=12)&((t.y-1403).abs()<=10)]
  def seconds(d):return sum(union(zip(m.a,m.b)) for _,m in d.groupby('video'))
  r.append(dict(video=video,q=q,segments=len(t),same_local_id_eating=n,time_overlap_eating=p0,narrow_segments=len(narrow),narrow_exclusive_s=seconds(t)-seconds(t.drop(narrow.index)),e5_s=seconds(t)))
df=pd.DataFrame(r);save(df,'d16_overlap');print(df.to_string(index=False))
x=[]
for v in vids():
 for i in range(120):
  if not boxes(v,i).exists():continue
  b=readbox(v,i);y=read(v,i);r=y['runtime']
  assert len(b['det'])==len(b['track'])==r['frames'] and sum(map(len,b['track']))==r['rows']
  x.append(dict(cam=v[:3],windows=1,frames=r['frames'],segments=len(y['preds']),rows=r['rows']))
z=pd.DataFrame(x).groupby('cam').sum().reset_index();save(z,'replay_totals')
assert len(x)==323
print(z)
