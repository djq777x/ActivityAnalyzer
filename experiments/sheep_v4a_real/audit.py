from common import *
def run():
 qs=questions();inputs,k=get('inputs');bank=get('observed')
 inv=pd.read_csv(OLD/'private/inventory.csv')
 assert len(qs)==60 and len(inv)==15
 rows=[];allcam=[]
 for f in inv.itertuples():
  v=f.video
  assert digest(V/(v+'.mp4'))==f.sha256 and digest(L/(v+'.npz'))==f.features
  a=np.load(L/(v+'.npy'))
  with np.load(L/(v+'.npz')) as z:
   assert np.array_equal(a,z['raw']) and json.loads(str(z['meta']))['fingerprint']==f.sha256
  us=[u for u,x in qs.items() if x['video']==v];assert len(us)==4
  h=hashlib.sha256()
  for i in range(120):
   ft=a[(a>=5*i)&(a<5*i+5)]
   if np.diff(np.r_[5*i,ft,5*i+5]).max()>.200001:
    assert all(i not in bank[u] for u in us)
    rows.append(dict(cam=f.camera,v=v,i=i,cause='invalid_decode_gap'));continue
   buf=(L/v/f'{i}.json').read_bytes();h.update(buf);x=json.loads(buf)
   r=x['runtime'];pr=x['preds']
   assert len(ft)==r['frames']==r['detector_calls']
   for u in us:
    data=bank[u][i]
    atoms=tuple((w['start_s'],w['end_s'],w['class_confidence']) for w in pr if w['pred'].lower().replace('feeding','eating')==inputs[u]['q'] and w['end_s']>w['start_s'])
    assert data[4]==atoms and data[1]==bool(pr) and data[2:4]==(len(ft),r['behavior_calls'])
    assert tuple((i*5 if abs(l-ft[0])<1e-6 else l,b,c) for l,b,c in atoms)==data[0]
    z=p.view({i:data},inputs[u]['rule'],True)
    allcam.append(dict(cam=f.camera,q=inputs[u]['q'],target_window=int(bool(atoms)),filtered_single=int(bool(atoms) and not z['kept']),seconds=p.length(z['runs'],5*i,5*i+5),classified=int(bool(pr))))
   if pr:cause='classified'
   elif r['behavior_calls']:cause='post_discard'
   elif r['tracker_calls']==0:cause='no_tracker_input'
   elif r['rows']==0:cause='unresolved_roi_or_track'
   elif r['rows']<6:cause='too_few_track_rows'
   else:cause='no_sequence'
   rows.append(dict(cam=f.camera,v=v,i=i,cause=cause,**r))
  assert h.hexdigest()==f.cache
  print(v,'hash+PTS OK',flush=True)
 df=pd.DataFrame(rows);assert len(df)==1800
 df.to_csv(D/'window_audit.csv',index=False)
 save(pd.crosstab(df.cam,df.cause).reset_index(),'audit')
 save(pd.DataFrame(allcam).groupby(['cam','q']).sum().reset_index(),'class_support')
 rng=random.Random(42);sample=[]
 for cam,g in df[~df.cause.str.startswith('invalid')].groupby('cam'):
  for _,sub in g.groupby('cause' if cam in ('D01','D03') else g.cause=='classified'):
   sample.append(rng.choice(list(sub.index)))
 df.loc[sample,['cam','v','i','cause']].to_csv(D/'sample.csv',index=False)
 print(pd.crosstab(df.cam,df.cause).to_string(),len(sample))
if __name__=='__main__':run()
