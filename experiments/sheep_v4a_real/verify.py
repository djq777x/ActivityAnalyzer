from common import *
import gzip
def run():
 df=pd.read_csv(D/'sample.csv')
 rows=[]
 for x in df.itertuples():
  z=json.loads((D/f'check_{x.v}_{x.i}.json').read_text())
  orig=json.loads((L/x.v/f'{x.i}.json').read_text())
  r=orig['runtime']
  same=all(z[k]==r[k] for k in ['frames','detector_calls','tracker_calls','behavior_calls','rows'])
  predicted=len(z['pred'])==len(orig['preds']) and all(a['pred']==b['pred'] and a['track_uid']==b['track_uid'] and max(abs(a[k]-b[k]) for k in ['start_s','end_s','class_confidence'])<1e-5 for a,b in zip(z['pred'],orig['preds']))
  rows.append(dict(cam=x.cam,cause=x.cause,match_counts=same,match_pred=predicted,frames=z['frames'],tracker=z['tracker_calls'],behavior=z['behavior_calls'],max_track_rows=max(z['tracks'],default=0)))
 save(pd.DataFrame(rows).groupby(['cam','cause']).agg(n=('frames','size'),counts=('match_counts','sum'),prediction=('match_pred','sum'),frames=('frames','sum'),tracker=('tracker','sum'),behavior=('behavior','sum'),max_rows=('max_track_rows','max')).reset_index(),'gpu_check')
 ix=json.loads((D/'prescan.json').read_text());save(pd.DataFrame([ix]),'index')
 with gzip.open(D/'paths10.pkl.gz','rb') as f:paths=pickle.load(f)
 uid=next(u for u,x in questions().items() if x['video']==min(y['video'] for y in questions().values()) and x['behavior']=='walking')
 vals=[]
 for m in ['Uadd','L','Tadd']:
  z=json.loads((D/f'online_{m}.json').read_text());r=z['r'];ref=paths[uid,42,m]
  match=len(ref)==len(z['path']) and all(all(x[k]==y[k] for k in ['i','frames','calls']) and np.allclose(x['ret'],y['ret'],rtol=0,atol=1e-5) for x,y in zip(z['path'],ref))
  vals.append(dict(**r,match=match,with_build=r['wall']+(ix['setup']+ix['index'] if r['need_index'] else 0)))
 save(pd.DataFrame(vals),'online')
 print('GPU checks',sum(x['match_counts'] for x in rows),sum(x['match_pred'] for x in rows),len(df),[z['match'] for z in vals])
 # D16 camera error, using actual predictions. Scoring process only.
 from score import refs
 ys=refs();inputs,_=get('inputs');bank=get('observed');out=[]
 for u,y in ys.items():
  d=inputs[u];z=p.view(bank[u],d['rule'])
  ref=p.length(y['evidence'],0,600)/600
  out.append(dict(cam=d['cam'],q=d['q'],reference=ref,estimate=z['occ'],bias=(z['occ']-ref) if z['occ']!=None else None,complete=int(z['occ']!=None)))
 save(pd.DataFrame(out).groupby(['cam','q']).mean().reset_index(),'full_support')
if __name__=='__main__':run()
