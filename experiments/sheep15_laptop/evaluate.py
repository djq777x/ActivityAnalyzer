"""Only run after the fixed decisions are written. All measures are coverage, never recognition."""
import os,json
from pathlib import Path
import numpy as np,pandas as pd
from choose import O,D,sha,save,tasks,methods
def load(name):return pd.read_csv(O/(name+'.csv'))
def summarize(data,keys):
 d=data.groupby(keys,dropna=False)
 cols=['events','hits','short','short_hits','ER10_hits','ER30_hits','ER50_hits','covered_s','event_s','sum_fraction','union_s','zero_event_s','adjacent','pairs','decision_ms','k','uniform_k']
 r=d[cols].sum()
 r['queries']=d.size()
 for new,num,den in [('ER','hits','events'),('ER10','ER10_hits','events'),('ER30','ER30_hits','events'),('ER50','ER50_hits','events'),('short_ER','short_hits','short'),('mean_fraction','sum_fraction','events'),('duration_coverage','covered_s','event_s'),('adjacency','adjacent','pairs'),('precision','covered_s','union_s')]:
  r[new]=r[num]/r[den].replace(0,np.nan)
 r['uniform_share']=r.uniform_k/r.k;r['actual_budget']=r.union_s/(600*r.queries)
 return r.reset_index()
def main():
 for f,digest in json.loads((O/'frozen.json').read_text()).items():assert sha(O/f)==digest
 src=Path(os.environ['SHEEP_INPUT'])/'sheep_project(16).json'
 assert sha(src)=='a31881422523cd24efc3757e841f8474fbfe624c664f0d05beb37dfbffbf584a'
 project=json.loads(src.read_text(encoding='utf-8-sig'))
 ids={v['id']:v['source_id'] for v in project['videos']}
 reviews={(ids[r['video']],r['class']):r['roi'] for r in project['reviews']}
 assert len(reviews)==120
 rows=[]
 for i,e in enumerate(project['events']):
  v=ids[e['video']];q=e['class']
  assert reviews[v,q]==e['roi'] and e['reviewed'] and e['visibility']=='clear' and e['confidence']=='high'
  rows.append(dict(video=v,task=q,event=i+1,start=e['start'],end=e['end'],left=e['left'],right=e['right'],boundary=bool(e['left'] or e['right'] or e['start']==0 or e['end']==600)))
 gt=pd.DataFrame(rows)
 save('boundary_events',gt[gt.boundary])
 plans=load('plans');wins=load('window_check');actions=load('decisions')
 assert len(wins)==1800 and not wins.duplicated(['video','window']).any()
 bad=wins[~wins.valid]
 save('failed_windows',bad)
 missing=np.zeros(len(gt),bool)
 for f in bad.itertuples():
  missing|=(gt.video==f.video)&(gt.start<f.end)&(gt.end>f.start)
 save('unscorable',gt[missing])
 gt=gt[~missing]
 idx=['video','task','budget','method']
 by={k:list(g.window) for k,g in actions.groupby(idx)}
 assert len(by)==len(plans)
 details=[];results=[]
 for x in plans.to_dict('records'):
  v=x['video'];q=x['task'];key={k:x[k] for k in idx+['camera']}
  selected=by[tuple(x[k] for k in idx)]
  assert (v,q) in reviews and selected==list(map(int,x['ids'].split())) and len(set(selected))==x['k']==round(x['budget']*120)
  adj=sum(i+1 in selected for i in selected)
  ev=gt[(gt.video==v)&(gt.task==q)]
  f=[];short=[];lt=[];covered=duration=0
  intervals=[]
  for e in ev.itertuples():
   ds=e.end-e.start
   hitids=[];sec=0
   for i in selected:
    a=max(e.start,i*5);b=min(e.end,i*5+5)
    if b>a:hitids.append(i);sec+=b-a;intervals.append((a,b))
   fr=sec/ds;assert -1e-9<=fr<=1+1e-9
   f.append(fr);lt.append(ds);duration+=ds;covered+=sec
   if ds<=5:short.append(fr)
   details.append(dict(**key,event=e.event,start=e.start,end=e.end,boundary=e.boundary,candidate_hit=True,candidate_seconds=ds,selected_hit=sec>0,selected_s=sec,fraction=fr,hit_windows=' '.join(map(str,sorted(hitids))),recognition='not_run'))
  union=0;last=-1
  for l,r in sorted(intervals):union+=max(0,r-max(last,l));last=max(last,r)
  f=np.array(f);short=np.array(short)
  results.append(dict(**key,events=len(ev),hits=int((f>0).sum()),short=len(short),short_hits=int((short>0).sum()),ER10_hits=int((f>=.1-1e-10).sum()),ER30_hits=int((f>=.3-1e-10).sum()),ER50_hits=int((f>=.5-1e-10).sum()),covered_s=covered,event_s=duration,sum_fraction=f.sum(),union_s=x['union_s'],zero_event_s=x['union_s'] if not len(ev) else 0,adjacent=adj,pairs=x['k']-1,decision_ms=x['decision_ms'],k=x['k'],uniform_k=x['uniform_k'],effective_union_s=union))
 a=pd.DataFrame(details);r=pd.DataFrame(results)
 r['ER']=r.hits/r.events.replace(0,np.nan)
 r['time_coverage']=r.covered_s/r.event_s.replace(0,np.nan)
 r['adjacency']=r.adjacent/r.pairs
 save('event_coverage',a);save('per_video_task',r)
 save('mounting',a[a.task=='mounting'])
 save('cases',a[((a.video=='D16_20260910195858')&(a.start<312.559)&(a.end>302.602))|((a.video=='D02_20260910185824')&(a.task=='eating'))])
 for name,keys in [('sampling',[]),('by_class',['task']),('per_video',['video','camera']),('by_camera',['camera']),('camera_class',['camera','task'])]:
  z=summarize(r,keys+['budget','method'])
  z['precision']=r.groupby(keys+['budget','method']).effective_union_s.sum().to_numpy()/z.union_s
  save(name,z)
 ab=[]
 for b,g in r.groupby('budget'):
  for method in methods[:-1]:
   pairs=g[g.method=='TES-V2'].merge(g[g.method==method],on=['video','task'],suffixes=('_t','_b'))
   h=pairs.groupby('video')[['hits_t','hits_b','events_t']].sum()
   delta=(h.hits_t-h.hits_b).to_numpy()
   den=h.events_t.to_numpy()
   idxs=np.random.default_rng(42).integers(len(h),size=(5000,len(h)))
   low,high=np.nanpercentile(delta[idxs].sum(1)/np.where(den[idxs].sum(1),den[idxs].sum(1),np.nan),[2.5,97.5])
   ab.append(dict(budget=b,contrast='TES-V2 minus '+method,events=den.sum(),delta_hits=delta.sum(),delta_ER=delta.sum()/den.sum(),low=low,high=high,win_videos=sum(delta>0),tie_videos=sum(delta==0),loss_videos=sum(delta<0)))
 save('ablation',ab)
 cams=['D01','D02','D03','D07','D15','D16']
 save('folds',[dict(test=c,validation=cams[(i+1)%6],train=' '.join(k for k in cams if k not in (c,cams[(i+1)%6])),seed=seed,status='not_run_no_fine_predictions') for i,c in enumerate(cams) for seed in [42,43,44]])
 save('replay',[dict(stage='fine_cache_replay',status='not_run',reason='AQQS and behavior implementation unavailable',metric='NA')])
 save('online',[dict(stage='on_demand_visual_tools',status='not_run',reason='No compatible fine tools or trained fold models',metric='NA')])
 print(load('sampling')[['budget','method','hits','ER','short_ER','duration_coverage','adjacency','uniform_share']].round(4).to_string(index=False))
 print('boundary',gt.boundary.sum(),'same-class overlap s',max(r.covered_s-r.effective_union_s))
if __name__=='__main__':main()
