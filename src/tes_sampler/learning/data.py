"""Construct task-window samples in (video, task, time) order from immutable caches."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

TASKS=['running','walking','eating','resting','mounting','following']

def build(args,out):
    prog=pd.read_csv(args.annotations/'annotation_progress.csv').query("review_status=='已完成'")
    e=pd.read_csv(args.annotations/'events.csv').query('video_id in @prog.video_id')
    assert len(prog)==7 and e.event_id.is_unique
    assert all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) for r in prog.itertuples())
    w=pd.read_csv(args.results/'september_window_scores.csv')
    score=pd.read_csv(args.v0/'clip_window_scores.csv')
    with np.load(args.cache) as z:
        ids=z['video_ids'].tolist()
        assert set(ids)==set(prog.video_id)
        ims=z['features'].astype(float); texts=z['text_features'][[list(z['classes']).index(q) for q in TASKS]]
        pts=z['pts']
    assert ims.shape==(7,120,3,512) and np.isfinite(ims).all()
    assert ((pts>=np.arange(120)[None,:,None]*5)&(pts<(np.arange(120)[None,:,None]+1)*5)).all()
    starts=np.arange(120)*5000
    rows=[]; features=[]; matrices={}; stats=[]
    semcols=['cos_mean','cos_max','cos_min','cos_top2','cos_std','cos_range']
    gcols=['global_norm','global_score','global_intensity']
    lcols=['local_norm','local_topk','local_variance','fusion_score','global_minus_local']
    vcols=['dist01','dist12','dist02']
    cxnames=['sem','global','local','visual']
    contextcols=[n+'_'+k for n in cxnames for k in ['ctx_mean','ctx_max','center_minus_mean','trend']]
    names=semcols+gcols+lcols+vcols+contextcols
    for i,vid in enumerate(ids):
        g=w[w.video_id==vid].sort_values('start')
        assert g.valid.all() and np.array_equal(g.start.to_numpy()*1000,starts)
        img=ims[i]
        visual=np.stack([1-(img[:,a]*img[:,b]).sum(axis=1) for a,b in ((0,1),(1,2),(0,2))],axis=1)
        def intersection(events):
            a=np.rint(events.start_time*1000).to_numpy(int);b=np.rint(events.end_time*1000).to_numpy(int)
            assert np.all((0<=a)&(a<b)&(b<=600000))
            return np.maximum(0,np.minimum(b[:,None],starts+5000)-np.maximum(a[:,None],starts))
        uncertain=intersection(e[(e.video_id==vid)&(e.event_class=='uncertain')]).any(axis=0)
        for j,q in enumerate(TASKS):
            ev=e[(e.video_id==vid)&(e.event_class==q)]
            mat=intersection(ev); matrices[i,j]=(ev,mat)
            sims=img@texts[j].astype(float)
            sem=np.stack([sims.mean(1),sims.max(1),sims.min(1),np.sort(sims)[:,1:].mean(1),sims.std(1),np.ptp(sims,axis=1)],1)
            assert np.allclose(sem[:,0],score[score.video_id==vid].sort_values('start')[q],atol=5e-6)
            base=np.column_stack([sem,g[gcols],g[lcols[:-1]],g.global_norm-g.local_norm,visual])
            signal=np.column_stack([sem[:,0],g.global_norm,g.local_norm,visual.mean(1)])
            ctx=[]
            for t in range(120):
                left=max(0,t-2);right=min(119,t+2)
                seg=signal[left:right+1]
                ctx.append(np.column_stack([seg.mean(0),seg.max(0),signal[t]-seg.mean(0),(seg[-1]-seg[0])/(right-left)]).ravel())
                hit=ev.iloc[np.flatnonzero(mat[:,t])]
                bound=starts[t];covered=0
                for r in hit.sort_values('start_time').itertuples():
                    a=max(starts[t],round(r.start_time*1000));b=min(starts[t]+5000,round(r.end_time*1000))
                    covered+=max(0,b-max(bound,a));bound=max(bound,b)
                rows.append(dict(video_id=vid,query=q,window_id=t,start=t*5,hard=int(bool(len(hit))),soft=covered/5000,eligible=bool(len(hit) or not uncertain[t]),event_overlaps='|'.join(f'{eid}:{ms}' for eid,ms in zip(ev.event_id[mat[:,t]>0],mat[mat[:,t]>0,t]))))
            features.append(np.column_stack([base,ctx]))
    frame=pd.DataFrame(rows)
    X=np.vstack(features).astype(np.float32)
    assert len(frame)==5040 and np.isfinite(X).all() and frame.soft.between(0,1).all()
    pd.concat([frame,pd.DataFrame(X,columns=names)],axis=1).to_csv(out/'feature_table.csv.gz',index=False,float_format='%.8g')
    pd.DataFrame(X,columns=names).describe().T.to_csv(out/'feature_statistics.csv')
    frame.groupby(['video_id','query']).agg(windows=('hard','size'),positive=('hard','sum'),eligible=('eligible','sum'),mean_soft=('soft','mean')).to_csv(out/'label_statistics.csv')
    return ids,frame,X,texts,matrices
