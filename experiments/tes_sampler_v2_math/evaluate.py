"""Evaluate the frozen selections independently of score generation."""
import argparse,hashlib,json,time,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from select_windows import HERE,runs,save,sha
K=['video_id','query','method','seed','budget']
M=['recall','r25','r50','coverage','precision','bins','adjacent','intervals','mean_interval_s']
def aggregate(df,keys):
    counts=['n','hit','hit25','hit50','sum_cov','positive_windows','windows','seconds','fallback_cases']
    out=df.groupby(keys,as_index=False).agg({**dict.fromkeys(counts,'sum'),**dict.fromkeys(M[5:],'mean')})
    for name,col in zip(M[:4],counts[1:5]):out[name]=out[col]/out.n.replace(0,np.nan)
    out['precision']=out.positive_windows/out.windows
    return out
def main(a):
    tic=time.perf_counter();cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
    tasks=cfg['tasks']
    progress=pd.read_csv(a.annotations/'annotation_progress.csv').query("review_status=='已完成'")
    assert len(progress)==7 and all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) for r in progress.itertuples())
    events=pd.read_csv(a.annotations/'events.csv');events=events[events.video_id.isin(progress.video_id)]
    assert len(events)==111 and events.event_id.is_unique and events.event_class.isin(tasks+['uncertain']).all()
    alloc=pd.read_csv(HERE/'budget_allocations.csv').set_index(K)
    sel=pd.read_csv(HERE/'selected_windows.csv.gz')
    selections={key:(g.window_id.to_numpy(),str(alloc.loc[key,'reason'])) for key,g in sel.groupby(K,sort=False)}
    archived=pd.read_csv(a.v0/'selected_windows.csv.gz')
    archived=archived[archived.method.isin(['B0','B1','B2','B3','B5','B6','B7','B8','B9','Ours','Fixed+GR'])&archived['query'].isin(tasks)].assign(seed=0)
    archived['method']=archived.method.replace({'Ours':'V0'})
    for key,g in archived.groupby(K,sort=False):selections[key]=(g.window_id.to_numpy(),'')
    arch1=pd.read_csv(a.v1/'sampling_results.csv.gz').query("split=='video' and method in ['L5','LearnFixed+GR']")
    for r in arch1.itertuples():
        key=(r.video_id,r.query,'V1' if r.method=='L5' else r.method,r.seed,r.budget)
        selections[key]=(np.fromstring(r.selected_ids,sep=' ',dtype=int),'archived_OOF_fallback' if r.fallback_cases else '')
    w=pd.read_csv(HERE/'window_evidence.csv.gz')
    ground={};aps=[];starts=np.arange(120)*5000
    def matrix(ev):
        left=np.rint(ev.start_time.to_numpy()*1000).astype(int);right=np.rint(ev.end_time.to_numpy()*1000).astype(int)
        mat=np.maximum(0,np.minimum(right[:,None],starts+5000)-np.maximum(left[:,None],starts))
        assert np.array_equal(mat.sum(1),right-left)
        return mat,right-left
    for (vid,q),g in w.groupby(K[:2]):
        ev=events[(events.video_id==vid)&(events.event_class==q)]
        mat,dur=matrix(ev);ground[vid,q]=(ev,mat,dur)
        uncertain=matrix(events[(events.video_id==vid)&(events.event_class=='uncertain')])[0].any(0)
        labels=mat.any(0);mask=labels|~uncertain;y=labels[mask]
        for col in ['C','G','L','R','motion','raw_critic','res_critic','res_entropy','res_equal']:
            score=g.sort_values('window_id')[col].to_numpy()[mask]
            ok=len(set(y))==2
            aps.append(dict(video_id=vid,query=q,score=col,positives=y.sum(),negatives=(~y).sum(),AP=average_precision_score(y,score) if ok else None,AUC=roc_auc_score(y,score) if ok else None))
    save(aps,'ranking_quality.csv')
    rows=[];miss=[]
    for key,(idx,why) in selections.items():
        vid,q,method,seed,b=key
        assert len(set(idx))==len(idx)==round(120*b) and min(idx)>=0 and max(idx)<120
        ev,mat,d=ground[vid,q];h=mat[:,idx].sum(1);n=len(idx);blocks=runs(idx)
        rec=dict(zip(K,key));rows.append(dict(**rec,n=len(ev),hit=int(sum(h>0)),hit25=int(sum(4*h>=d)),hit50=int(sum(2*h>=d)),sum_cov=sum(h/d),positive_windows=int(mat[:,idx].any(0).sum()),windows=n,seconds=n*5,intervals=len(blocks),mean_interval_s=n*5/len(blocks),adjacent=(n-len(blocks))/max(1,n-1),bins=len(set(idx//12))/10,fallback_cases=int(why not in ['','nan'])))
        for j in np.flatnonzero(h==0):
            e=ev.iloc[j]
            miss.append(dict(**rec,event_id=e.event_id,start=e.start_time,end=e.end_time,reason=why if why!='nan' else ''))
    detail=pd.DataFrame(rows);save(detail,'by_video.csv.gz');save(miss,'missed_events.csv.gz')
    keys=['method','seed','budget']
    cl=aggregate(detail,keys+['query']);mi=aggregate(detail,keys)
    ma=cl.groupby(keys,as_index=False)[M].mean().assign(average='macro')
    full=pd.concat([mi.assign(average='micro'),ma],ignore_index=True)
    save(full,'event_metrics.csv');save(cl,'by_class.csv')
    su=full.groupby(['method','budget','average'])[M].agg(['mean','std'])
    su.columns=['_'.join(c) for c in su.columns];save(su.reset_index(),'ablation.csv')
    # Check archived V1/V0 metrics before interpreting new scores.
    ref=pd.read_csv(a.v1/'event_recall_by_budget.csv').query("split=='video'").copy()
    ref['method']=ref.method.replace({'L5':'V1'}); checked=0
    for r in mi.itertuples():
        if r.method not in set(archived.method)|{'V1','LearnFixed+GR'}:continue
        g=ref[(ref.method==r.method)&(ref.budget==r.budget)&(ref.seed==(r.seed or 42))].iloc[0]
        assert (r.n,r.hit,r.hit25,r.hit50,r.positive_windows)==(g.n,g.hit_any,g.hit25,g.hit50,g.positive_windows)
        assert np.isclose(r.coverage,g.coverage)
        checked+=1
    assert (mi.n==110).all() and np.allclose(mi.seconds,mi.budget*25200)
    runtime=json.loads((HERE/'runtime.json').read_text())
    runtime.update(eval_s=time.perf_counter()-tic,archived_metrics_checked=checked,eval_groups=len(rows),min_free_end=shutil.disk_usage(HERE).free,annotation_sha256={f:sha(a.annotations/f) for f in ['events.csv','annotation_progress.csv']})
    (HERE/'runtime.json').write_text(json.dumps(runtime,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('v0','v1','annotations'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
