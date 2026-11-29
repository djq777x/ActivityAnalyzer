"""Read frozen CSVs and CLIP scores; evaluate task budgets independently."""
from pathlib import Path
import argparse,json,sys,time,gzip,csv
import numpy as np
import pandas as pd
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
from tes_sampler import select,resolve
BASE=['B0','B1','B2','B3','B5']
NEW=['B6','B7','B8','B9','Ours','A1','A2','A3','A4','A5','A6','Fixed+GR']
def main(a):
    start=time.perf_counter();cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
    prompts=json.loads((HERE/'clip_prompts.json').read_text(encoding='utf-8-sig'))
    def save(df,name):df.to_csv(HERE/name,index=False,na_rep='NA',float_format='%.9g')
    def inp(p):return pd.read_csv(p)
    prog=inp(a.annotations/'annotation_progress.csv').query("review_status=='已完成'")
    ids=list(prog.video_id);assert len(ids)==len(set(ids))==7
    assert all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) and not json.loads(r.open_events) for r in prog.itertuples())
    e=inp(a.annotations/'events.csv').query("video_id in @ids and event_class!='uncertain'")
    assert len(e)==110 and e.event_id.is_unique
    w=inp(a.results/'september_window_scores.csv').query('video_id in @ids')
    old=inp(a.results/'september_sampling_results.csv').query('video_id in @ids')
    scores=inp(HERE/'clip_window_scores.csv')
    w=w.merge(scores,on=['video_id','window_id','start','end'],validate='one_to_one')
    assert len(w)==840 and w.valid.all()
    events=[]; stats=[];auc=[];costs=[]
    with gzip.open(HERE/'selected_windows.csv.gz','wt',encoding='utf8',newline='') as handle:
        writer=csv.writer(handle);writer.writerow('video_id query method budget rank window_id start end phase base_score G R marginal'.split())
        for vid in ids:
            g=w[w.video_id==vid].sort_values('start');starts=g.start.to_numpy();ends=g.end.to_numpy()
            assert np.array_equal(starts,np.arange(0,600,5)) and np.array_equal(ends,starts+5)
            original=old[old.video_id==vid]
            for q,prompt in prompts.items():
                assert resolve(prompt)==q
                ev=e[(e.video_id==vid)&(e.event_class==q)]
                ea=np.rint(1000*ev.start_time.to_numpy()).astype(int)
                eb=np.rint(1000*ev.end_time.to_numpy()).astype(int)
                mat=np.maximum(0,np.minimum(eb[:,None],(ends*1000).astype(int))-np.maximum(ea[:,None],(starts*1000).astype(int)))
                assert np.array_equal(mat.sum(axis=1),eb-ea)
                positives=mat.any(axis=0); npos=int(positives.sum());nneg=len(g)-npos
                auc.append(dict(video_id=vid,query=q,positives=npos,negatives=nneg,clip_auc=(g[q].rank().to_numpy()[positives].sum()-npos*(npos+1)/2)/(npos*nneg) if npos*nneg else np.nan))
                sem=g[q].to_numpy();motion=g.fusion_score.to_numpy()
                for b,method in [(1.,'B0')]+[(b,m) for b in cfg['budgets'] for m in BASE[1:]+NEW]:
                    k=round(120*b);tic=time.perf_counter()
                    if method in BASE:
                        sub=original[(original.method==method)&(original.budget==b)]
                        chosen=g.index.get_indexer(g[g.window_id.isin(sub.window_id)].index).tolist()
                        trace=[(i,'archived',None,None,None,None) for i in chosen]
                    else:chosen,trace=select(method,prompt,sem,motion,starts,k,cfg)
                    costs.append(dict(video_id=vid,query=q,budget=b,method=method,seconds=time.perf_counter()-tic))
                    assert len(set(chosen))==len(chosen)==k
                    for rank,(i,phase,base,gain,red,value) in enumerate(trace,1):
                        writer.writerow((vid,q,method,b,rank,int(g.window_id.iloc[i]),starts[i],ends[i],phase,base,gain,red,value))
                    hits=mat[:,chosen].sum(axis=1);dur=eb-ea;cov=hits/dur
                    pos=int(mat[:,chosen].any(axis=0).sum())
                    stats.append(dict(video_id=vid,query=q,method=method,budget=b,n=len(ev),hit_any=sum(hits>0),hit25=sum(4*hits>=dur),hit50=sum(2*hits>=dur),coverage_sum=sum(cov),positive_windows=pos,windows=k,seconds=k*5,bin_coverage=len(set(starts[chosen]//60))/10,adjacency=np.sum(np.diff(np.sort(chosen))==1)/max(1,k-1)))
                    for j,r in enumerate(ev.itertuples()):
                        events.append(dict(video_id=vid,query=q,event_id=r.event_id,start=r.start_time,end=r.end_time,method=method,budget=b,covered_s=hits[j]/1000,coverage=cov[j]))
    costs=pd.DataFrame(costs);save(costs,'decision_times.csv')
    stats=pd.DataFrame(stats);save(stats,'per_video.csv');save(pd.DataFrame(auc),'semantic_diagnostics.csv')
    def aggregate(keys):
        table=stats.groupby(keys,sort=False,as_index=False).agg({k:('mean' if k in ('bin_coverage','adjacency') else 'sum') for k in ('n','hit_any','hit25','hit50','coverage_sum','positive_windows','windows','seconds','bin_coverage','adjacency')})
        for k,j in [('recall','hit_any'),('recall25','hit25'),('recall50','hit50'),('mean_coverage','coverage_sum')]:
            table[k]=table[j]/table.n.replace(0,np.nan)
        table['precision']=table.positive_windows/table.windows
        return table
    cls=aggregate(['method','budget','query']);micro=aggregate(['method','budget'])
    metrics=['recall','recall25','recall50','mean_coverage','precision','bin_coverage','adjacency']
    macro=cls.groupby(['method','budget'],as_index=False)[metrics].mean()
    save(cls,'by_class.csv');save(micro,'micro.csv');save(macro,'macro.csv')
    save(micro[micro.method.isin(['A1','A2','A3','A4','A5','A6','Fixed+GR'])],'ablation.csv')
    details=pd.DataFrame(events);save(details,'event_coverage.csv.gz')
    key=['video_id','query','event_id','start','end','budget']
    misses=details[details.budget<1].pivot(index=key,columns='method',values='covered_s').reset_index()
    save(misses[misses.Ours==0],'missed_ours.csv')
    # Regression checks against archived actual labels and shared baseline metrics.
    ref=inp(a.reference/'event_recall_by_class.csv').query('event_class in @prompts').rename(columns={'event_class':'query'})
    baseline=cls[cls.method.isin(BASE)].merge(ref,on=['method','query','budget'],validate='one_to_one')
    assert len(baseline)==17*len(prompts)
    for ours,theirs in [('recall','recall_any'),('recall25','recall_25'),('recall50','recall_50'),('mean_coverage','mean_event_coverage'),('precision','window_precision')]:
        assert np.allclose(baseline[ours],baseline[theirs],equal_nan=True)
    for first,second in [('A1','B6'),('A2','B5'),('A3','B9'),('A6','Ours')]:
        u=micro[micro.method==first][metrics];v=micro[micro.method==second][metrics]
        assert np.allclose(u,v)
    figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
    def finish(name):
        plt.tight_layout();plt.savefig(figdir/(name+'.png'),dpi=135);plt.close()
    for metric in ('recall','mean_coverage'):
        tab=micro[micro.method.isin(['B1','B5','B6','B7','B8','B9','Ours'])].pivot(index='budget',columns='method',values=metric)
        ax=tab.plot(marker='o',figsize=(7,4));ax.set(xlabel='Budget per query',ylabel='Micro '+metric);finish(metric)
    tab=cls[(cls.budget==.1)&(cls.n>0)&cls.method.isin(['B1','B5','B6','Ours'])].pivot(index='query',columns='method',values='recall')
    tab.plot.barh(figsize=(7,4));plt.xlabel('Event recall at 10% per query');finish('classes')
    tab=micro[micro.method.isin(['A1','A2','A3','A4','A5','A6','Fixed+GR'])].pivot(index='budget',columns='method',values='recall')
    tab.plot(marker='o',figsize=(7,4));plt.ylabel('Micro event recall');finish('ablation')
    times=json.loads((HERE/'clip_extraction_log.json').read_text(encoding='utf8'))
    stages={k:sum(v[k] for v in times['videos'].values()) for k in ('decode','preprocess','image_inference')}
    stages['selection (all policies)']=costs.seconds.sum()
    pd.Series(stages).plot.barh(figsize=(7,3));plt.xlabel('Seconds');finish('cost')
    log=dict(decision_all_s=costs.seconds.sum(),decision_ours_s=costs[costs.method=='Ours'].seconds.sum(),elapsed_s=time.perf_counter()-start,peak_rss_bytes=psutil.Process().memory_info().peak_wset,baseline_rows_checked=len(baseline),reference_source='event_evaluation_7/event_recall_by_class.csv')
    (HERE/'evaluation_log.json').write_text(json.dumps(log,indent=2),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('results','annotations','reference'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
