"""Post-hoc evaluation only. Imported after closing all policies."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import hashlib

def evaluate(out,root,base,error,cache,cfg,snapshots,methods,save):
    vid=cfg['video']
    ann=root/'september_pilot/event_evaluation_7/event_coverage_results.csv'
    labels=pd.read_csv(ann)
    labels=labels[(labels.video_id==vid)&(labels.event_class=='walking')][['event_id','start_time','end_time']].drop_duplicates().sort_values('start_time')
    gt=list(labels.itertuples(index=False,name=None))
    assert len(gt)==labels.event_id.nunique()==13
    old=pd.read_csv(base/'event_matching_details.csv')
    pred=pd.read_csv(base/'predicted_events.csv')
    evidence=pd.read_csv(error/'event_evidence_completeness.csv')
    metrics=[];details=[];scenes=[];trace=[]
    def score(state,key,th,final=False):
        events=state['events']
        mat=np.zeros((len(gt),len(events)))
        covered=[]
        for i,(_,a,b) in enumerate(gt):
            covered.append([min(b,r)-max(a,l) for l,r in state['runs'] if min(b,r)>max(a,l)])
            for j,x in enumerate(events):
                v=max(0,min(b,x['end'])-max(a,x['start']))
                mat[i,j]=v/(x['end']-x['start']+b-a-v)
        ii,jj=linear_sum_assignment(-np.where(mat>=th,len(gt)+1+mat,0))
        pair={i:j for i,j in zip(ii,jj) if mat[i,j]>=th}
        inv={j:i for i,j in pair.items()}
        tp=len(pair);n=len(events);fp=n-tp;fn=len(gt)-tp
        row=dict(TP=tp,FP=fp,FN=fn,Precision=tp/n if n else 0,Recall=tp/len(gt),F1=2*tp/(n+len(gt)),
                 predictions=n,count_error=n-len(gt),absolute_count_error=abs(n-len(gt)),task_error=fp+fn)
        if not final:return row
        m=key['method'];bgt=key['budget']
        def archived(t):return t[(t.video_id==vid)&(t['query']=='walking')&(t.method==methods[m])&(t.budget==bgt)]
        if m in methods:
            p=archived(pred).sort_values('scene_id')
            assert np.allclose(p[['start_s','end_s']],[(x['start'],x['end']) for x in events],atol=1e-8,rtol=0)
            d=archived(old);d=d[d.tiou==th].set_index('event_id')
        fc={f'FP_{c}':0 for c in 'ABCDE'};nc={f'FN_{c}':0 for c in range(1,6)}
        for j,x in enumerate(events):
            col=mat[:,j]
            typ='TP' if j in inv else 'D' if max(col)==0 else 'B' if max(col)<th else 'A' if any(col[i]>=th for i in pair) else 'C'
            if typ!='TP':fc['FP_'+typ]+=1
            if th==.1:
                scenes.append(dict(**key,scene_id=j,prediction='Walking',start_s=x['start'],end_s=x['end'],mean_p=x['mean_p'],calls=x['calls'],result=typ,max_tiou=max(col),matched_event=gt[inv[j]][0] if j in inv else ''))
        for i,(eid,a,b) in enumerate(gt):
            lengths=covered[i];best=max(mat[i],default=0)
            code=0 if i in pair else 1 if not lengths else 2 if best==0 else 3 if best<th else 4
            if code:nc[f'FN_{code}']+=1
            if m in methods:
                o=d.loc[eid]
                assert o.result==['TP','unsampled','no_positive','below_tiou','competition'][code]
                assert np.isclose(best,o.best_iou) and np.isclose(sum(lengths),o.covered_s)
                assert (o.scene_id==pair[i] if i in pair else pd.isna(o.scene_id))
                if th==.1:
                    q=evidence[(evidence.method==('Top-K' if m=='P1' else methods[m]))&(evidence.budget==bgt)&(evidence.event_id==eid)].iloc[0]
                    assert q.fn_code==code and np.isclose(q.longest_s,max(lengths,default=0))
            if th==.1:
                details.append(dict(**key,event=f'E{i+1:02}',event_id=eid,start_s=a,end_s=b,duration_s=b-a,covered_s=sum(lengths),
                    coverage=sum(lengths)/(b-a),segments=len(lengths),longest_s=max(lengths,default=0),max_tiou=best,
                    predictions=sum(mat[i]>0),matched=i in pair,scene_id=pair.get(i),fn_code=code))
        assert sum(fc.values())==fp and sum(nc.values())==fn
        metrics.append(dict(**key,tiou=th,**row,**fc,**nc,mean_matched_tiou=np.mean([mat[i,j] for i,j in pair.items()]) if pair else np.nan,
            hits=sum(bool(z) for z in covered),mean_coverage=np.mean([sum(z)/(b-a) for z,(_,a,b) in zip(covered,gt)]),
            mean_longest_s=np.mean([max(z,default=0) for z in covered]),pieces=sum(map(len,covered)),split=sum(len(z)>1 for z in covered),
            runs=len(state['runs']),windows=state['used'],cached_calls=state['calls'],Explore=sum(a=='Explore' for a,i in state['history']),
            Expand=sum(a=='Expand' for a,i in state['history']),empty_expands=len(state['stale'])))
    for (m,k),states in snapshots.items():
        key=dict(method=m,budget=k/120)
        before=score(states[0],key,.1)
        for step,state in enumerate(states[1:],1):
            after=score(state,key,.1)
            trace.append(dict(**key,step_id=step,action_type=state['history'][-1][0],window_id=state['history'][-1][1],
                **{x+'_before':v for x,v in before.items()},**{x+'_after':v for x,v in after.items()},
                reward=after['F1']-before['F1'],error_reduction=before['task_error']-after['task_error']))
            before=after
        for th in cfg['tiou']:score(states[-1],key,th,True)
    save('offline_evaluation_trace',trace);save('predicted_events',scenes);save('evaluation_summary',metrics)
    save('event_evidence_completeness',details)
    S=pd.DataFrame(metrics);E=pd.DataFrame(details)
    for prefix in ['FP','FN']:
        save(prefix.lower()+'_error_summary',S[['method','budget','tiou',prefix]+[c for c in S if c.startswith(prefix+'_')]])
    save('representative_cases',E[E.event.isin(['E01','E02','E06','E09','E11'])])
    files=[base/n for n in ['selected_windows.csv','predicted_events.csv','event_matching_details.csv','implementation_audit.md','dataset_validation.csv','final_b5.py']]+[cache,ann,error/'event_evidence_completeness.csv',error/'error_analysis_report.md',root/'tes_sampler_v2_math/window_evidence.csv.gz',out/'experiment_config.json']
    save('source_hashes',[dict(source=f.as_posix() if f.parent!=out else f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files])
    cost=pd.read_csv(base/'dataset_validation.csv')
    save('low_cost_evidence_runtime',cost[cost.video_id==vid][['video_id','historical_global_s','historical_clip_wall_s']].assign(new_extraction_s=0))
    print(S[S.tiou==.1].round(4).to_string(index=False))
