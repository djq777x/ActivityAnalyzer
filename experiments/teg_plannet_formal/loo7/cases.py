"""Reconstruct failure attribution from disclosed windows. Raw intervals stay private."""
from loo import *
def details(out):
    root=out/'local'/(out/'run_id.txt').read_text()
    jobs,envs,_=inputs(False)
    data=read(root/'heldout.csv')
    keys=['video_id','policy','seed','cap','task','start']
    idx=data.set_index(keys+['mode'])
    assert idx.index.is_unique
    w=data[data['mode']=='adaptive'].merge(data[data['mode']=='fixed'],on=keys,suffixes=('','_more'),validate='one_to_one')
    w['helped_by_continuation']=w.early & (w.loss_more<w.loss-1e-9)
    w['hurt_by_continuation']=w.early & (w.loss_more>w.loss+1e-9)
    w['avoidable_loss']=(w.loss-w.loss_more).clip(lower=0)
    cols=['early','wrong_stop','helped_by_continuation','hurt_by_continuation','avoidable_loss']
    save(out/'continuation.csv',w.groupby(['policy','cap','task','video_id'])[cols].mean().groupby(['policy','cap','task']).mean().reset_index())
    per=[];private=[];agreement=[]
    for fold,v in enumerate(jobs,1):
        env=envs[v];br.scores=env.scores
        gt=jobs[v][2]
        trace=read(root/f'trace_{fold}.csv')
        for (m,k,seed),group in trace.query("mode=='fixed' and task!='existence'").groupby(['policy','cap','seed']):
            seq=[list(group[group.task==t].window) for t in ['count','location']]
            assert len(seq[0])==len(seq[1])==k//2
            agreement.append(dict(video_id=v,policy=m,cap=k,seed=seed,first_diff=int(seq[0][0]!=seq[1][0]),
                sequence_diff=int(seq[0]!=seq[1]),unique_per_task=len(set(seq[0])-set(seq[1]))))
        trace=trace[trace.task=='location']
        groups={key:q for key,q in trace.groupby(['policy','seed','cap','mode'])}
        z=data[(data.video_id==v)&(data.task=='location')]
        for row in z.itertuples():
            m=row.policy;k=row.cap
            if m in ['P0','P1','P2','P3','P8']:ids=env.select(m,k)
            else:
                tr=groups[m,row.seed,k,row.mode]
                ids=env.select('P3',k//2)+[int(x) for x in tr.window if x>=0]
            assert len(ids)==len(set(ids))==row.observed
            assert env.rt.loc[ids].frames.sum()==row.frames
            preds=json.loads(row.predicted_intervals)
            key=dict(video_id=v,policy=m,cap=k,seed=row.seed,mode=row.mode)
            mat=np.zeros((len(gt),len(preds)))
            cover=[]
            for i,(_,l,h) in enumerate(gt):
                cover.append(sum(max(0,min(h,x*5+5)-max(l,x*5)) for x in ids))
                for j,(a,b) in enumerate(preds):
                    ov=max(0,min(b,h)-max(a,l))
                    mat[i,j]=ov/(b-a+h-l-ov)
            ii,jj=linear_sum_assignment(-np.where(mat>=.1,len(gt)+1+mat,0))
            hit={i:j for i,j in zip(ii,jj) if mat[i,j]>=.1}
            assert len(hit)==row.TP and len(preds)-len(hit)==row.FP and len(gt)-len(hit)==row.FN
            count=dict(unseen=0,no_prediction=0,boundary=0,competition=0,fp_unaligned=0,fp_boundary=0,fp_competing=0)
            for i,(_,l,h) in enumerate(gt):
                best=mat[i].max(initial=0)
                kind='TP' if i in hit else 'unseen' if not cover[i] else 'no_prediction' if best==0 else 'boundary' if best<.1 else 'competition'
                if kind!='TP':count[kind]+=1
                private.append(dict(**key,event_index=i+1,start=l,end=h,covered_s=cover[i],max_iou=best,kind=kind))
            for j,(a,b) in enumerate(preds):
                if j in hit.values():continue
                best=mat[:,j].max(initial=0)
                kind='fp_unaligned' if not best else 'fp_boundary' if best<.1 else 'fp_competing'
                count[kind]+=1
                private.append(dict(**key,start=a,end=b,max_iou=best,kind=kind))
            assert count['unseen']==row.unseen and sum(count.values())==row.FP+row.FN
            per.append(dict(**key,**count))
    ag=pd.DataFrame(agreement)
    assert ag[ag.policy=='A3'].sequence_diff.sum()==0
    save(out/'task_divergence.csv',ag)
    save(root/'event_diagnostics.csv',private)
    save(out/'failure_breakdown.csv',per)
    print('Location paths checked',len(per),flush=True)
if __name__=='__main__':details(OUT)
