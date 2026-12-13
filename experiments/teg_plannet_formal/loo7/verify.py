"""Verify V1 input signatures and reproduce selected inner-validation STOP paths."""
from loo import *
def verify(out,partial=False):
    jobs,envs,_=inputs(False)
    hist=read(SEPT/'event_evaluation_7/event_coverage_results.csv')
    hist=hist[hist.event_class=='walking'][['video_id','event_id','start_time','end_time']].drop_duplicates()
    assert hist.event_id.is_unique
    approved=set(read(H/'frozen_cohort.csv').query("split=='train'").video_id)
    assert set(jobs)<=approved
    checks=[]
    for v,(_,_,truth,qs) in jobs.items():
        f=LOCAL/v
        gt=list(hist[hist.video_id==v].sort_values('start_time')[['event_id','start_time','end_time']].itertuples(index=False,name=None))
        if gt:
            assert [(l,h) for _,l,h in truth]==[(l,h) for _,l,h in gt]
            pred=BEH/'full_scan_predictions.csv' if v==D01 else f/'full/full_predictions.csv'
            stamp=hashlib.sha256(json.dumps([gt,qs,sha(pred),sha(f/'evidence.csv'),{k:C[k] for k in ['limits','count_scale','tiou','merge_s','depth']},sha(H/'src/feature_encoder.py'),sha(H/'src/formal_env.py')]).encode()).hexdigest()
            assert (f/'decision.sha').read_text()==stamp,v
        z=read(DATA/'task_dataset.csv')
        z=z[(z.video_id==v)&(z.task=='existence')]
        assert all(json.loads(r.answer)==exists(truth,('existence',r.start,r.end)) for r in z.itertuples())
        checks.append(dict(video_id=v,archive_signature='pass' if gt else 'new',positive=sum(z.answer=='true'),negative=sum(z.answer=='false')))
    print(checks,flush=True)
    root=out/'local'/(out/'run_id.txt').read_text()
    settings=read(out/'settings.csv');folds=read(out/'folds.csv')
    torch.set_num_threads(2)
    summaries=[]
    for i,z in folds.groupby('fold'):
        val=z[z.role=='validation'].video_id.item()
        test=z[z.role=='heldout'].video_id.item()
        tr=balanced(list(z[z.role=='fit'].video_id))
        for row in settings[settings.fold==i].itertuples():
            assert row.video_id==test
            folder=root/f'{i}_{row.policy}_{row.seed}'
            assert sha(folder/'best.pt')==row.checkpoint
            o=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            for t,(mu,std) in zip(tr,o['stats']):
                u=t.reshape(-1,t.size(-1))
                assert torch.allclose(mu,u.mean(0)) and torch.allclose(std,u.std(0,unbiased=False).clamp_min(1e-5))
            if row.seed!=42:continue
            m=TEGPlanNet(tr[0].size(-1),tr[1].size(-1),row.policy)
            m.load_state_dict(o['weights'])
            a,_=test_video(envs[val],jobs[val],row.policy,(m.eval(),o['stats']),row.seed,row.price,row.tol)
            y=pd.DataFrame(a).groupby(['task','cap'])[['loss','observed']].mean().mean()
            c=read(folder/'validation_costs.csv')
            w=c[(c.price==row.price)&(c.tol==row.tol)].iloc[0]
            assert np.allclose([y.loss,y.observed],[w.loss,w.windows])
            summaries.append(dict(fold=i,policy=row.policy,seed=row.seed,validation=val,loss=y.loss,windows=y.observed,check='pass'))
        print(i,'checked',flush=True)
    if not partial:
        assert len(summaries)==len(jobs)*6
        save(out/'validation_check.csv',summaries)
        save(out/'annotation_check.csv',checks)
if __name__=='__main__':verify(OUT,'--partial' in sys.argv)
