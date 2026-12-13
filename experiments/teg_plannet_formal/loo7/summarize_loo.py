"""Aggregate seeds within each original recording before computing dispersion."""
import sys,os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy,pandas
from pathlib import Path
sys.path.insert(0,str(Path('experiments/teg_plannet_formal/src').resolve()))
from ablation import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
keys=['policy','mode','cap','task']
def ratio(a,b):
    return a/b if b else np.nan

def score(d):
    rows=[]
    for key,z in d.groupby(keys+['video_id','seed']):
        r=dict(zip(keys+['video_id','seed'],key))
        for field in 'loss observed observed_s frames detector_calls tracker_calls behavior_calls decisions expert_component_s low_source_s policy_s replay_s end_to_end_s over early wrong_stop no_gain'.split():
            r[field]=z[field].mean()
        if key[3]=='existence':
            y=z.exist_true;p=z.exist_pred
            tp=sum(y*p);fn=sum(y*(1-p));fp=sum((1-y)*p);tn=sum((1-y)*(1-p))
            r.update(accuracy=(y==p).mean(),ex_precision=ratio(tp,tp+fp),ex_recall=ratio(tp,tp+fn),
                     ex_F1=ratio(2*tp,2*tp+fp+fn),fnr=ratio(fn,tp+fn),specificity=ratio(tn,tn+fp),
                     negatives=tn+fp,true_negative=tn,uncertain=z.answer_uncertain.mean(),always_yes=y.mean())
        else:
            assert len(z)==1
            for f in 'predictions true_count count_error F1_10 F1_30 F1_50 TP FP FN unseen covered_FN precision recall mean_iou'.split():
                r[f]=z[f].item()
            r.update(exact=float(r['count_error']==0),mse=r['count_error']**2)
        rows.append(r)
    return pd.DataFrame(rows)

def stats(d,by,cols):
    z=d.groupby(by)[cols]
    return z.mean().join(z.std().add_suffix('_sd')).reset_index()

def heads(out,folds,plots):
    rr=read(out/'risk.csv');vv=read(out/'value.csv')
    const=[];sc=[]
    for fold,z in folds.groupby('fold'):
        v=z[z.role=='heldout'].video_id.item()
        def labels(u):
            a=read(LOCAL/u/'state_features.csv')
            return read(LOCAL/u/'residual_error_labels.csv')[['R','I']].assign(task=a.task)
        med=pd.concat([labels(u) for u in z[z.role=='fit'].video_id]).groupby('task')[['R','I']].median()
        for t,y in labels(v).groupby('task'):
            for f,name in zip(['R','I'],['risk','improvement']):
                const.append(dict(video_id=v,task=t,target=name,median_mae=abs(y[f]-med.loc[t,f]).mean(),oracle_mean=y[f].mean()))
        obj=torch.load(plots.parent/'local'/(out/'run_id.txt').read_text()/f'{fold}_P7_42/best.pt',map_location='cpu',weights_only=True)
        x,a,r,g=normalize(load([v]),obj['stats'])
        model=TEGPlanNet(x.size(-1),a.size(-1),'P7')
        model.load_state_dict(obj['weights'])
        with torch.no_grad():pr,_=model.eval()(x,a)
        sc.append(pd.DataFrame(dict(task=labels(v).task,y=r[:,0],p=pr[:,0])))
    rr=rr.merge(pd.DataFrame(const),on=['video_id','task','target'],validate='many_to_one')
    for frame,n,cols,fields in [(rr,'risk',['policy','task','target'],['mae','rmse','spearman','calibration_gap','median_mae','oracle_mean']),
                                 (vv,'value',['policy','task','horizon'],['mae','rank_rho','rank_defined','top_hit','regret'])]:
        g=frame.groupby(cols+['video_id'])[fields].mean().reset_index()
        save(out/(n+'_summary.csv'),stats(g,cols,fields))
    fig,axs=plt.subplots(1,3,figsize=(10,3))
    for ax,(t,g) in zip(axs,pd.concat(sc).groupby('task')):
        ax.scatter(g.y,g.p,s=4,alpha=.15);ax.set(title=t,xlabel='Observed loss',ylabel='P7 estimated risk')
        ax.axline((0,0),slope=1,color='gray',ls='--')
    plot(plots,'risk')
    vv.query("policy=='P7'").groupby(['task','horizon'])[['rank_rho','top_hit','regret']].mean().plot.bar(title='P7 candidate ranking')
    plot(plots,'ranking')

def plot(p,n):
    plt.tight_layout();plt.savefig(p/(n+'.png'),dpi=145,bbox_inches='tight');plt.close()

def report(out):
    root=out/'local'/(out/'run_id.txt').read_text()
    folds=read(out/'folds.csv')
    n=folds.fold.nunique()
    assert folds.query("role=='heldout'").video_id.nunique()==n
    assert all(len(z)==z.video_id.nunique()==n and sum(z.role=='fit')==n-2 and sum(z.role=='validation')==1 for _,z in folds.groupby('fold'))
    d=read(root/'heldout.csv')
    assert not d.over.any() and (d.query("mode=='fixed'").eval('observed==cap')).all()
    assert not d.duplicated(keys+['video_id','seed','start']).any()
    assert len(d)==len(read(DATA/'task_dataset.csv').query("split=='train' and behavior=='Walking'"))*(19+36*3)
    assert len(read(out/'settings.csv'))==18*n
    b=score(d)
    save(out/'by_seed_video.csv',b)
    cols=[c for c in b if c not in keys+['video_id','seed']]
    a=b.groupby(keys+['video_id'])[cols].mean().reset_index()
    assert (a.groupby(keys).size()==n).all()
    save(out/'per_video_results.csv',a)
    s=stats(a,keys,cols)
    s['count_rmse']=np.sqrt(s.mse)
    s['stop_error_conditional']=s.wrong_stop/s.early.replace(0,np.nan)
    save(out/'task_metrics.csv',s)
    seeds=b.groupby(keys+['seed'])[cols].mean().reset_index()
    save(out/'seed_dispersion.csv',stats(seeds,keys,['loss','F1_10','count_error','accuracy','observed']))
    save(out/'policy_comparison.csv',s[s.policy.str.startswith('P')])
    ab=s[s.policy.isin(['P7','A1','A2','A3','A5'])].copy()
    ab['variant']=np.where(ab.policy=='P7',np.where(ab['mode']=='adaptive','A0','A4'),ab.policy)
    save(out/'ablation_results.csv',ab)
    save(out/'runtime_statistics.csv',s[keys+'observed observed_s frames detector_calls tracker_calls behavior_calls decisions expert_component_s low_source_s policy_s replay_s end_to_end_s over'.split()])
    st=s.query("mode=='adaptive'").merge(s.query("mode=='fixed'")[['policy','cap','task','loss','observed']],on=['policy','cap','task'],suffixes=('','_fixed'))
    st['loss_change']=st.loss-st.loss_fixed
    st['comparable']=st.loss_change<=C['quality_tolerance']
    st['saving']=1-st.observed/st.observed_fixed
    save(out/'stop_analysis.csv',st)
    pairs=[]
    for m in ['P0','P2','P3','P4','P5','P6','A1','A2','A3','A5']:
        for (t,k),z in a.query("mode=='fixed' and cap<120").groupby(['task','cap']):
            tab=z.pivot(index='video_id',columns='policy',values='loss')
            delta=tab[m]-tab.P7
            pairs.append(dict(task=t,cap=k,baseline=m,loss_reduction=delta.mean(),sd=delta.std(),wins=sum(delta>1e-8),ties=sum(abs(delta)<=1e-8),losses=sum(delta< -1e-8)))
    save(out/'paired_comparison.csv',pairs)
    p=out/'plots';p.mkdir(exist_ok=True)
    heads(out,folds,p)
    trace=pd.concat([read(root/f'trace_{i}.csv') for i in range(1,n+1)],ignore_index=True)
    alloc=trace.groupby(keys+['video_id','seed','start','action']).size().unstack(fill_value=0).reset_index()
    act=[x for x in ['Explore','Expand','STOP'] if x in alloc]
    av=alloc.groupby(keys+['video_id'])[act].mean().groupby(keys).mean().reset_index()
    save(out/'allocation.csv',av)
    av.query("policy=='P7' and mode=='adaptive'").set_index(['task','cap'])[act].plot.bar(stacked=True,title='Mean P7 actions after seed')
    plot(p,'actions')
    fail=b.query("policy in ['P7','A2','P5','P3'] and loss>0").sort_values('loss',ascending=False)
    save(out/'failure_cases.csv',fail)
    h=read(out/'training_history.csv')
    h.query("variant=='P7'").pivot_table(index='epoch',columns='fold',values='val_loss').plot(title='P7 validation loss by fold (available seeds)')
    plt.ylabel('Huber');plot(p,'validation')
    h.query("variant=='P7' and seed==42 and fold==1").plot(x='epoch',y=['train_loss','val_loss'],title='P7 fold 1, seed 42')
    plot(p,'training')
    for name,pol in [('comparison',['P0','P2','P3','P4','P5','P6','P7']),('ablation',['P7','A1','A2','A3','A5'])]:
        fig,axs=plt.subplots(1,3,figsize=(12,3.8))
        for ax,(t,z) in zip(axs,s.query("mode=='fixed' and policy in @pol").groupby('task')):
            z.pivot(index='cap',columns='policy',values='loss').plot.bar(ax=ax,title=t+' loss',legend=False)
        axs[-1].legend(bbox_to_anchor=(1,1))
        plot(p,name)
    fig,axs=plt.subplots(1,3,figsize=(12,3.6))
    for ax,(t,z) in zip(axs,s.query("policy in ['P3','P5','P7','A2']").groupby('task')):
        for (m,mode),sub in z.groupby(['policy','mode']):
            ax.plot(sub.observed,sub.loss,'o-' if mode=='fixed' else 'x--',label=m+' '+mode)
        ax.set(title=t,xlabel='Observed windows',ylabel='Mean loss')
    axs[-1].legend(bbox_to_anchor=(1,1));plot(p,'cost')
    st.query("policy=='P7'").set_index(['task','cap'])[['early','wrong_stop','saving']].plot.bar(title='P7 stop and window savings')
    plot(p,'stop')
    q=trace.query("policy=='P7' and mode=='fixed' and task=='location' and cap==48 and seed==42")
    for v,z in q.groupby('video_id'):plt.plot(z.step,z.gain.cumsum(),label=v)
    plt.legend(fontsize=7);plt.xlabel('Step after B5 seed');plt.ylabel('Cumulative F1 change');plot(p,'trajectories')
    from narrative import write
    write(out)
    print('Verified',len(d),'query results',len(trace),'decisions',flush=True)
if __name__=='__main__':report(Path(__file__).resolve().parent)
