from decision_policy import *
from train import load,normalize
from scipy.stats import rankdata

def predict_metrics(v,trained,key):
    model,stats=trained
    x,a,r,g=normalize(load([v]),stats)
    with torch.no_grad():R,G=model(x,a)
    tasks=read(LOCAL/v/'state_features.csv').task
    risks=[];values=[];plot=[]
    for task in tasks.unique():
        mask=(tasks==task).to_numpy()
        if R is not None:
            for j,label in enumerate(['risk','improvement']):
                y,p=r.numpy()[mask,j],R.numpy()[mask,j]
                cuts=pd.cut(p,bins=[-np.inf,.05,.1,.25,.5,.75,1,np.inf])
                z=pd.DataFrame(dict(real=y,estimate=p,bin=cuts)).groupby('bin',observed=True)
                risks.append(dict(**key,task=task,target=label,mae=np.abs(y-p).mean(),rmse=np.sqrt(np.mean((y-p)**2)),
                    spearman=pd.DataFrame({'y':y,'p':p}).corr('spearman').iloc[0,1],calibration_gap=sum(len(w)*abs(w.real.mean()-w.estimate.mean()) for _,w in z)/len(y)))
                if j==0:plot.extend([dict(**key,task=task,true=float(i),pred=float(l)) for i,l in zip(y,p)])
        if G is not None:
            for j in range(model.depth):
                ok=mask & torch.isfinite(g[:,0,j]).numpy()
                y,p=g.numpy()[ok,:,j],G.numpy()[ok,:,j]
                pick=p.argmax(1);reg=y.max(1)-y[np.arange(len(y)),pick]
                def centered(z):
                    a=rankdata(z,axis=1);return a-a.mean(1,keepdims=True)
                l,h=centered(y),centered(p)
                den=np.linalg.norm(l,axis=1)*np.linalg.norm(h,axis=1)
                rank=np.divide((l*h).sum(1),den,out=np.full_like(den,np.nan),where=den>0)
                values.append(dict(**key,task=task,horizon=j+1,mae=np.abs(y-p).mean(),rank_rho=pd.Series(rank).mean(),
                    rank_defined=int((den>0).sum()),top_hit=(reg<1e-7).mean(),regret=reg.mean()))
    return risks,values,plot

def test_video(env,job,policy,trained=None,seed=0,price=0.,tol=0.,fixed=False):
    p,split,gt,queries=job
    rows=[];trace=[]
    for k in ([120] if policy=='P8' else C['limits']):
        for q in queries:
            key=dict(video_id=env.v,split=split,policy=policy,seed=seed,mode='fixed' if fixed else 'adaptive',cap=k,task=q[0],start=q[1],end=q[2])
            b,steps,dec,wall=rollout(env,q,k,policy,trained,price,tol,fixed)
            s=b.s;r=match(s,gt)
            L=loss(s,r,q,gt)
            runtime=env.rt.loc[sorted(s['seen'])]
            elapsed=runtime[['detector_s','tracker_s','behavior_s']].sum().sum()
            early=s['remaining']>0
            allowed=C['error_limits'][q[0]]
            truth=exists(gt,q);ans=positive(s,q)
            sequence=[loss(st,match(st,gt),q,gt) for st,_,_ in steps]+[L]
            no_gain=[]
            for j,(st,move,info) in enumerate(steps):
                delta=sequence[j]-sequence[j+1]
                if move:no_gain.append(delta<=1e-10)
                trace.append(dict(**key,step=j+1,window=move[0] if move else -1,action=move[1] if move else 'STOP',gain=delta,**info))
            rows.append(dict(**key,**r,loss=L,exist_true=truth,exist_pred=ans,answer_uncertain=q[0]=='existence' and not ans and sum(max(0,min(q[2],r0)-max(q[1],l0)) for l0,r0 in s['runs'])<q[2]-q[1],
                predicted_intervals=json.dumps([(x['start'],x['end']) for x in s['events']]),early=early,
                wrong_stop=early and L>allowed,no_gain=np.mean(no_gain) if no_gain else np.nan,observed=s['used'],observed_s=s['used']*5,
                over=s['used']>k,frames=runtime.frames.sum(),detector_calls=runtime.detector_calls.sum(),tracker_calls=runtime.tracker_calls.sum(),behavior_calls=runtime.behavior_calls.sum(),
                decisions=len(steps),expert_component_s=elapsed,low_source_s=env.low.source_seconds.iloc[0],policy_s=dec,replay_s=wall,end_to_end_s=np.nan))
    return rows,trace

keys=['policy','mode','seed','cap','task']
def summarize(rows):
    d=pd.DataFrame(rows)
    assert not d.over.any()
    per=[]
    for group,x in d.groupby(['video_id']+keys):
        y=x.exist_true;pred=x.exist_pred;tp=(pred*y).sum();fp=pred.sum()-tp;fn=y.sum()-tp
        stats=x[['precision','recall','F1_10','F1_30','F1_50','mean_iou','loss','observed','observed_s','early','wrong_stop','no_gain','frames','behavior_calls','policy_s','expert_component_s','over']].mean().to_dict()
        if group[-1]=='existence':
            stats.update(accuracy=(pred==y).mean(),exist_precision=tp/(tp+fp) if tp+fp else np.nan,exist_recall=tp/(tp+fn) if tp+fn else np.nan,
                exist_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,false_negative_rate=fn/(tp+fn) if tp+fn else np.nan)
        if group[-1]=='count':stats.update(mae=x.count_error.mean(),rmse=np.sqrt((x.count_error**2).mean()),exact=(x.count_error==0).mean())
        per.append(dict(**dict(zip(['video_id']+keys,group)),**stats))
    per=pd.DataFrame(per)
    save(RES/'per_video_results.csv',per)
    per['camera_prefix']=per.video_id.str.split('_').str[0]
    save(RES/'prefix_holdout.csv',per[per.camera_prefix=='D16'])
    save(RES/'video_dispersion.csv',per.groupby(keys)[['loss','F1_10','observed']].std().reset_index())
    by=per.groupby(keys).mean(numeric_only=True).reset_index()
    save(RES/'task_metrics.csv',by)
    overall=by.groupby([k for k in keys if k!='seed']).agg(['mean','std'])
    overall.columns=['_'.join(x) for x in overall.columns];overall=overall.reset_index()
    save(RES/'policy_comparison.csv',overall)
    save(RES/'ablation_results.csv',overall[overall.policy.str.startswith('A')])
    save(RES/'runtime_statistics.csv',d.drop(columns=['predicted_intervals']))
    save(RES/'stop_analysis.csv',per[keys+['video_id','early','wrong_stop','no_gain','observed']])
    save(RES/'failure_cases.csv',d[d.loss>0])
    save(RES/'predicted_answers.csv',d)
    pairs=[]
    for task,subset in overall.groupby('task'):
        for a in subset[subset.policy=='P7'].itertuples():
            for z in subset[(subset.policy!='P7')&((subset.loss_mean-a.loss_mean).abs()<=C['quality_tolerance'])].itertuples():
                pairs.append(dict(task=task,mode=a.mode,cap=a.cap,other=z.policy,other_cap=z.cap,other_mode=z.mode,loss_gap=a.loss_mean-z.loss_mean,window_saving=z.observed_mean-a.observed_mean))
    save(RES/'matched_quality.csv',pairs or pd.DataFrame(columns=['task','mode','cap','other']))
    return overall
