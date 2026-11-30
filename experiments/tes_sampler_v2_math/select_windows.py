"""Stage A selection. No events or review labels are read by this entry point."""
import argparse,hashlib,json,sys,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
from tes_sampler.math_sampling import norm,residual,fuse,hj,sample,has_window,runs,partition,uniform,EPS
def save(rows,name):pd.DataFrame(rows).to_csv(HERE/name,index=False,float_format='%.10g',na_rep='NA')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
METHODS={
 'RawEqual':('raw_equal','none','rank'),'ResidualEqual':('res_equal','none','rank'),
 'RawCRITIC':('raw_critic','none','rank'),'ResidualCRITIC':('res_critic','none','rank'),
 'ResidualEntropy':('res_entropy','none','rank'),'HalfRank':('res_critic','half','rank'),
 'HRank':('res_critic','H','rank'),'HJRank':('res_critic','HJ','rank'),
 'HJFacility':('res_critic','HJ','facility'),'HJExtension':('res_critic','HJ','extension'),
 'V2':('res_critic','HJ','full'),'FacilityOnly':('res_critic','none','facility'),
 'HalfFacility':('res_critic','half','facility'),'HalfFull':('res_critic','half','full')}
for budget in ('HJ','half'):
    for rule in ('utility','proportional','equal_counts'):
        METHODS[budget+'_'+rule]=('res_critic',budget,rule)

def main(a):
    started=time.perf_counter();free=shutil.disk_usage(HERE).free
    assert free>10*2**30
    cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
    src=[a.results/'september_window_scores.csv',a.v0/'clip_window_scores.csv',a.cache,
         a.v1/'out_of_fold_predictions.csv.gz',a.v0/'selected_windows.csv.gz',a.v1/'sampling_results.csv.gz']
    clip=pd.read_csv(src[1]);w=pd.read_csv(src[0]).merge(clip,on=['video_id','window_id','start','end'],validate='one_to_one')
    with np.load(src[2]) as z:
        ids=z['video_ids'].tolist();vis=z['features'].mean(axis=2)
    assert len(ids)==7 and vis.shape==(7,120,512) and w.valid.all() and len(w)==840
    pred=pd.read_csv(src[3]).query("split=='video' and model=='L4'")
    assert (pred.video_id==pred.fold).all()
    weights=[];redundancy=[];scores=[];alloc=[];selected=[];density=[]
    for vi,vid in enumerate(ids):
        g=w[w.video_id==vid].sort_values('window_id')
        assert np.array_equal(g.start,np.arange(0,600,5)) and np.array_equal(g.window_id,np.arange(120))
        rawg,rawl=g.global_score.to_numpy(),g.local_topk.to_numpy()
        G,L=norm(rawg),norm(rawl);res,slope,intercept=residual(G,L);R=norm(res)
        for b in cfg['budgets']:
            k=round(120*b)
            x=set(np.argsort(-rawg,kind='stable')[:k]);y=set(np.argsort(-rawl,kind='stable')[:k])
            redundancy.append(dict(video_id=vid,budget=b,pearson=np.corrcoef(rawg,rawl)[0,1] if np.ptp(G)*np.ptp(L)>0 else np.nan,spearman=spearmanr(rawg,rawl).statistic if np.ptp(G)*np.ptp(L)>0 else np.nan,topk_iou=len(x&y)/len(x|y),slope=slope,intercept=intercept,res_mean=res.mean(),res_p50=np.median(res),res_p95=np.quantile(res,.95),res_max=res.max(),zero_fraction=(res<=EPS).mean(),peak_windows=' '.join(map(str,np.flatnonzero((res>=np.quantile(res,.95))&(res>0))))))
        for q in cfg['tasks']:
            C=norm(g[q]);motion=1-G if q=='resting' else G
            M=1-G if q=='resting' else np.maximum(G,R)
            results={}
            for key in ['raw_equal','raw_critic','res_equal','res_critic','res_entropy']:
                kind,rule=key.split('_');z=np.column_stack((C,motion,L if kind=='raw' else R))
                S,ws,why=fuse(z,rule);results[key]=S
                weights.append(dict(video_id=vid,query=q,evidence=key,w_C=ws[0],w_motion=ws[1],w_local=ws[2],sd_C=z[:,0].std(),sd_motion=z[:,1].std(),sd_local=z[:,2].std(),constant_columns=' '.join(np.array(['C','motion','local'])[np.ptp(z,axis=0)<=EPS]),reason=why))
            for i in range(120):
                scores.append(dict(video_id=vid,query=q,window_id=i,C=C[i],G=G[i],L=L[i],res_positive=res[i],R=R[i],motion=M[i],**{k:s[i] for k,s in results.items()}))
            def record(method,seed,b,trace,kg,H,J,why,s,extra=None):
                key=dict(video_id=vid,query=q,method=method,seed=seed,budget=b)
                order=[v[0] for v in trace];k=round(b*120)
                assert len(set(order))==len(order)==k
                blocks=runs(order)
                alloc.append(dict(**key,H=H,J=J,kg=kg,kl=k-kg,reason=why,intervals=json.dumps([[5*i,5*(j+1)] for i,j in blocks]),**(extra or {})))
                for rank,(i,phase,gain,group,before) in enumerate(trace,1):
                    selected.append(dict(**key,rank=rank,window_id=i,phase=phase,value=gain,group=group,n_before=before))
            for b in cfg['budgets']:
                k=round(120*b)
                for name,(ev,plan,rule) in METHODS.items():
                    s=results[ev];H,J,zeros=hj(s,C,M)
                    trace,kg,why=sample(s,k,H,J,plan,rule,cfg)
                    record(name,0,b,trace,kg,H,J,why,s,dict(zero_S= zeros[0],zero_C=zeros[1],zero_M=zeros[2]))
                    if rule in ('utility','proportional','equal_counts'):
                        take=[z[0] for z in trace]
                        for gi,grp in enumerate(partition(s,cfg['q_extend'])):
                            density.append(dict(video_id=vid,query=q,method=name,budget=b,group=gi,start=5*grp[0],end=5*(grp[-1]+1),capacity=len(grp),v=s[grp].mean(),explore=np.isin(grp,take[:kg]).sum(),final=np.isin(grp,take).sum()))
                trace,kg,H=has_window(C,vis[vi],k)
                record('HAS-Window',0,b,trace,kg,H,np.nan,'',C)
                for seed in cfg['seeds']:
                    p=pred[(pred.video_id==vid)&(pred['query']==q)&(pred.seed==seed)].sort_values('window_id')
                    assert len(p)==120 and np.array_equal(p.window_id,g.window_id) and p.fallback.nunique()==1
                    s=p.score.to_numpy();H,J,zeros=hj(s,C,M)
                    trace,kg,why=sample(s,k,H,J,'HJ','full',cfg)
                    if p.fallback.iloc[0]:
                        trace=[(i,'uniform',None,None,None) for i in uniform(120,k)];kg=k;why='archived_OOF_fallback'
                    record('OOF+V2',seed,b,trace,kg,H,J,why,s)
    for rows,name in [(redundancy,'feature_redundancy.csv'),(weights,'weights.csv'),(scores,'window_evidence.csv.gz'),(alloc,'budget_allocations.csv'),(selected,'selected_windows.csv.gz'),(density,'sampling_density.csv.gz')]:
        save(rows,name)
    (HERE/'runtime.json').write_text(json.dumps(dict(selection_and_exports_s=time.perf_counter()-started,input_hashes={p.name:sha(p) for p in src},config_hash=sha(HERE/'config.json'),free_before=free,free_after=shutil.disk_usage(HERE).free),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('results','v0','v1','cache'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
