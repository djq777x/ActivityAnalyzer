"""Score out-of-fold windows and evaluate single-query selections on the original event timeline."""
from pathlib import Path
import argparse,json,time,shutil
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import roc_auc_score,average_precision_score
OUT=Path(__file__).resolve().parent
BASE=['B0','B1','B2','B3','B5','B6','B7','B8','B9','Fixed+GR','Ours']
METRICS=['recall','r25','r50','coverage','precision','bins','adjacent']
KEY=['video_id','query','window_id']
def save(frame,name):frame.to_csv(OUT/name,index=False,na_rep='NA',float_format='%.9g')

def classification(rows):
    y=rows.hard.to_numpy();p=rows.score.to_numpy();hat=p>=.5
    n=len(y);pos=int(y.sum());tp=int(y[hat].sum());n_hat=int(hat.sum())
    return dict(n=n,positive=pos,negative=n-pos,raw_fallback_rows=int(rows.fallback.sum()),auc=roc_auc_score(y,p) if 0<pos<n else np.nan,ap=average_precision_score(y,p) if 0<pos<n else np.nan,precision=tp/n_hat if n_hat else np.nan,recall=tp/pos if pos else np.nan,f1=2*tp/(pos+n_hat) if pos else np.nan)

def pick(score,k,mode,fb,cfg):
    n=len(score);grid=np.arange(n)
    if fb:return np.floor((np.arange(k)+.5)*n/k).astype(int)
    order=np.argsort(-score,kind='stable')
    if mode=='rank':return order[:k]
    if mode=='half':
        a=np.floor((np.arange(k//2)+.5)*n/(k//2)).astype(int)
        return np.r_[a,order[~np.isin(order,a)][:k-len(a)]]
    used=np.zeros(n,bool);covered=np.zeros(10,bool);neighbors=np.zeros(n)
    chosen=[]
    for _ in range(k):
        u=score+cfg['lambda']*(~covered[grid//12])-cfg['mu']*(neighbors/6)*(mode=='gr')
        i=int(np.argmax(np.where(used,-np.inf,u)))
        chosen.append(i);used[i]=True;covered[i//12]=True;neighbors+=((abs(grid-i)<=3)&(grid!=i))
    return np.array(chosen)

def aggregate(data,keys):
    sums=['n','hit_any','hit25','hit50','coverage_sum','positive_windows','windows','seconds','fallback_cases']
    g=data.groupby(keys,as_index=False).agg({**dict.fromkeys(sums,'sum'),'bins':'mean','adjacent':'mean'})
    for k,c in zip(METRICS[:4],sums[1:5]):g[k]=g[c]/g.n.replace(0,np.nan)
    g['precision']=g.positive_windows/g.windows
    return g

def main(a):
    t=time.perf_counter();cfg=json.loads((OUT/'experiment_config.json').read_text(encoding='utf-8-sig'))
    feats=pd.read_csv(OUT/'feature_table.csv.gz')
    pred=pd.read_csv(OUT/'out_of_fold_predictions.csv.gz').merge(feats[KEY+['hard','eligible']],on=KEY,validate='many_to_one')
    assert not pred.duplicated(['split','seed','model']+KEY).any()
    labels=pd.read_csv(a.annotations/'events.csv')
    ground={}
    starts=np.arange(120)*5000
    for (vid,q),sub in feats.groupby(KEY[:2]):
        e=labels[(labels.video_id==vid)&(labels.event_class==q)]
        begin=np.rint(e.start_time.to_numpy()*1000).astype(int);end=np.rint(e.end_time.to_numpy()*1000).astype(int)
        mat=np.maximum(0,np.minimum(end[:,None],starts+5000)-np.maximum(begin[:,None],starts))
        assert np.array_equal(mat.sum(1),end-begin) and np.array_equal(mat.any(0),sub.sort_values('window_id').hard)
        ground[vid,q]=(e,mat,end-begin)
    cl=[]
    eligible=pred[pred.eligible]
    for cols in [['split','fold','seed','model','query'],['split','seed','model','query'],['split','seed','model']]:
        for keys,g in eligible.groupby(cols,sort=False):
            cl.append(dict(fold='ALL',query='ALL')|dict(zip(cols,keys))|classification(g))
    save(pd.DataFrame(cl),'classification_metrics.csv.gz')
    stats=[];miss=[];decisions=0.
    for keys,g in pred.groupby(['split','fold','seed','model','video_id','query'],sort=False):
        split,fold,seed,model,vid,q=keys
        e,mat,dur=ground[vid,q];g=g.sort_values('window_id');s=g.score.to_numpy();fb=bool(g.fallback.iloc[0])
        assert len(s)==120 and g.fallback.nunique()==1
        strategies=[(model,'rank')]
        if model=='L4':strategies += [('L5','gr'),('A7','g'),('L4+Uniform','half')]
        if model=='A4':strategies += [('LearnFixed+GR','gr')]
        for method,mode in strategies:
            for b in cfg['budgets']:
                k=round(120*b);tic=time.perf_counter()
                selected=pick(s,k,mode,fb,cfg)
                decisions+=time.perf_counter()-tic
                assert len(set(selected))==k
                hits=mat[:,selected].sum(1);cov=hits/dur
                stats.append(dict(split=split,fold=fold,seed=seed,method=method,video_id=vid,query=q,budget=b,n=len(e),hit_any=int(sum(hits>0)),hit25=int(sum(4*hits>=dur)),hit50=int(sum(2*hits>=dur)),coverage_sum=cov.sum(),positive_windows=int(mat[:,selected].any(0).sum()),windows=k,seconds=5*k,bins=len(set(selected//12))/10,adjacent=np.sum(np.diff(np.sort(selected))==1)/max(1,k-1),fallback_cases=int(fb),selected_ids=' '.join(map(str,selected))))
                if method=='L5':
                    for j in np.flatnonzero(hits==0):
                        r=e.iloc[j];miss.append(dict(split=split,fold=fold,seed=seed,budget=b,video_id=vid,query=q,event_id=r.event_id,start=r.start_time,end=r.end_time,fallback=fb))
    learned=pd.DataFrame(stats);save(learned,'sampling_results.csv.gz')
    save(pd.DataFrame(miss),'missed_events.csv.gz')
    ref=pd.read_csv(a.v0/'per_video.csv')
    ref=ref[ref.method.isin(BASE)&ref['query'].isin(feats['query'].unique())].rename(columns={'adjacency':'adjacent','bin_coverage':'bins'})
    ref['method']=ref.method.replace({'Ours':'V0'})
    reference=[]
    for split in ['video','camera']:
        for seed in cfg['seeds']:
            reference.append(ref.assign(split=split,seed=seed,fold=ref.video_id if split=='video' else ref.video_id.str.split('_').str[0],fallback_cases=0))
    allrows=pd.concat([learned,*reference],ignore_index=True)
    key=['split','seed','method','budget']
    cls=aggregate(allrows,key+['query']);save(cls,'event_recall_by_class.csv.gz')
    micro=aggregate(allrows,key);save(micro,'event_recall_by_budget.csv')
    macro=cls.groupby(key,as_index=False)[METRICS].mean()
    avg=pd.concat([micro[key+METRICS].assign(average='micro'),macro.assign(average='macro')])
    means=avg.groupby(['split','method','budget','average'])[METRICS].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means=means.reset_index()
    save(means,'macro_micro_comparison.csv')
    fold=aggregate(allrows,key+['fold']);save(fold,'fold_results.csv.gz')
    ab=means[means.method.isin(['A1','A2','A3','A4','L3','L4','A7','L5','LearnFixed+GR','T_BCE','T_weighted','T_rank','T_cov','Text'])].copy()
    ab['alias']=ab.method.replace({'L3':'A5','L4':'A6 / T4','L5':'A8'})
    save(ab,'ablation_results.csv')
    assert (micro.n==110).all() and (micro.seconds==micro.budget*25200).all()
    (OUT/'evaluation_runtime.json').write_text(json.dumps(dict(eval_wall_s=time.perf_counter()-t,decision_s=decisions,peak_rss_bytes=psutil.Process().memory_info().peak_wset)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,required=True);p.add_argument('--v0',type=Path,required=True);main(p.parse_args())
