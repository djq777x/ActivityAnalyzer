"""Train grouped folds, emitting held-out scores only."""
import argparse,json,sys,time,platform,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch,psutil
from sklearn.preprocessing import StandardScaler
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]/'src'))
from tes_sampler.learning.data import build,TASKS
from tes_sampler.learning.models import fit
# Each alias used for sampling shares its corresponding trained predictor.
VARIANTS={'L1':('logit','bce','one'),'L2':('dense','joint','one'),'A1':('sem','joint','one'),'A2':('motion','joint','one'),'A3':('sem_motion','joint','one'),'A4':('fixed','joint','one'),'L3':('gate','joint','one'),'L4':('context','joint','one'),'T_BCE':('context','bce','one'),'T_weighted':('context','weighted','one'),'T_rank':('context','rank','one'),'T_cov':('context','cov','one'),'Text':('context','joint','text')}

def main(a):
    began=time.perf_counter()
    torch.set_num_threads(1)
    cfg=json.loads((OUT/'experiment_config.json').read_text(encoding='utf-8-sig'))
    ids,frame,X,texts,mats=build(a,OUT)
    feature_time=time.perf_counter()-began
    vid=np.repeat(np.arange(7),720); task=np.tile(np.repeat(np.arange(6),120),7)
    enc={'one':np.eye(6,dtype='f'),'text':(texts@np.random.default_rng(1729).normal(size=(512,6))).astype('f')}
    logs=[]; folds=[]; dist=[]; preds=[]; gate=[]
    for split,labels in [('video',np.array(ids)),('camera',np.array([v.split('_')[0] for v in ids]))]:
        for fold in sorted(set(labels)):
            test=labels[vid]==fold;train=~test & frame.eligible.to_numpy()
            assert not set(vid[test])&set(vid[train])
            folds.extend(dict(split=split,fold=fold,video_id=v,role='test' if labels[i]==fold else 'train') for i,v in enumerate(ids))
            scaler=StandardScaler().fit(X[train]);xx=torch.from_numpy(scaler.transform(X))
            y=torch.tensor(frame.hard.to_numpy(),dtype=torch.float32)
            soft=torch.tensor(frame.soft.to_numpy(),dtype=torch.float32)
            fb=[]
            for j,q in enumerate(TASKS):
                rec={'split':split,'fold':fold,'query':q}
                for which,mask in [('train',~test),('test',test)]:
                    f=frame[mask&(task==j)]; eligible=f[f.eligible]
                    ne=sum(len(mats[i,j][0]) for i in np.unique(vid[mask]))
                    rec.update({which+'_events':ne,which+'_pos':int(eligible.hard.sum()),which+'_neg':int((eligible.hard==0).sum()),which+'_masked':len(f)-len(eligible)})
                rec['fallback']=rec['train_events']<2 or rec['train_neg']==0
                fb.append(rec['fallback']);dist.append(rec)
            for seed in cfg['seeds']:
                for name,(kind,lossmode,encoding) in VARIANTS.items():
                    if split=='camera' and name not in ('L1','L4'):continue
                    if shutil.disk_usage(OUT).free<10*2**30:raise RuntimeError('disk reserve')
                    tic=time.perf_counter()
                    q=torch.from_numpy(enc[encoding][task])
                    model,loss=fit(kind,lossmode,seed,xx[train],q[train],y[train],soft[train],(vid*6+task)[train],cfg)
                    elapsed=time.perf_counter()-tic
                    tic=time.perf_counter()
                    with torch.no_grad():score,_,weights=model(xx[test],q[test]);p=score.sigmoid().numpy()
                    infer=time.perf_counter()-tic
                    assert np.isfinite(p).all()
                    trainable=sum(k.numel() for k in model.parameters())
                    logs.append(dict(split=split,fold=fold,seed=seed,model=name,loss=loss,train_s=elapsed,infer_s=infer,parameters=trainable,parameter_bytes=sum(k.numel()*k.element_size() for k in model.parameters())))
                    temp=frame.loc[test,['video_id','query','window_id']].copy()
                    temp=temp.assign(split=split,fold=fold,seed=seed,model=name,score=p,fallback=np.array(fb)[task[test]])
                    preds.append(temp)
                    if name in ('L3','L4') and weights is not None:
                        for j,label in enumerate(TASKS):
                            v=weights.numpy()[task[test]==j]
                            for k,branch in enumerate(['semantic','global','local','visual']):
                                gate.append(dict(split=split,fold=fold,seed=seed,model=name,query=label,branch=branch,mean=v[:,k].mean(),sd=v[:,k].std()))
            print(split,fold,flush=True)
    for name,rows in [('training_logs',logs),('fold_assignments',folds),('fold_class_distribution',dist),('gate_weights_statistics',gate)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    pd.concat(preds).to_csv(OUT/'out_of_fold_predictions.csv.gz',index=False,float_format='%.9g')
    (OUT/'train_runtime.json').write_text(json.dumps(dict(feature_s=feature_time,wall_s=time.perf_counter()-began,peak_rss=psutil.Process().memory_info().peak_wset,cpu=platform.processor(),torch=torch.__version__,device='CPU',threads=1,epochs=cfg['epochs'],free_bytes=shutil.disk_usage(OUT).free),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','results','v0','annotations'):p.add_argument('--'+k,required=True,type=Path)
    main(p.parse_args())
