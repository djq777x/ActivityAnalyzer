"""Repeat four frozen fits to audit training-vs-held-out AP and verify saved OOF scores."""
import json,time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from train import OUT,TASKS,VARIANTS,StandardScaler,torch,fit
def main():
    tic=time.perf_counter();torch.set_num_threads(1)
    cfg=json.loads((OUT/'experiment_config.json').read_text(encoding='utf-8-sig'))
    f=pd.read_csv(OUT/'feature_table.csv.gz')
    ids=f.video_id.unique(); task=f['query'].map({q:j for j,q in enumerate(TASKS)}).to_numpy()
    ix=f.video_id.map({v:i for i,v in enumerate(ids)}).to_numpy()
    x=f.loc[:,'cos_mean':].to_numpy(dtype='f')
    q=torch.from_numpy(np.eye(6,dtype='f')[task])
    y=torch.tensor(f.hard.to_numpy(),dtype=torch.float32)
    soft=torch.tensor(f.soft.to_numpy(),dtype=torch.float32)
    records=[]
    # Feature export is rounded; reproduce from original NPZ rather than use rounded floats for fit.
    import argparse
    from train import build
    p=argparse.ArgumentParser()
    for k in ('cache','results','v0','annotations'):p.add_argument('--'+k,required=True,type=__import__('pathlib').Path)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        actual_ids,_,x,_,_=build(p.parse_args(),__import__('pathlib').Path(tmp))
    assert list(ids)==actual_ids
    pred=pd.read_csv(OUT/'out_of_fold_predictions.csv.gz')
    for fold in ids:
        held=f.video_id.eq(fold).to_numpy();tr=(~held)&f.eligible
        X=torch.from_numpy(StandardScaler().fit(x[tr]).transform(x))
        for name in ['L1','L2','L3','L4']:
            for seed in cfg['seeds']:
                kind,loss,_=VARIANTS[name]
                model,_=fit(kind,loss,seed,X[tr.to_numpy()],q[tr.to_numpy()],y[tr.to_numpy()],soft[tr.to_numpy()],(6*ix+task)[tr],cfg)
                with torch.no_grad():z=model(X,q)[0].sigmoid().numpy()
                archived=pred[(pred.split=='video')&(pred.fold==fold)&(pred.seed==seed)&(pred.model==name)].score
                assert np.allclose(z[held],archived,atol=2e-5)
                for partition,mask in [('train',tr),('test',held&f.eligible)]:
                    labels=f.hard[mask];scores=z[mask]
                    records.append(dict(fold=fold,seed=seed,model=name,partition=partition,ap=average_precision_score(labels,scores),bce=float(np.mean(-labels*np.log(scores.clip(1e-7,1))-(1-labels)*np.log((1-scores).clip(1e-7,1))))))
    pd.DataFrame(records).to_csv(OUT/'generalization_audit.csv',index=False)
    print('84 fits reproduced',round(time.perf_counter()-tic,3))
if __name__=='__main__':main()
