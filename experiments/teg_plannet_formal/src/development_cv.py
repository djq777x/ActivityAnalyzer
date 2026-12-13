"""Supplementary grouped development CV, no use of the frozen validation or test sets."""
from run_pipeline import prepare
from ablation import fit,load,threshold,predict_metrics,test_video
from dataset import *
import time,torch
import evaluate as ev

def make_folds():
    versions=['D02_20260914080031','D02_20260915183328','D03_20260910194114','D03_20260913070642','D07_20260916065832','D07_20260917184948']
    rows=[]
    for j,(hold,val) in enumerate([((0,2),5),((1,4),3),((3,5),0)],1):
        for i,v in enumerate(versions):
            rows.append(dict(video_id=v,fold=j,role='heldout_dev' if i in hold else 'validation' if i==val else 'fit'))
    return pd.DataFrame(rows)
def tensors(videos):
    data=load(videos)
    mask=np.concatenate([read(LOCAL/v/'state_features.csv').task.isin(['count','location']).to_numpy() for v in videos])
    assert mask.sum()>0
    return [arr[mask] for arr in data]

def run():
    torch.set_num_threads(2)
    cv=RES/'development_cv';cv.mkdir(exist_ok=True)
    ev.RES=cv
    folds=make_folds()
    save(cv/'folds.csv',folds)
    original,_=inventory()
    jobs=original
    if not os.environ.get('TEG_FFMPEG'):
        import shutil
        os.environ['TEG_FFMPEG']=shutil.which('ffmpeg') or str(next(Path('E:/djq/download').glob('ffmpeg*/**/bin/ffmpeg.exe')))
    labels=read(DATA/'annotation_manifest.csv').set_index('video_id')
    jobs={v:(jobs[v][0],'development',jobs[v][2],[q for q in jobs[v][3] if q[0] in ('count','location')]) for v in folds.video_id.unique()}
    for v in jobs:
        assert labels.loc[v,'status']=='verified' and labels.loc[v,'split']=='train' and v!=D01
    envs={v:prepare(v,original[v]) for v in jobs}
    stamp=hashlib.sha256((''.join((LOCAL/v/'decision.sha').read_text()+v for v in jobs)+str(C)+''.join(sha(H/'src'/f) for f in ['ablation.py','train.py','decision_policy.py','teg_plannet.py','development_cv.py'])).encode()).hexdigest()[:16]
    resume=LOCAL/'development_weights'/'resume.json'
    if resume.exists():
        record=json.loads(resume.read_text())
        if record['inputs']==stamp:stamp=record['run_id']
    (cv/'run_id.txt').write_text(stamp)
    weights=LOCAL/'development_weights'/stamp
    print('Verified 6 training-group sources; CV:',stamp,flush=True)
    rows=[];traces=[];risks=[];values=[];scat=[];history=[];selected=[]
    now=time.perf_counter();nr=0
    for fold,split in folds.groupby('fold'):
        train,val,test=[split[split.role==r].video_id.tolist() for r in ['fit','validation','heldout_dev']]
        assert len(train)==3 and len(val)==1 and len(test)==2 and len(set(train+val+test))==6
        tr,va=tensors(train),tensors(val)
        models=[]
        for variant in ['P6','P7','A0','A1','A2','A3','A4','A5']:
            for seed in C['train_seeds']:
                folder=weights/f'fold{fold}_{variant}_{seed}'
                folder.mkdir(parents=True,exist_ok=True)
                net=fit(tr,va,variant,seed,folder)
                history.append(read(folder/'history.csv').assign(fold=fold))
                choice=folder/'selected.json'
                if choice.exists():price,tol=json.loads(choice.read_text())
                else:
                    price,tol=threshold(net,envs,jobs,val,variant,seed,folder) if variant!='A4' else (0.,0.)
                    choice.write_text(json.dumps([price,tol]))
                models.append((variant,seed,net,price,tol))
                selected.append(dict(fold=fold,policy=variant,seed=seed,price=price,risk_gate=tol,epochs=len(history[-1]),best_epoch=int(history[-1].val_loss.idxmin()+1)))
                nr+=1
                used=time.perf_counter()-now
                print(f'{nr}/72 fold {fold} {variant} seed={seed} epochs={len(history[-1])} elapsed={used:.1f}s ETA={used*(72-nr)/nr:.1f}s',flush=True)
        save(cv/'training_history.csv',pd.concat(history))
        save(cv/'settings.csv',selected)
        for v in test:
            env=envs[v]
            for variant in ['P0','P1','P2','P3','P4','P5','P8']:
                y,t=test_video(env,jobs[v],variant,fixed=True);rows+=y;traces+=t
            for m,seed,net,price,tol in models:
                r,g,pr=predict_metrics(v,net,dict(fold=fold,video_id=v,policy=m,seed=seed))
                for src,dst in [(r,risks),(g,values),(pr,scat)]:
                    dst.extend([item for item in src if item['task']!='existence'])
                for fixed in ([True] if m=='A4' else [True,False]):
                    y,t=test_video(env,jobs[v],m,net,seed,price,tol,fixed)
                    rows+=y;traces+=t
            save(weights/'heldout_results.csv',rows)
            print('Scored',v,flush=True)
    save(cv/'risk_prediction_metrics.csv',risks)
    save(cv/'action_value_metrics.csv',values)
    save(weights/'decision_trace.csv',traces)
    save(weights/'scatter.csv',scat)
    assert len(pd.DataFrame(rows).video_id.unique())==6
    summary=ev.summarize(rows)
    from cv_report import make
    make()
    print('Development CV finished',len(rows),len(summary),flush=True)
if __name__=='__main__':run()
