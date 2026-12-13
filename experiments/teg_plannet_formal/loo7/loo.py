"""Run from ActivityAnalyzer root. Outputs contain private checkpoints in local/."""
import sys,time,functools,argparse
from pathlib import Path
sys.path.insert(0,str(Path('experiments/teg_plannet_formal/src').resolve()))
from run_pipeline import prepare
from ablation import *
OUT=Path(__file__).resolve().parent
def inputs(refresh):
    if refresh:
        js,_=inventory()
        for v,j in js.items():
            if j[1]=='train' and j[0].exists() and j[2]:prepare(v,j)
    jobs={};envs={};audit=[]
    for v,z in read(DATA/'task_dataset.csv').query("split=='train' and behavior=='Walking'").groupby('video_id'):
        f=LOCAL/v
        gt=[(str(i),l,h) for i,(l,h) in enumerate(json.loads(z[z.task=='location'].answer.item()))]
        assert len(gt)==int(z[z.task=='count'].answer.item())
        qs=list(z[['task','start','end']].itertuples(index=False,name=None))
        jobs[v]=(None,'development',gt,qs)
        for name,h in json.loads((f/'cache_manifest.json').read_text()).items():assert sha(f/name)==h
        pred=BEH/'full_scan_predictions.csv' if v==D01 else f/'full/full_predictions.csv'
        rt=read(BEH/'window_runtime.csv').query("method=='Full Scan'") if v==D01 else read(f/'full/window_runtime.csv')
        env=envs[v]=Environment(v,read(f/'evidence.csv'),pred,rt)
        env.seed=functools.lru_cache(None)(env.seed)
        assert len(rt)==rt.window_id.nunique()==120 and read(f/'comparison.csv').same.item()
        x,a,r,g=load([v])
        states=read(f/'state_features.csv')
        assert len(states)==len(x) and set(states.video_id)=={v}
        assert np.allclose(read(f/'residual_error_labels.csv')[['R','I']],r.numpy())
        assert np.allclose(read(f/'action_value_labels.csv')[['G1','G2','G3']],g.numpy().reshape(-1,3),equal_nan=True)
        audit.append(dict(video_id=v,walking=len(gt),frames=rt.frames.sum(),calls=rt.behavior_calls.sum(),roots=states.root.nunique(),states=len(x),actions=len(x)*6,branches=len(read(f/'rollout_records.csv')),labels=sha(f/'decision.npz'),pred=sha(pred),evidence=sha(f/'evidence.csv')))
    save(OUT/'cache_check.csv',audit)
    return jobs,envs,audit

def balanced(vs):
    masks=[]
    for v in vs:
        s=read(LOCAL/v/'state_features.csv')
        mask=s.task!='existence'
        for i,(_,z) in enumerate(s[~mask].groupby('root')):
            mask.loc[z.index[i%len(z)]]=True
        assert mask.sum()==3*s.root.nunique()
        masks.extend(mask)
    return [t[np.array(masks)] for t in load(vs)]

def calibrate(net,e,j,m,folder):
    # Fixed traces are prefixes of adaptive traces. The scalar action cost is common to all candidates.
    rows=[]
    for k in C['limits']:
        for q in j[3]:
            b,steps,_,_=rollout(e,q,k,m,net,fixed=True)
            for p in C['lambda_candidates']:
                for tol in C['soft_risk_limits']:
                    end=b.s
                    for s,move,a in steps:
                        if a['value']<=p*a['horizon'] or (a['risk'] is not None and (a['risk']<=min(tol,C['error_limits'][q[0]]) or a['improvement']<=p)):
                            end=s;break
                    rows.append(dict(price=p,tol=tol,cap=k,task=q[0],loss=loss(end,match(end,j[2]),q,j[2]),windows=end['used']))
    z=pd.DataFrame(rows).groupby(['price','tol','cap','task'],as_index=False).mean().groupby(['price','tol'],as_index=False)[['loss','windows']].mean()
    save(folder/'validation_costs.csv',z)
    a=z[z.loss<=z.loss.min()+C['quality_tolerance']].sort_values(['windows','loss','tol','price']).iloc[0]
    return a.price,a.tol

def run():
    args=argparse.ArgumentParser()
    args.add_argument('--refresh',action='store_true')
    args.add_argument('--n',type=int,default=7)
    opt=args.parse_args()
    torch.set_num_threads(2)
    jobs,envs,audit=inputs(opt.refresh)
    vs=list(jobs);n=len(vs)
    assert n==opt.n and n>=4,vs
    stamp=hashlib.sha256((str(audit)+sha(DATA/'task_dataset.csv')+str(C)+sha(Path(__file__))+''.join(sha(p) for p in sorted((H/'src').glob('*.py')))).encode()).hexdigest()[:16]
    root=OUT/'local'/stamp;root.mkdir(exist_ok=True,parents=True)
    (OUT/'run_id.txt').write_text(stamp)
    sets=[];risks=[];values=[];hist=[];rows=[];choices=[]
    start=time.perf_counter()
    for i,v in enumerate(vs):
        val=vs[(i+3)%n];train=[u for u in vs if u not in (val,v)]
        sets.extend(dict(fold=i+1,video_id=u,role='validation' if u==val else 'heldout' if u==v else 'fit') for u in vs)
        tr,va=balanced(train),balanced([val])
        env=envs[v];traces=[]
        for m in ['P0','P1','P2','P3','P4','P5','P8']:
            y,t=test_video(env,jobs[v],m,fixed=True);rows+=y;traces+=t
        for seed in C['train_seeds']:
            for m in ['P6','P7','A1','A2','A3','A5']:
                folder=root/f'{i+1}_{m}_{seed}';folder.mkdir(exist_ok=True)
                net=fit(tr,va,m,seed,folder)
                h=read(folder/'history.csv');hist.append(h.assign(fold=i+1))
                price,tol=calibrate(net,envs[val],jobs[val],m,folder)
                key=dict(fold=i+1,video_id=v,policy=m,seed=seed)
                choices.append(dict(**key,price=price,tol=tol,best_epoch=h.val_loss.idxmin()+1,epochs=len(h),parameters=sum(x.numel() for x in net[0].parameters()),checkpoint=sha(folder/'best.pt')))
                r,g,_=predict_metrics(v,net,key);risks+=r;values+=g
                for fixed in [True,False]:
                    y,t=test_video(env,jobs[v],m,net,seed,price,tol,fixed)
                    rows+=y;traces+=t
                elapsed=time.perf_counter()-start
                print(len(choices),'/',18*n,v,m,seed,len(h),round(elapsed,1),'s ETA',round(elapsed*(18*n/len(choices)-1)),flush=True)
        save(root/f'trace_{i+1}.csv',traces)
        for file,data in [('heldout',rows),('folds',sets),('settings',choices),('risk',risks),('value',values),('training_history',pd.concat(hist))]:
            save((root if file=='heldout' else OUT)/(file+'.csv'),data)
    from summarize_loo import report
    report(OUT)
if __name__=='__main__':run()
