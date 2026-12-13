from evaluate import *
from train import fit,objective,TEGPlanNet

def check(env,job):
    # No optimizer step on development-only data.
    torch.manual_seed(42)
    x,a,r,g=load([env.v])
    stats=[(z.reshape(-1,z.shape[-1]).mean(0),z.reshape(-1,z.shape[-1]).std(0,unbiased=False).clamp_min(1e-5)) for z in (x,a)]
    batch=normalize([x[:64],a[:64],r[:64],g[:64]],stats)
    tests=[]
    for variant in ['P6','P7','A0','A1','A2','A3','A4','A5']:
        net=TEGPlanNet(x.shape[-1],a.shape[-1],variant)
        objective(net,batch)[0].backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
        for q in job[3][:3]:
            b,steps,_,_=rollout(env,q,12,variant,(net,stats),fixed=True)
            assert b.s['used']==12
            b,_,_,_=rollout(env,q,12,variant,(net,stats),price=1e6)
            assert b.s['used']==6
        tests.append(dict(variant=variant,parameters=sum(w.numel() for w in net.parameters()),forward_backward='pass',budget_stop='pass',epochs=0))
    save(RES/'engineering_checks.csv',tests)
    # Compare only existing baseline implementations. Never report untrained outputs.
    rows=[]
    for p in ['P0','P1','P2','P3','P4','P5','P8']:
        for k in ([120] if p=='P8' else C['limits']):
            b,_,_,_=rollout(env,job[3][0],k,p,fixed=True)
            r=match(b.s,job[2])
            rows.append(dict(policy=p,budget=k,**r))
    v0=read(E/'teg_plannet_feasibility_v0/evaluation_summary.csv')
    for item in rows:
        m={'P0':'P0','P2':'P1','P3':'P2','P4':'P4','P5':'P5','P8':'P6'}.get(item['policy'])
        if m:
            z=v0[(v0.budget==item['budget']/120)&(v0.method==m)&(v0.tiou==.1)].iloc[0]
            assert tuple(item[n] for n in ['TP','FP','FN'])==(z.TP,z.FP,z.FN)
    save(RES/'development_reproduction.csv',rows)

def threshold(net,envs,jobs,val,policy,seed,out):
    records=[]
    for tol in C['soft_risk_limits']:
      for price in C['lambda_candidates']:
        rows=[]
        for v in val:rows.extend(test_video(envs[v],jobs[v],policy,net,seed,price,tol)[0])
        z=pd.DataFrame(rows)
        quality=z.groupby(['video_id','task','cap']).loss.mean().mean()
        records.append(dict(price=price,tol=tol,loss=quality,windows=z.observed.mean()))
    save(out/'validation_costs.csv',records)
    best=min((row for row in records if row['loss']<=min(r['loss'] for r in records)+C['quality_tolerance']),key=lambda r:(r['windows'],r['loss']))
    return best['price'],best['tol']

def execute(jobs,envs,verified):
    from reporting import report
    if D01 in envs:check(envs[D01],jobs[D01])
    if not verified or len(envs)!=20:
        report(False,envs)
        print('Held: incomplete corpus or unverified original annotations')
        return
    sets={part:sorted(v for v in envs if jobs[v][1]==part) for part in ['train','val','test']}
    assert list(map(len,sets.values()))==[12,4,4]
    assert D01 not in sets['test']
    for part in ('train','val'):
        classes={exists(jobs[v][2],q) for v in sets[part] for q in jobs[v][3] if q[0]=='existence'}
        if len(classes)<2:raise ValueError('Missing positive/negative queries in '+part)
    stamp=hashlib.sha256((''.join((LOCAL/v/'decision.sha').read_text()+v+jobs[v][1] for v in sorted(envs))+str(C)+''.join(sha(p) for p in sorted((H/'src').glob('*.py')))).encode()).hexdigest()[:16]
    train,val=load(sets['train']),load(sets['val'])
    history=[];trained=[];failures=[]
    for variant in ['P6','P7','A0','A1','A2','A3','A4','A5']:
        for seed in C['train_seeds']:
            folder=LOCAL/'weights'/stamp/f'{variant}_{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            try:
                net=fit(train,val,variant,seed,folder)
                history.append(read(folder/'history.csv'))
                save(RES/'training_history.csv',pd.concat(history))
                price,tol=threshold(net,envs,jobs,sets['val'],variant,seed,folder) if variant!='A4' else (0.,0.)
                trained.append((variant,seed,net,price,tol))
            except Exception as exc:
                failures.append(dict(variant=variant,seed=seed,reason=repr(exc)));save(LOCAL/'training_errors.csv',failures)
    if failures:raise RuntimeError('Incomplete runs; test remains closed')
    save(RES/'frozen_thresholds.csv',[dict(variant=m,seed=sd,price=px,tolerance=tol) for m,sd,net,px,tol in trained])
    rows=[];traces=[];risks=[];values=[];plots=[];oracles=[]
    for v in sets['test']:
        env=envs[v]
        # Oracle stays separate from deployable policy results.
        lab=read(LOCAL/v/'residual_error_labels.csv')
        lab['video_id']=v;oracles.append(lab)
        for p in ['P0','P1','P2','P3','P4','P5','P8']:
            y,t=test_video(env,jobs[v],p,fixed=True);rows+=y;traces+=t
        for m,seed,net,price,tol in trained:
            r,g,pr=predict_metrics(v,net,dict(video_id=v,policy=m,seed=seed))
            risks+=r;values+=g;plots+=pr
            for fixed in ([True] if m=='A4' else [True,False]):
                y,t=test_video(env,jobs[v],m,net,seed,price,tol,fixed)
                rows+=y;traces+=t
        save(LOCAL/'partial_test.csv',rows)
    save(RES/'oracle_reference.csv',pd.concat(oracles))
    save(RES/'risk_prediction_metrics.csv',risks)
    save(RES/'action_value_metrics.csv',values)
    save(RES/'decision_log.csv',traces)
    summary=summarize(rows)
    report(True,envs,summary,pd.DataFrame(plots))
