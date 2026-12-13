"""Offline labels only. Trees passed here are already closed."""
import random
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from branch_replay import ROOT,CFG,dump
ann=ROOT/'september_pilot/event_evaluation_7/event_coverage_results.csv'
def truth():
    g=pd.read_csv(ann)
    t=g[(g.video_id==CFG['video'])&(g.event_class=='walking')][['event_id','start_time','end_time']].drop_duplicates().sort_values('start_time')
    assert t.event_id.nunique()==len(t)==13
    return list(t.itertuples(index=False,name=None))

def score(s,gt):
    pred=s['events'];n=len(pred)
    x=np.array([p['start'] for p in pred]);y=np.array([p['end'] for p in pred])
    left=np.array([a for _,a,b in gt])[:,None];right=np.array([b for _,a,b in gt])[:,None]
    ol=np.maximum(0,np.minimum(right,y)-np.maximum(left,x))
    mat=ol/(y-x+right-left-ol)
    row=dict(predicted_count=n,true_count=len(gt),count=abs(n-len(gt)))
    for th in CFG['tiou']:
        ii,jj=linear_sum_assignment(-np.where(mat>=th,14+mat,0))
        paired={i:j for i,j in zip(ii,jj) if mat[i,j]>=th}
        tp=len(paired);f=2*tp/(n+len(gt))
        row['F1_'+str(int(th*100))]=f
        if th==.1:
            reasons=[];frags=[]
            for i,(_,a,b) in enumerate(gt):
                longest=max([0]+[min(b,r)-max(a,l) for l,r in s['runs']])
                frags.append(round(longest,4))
                best=max(mat[i],default=0)
                reasons.append('TP' if i in paired else 'unseen' if not longest else 'no_positive' if not best else 'insufficient' if best<th else 'competition')
            row.update(TP=tp,FP=n-tp,FN=len(gt)-tp,location=1-f,event_status='|'.join(reasons),longest_s=dump(frags),
                **{a:reasons.count(a) for a in ['unseen','no_positive','insufficient','competition']})
    return row
def pathstr(p):return '|'.join(f'{a}:{i}' for i,a in p)
def solve(root,k,nodes,menus,fixed,gt,emit):
    h=len(fixed);base=nodes[()]
    vals={};memo={}
    for path,s in nodes.items():
        if s['seen'] not in memo:memo[s['seen']]=score(s,gt)
        vals[path]=memo[s['seen']]
    start=vals[()]
    key=dict(root=root,budget=k/120)
    valid=[p for p in nodes if p and p[:-1] in menus and p[-1] in menus[p[:-1]]]
    assert len(valid)==sum(6**d for d in range(1,h+1))
    for p in nodes:
        if not p:continue
        x=nodes[p];r=vals[p]
        emit('branch_rollout_results',dict(**key,path=pathstr(p),depth=len(p),in_tree=p in valid,
             cost_s=len(p)*5,additional_cached_calls=x['calls']-base['calls'],remaining=x['remaining'],
             runs=len(x['runs']),prediction_intervals=dump([(z['start'],z['end']) for z in x['events']]),
             delta_F1=start['location']-r['location'],count_gain=start['count']-r['count'],**r))
    # Repeated expansion must extend the same connected component.
    for p in valid:
        region=None;ok=True
        for d,(i,a) in enumerate(p,1):
            if a!='Expand' or (region and 5*i!=region[1] and 5*i+5!=region[0]):
                ok=False;break
            region=next((l,r) for l,r in nodes[p[:d]]['runs'] if l<=5*i<r)
        if not ok:continue
        after=vals[p];prev=vals[p[:-1]]
        local=[x['duration'] for x in nodes[p]['events'] if x['run']==region]
        emit('marginal_expansion_gain',dict(**key,path=pathstr(p),depth=len(p),region_start=region[0],region_end=region[1],
             continuous_s=region[1]-region[0],candidate_events=after['predicted_count'],region_events=len(local),duration_s=max(local,default=0),
             immediate=prev['location']-after['location'],cumulative=start['location']-after['location'],
             **{'delta_'+a:after[a]-prev[a] for a in ['TP','FP','FN']}))
    for task in CFG['tasks']:
        info=dict(**key,state_id=root+'_'+task,task=task,horizon=h)
        def gain(p):return start[task]-vals[p][task]
        eps=CFG['epsilon']
        def best(paths):
            value=max(gain(p) for p in paths)
            return next(p for p in paths if gain(p)>=value-eps)
        moves=menus[()]
        q={};opts={};optimal={}
        for d in range(1,h+1):
            paths=[p for p in valid if len(p)==d]
            q[d]={m:best([p for p in paths if p[0]==m]) for m in moves}
            optimal[d]=max(gain(p) for p in paths)
            opts[d]=[m for m in moves if gain(q[d][m])>=optimal[d]-eps]
        for m in moves:
            v=dict(**info,action=m[1],window_id=m[0],rule=m==moves[0])
            for d in q:
                p=q[d][m];g=gain(p)
                v.update({f'G{d}':g,f'path{d}':pathstr(p),f'rank{d}':1+sum(gain(y)>g+eps for y in q[d].values()),f'cost{d}_s':5*d})
            emit('action_value_labels',v)
        emit('residual_error_labels',dict(**info,**start,current_loss=start[task],STOP_gain=0,STOP_cost_s=0,
            best_gain_at_h=optimal[h],improvable_with_stop=max(0,*optimal.values()),
            **{f'gain_vs_STOP_{d}':optimal[d] for d in q}))
        for d in q:
            common=set(opts[1])&set(opts[d])
            extra=optimal[d]-max(gain(q[d][m]) for m in opts[1])
            emit('single_vs_multi_step',dict(**info,depth=d,single_ids=dump([m[0] for m in opts[1]]),best_ids=dump([m[0] for m in opts[d]]),
                disjoint=not common,extra_vs_best_greedy_first=extra,rule_first_regret=optimal[d]-gain(q[d][moves[0]]),
                best_gain=optimal[d],worst_gain=min(map(gain,q[d].values()))))
        def record(policy,path,seed=0):
            assert len(path)==h
            r=vals[path]
            emit('policy_comparison',dict(**info,policy=policy,seed=seed,path=pathstr(path),in_tree=path in valid,
                added_windows=h,added_s=h*5,initial_loss=start[task],gain=gain(path),regret=optimal[h]-gain(path),**r))
        for seed in CFG['seeds']:
            rng=random.Random(seed+int(root[1:])*100)
            p=()
            for _ in range(h):p+=(rng.choice(menus[p]),)
            record('P0',p,seed)
        p=()
        for _ in range(h):p+=(menus[p][0],)
        record('P1',p);record('P2',fixed)
        for depth in [1,2,3]:
            p=()
            for j in range(h):
                end=min(h,j+depth)
                chosen=best([z for z in valid if len(z)==end and z[:j]==p])
                p=chosen[:j+1]
            record('P'+str(depth+2),p)
            if depth==3:assert abs(gain(p)-optimal[h])<=eps
