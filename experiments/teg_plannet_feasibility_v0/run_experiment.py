"""From repository root: python -B experiments/teg_plannet_feasibility_v0/run_experiment.py NEW_DIR"""
import sys, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from observation_environment import Replay
from rule_based_planner import Planner

here=Path(__file__).resolve().parent
cfg=json.loads((here/'experiment_config.json').read_text(encoding='utf8'))
root=Path('experiments')
base=root/'tes_sampler_b5_final_ablation'
cache=root/'tes_sampler_behavior_integration/full_scan_predictions.csv'
error=root/'tes_sampler_b5_error_analysis'
vid=cfg['video']
def subset(d):
    return d[(d.video_id==vid)&(d['query']==cfg['task'].lower())]
archive=subset(pd.read_csv(base/'selected_windows.csv'))
low=subset(pd.read_csv(root/'tes_sampler_v2_math/window_evidence.csv.gz')).sort_values('window_id')
assert low.window_id.tolist()==list(range(120))
scores=(low.G.to_numpy()+low.C.to_numpy())/2
scores.flags.writeable=False
def picks(m,n):
    d=archive[(archive.method==m)&(archive.budget==n/120)].sort_values('rank')
    assert len(d)==n and np.allclose(scores[d.window_id],d.score)
    return d.window_id.tolist()
methods={'P0':'Uniform','P1':'w/o-Submodular','P2':'B5-Full','P6':'Full Scan'}
def dump(x):return json.dumps(x,separators=(',',':'))
def save(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')

def replay():
    planner=Planner(cfg)
    trace=[];windows=[];snapshots={}
    for limit in cfg['limits']+[120]:
        initial=int(limit*cfg['initial_fraction'])
        seed=picks('B5-Full',initial) if limit!=120 else []
        for m in (['P6'] if limit==120 else ['P0','P1','P2','P3','P4','P5']):
            env=Replay(cache,cfg,scores,limit)
            state=env.state()
            fixed=picks(methods[m],limit) if m in methods else seed
            states=[state]
            for j in range(1,limit+1):
                t=j-initial
                if j<=len(fixed):
                    i=fixed[j-1];act='Archive' if m in methods else 'Seed'
                    reason=methods.get(m,'B5-Full half budget')
                else:
                    if t==1 or m=='P5':
                        plan=planner.plan(m,state,t,limit-initial)
                    i,act,reason=plan.pop(0)
                prev=state
                state=env.observe(i,act)
                states.append(state)
                key=dict(method=m,budget=limit/120,step_id=j,round_id=max(0,t) if m not in methods else 0)
                windows.append(dict(**key,window_id=i,start_s=i*5,end_s=i*5+5,action_type=act,
                    G=low.G.iloc[i],C=low.C.iloc[i],score=scores[i]))
                new=sum(not any(min(x['end'],y['end'])>max(x['start'],y['start']) for y in prev['events']) for x in state['events'])
                trace.append(dict(**key,action_type=act,action_reason=reason,selected_window_id=i,
                    selected_start_time=i*5,selected_end_time=i*5+5,budget_before=prev['remaining'],
                    budget_after=state['remaining'],observed_windows=dump(sorted(state['seen'])),
                    unobserved_windows=dump(sorted(state['unseen'])),candidate_events_before=len(prev['events']),
                    candidate_events_after=len(state['events']),new_events=new,continuous_segments_before=len(prev['runs']),
                    continuous_segments_after=len(state['runs']),runs_after=dump(state['runs']),events_after=dump(state['events']),
                    longest_run_before=max([b-a for a,b in prev['runs']],default=0),
                    longest_run_after=max(b-a for a,b in state['runs']),calls=state['calls']-prev['calls'],
                    empty_expansion=i in state['stale']))
            assert len(state['seen'])==limit
            if m not in methods:
                assert [i for _,i in state['history'][:initial]]==seed
                assert sum(a=='Explore' for a,i in state['history'])>=np.ceil((limit-initial)/4)
            snapshots[m,limit]=states
    save('decision_trace',trace);save('selected_windows',windows)
    return snapshots

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    (out/'figures').mkdir()
    (out/'experiment_config.json').write_bytes((here/'experiment_config.json').read_bytes())
    snapshots=replay()
    print('All observation trajectories closed.')
    from offline_evaluator import evaluate
    evaluate(out,root,base,error,cache,cfg,snapshots,methods,save)
    from make_report import render
    render(out)
