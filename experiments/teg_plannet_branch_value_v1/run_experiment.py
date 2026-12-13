"""Run from repo root with a fresh destination path."""
import time,shutil,hashlib,csv
from state_generation import *
import action_value_search as av

def run(out):
    out.mkdir(exist_ok=False)
    here=Path(__file__).resolve().parent
    shutil.copyfile(here/'experiment_config.json',out/'experiment_config.json')
    started=time.monotonic()
    states,sources=generate()
    pd.DataFrame(sources).to_csv(out/'state_sources.csv',index=False)
    gt=av.truth()
    rows={}
    def emit(name,item):
        rows.setdefault(name,[]).append(item)
    for j,(root,b) in enumerate(states,1):
        h=min(CFG['depth'],b.s['remaining'])
        nodes,menus,(links,gain),fixed=tree(b,h)
        feat=features(root,b,links)
        for task in CFG['tasks']:
            key=dict(state_id=root+'_'+task,task=task)
            emit('states',dict(**key,**feat))
            for i,a in menus[()]+[(-1,'STOP')]:
                emit('candidate_actions',dict(**key,root=root,action=a,window_id=i,linked_events=dump(links.get(i,[])),
                     G=evidence.G.iloc[i] if i>=0 else None,C=evidence.C.iloc[i] if i>=0 else None,
                     score=scores[i] if i>=0 else None,marginal=gain[i] if i>=0 else None,cost_s=5 if i>=0 else 0))
        av.solve(root,b.k,nodes,menus,fixed,gt,emit)
        if j%10==0 or j==len(states):
            sec=time.monotonic()-started
            print(f'{j}/{len(states)} roots; {sec:.1f}s elapsed; ETA {sec*(len(states)-j)/j:.1f}s',flush=True)
    for name,items in rows.items():
        pd.DataFrame(items).to_csv(out/(name+'.csv'),index=False,float_format='%.12g',encoding='utf-8-sig')
    paths=[archive,cache,av.ann,ROOT/'tes_sampler_v2_math/window_evidence.csv.gz',ROOT/'tes_sampler_b5_error_analysis/event_evidence_completeness.csv']+[V0/n for n in ['selected_windows.csv','decision_trace.csv','observation_environment.py','rule_based_planner.py','evaluation_summary.csv','predicted_events.csv']]
    err=pd.read_csv(paths[4])
    dec=pd.read_csv(V0/'decision_trace.csv')
    for k in CFG['limits']:
        b=Branch(k)
        for r in dec[(dec.method=='P5')&(dec.budget==k/120)].itertuples():
            b=b.child((r.selected_window_id,r.action_type))
            assert len(b.s['events'])==r.candidate_events_after
        ref=pd.read_csv(V0/'evaluation_summary.csv')
        check=av.score(b.s,gt)
        for r in ref[(ref.method=='P5')&(ref.budget==k/120)].itertuples():
            assert np.isclose(check['F1_'+str(round(r.tiou*100))],r.F1)
    b=Branch(48)
    w=subset(pd.read_csv(archive))
    for i in w[(w.method=='B5-Full')&(w.budget==.4)].window_id:b=b.child((i,'Seed'))
    assert np.allclose(json.loads(av.score(b.s,gt)['longest_s']),err[(err.method=='B5-Full')&(err.budget==.4)].sort_values('start_s').longest_s)
    pd.DataFrame([dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths+[out/'experiment_config.json']]).assign(path=lambda x:x.path.where(x.path.str.startswith('experiments/'),'experiment_config.json')).to_csv(out/'input_hashes.csv',index=False)
    print('Archive checks passed.')
    if (here/'report.py').exists():
        from report import build
        build(out)
if __name__=='__main__':run(Path(sys.argv[1]))
