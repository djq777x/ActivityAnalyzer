"""Copy-on-branch V0 observation API. No annotation or oracle access."""
from copy import copy
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path('experiments')
V0=ROOT/'teg_plannet_feasibility_v0'
sys.path.insert(0,str(V0.resolve()))
from observation_environment import Replay
from rule_based_planner import Planner
CFG=json.loads(Path(__file__).with_name('experiment_config.json').read_text(encoding='utf8'))
plan=Planner(CFG)
def dump(x):return json.dumps(x,separators=(',',':'))
def subset(d):
    return d[(d.video_id==CFG['video'])&(d['query']=='walking')]
evidence=subset(pd.read_csv(ROOT/'tes_sampler_v2_math/window_evidence.csv.gz')).sort_values('window_id')
assert evidence.window_id.tolist()==list(range(120))
scores=(evidence.G.to_numpy()+evidence.C.to_numpy())/2
scores.flags.writeable=False
cache=ROOT/'tes_sampler_behavior_integration/full_scan_predictions.csv'
class Branch:
    def __init__(self,k):
        self.env=Replay(cache,CFG,scores,k)
        self.s=self.env.state()
        self.k=k
    def child(self,move):
        i,kind=move
        other=copy(self)
        other.env=copy(self.env)
        for attr in ['history','seen','stale','revealed']:
            setattr(other.env,attr,getattr(self.env,attr).copy())
        other.s=other.env.observe(i,kind)
        assert other.s['seen']==self.s['seen']|{i} and i not in self.s['seen']
        return other

def rule(s,fixed=False):
    k=s['remaining']+s['used']
    total=k//2 if s['used']>=k//2 else k
    steps=plan.plan('P4' if fixed else 'P5',s,total-s['remaining']+1,total)
    return [(i,a) for i,a,_ in steps]

def options(s):
    # Expansion provenance uses only previously disclosed positive events.
    links={}
    for j,x in enumerate(s['events']):
        l,r=x['run']
        for i,side in [(l//5-1,'left'),(r//5,'right')]:
            if x[side] and i in s['unseen']:
                links.setdefault(i,[]).append((j,side,x['start'],x['end']))
    neigh=[i for i,_ in plan.neighbors(s)]
    assert set(neigh)==set(links)
    best=plan.K[:,sorted(s['seen'])].max(1)
    gain=(np.maximum(plan.K-best[:,None],0)*scores[:,None]).sum(0)
    explore=sorted(s['unseen'],key=lambda i:(-gain[i],i))
    moves=rule(s)
    def add(i,t):
        if len(moves)<CFG['max_candidates'] and all(j!=i for j,_ in moves):
            moves.append((i,t))
    add(explore[0],'Explore')
    for side in ['left','right']:
        for i in neigh:
            if any(z[1]==side for z in links[i]) and all(j!=i for j,_ in moves):
                add(i,'Expand')
                break
    for i in neigh:
        if sum(a=='Expand' for _,a in moves)>=CFG['max_candidates']-CFG['explore_slots']:break
        add(i,'Expand')
    for i in explore:
        if len(moves)==CFG['max_candidates']:break
        add(i,'Explore')
    assert len(moves)==6
    return moves,links,gain
