"""Generate and deduplicate observation roots without labels."""
import random
from branch_replay import *
archive=ROOT/'tes_sampler_b5_final_ablation/selected_windows.csv'
def generate():
    w=subset(pd.read_csv(archive))
    v=pd.read_csv(V0/'selected_windows.csv')
    states={};sources=[]
    for k in CFG['limits']:
        for n in sorted(set([k//2]+([k//4] if k>=24 else []))):
            for style,init,seed in [('V0','B5-Full',0),('Fixed','B5-Full',0),('Uniform','Uniform',0),('Top-K','w/o-Submodular',0)]+[('Random','B5-Full',r) for r in CFG['seeds']]:
                rng=random.Random(seed)
                d=w[(w.method==init)&(w.budget==n/120)].sort_values('rank')
                assert len(d)==n and np.allclose(scores[d.window_id],d.score)
                b=Branch(k)
                for i in d.window_id:b=b.child((i,'Seed'))
                queue=rule(b.s,True)
                for t in range(k-n):
                    s=b.s
                    if t in (0,(k-n)//2) or s['remaining']<=3:
                        key=(k,s['seen'],s['stale'])
                        if key not in states:states[key]=(f'S{len(states)+1:03}',b)
                        sid=states[key][0]
                        sources.append(dict(root=sid,strategy=style,initial=init,seed=seed,initial_size=n,step=t,history=dump(s['history'])))
                    if style=='Random':move=rng.choice(options(s)[0])
                    elif style=='Fixed':move=queue[t]
                    else:move=rule(s)[0]
                    b=b.child(move)
                if style in ['Fixed','V0'] and n==k//2:
                    old=v[(v.method==('P4' if style=='Fixed' else 'P5'))&(v.budget==k/120)]
                    assert old.window_id.tolist()==[i for a,i in b.s['history']]
    return list(states.values()),sources

def features(root,b,links):
    s=b.s
    events=s['events'];dur=[x['duration'] for x in events]
    u=sorted(s['unseen'])
    feat=dict(root=root,budget=b.k/120,remaining=s['remaining'],observed_ratio=s['used']/120,
        observed=dump(sorted(s['seen'])),history=dump(s['history']),stale=dump(sorted(s['stale'])),
        runs=len(s['runs']),run_intervals=dump(s['runs']),candidates=len(events),events=dump(events),
        expandable=len(links),edge_events=sum(x['left'] or x['right'] for x in events),
        mean_duration=np.mean(dur) if dur else 0,longest=max(dur,default=0),
        walking_p=np.mean([x['mean_p'] for x in events]) if events else np.nan)
    for key,col in [('G',evidence.G.to_numpy()),('C',evidence.C.to_numpy()),('fusion',scores)]:
        for tag,fn in [('mean',np.mean),('sd',np.std),('max',np.max)]:
            feat[key+'_'+tag]=fn(col[u])
    return feat

def tree(b,h):
    # The fixed policy is committed before any child observation.
    fixed=rule(b.s,True)[:h]
    nodes={():b.s};menus={};links0=None
    def visit(node,path):
        nonlocal links0
        if len(path)==h:return
        moves,links,gain=options(node.s)
        menus[path]=moves
        if not path:links0=(links,gain)
        for move in moves:
            child=node.child(move)
            nxt=path+(move,)
            nodes[nxt]=child.s
            visit(child,nxt)
    visit(b,())
    node=b;path=()
    for move in fixed:
        node=node.child(move);path+=(move,)
        if path not in nodes:nodes[path]=node.s
    return nodes,menus,links0,tuple(fixed)
