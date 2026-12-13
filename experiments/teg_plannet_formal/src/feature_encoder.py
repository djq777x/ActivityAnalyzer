from formal_env import *
import random
def encode(env,s,q,moves):
    task,l,h=q
    events=s['events'];u=sorted(s['unseen'])
    dur=[x['duration'] for x in events]
    features=[int(task==name) for name in ['existence','count','location']]+[0,0,1,0,l/600,h/600,
        s['used']/120,s['remaining']/120,len(s['runs']),len(events),sum(dur),max(dur,default=0),
        sum(x['left'] or x['right'] for x in events),len(br.plan.neighbors(s)),
        np.mean([x['mean_p'] for x in events]) if events else 0,positive(s,q),
        sum(max(0,min(h,b)-max(l,a)) for a,b in s['runs'])/(h-l),
        sum(a=='Expand' for a,i in s['history']),len(s['stale'])]
    for low in [env.g,env.c,env.scores]:
        features.extend([np.mean(low[u]),np.std(low[u]),np.max(low[u])] if u else [0]*3)
    acts=[]
    for i,a in moves:
        adj=[b-l0 for l0,b in s['runs'] if i*5==b or i*5+5==l0]
        acts.append([int(a=='Explore'),int(a=='Expand'),env.g[i],env.c[i],env.scores[i],i/120,
            min(abs(i-j) for j in s['seen']),int(bool(adj)),int(len(adj)==2),5+sum(adj),5/600,
            int(l<=i*5<h),max(0,l-i*5-5,i*5-h)/600])
    return np.array(features,dtype=np.float32),np.array(acts,dtype=np.float32)
def roots(env):
    roots={};sources=[]
    for k in C['limits']:
        n=k//2
        for m,seed in [('P0',0),('P2',0),('P3',0),('P4',0),('P5',0)]+[('random',i) for i in range(42,47)]:
            b=env.seed(m,n,k)
            fixed=br.rule(b.s,True)
            rng=random.Random(seed)
            for step in range(n):
                s=b.s
                if step in [0,n//2,n-3,n-2,n-1]:
                    # Expansion count is an input feature, so retain it in the key.
                    key=(k,s['seen'],s['stale'],sum(a=='Expand' for a,i in s['history']))
                    if key not in roots:roots[key]=(f'{env.v}_{len(roots):04}',b)
                    sources.append(dict(root=roots[key][0],origin=m,seed=seed,step=step,history=br.dump(s['history'])))
                move=fixed[step] if m=='P4' else rng.choice(br.options(s)[0]) if m=='random' else br.rule(s)[0]
                b=b.child(move)
    return list(roots.values()),sources
def build(env,gt,queries,folder):
    rr,sources=roots(env)
    save(folder/'sources.csv',sources)
    states=[];actions=[];risks=[];values=[];roll=[];features=[];acts=[];labels=[];gains=[]
    for j,(sid,b) in enumerate(rr):
        h=min(3,b.s['remaining'])
        nodes,menus,_,_=tree(b,h)
        paths=[()] + [p for p in nodes if p and p[:-1] in menus and p[-1] in menus[p[:-1]]]
        assert len(paths)==1+sum(6**i for i in range(1,h+1))
        scores={p:match(nodes[p],gt) for p in paths}
        for p in paths:
            roll.append(dict(root=sid,path=br.dump(p),depth=len(p),**scores[p],predictions_s=br.dump([(x['start'],x['end']) for x in nodes[p]['events']])))
        for q in queries:
            i=sid+'_'+q[0]+str(q[1]);moves=menus[()]
            x,a=encode(env,b.s,q,moves)
            states.append(dict(state_id=i,video_id=env.v,root=sid,task=q[0],target='Walking',query_start=q[1],query_end=q[2],
                seen=br.dump(sorted(b.s['seen'])),history=br.dump(b.s['history']),events=br.dump(b.s['events']),runs=br.dump(b.s['runs']),features=br.dump(x.tolist())))
            costs={p:loss(nodes[p],scores[p],q,gt) for p in paths}
            risk=costs[()];improve=risk-min(costs.values())
            risks.append(dict(state_id=i,R=risk,I=improve,**scores[()]))
            g=np.full((len(moves),3),np.nan)
            for k,(w,t) in enumerate(moves):
                for d in range(1,h+1):
                    g[k,d-1]=risk-min(v for p,v in costs.items() if len(p)==d and p[0]==(w,t))
                actions.append(dict(state_id=i,window_id=w,action=t,features=br.dump(a[k].tolist())))
                values.append(dict(state_id=i,window_id=w,G1=g[k,0],G2=g[k,1],G3=g[k,2]))
            features.append(x);acts.append(a);labels.append([risk,improve]);gains.append(g)
        if j%20==0:print(env.v,j+1,'/',len(rr),flush=True)
    for name,items in zip(['state_features','action_features','residual_error_labels','action_value_labels','rollout_records'],[states,actions,risks,values,roll]):
        save(folder/(name+'.csv'),items)
    np.savez_compressed(folder/'decision.npz',x=features,a=acts,r=labels,g=gains)
