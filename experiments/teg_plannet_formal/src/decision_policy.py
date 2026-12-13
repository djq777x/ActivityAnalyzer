from feature_encoder import *
import torch,time
@torch.inference_mode()
def decide(model,stats,env,s,q,price,tol,fixed):
    moves=br.options(s)[0]
    if s['remaining']<=0 or not moves:return None,{}
    x,a=encode(env,s,q,moves)
    xx,aa=[(torch.from_numpy(z)[None]-mu)/sd for z,(mu,sd) in zip((x,a),stats)]
    r,g=model(xx,aa)
    risk,improve=(r[0].tolist() if r is not None else (None,None))
    # Fixed H2 as the optional planning horizon. H3 remains a diagnostic head.
    h=min(s['remaining'],2,model.depth)
    if g is None:
        pick=0;value=improve
    else:
        util=g[0,:,h-1]-price*h
        pick=int(util.argmax());value=float(g[0,pick,h-1])
    allowed=min(tol,C['error_limits'][q[0]])
    stop=value<=price*h
    if risk is not None:stop=stop or risk<=allowed or improve<=price
    row=dict(risk=risk,improvement=improve,value=value,price=price,horizon=h)
    return (None if stop and not fixed else moves[pick]),row

def rollout(env,q,k,policy,trained=None,price=0,tol=0,fixed=False):
    br.scores=env.scores  # V1 facility gain reads its module score vector; one video at a time.
    t=time.perf_counter()
    if policy in ['P0','P1','P2','P3','P8']:
        b=env.seed(policy,k,k)
    else:b=env.seed('P3',k//2,k)
    schedule=br.rule(b.s,True) if policy=='P4' else []
    steps=[];decision=0
    while b.s['remaining']:
        begin=time.perf_counter()
        info={}
        if policy=='P4':move=schedule.pop(0)
        elif policy=='P5':move=br.rule(b.s)[0]
        else:move,info=decide(*trained,env,b.s,q,price,tol,fixed)
        decision+=time.perf_counter()-begin
        steps.append((b.s,move,info))
        if move is None:break
        b=b.child(move)
    return b,steps,decision,time.perf_counter()-t
