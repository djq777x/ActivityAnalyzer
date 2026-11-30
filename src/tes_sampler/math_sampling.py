"""Label-free temporal selection. Inputs are ordered nonoverlapping five-second windows."""
import numpy as np
EPS=1e-12
def norm(x):
    x=np.asarray(x,float)
    if not np.isfinite(x).all():raise ValueError('Non-finite evidence')
    return (x-x.min())/np.ptp(x) if np.ptp(x)>EPS else np.zeros_like(x)
def residual(g,l):
    slope=float(np.dot(g-g.mean(),l-l.mean())/np.dot(g-g.mean(),g-g.mean())) if np.ptp(g)>EPS else 0.
    intercept=l.mean()-slope*g.mean()
    return np.maximum(0,l-(slope*g+intercept)),slope,intercept
def fuse(x,rule):
    valid=np.ptp(x,axis=0)>EPS
    w=np.zeros(x.shape[1]);z=x[:,valid]
    n=z.shape[1];why=''
    if not n:return x@w,w,'no_valid_column'
    if n==1:info=np.ones(1);why='one_valid_column'
    elif rule=='equal':info=np.ones(n)
    elif rule=='critic':
        info=z.std(0)*np.maximum(0,1-np.corrcoef(z.T)).sum(axis=1)
    elif rule=='entropy':
        p=z+EPS;p=p/p.sum(0)
        info=np.maximum(0,1+(p*np.log(p)).sum(0)/np.log(len(z)))
    else:raise ValueError(rule)
    if info.sum()<=EPS:info=np.ones(n);why='zero_information_equal'
    w[valid]=info/info.sum()
    return x@w,w,why
def dist(x):
    mass=x.reshape(10,-1).sum(1)
    return (mass/mass.sum(),False) if mass.sum()>EPS else (np.ones(10)/10,True)
def ent(p):
    v=p[p>0];return -(v*np.log2(v)).sum()
def hj(s,c,m):
    p,p0=dist(s);a,a0=dist(c);b,b0=dist(m)
    return np.clip(ent(p)/np.log2(len(p)),0,1),np.clip(ent((a+b)/2)-(ent(a)+ent(b))/2,0,1),(p0,a0,b0)
def uniform(n,k):
    return np.floor((np.arange(k)+.5)*n/k).astype(int).tolist() if k else []
def runs(ids):
    ids=np.sort(ids)
    return [(int(a[0]),int(a[-1])) for a in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(a)]
def partition(s,q):
    high=s>=np.quantile(s,q);groups=[];i=0
    while i<len(s):
        j=i+1
        if high[i]:
            while j<len(s) and high[j]:j+=1
        groups.append(np.arange(i,j));i=j
    return groups
def sample(s,k,h,j,budget,rule,cfg):
    n=len(s);idx=np.arange(n);why=''
    e={'none':0,'half':.5,'H':h,'HJ':h+(1-h)*j}[budget]
    kg=int(np.floor(k*e+.5))
    if budget in ('H','HJ'):kg=max(kg,int(np.ceil(cfg['min_explore']*k)))
    if np.ptp(s)<=EPS:kg=k;why='flat_uniform'
    picks=uniform(n,kg);steps=[(i,'uniform',None,None,None) for i in picks]
    used=np.zeros(n,bool);used[picks]=True;local=np.zeros(n,bool)
    a=np.maximum(0,1-abs(idx[:,None]-idx)*cfg['seconds']/cfg['radius_s'])
    best=a[:,picks].max(1) if picks else np.zeros(n)
    hi,lo=np.quantile(s,[cfg['q_seed'],cfg['q_extend']])
    is_density=rule in ('utility','proportional','equal_counts')
    if is_density:
        groups=partition(s,cfg['q_extend']);v=np.array([s[g].mean() for g in groups]);cap=np.array([len(g) for g in groups])
        counts=np.array([used[g].sum() for g in groups])
    while len(picks)<k:
        available=~used;stage=rule;grp=before=None
        if is_density:
            if rule=='utility':priority=v*np.log1p(1/(counts+1))
            elif rule=='proportional':priority=(len(picks)+1)*v/v.sum()-counts
            else:priority=-counts.astype(float)
            grp=int(np.argmax(np.where(counts<cap,priority,-np.inf)))
            before=int(counts[grp]);g=groups[grp];remain=g[~used[g]]
            i=int(remain[np.argmax(s[remain])]);value=float(priority[grp]);counts[grp]+=1
        else:
            score=(np.maximum(a-best[:,None],0)*s[:,None]).sum(0) if rule in ('facility','full') else s
            if rule in ('extension','full'):
                near=np.r_[False,local[:-1]]|np.r_[local[1:],False]
                cand=available&((s>=hi)|(near&(s>=lo)))
                if cand.any():available=cand
                else:stage='fill'
            i=int(np.argmax(np.where(available,score,-np.inf)));value=float(score[i])
            if rule in ('extension','full') and stage!='fill':stage='seed' if s[i]>=hi else 'extend'
        picks.append(i);used[i]=local[i]=True;best=np.maximum(best,a[:,i])
        steps.append((i,stage,value,grp,before))
    return steps,kg,why
def has_window(c,vectors,k):
    n=len(c);idx=np.arange(n);v=vectors/np.maximum(EPS,np.linalg.norm(vectors,axis=1,keepdims=True))
    z=(c+EPS)[:,None]*v;gram=z@z.T;diag=np.diag(gram).copy()
    proj=np.zeros((k//2,n));picks=[];trace=[]
    for t in range(k//2):
        i=int(np.argmax(diag))
        if diag[i]<=EPS:break
        picks.append(i);trace.append((i,'dpp',diag[i],None,None))
        proj[t]=(gram[i]-proj[:t,i]@proj[:t])/np.sqrt(diag[i])
        diag-=proj[t]**2;diag[picks]=-np.inf
    mass=np.bincount(np.array(picks,dtype=int)//12,minlength=10)
    h=ent(mass/mass.sum())/np.log2(10) if picks else 1.
    rem=k-len(picks);kg=min(rem,int(np.floor(rem*h+.5)))
    for target in uniform(n,kg):
        pool=np.setdiff1d(idx,picks)
        i=int(pool[np.argmin(abs(pool-target))]);picks.append(i);trace.append((i,'uniform',None,None,None))
    while len(picks)<k:
        pool=np.setdiff1d(idx,picks)
        near=pool[np.min(abs(pool[:,None]-np.array(picks)),axis=1)==1] if picks else pool
        pool=near if len(near) else pool
        i=int(pool[np.argmax(c[pool])]);picks.append(i);trace.append((i,'expand',c[i],None,None))
    return trace,kg,h
