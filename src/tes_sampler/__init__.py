"""Deterministic task-conditioned window ranking for the September pilot."""
import re
import numpy as np

ALIASES={
    'mounting_acceptance':('接受爬跨','standing still while another sheep mounts','mounting acceptance'),
    'mounting':('爬跨','mounting','mounts'),
    'following':('追随','following','follow'),
    'running':('奔跑','running','run'),
    'walking':('行走','walking','walk'),
    'eating':('采食','eating','feeding'),
    'resting':('休息','resting','lying down'),
}

def resolve(text):
    folded=text.casefold().replace('_',' ')
    for name,aliases in ALIASES.items():
        if any((word in folded if not word.isascii() else re.search(r'\b'+re.escape(word)+r'\b',folded)) for word in aliases):
            return name
    raise ValueError('Unsupported query: '+text)

def normalize(values):
    x=np.asarray(values,dtype=float)
    if not np.isfinite(x).all():raise ValueError('Missing semantic evidence')
    span=np.ptp(x)
    return (x-x.min())/span if span>0 else np.full(len(x),.5)

def select(method,text,semantic,fusion,starts,k,cfg):
    query=resolve(text)
    c=normalize(semantic)
    f=np.asarray(fusion,dtype=float)
    starts=np.asarray(starts,dtype=float)
    if not np.isfinite(f).all() or np.any(np.diff(starts)<=0) or not 0<k<=len(f):
        raise ValueError('Invalid window grid, motion data or budget')
    direction=cfg['motion'][query]
    m={'high':f,'low':1-f,'neutral':np.full(len(f),.5)}[direction]
    alpha=cfg['alpha'][query]
    mode={'A1':'B6','A2':'motion','A3':'B9','A6':'Ours'}.get(method,method)
    base={'B6':c,'B7':c,'B8':f,'motion':f,'B9':(c+f)/2,'Fixed+GR':(c+f)/2}.get(mode,alpha*c+(1-alpha)*m)
    with_g=mode in ('Ours','A5','Fixed+GR')
    with_r=mode in ('Ours','Fixed+GR')
    bins=(starts//cfg['bin_seconds']).astype(int)
    centers=starts+2.5
    chosen=[]; trace=[]
    if mode in ('B7','B8'):
        half=k//2
        chosen=np.floor((np.arange(half)+.5)*len(f)/half).astype(int).tolist() if half else []
        trace=[(i,'uniform',base[i],0.,0.,None) for i in chosen]
    used=np.zeros(len(f),dtype=bool);used[chosen]=True
    while len(chosen)<k:
        gain=(~np.isin(bins,bins[chosen])).astype(float) if with_g else np.zeros(len(f))
        red=(np.abs(centers[:,None]-centers[chosen])<=cfg['neighborhood_seconds']).sum(axis=1)/6 if with_r else np.zeros(len(f))
        utility=base+cfg['lambda']*gain-cfg['mu']*red
        i=int(np.argmax(np.where(used,-np.inf,utility)))
        chosen.append(i);used[i]=True
        trace.append((i,'greedy',base[i],gain[i],red[i],utility[i]))
    return chosen,trace
