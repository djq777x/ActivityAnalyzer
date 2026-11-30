"""Rebuild frozen Stage A selections from cached evidence. No annotations are inputs."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'tes_sampler_v2_math'
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from tes_sampler.math_sampling import hj, sample, runs

CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8-sig'))
OLD = json.loads((V2 / 'config.json').read_text(encoding='utf-8-sig'))
IDX = np.arange(120)
AFF = np.maximum(0, 1-abs(IDX[:, None]-IDX)*OLD['seconds']/OLD['radius_s'])


def facility(s, used, allowed):
    best = AFF[:, used].max(1) if used.any() else np.zeros(len(s))
    gain = (np.maximum(AFF-best[:, None], 0)*s[:, None]).sum(0)
    return int(np.argmax(np.where(allowed & ~used, gain, -np.inf)))


def backbone(s, visual, k, dpp):
    pool = np.sort(np.argsort(-s, kind='stable')[:6*k])
    allowed = np.isin(IDX, pool)
    cap = max(1, k//2)
    used = np.zeros(120, bool)
    result = []
    if not dpp:
        for _ in range(cap):
            i = facility(s, used, allowed)
            result.append(i)
            used[i] = True
        return result, None
    z = visual[pool]*s[pool, None]
    gram = z @ z.T + CFG['ridge']*np.eye(len(z))
    residual = np.diag(gram).copy()
    proj = np.zeros((cap, len(z)))
    gains = []
    for t in range(cap):
        j = int(np.argmax(residual))
        gains.append(residual[j])
        result.append(int(pool[j]))
        proj[t] = (gram[j]-proj[:t,j]@proj[:t])/np.sqrt(max(residual[j],CFG['ridge']))
        residual = np.maximum(0, residual-proj[t]**2)
        residual[np.isin(pool,result)] = -np.inf
    dynamic = next((t for t in range(1,cap) if gains[t]<gains[0]*CFG['diagnostic_relative_schur']),cap)
    return result, dynamic


def grid(count, phase, used):
    picks = []
    for j in range(count):
        target = int((j+phase)*len(used)/count)
        i = int(np.argmin(np.where(used, np.inf, abs(IDX-target))))
        picks.append(i)
        used[i] = True
    return picks


def select(s, cosine, tau, bones, k, phase, method, js):
    used = np.isin(IDX, bones)
    local = used.copy()
    bins = max(2,len(bones))
    mass = np.bincount(IDX[bones]*bins//120,weights=s[bones], minlength=bins)
    p = mass/mass.sum() if mass.sum() else np.ones(bins)/bins
    p = p[p>0]
    h = float(np.clip(-p@np.log(p)/np.log(bins),0,1))
    ratio = h+(1-h)*js if method=='A4' else h
    g = int(np.floor(ratio*(k-len(bones))))
    trace = [(i,'backbone') for i in bones]+[(i,'global') for i in grid(g,phase,used)]
    queue = deque(sorted(bones,key=lambda i:(-s[i],i)))
    hi,lo = np.quantile(s,[OLD['q_seed'],OLD['q_extend']])
    if method in ('A1','A2'):
        while len(trace)<k:
            near = np.r_[False,local[:-1]] | np.r_[local[1:],False]
            allowed = ~used & ((s>=hi) | (near & (s>=lo)))
            if not allowed.any():
                break
            i = facility(s,used,allowed)
            trace.append((i,'seed' if s[i]>=hi else 'extend'))
            used[i] = local[i] = True
    else:
        while queue and len(trace)<k:
            i = queue.popleft()
            for j in (i-1,i+1):
                if 0<=j<120 and not used[j] and cosine[min(i,j)]>=tau:
                    trace.append((j,'fifo'))
                    used[j] = True
                    queue.append(j)
                    if len(trace)==k:
                        break
    while len(trace)<k:
        i = facility(s,used,~used)
        trace.append((i,'fallback'))
        used[i] = True
    return trace,h


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(cache):
    started = perf_counter()
    ref = json.loads((V2/'runtime.json').read_text())
    assert digest(cache)==ref['input_hashes']['clip_frame_features.npz']
    with np.load(cache) as f:
        assert f['features'].shape[:3]==(7,120,3)
        vectors = dict(zip(f['video_ids'].tolist(), f['features'].astype(float).mean(axis=2)))
    scores = pd.read_csv(V2/'window_evidence.csv.gz')
    historic = pd.read_csv(V2/'selected_windows.csv.gz')
    archived = {key:g.sort_values('rank').window_id.tolist() for key,g in
                historic[historic.method.isin(['V2','HalfFacility'])].groupby(['video_id','query','budget','method'])}
    selections, allocations = [], []
    assert len(scores)==5040 and set(scores.video_id)==set(vectors)
    for (vid,q),frame in scores.groupby(['video_id','query']):
        frame = frame.sort_values('window_id')
        assert np.array_equal(frame.window_id,IDX)
        s = frame.res_critic.to_numpy()
        h,j,_ = hj(s,frame.C.to_numpy(),frame.motion.to_numpy())
        z = vectors[vid]
        z = z/np.maximum(1e-12,np.linalg.norm(z,axis=1,keepdims=True))
        cos = (z[:-1]*z[1:]).sum(1)
        tau = np.median(cos)
        for k in CFG['K']:
            for method in ['A0','A1','A2','A3','A4','A5','UniformPhase']:
                tic = perf_counter()
                adapt = method in ['A1','A2','A3','A4']
                bones, dynamic = backbone(s,z,k,method=='A2') if adapt else ([],None)
                prep = perf_counter()-tic
                for phase in CFG['phases'] if adapt or method=='UniformPhase' else [0.5]:
                    tic = perf_counter()
                    entropy = None
                    if adapt:
                        trace,entropy = select(s,cos,tau,bones,k,phase,method,j)
                    elif method=='UniformPhase':
                        trace = [(i,'global') for i in grid(k,phase,np.zeros(120,bool))]
                    else:
                        orig = method=='A0'
                        raw,_,_ = sample(s,k,h,j,'HJ' if orig else 'half','full' if orig else 'facility',OLD)
                        trace = [(i,'global' if stage=='uniform' else stage) for i,stage,*_ in raw]
                        assert [i for i,_ in trace]==archived[vid,q,k/120,'V2' if orig else 'HalfFacility']
                    elapsed = perf_counter()-tic+prep
                    ids = [i for i,_ in trace]
                    assert len(ids)==len(set(ids))==k
                    key = dict(video_id=vid,query=q,method=method,k=k,phase=phase)
                    selections.extend(dict(**key,rank=t,window_id=i,stage=stage) for t,(i,stage) in enumerate(trace,1))
                    global_count = sum(stage=='global' for _,stage in trace)
                    lengths = [(b-a+1)*5 for a,b in runs(ids)]
                    allocations.append(dict(**key,backbone=len(bones),global_windows=global_count,
                        local=k-global_count-len(bones),fallback=sum(stage=='fallback' for _,stage in trace),
                        H_A=entropy,J=j,tau=tau,dynamic_dpp_count=dynamic,mean_run_s=np.mean(lengths),
                        max_run_s=max(lengths),seconds_selected=k*5,selection_ms=elapsed*1000))
    pd.DataFrame(selections).to_csv(HERE/'selections.csv.gz',index=False)
    pd.DataFrame(allocations).to_csv(HERE/'allocation.csv.gz',index=False)
    (HERE/'selection_runtime.json').write_text(json.dumps(dict(seconds=perf_counter()-started,
        cache_sha256=digest(cache),evidence_sha256=digest(V2/'window_evidence.csv.gz'),
        archived_sequences_verified=len(archived),groups=len(allocations)),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    main(parser.parse_args().cache)
