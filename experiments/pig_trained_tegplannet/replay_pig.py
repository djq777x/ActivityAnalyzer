from planner import *
from prepare import out,local,targets,capture_times,root,csv_rows,ground_grid,write
from evaluate import intervals
from collections import defaultdict
import time,pandas as pd
def timeline(p):
    t=np.array(capture_times(p))
    return np.r_[t,t[-1]+np.median(np.diff(t))]
def truth(p,t):
    grid,_=ground_grid(p/'output.json')
    return [intervals([any(r[1]==q for r in g) for g in grid],np.r_[t[:-1:3],t[-1]]) for q in targets]
def evidence(rows,t,w,label):
    scores=defaultdict(float)
    for r in rows:
        assert int(r['window_id'])==w
        if r['behavior']==label:
            i=int(r['frame_id']);scores[i]=max(scores[i],float(r['confidence']))
    f=np.flatnonzero((t[:-1]//5==w)&(np.arange(len(t)-1)%3==0))
    if not len(f):return ()
    edges=np.r_[5*w,t[f[1:]],min(5*w+5,t[-1])]
    return tuple((float(a),float(b),scores[i]) for a,b,i in zip(edges,edges[1:],f) if scores[i]>0)
def shifted(parts,offset):
    return tuple((a-offset,b-offset,c) for a,b,c in parts)
def summarize(df):
    x=df[df.task=='existence'];u=df[df.task=='location'];c=df[df.task=='count']
    pos=x.actual>0;yes=x.pred>0
    return dict(queries=len(df),windows=df.used.mean(),observed=df.fraction.mean(),tool_calls=df.used.mean(),frames=df.frames.mean(),replay_ms=df.ms.mean(),
        early=df.early.mean(),wrong_early=df.wrong_stop.sum()/df.early.sum() if df.early.sum() else None,
        strict=df.correct.mean(),refusal=df.refuse.mean(),answered_accuracy=df.loc[~df.refuse,'correct'].mean(),
        exist_pos=pos.sum(),exist_neg=(~pos).sum(),exist_all_acc=x.correct.mean(),exist_answered_acc=x.loc[~x.refuse,'correct'].mean(),
        exist_f1=2*(pos&yes).sum()/(pos.sum()+yes.sum()) if pos.sum()+yes.sum() else None,
        exist_refuse=x.refuse.mean(),count_mae=c.AE.mean(),cancelled=c.cancel.mean(),
        loc10=u.f10.mean(),loc30=u.f30.mean(),loc50=u.f50.mean())
def run():
    net=load();results=[];logs=[];actions=[];scenes=[]
    for info in csv_rows(out/'split.csv'):
        if info['split']!='test':continue
        v=info['clip'];p=root/info['date_folder']/v
        t=timeline(p);features=np.load(local/(v+'.npy'));n=len(features)
        cache=defaultdict(list)
        for r in csv_rows(local/'test'/info['date_folder']/v/'tracks.csv'):
            cache[int(r['window_id'])].append(r)
        gt=truth(p,t)
        for q,label in enumerate(targets):
            for j,job in enumerate(jobs):
                for start in (range(0,n,20) if j==0 else [0]):
                    end=min(n,start+20) if j==0 else n
                    a=5*start;b=min(5*end,t[-1]);size=end-start
                    ref=tuple((max(x,a)-a,min(y,b)-a) for x,y in gt[q] if x<b and y>a)
                    for ratio in [.05,.1,.2,.4]:
                        k=int(size*ratio+1e-8)
                        for policy in ['B0','B1','B2','B3','B4','B4_R','B4_RIG']:
                            if policy=='B0' and ratio!=.05:continue
                            cap=size if policy=='B0' else k
                            key=dict(video=v,label=label,task=job,start=a,end=b,budget=1 if policy=='B0' else ratio,policy=policy)
                            tick=time.perf_counter()
                            env=Pig(q,features[start:end],lambda i:shifted(evidence(cache[start+i],t,start+i,label),a))
                            h,pred,conf,tr=rollout(net,env,cap,j,policy)
                            ms=1000*(time.perf_counter()-tick)
                            metrics=assess(pred,ref,j)
                            used=sum(min(5,b-a-i*5) for i in h);early=len(h)<cap
                            refuse=j==0 and not pred and len(h)<size
                            ok=bool(metrics['success']) and not refuse
                            if policy=='B4':fixed=ok
                            results.append(dict(**key,windows=list(h),cap=cap,used=len(h),seconds=used,fraction=used/(b-a),
                              frames=sum(int((t[:-1]//5==i+start).sum()) for i in h),ms=ms,early=early,wrong_stop=early and not ok,
                              lost_success=early and fixed and not ok,refuse=refuse,correct=ok,**metrics,
                              f10=match(pred,ref,.1)[1],f30=match(pred,ref,.3)[1],f50=match(pred,ref,.5)[1]))
                            if policy=='B0' and j==2:
                                for x,y in pred:scenes.append(dict(video=v,label=label,start=x,end=y))
                            for l,d in enumerate(tr):
                                logs.append(dict(**key,step=l,seen=d['seen'],pool=d['pool'],action=d['action'],R=d.get('R'),I=d.get('I'),G=d.get('G'),outside3=d.get('outside3'),max_abs_z=d.get('max_abs_z')))
    df=pd.DataFrame(results)
    assert df.query("task=='existence'").actual.eq(0).any()
    df.to_csv(out/'queries.csv',index=False)
    write(out/'decisions.csv',logs);write(out/'predicted_scenes.csv',scenes)
    for name,cols in [('policies',[]),('by_video',['video']),('by_class',['label'])]:
        keys=cols+['budget','policy']
        write(out/(name+'.csv'),[dict(**dict(zip(keys,key)),**summarize(z)) for key,z in df.groupby(keys)])
    print(pd.read_csv(out/'policies.csv')[['budget','policy','observed','strict','count_mae','loc30']])
if __name__=='__main__':run()
