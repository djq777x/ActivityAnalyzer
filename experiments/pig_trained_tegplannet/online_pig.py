"""Predeclared single-video warm benchmark. No prediction cache access."""
from validate import *
from replay_pig import Pig,rollout,load,evidence,timeline
import features,numpy as np
def query(p,t,net,tracker_args,w,label,counters):
    a,b=np.searchsorted(t[:-1],[5*w,5*w+5])
    cap=cv2.VideoCapture(str(p/'color.mp4'))
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,int(a))
    frames=[]
    for i in range(a,b):
        ok,f=cap.read()
        assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
        frames.append(f)
    cap.release()
    tracker=BYTETracker(tracker_args,frame_rate=6)
    rows=[]
    for offset in range(0,len(frames),16):
        results=net.predict(frames[offset:offset+16],device=0,imgsz=640,seed=42,conf=.001,iou=.7,verbose=False)
        counters['batches']+=1
        for i,r in enumerate(results,offset):
            boxes=r.boxes.cpu().numpy()
            for track in tracker.update(boxes[boxes.conf>=.25],frames[i]):
                rows.append(dict(frame_id=a+i,window_id=w,behavior=net.names[int(track[6])],confidence=float(track[5])))
    counters['frames']+=len(frames)
    counters['calls']+=1
    return evidence(rows,t,w,label)
def bench():
    start=time.perf_counter()
    model,args,_=init()
    net=load()
    clip_model=features.setup()
    r=next(r for r in csv_rows(out/'split.csv') if r['split']=='test')
    p=root/r['date_folder']/r['clip']
    t=timeline(p)
    model.predict(str(local/(r['date_folder']+'_'+p.name+'_0000.jpg')),device=0,imgsz=640,verbose=False)
    torch.cuda.synchronize()
    cold=time.perf_counter()-start
    data,cost=features.scan(p,clip_model)
    rows=[]
    for mode in ['B0','B1','B2','B3','B4','B4_R','B4_RIG']:
        k=60 if mode=='B0' else 12
        tick=time.perf_counter()
        counters=Counter()
        e=Pig(2,data,lambda w:query(p,t,model,args,w,'walk',counters))
        h,pred,c,tr=rollout(net,e,k,2,mode)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-tick
        assert len(h)==counters['calls']
        low=cost if mode not in ('B0','B1') else 0
        rows.append(dict(video=p.name,task='location',target='walk',mode=mode,cap=k,observed=h,events=len(pred),init_shared=cold,feature_seconds=low,warm_s=elapsed,including_features=elapsed+low,**counters))
        print(rows[-1],flush=True)
        write(out/'online.csv',rows)
if __name__=='__main__':bench()
