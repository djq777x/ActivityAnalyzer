"""Only the replay environment has access to historical inference rows."""
import pandas as pd
import numpy as np

def merge(intervals, tolerance=0):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]+tolerance+1e-9:
            out[-1]=(out[-1][0],max(out[-1][1],b))
        else:
            out.append((a,b))
    return out

class Replay:
    def __init__(self,path,config,scores,limit):
        self.cfg=config
        self.scores=scores
        self.limit=limit
        self.history=[]
        self.seen=set()
        self.revealed=[]
        self.stale=set()
        data=pd.read_csv(path)
        assert set(data.window_id)==set(range(len(scores)))
        assert data.pred.isin(['Walking','Feeding','Lying','Standing']).all()
        assert data.walking_probability.between(0,1).all()
        assert ((data.start_s>=5*data.window_id)&(data.end_s<=5*data.window_id+5)&(data.end_s>data.start_s)).all()
        self.__cache={int(i):list(g.itertuples(index=False)) for i,g in data.groupby('window_id')}

    def observe(self,i,action):
        if i in self.seen or i not in self.__cache or len(self.seen)>=self.limit:
            raise ValueError('Invalid observation')
        self.history.append((action,i))
        self.seen.add(i)
        rows=self.__cache[i]
        self.revealed.extend(rows)
        if action=='Expand' and not any(x.pred==self.cfg['task'] for x in rows):
            self.stale.add(i)
        return self.state()

    def state(self):
        runs=merge((i*5,i*5+5) for i in self.seen)
        pos=[x for x in self.revealed if x.pred==self.cfg['task']]
        events=[]
        for l,r in runs:
            part=[x for x in pos if x.start_s>=l and x.end_s<=r]
            for a,b in merge(((x.start_s,x.end_s) for x in part),self.cfg['merge_s']):
                probs=[x.walking_probability for x in part if a<=x.start_s and x.end_s<=b]
                events.append(dict(start=a,end=b,duration=b-a,run=(l,r),
                    left=a-l<=self.cfg['edge_s']+1e-9,right=r-b<=self.cfg['edge_s']+1e-9,
                    gap_left=l>0,gap_right=r<self.cfg['seconds'],
                    mean_p=float(np.mean(probs)),max_p=max(probs),calls=len(probs)))
        return dict(task=self.cfg['task'],query_type=self.cfg['type'],time_range=(0,self.cfg['seconds']),
            seen=frozenset(self.seen),unseen=frozenset(range(len(self.scores)))-self.seen,
            remaining=self.limit-len(self.seen),used=len(self.seen),runs=runs,events=events,
            history=tuple(self.history),stale=frozenset(self.stale),scores=self.scores,
            calls=len(self.revealed),step=len(self.history))
