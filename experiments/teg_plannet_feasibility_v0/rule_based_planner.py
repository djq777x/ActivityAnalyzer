"""Pure policy: no cache, evaluator, annotation or file access."""
import numpy as np

class Planner:
    def __init__(self,cfg):
        self.period=cfg['explore_period']
        ix=np.arange(cfg['seconds']//cfg['window_s'])
        self.K=np.maximum(0,1-abs(ix[:,None]-ix)*cfg['window_s']/cfg['radius_s'])

    def explore(self,used,s):
        best=self.K[:,sorted(used)].max(axis=1)
        gain=(np.maximum(self.K-best[:,None],0)*s[:,None]).sum(axis=0)
        gain[sorted(used)]=-np.inf
        i=int(gain.argmax())
        return i,float(gain[i])

    def neighbors(self,state):
        candidates={}
        for ev in state['events']:
            l,r=ev['run']
            stale=any(l<=i*5<r for i in state['stale'])
            for i,allowed in [(l//5-1,ev['left']),(r//5,ev['right'])]:
                if not allowed or i not in state['unseen']:
                    continue
                adjacent=[(a,b) for a,b in state['runs'] if b==5*i or a==5*i+5]
                key=(int(not stale),int(len(adjacent)==2),float(state['scores'][i]),5+sum(b-a for a,b in adjacent),-i)
                candidates[i]=max(candidates.get(i,()),key)
        return sorted(candidates.items(),key=lambda p:p[1],reverse=True)

    def plan(self,method,state,step,total):
        # P3/P4 commit a complete batch. P5 receives only one decision per call.
        used=set(state['seen'])
        queue=[] if method=='P3' else self.neighbors(state)
        plan=[]
        for j in range(step,step+1 if method=='P5' else total+1):
            reserve=j%self.period==0 or j==total
            while queue and queue[0][0] in used:
                queue.pop(0)
            if queue and not reserve:
                i,key=queue.pop(0)
                action='Expand'
                reason=f'edge: fresh,bridge,score,length,-id={key}'
            else:
                i,gain=self.explore(used,state['scores'])
                action='Explore'
                cause='fixed global' if method=='P3' else 'reserved' if reserve else 'no eligible edge'
                reason=f'{cause}, marginal={gain:.10g}'
            plan.append((i,action,reason))
            used.add(i)
        return plan
