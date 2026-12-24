"""Frozen Sheep15 A2. No labels or unrequested tracker results in this module."""
import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OMP_NUM_THREADS='1')
from frozen import *
from pathlib import Path
import json,hashlib
torch.set_num_threads(1)
cfg=json.loads(Path(__file__).with_name('v2.json').read_text())
def load():
    p=Path(os.environ.get('A2','local/D01_42_A2.pt'))
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='029c34d4ce17d73929de0eb2026e788dee7ce9bac1cb04e79cc60e9bdaef5eff'
    d=torch.load(p,weights_only=True,map_location='cpu')
    assert d['cam']=='D01' and d['seed']==42
    n=TEGPlanNet(31,13,'A2')
    n.load_state_dict(d['state'],strict=True)
    return n.eval(),d
class Pig(Frozen):
    def __init__(self,q,features,read):
        self.q=cats[q]
        self.n=len(features)
        self.ok=idx<self.n
        self.g,self.l,self.c=[np.pad(a.astype(float),(0,120-self.n),constant_values=np.nan) for a in features[:,[0,1,q+2]].T]
        G,L,C=map(norm,(self.g[self.ok],self.l[self.ok],self.c[self.ok]))
        r=norm(residual(G,L)[0])
        self.s=np.zeros(120)
        self.s[self.ok]=fuse(np.column_stack([C,G,r]),'critic')[0]
        self.h,self.j,_=hj(self.s[self.ok],C,np.maximum(G,r))
        self.read=read
        self.obs={}
    def seed(self,k):
        return tuple(int(z[0]) for z in sample(self.s[self.ok],k,self.h,self.j,'HJ','full',cfg)[0])
    def observe(self,i):
        assert 0<=i<self.n
        if i not in self.obs:self.obs[i]=self.read(i)
        return self.obs[i]
def rollout(net,e,k,j,mode):
    logs=[]
    if mode=='B0':h=tuple(range(e.n))
    elif mode=='B1':h=tuple(uniform(e.n,k))
    elif mode=='B2' or k<2:h=e.seed(k) if k else ()
    else:
        h=e.seed(k//2)
        while len(h)<k:
            m=e.pool(h)
            assert m and not set(m)&set(h) and len(m)==len(set(m))
            if mode=='B3':
                i=m[0];stop=False
                log=dict(pool=m,action=i,why='edge first then TES gain')
            else:
                (r,b),g=predict(net,e,h,k,j,m)
                x,a=e.encode(h,k,j,m)
                z=[(torch.tensor(y)-mu)/sd for y,(mu,sd) in zip((x,a),net[1]['stats'])]
                assert np.isfinite([r,b,*g]).all()
                i=m[int(g.argmax())]
                stop=(mode=='B4_R' and r<=.4) or (mode=='B4_RIG' and r<=.4 and b<=.05 and max(g)<=.05)
                log=dict(pool=m,action=-1 if stop else i,R=r,I=b,G=g.tolist(),max_abs_z=float(z[0].abs().max()),outside3=int((z[0].abs()>3).sum()))
            logs.append(dict(seen=h,**log))
            if stop:break
            h+=(i,)
    p,c=e.view(h)
    assert tuple(e.obs)==h and len(set(h))==len(h)<=k
    return h,p,c,logs
if __name__=='__main__':
    net=load()
    print(sum(p.numel() for p in net[0].parameters()),[a.size() for a,b in net[1]['stats']])
