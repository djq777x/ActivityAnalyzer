import torch
from torch import nn
from dataset import C

class TEGPlanNet(nn.Module):
    def __init__(self,n,d,variant):
        super().__init__()
        self.variant=variant
        a,b=C['hidden']
        self.state=nn.Sequential(nn.Linear(n,a),nn.ReLU(),nn.Linear(a,b),nn.ReLU())
        self.risk=None if variant in ['A1','P6'] else nn.Sequential(nn.Linear(b,2),nn.Softplus())
        self.depth=1 if variant in ['A2','P6'] else 3
        self.value=None if variant=='A5' else nn.Sequential(nn.Linear(b+d,b),nn.ReLU(),nn.Linear(b,self.depth))
    def forward(self,x,a):
        if self.variant=='A3':
            x=x.clone();a=a.clone()
            x[:,:9]=0;x[:,18:20]=0;a[:,:,-2:]=0
        z=self.state(x)
        r=self.risk(z) if self.risk is not None else None
        g=self.value(torch.cat([z[:,None].expand(-1,a.shape[1],-1),a],-1)) if self.value is not None else None
        return r,g
def objective(model,batch):
    x,a,r,g=batch
    R,G=model(x,a)
    huber=nn.HuberLoss(delta=.1)
    parts=[]
    if R is not None:parts.extend(huber(R[:,i],r[:,i]) for i in range(2))
    if G is not None:
        for i in range(G.shape[-1]):
            ok=torch.isfinite(g[:,:,i])
            if ok.any():parts.append(huber(G[:,:,i][ok],g[:,:,i][ok]))
    return torch.stack(parts).mean(),G
