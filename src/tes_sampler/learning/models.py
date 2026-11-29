"""Small score predictors. Coordinates below follow data.build's field order."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='logit':
            self.head=nn.Linear(14+6,1)
            return
        if kind=='dense':
            self.hidden=nn.Sequential(nn.Linear(17+6,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU())
        else:
            self.slices=[slice(0,6),slice(6,9),slice(9,14),slice(14,17)]
            active={'sem':[0],'motion':[1,2],'sem_motion':[0,1,2]}
            self.branches=nn.ModuleList(nn.Linear(n,8) for n in (6,3,5,3))
            self.active=active.get(kind,[0,1,2,3])
            if kind in ('gate','context'):
                self.gate=nn.Sequential(nn.Linear(23,12),nn.ReLU(),nn.Linear(12,4))
            self.hidden=nn.Sequential(nn.Linear(14+(16 if kind=='context' else 0),16),nn.ReLU())
        self.head=nn.Linear(16,1)
        self.aux=nn.Linear(16,1)

    def forward(self,x,q):
        if self.kind=='logit':
            return self.head(torch.cat([x[:,:14],q],1)).flatten(),None,None
        short=torch.cat([x[:,:17],q],1); weights=None
        if self.kind=='dense':h=self.hidden(short)
        else:
            branches=torch.stack([F.relu(layer(x[:,s])) for layer,s in zip(self.branches,self.slices)],1)
            if hasattr(self,'gate'):weights=self.gate(short).softmax(1)
            else:
                weights=x.new_zeros(len(x),4)
                weights[:,self.active]=1/len(self.active)
            parts=[(branches*weights[:,:,None]).sum(1),q]
            if self.kind=='context':parts.append(x[:,17:])
            h=self.hidden(torch.cat(parts,1))
        return self.head(h).flatten(),self.aux(h).flatten(),weights

def fit(kind,lossmode,seed,x,q,y,soft,groups,cfg):
    torch.manual_seed(seed)
    model=Net(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(seed)
    bins=[]
    for group in np.unique(groups):
        pos=np.flatnonzero((groups==group)&(y.numpy()==1))
        neg=np.flatnonzero((groups==group)&(y.numpy()==0))
        if len(pos) and len(neg):bins.append((pos,neg))
    positives=torch.bincount(torch.from_numpy(groups%6),weights=y,minlength=6)
    totals=torch.bincount(torch.from_numpy(groups%6),minlength=6)
    pw=((totals-positives)/positives.clamp_min(1)).clamp(.1,20)
    for epoch in range(cfg['epochs']):
        logits,aux,_=model(x,q)
        loss=F.binary_cross_entropy_with_logits(logits,y,pos_weight=pw[groups%6] if lossmode=='weighted' else None)
        if lossmode in ('rank','joint') and bins:
            pairs=np.concatenate([np.column_stack([rng.choice(v,cfg['rank_pairs_per_group']) for v in b]) for b in bins])
            loss=loss+cfg['eta']*F.softplus(logits[pairs[:,1]]-logits[pairs[:,0]]).mean()
        if lossmode in ('cov','joint'):
            loss=loss+cfg['gamma']*F.mse_loss(aux.sigmoid(),soft)
        opt.zero_grad();loss.backward();opt.step()
    return model,float(loss.detach())
