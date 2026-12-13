from dataset import *
from teg_plannet import *
import random,math
def load(videos):
    arrays=[dict(np.load(LOCAL/v/'decision.npz')) for v in videos]
    return [torch.tensor(np.concatenate([d[k] for d in arrays]),dtype=torch.float32) for k in ['x','a','r','g']]
def normalize(data,stats):
    return [(v-stats[i][0])/stats[i][1] if i<2 else v for i,v in enumerate(data)]
def fit(train,val,variant,seed,out):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.set_num_threads(2)
    stats=[(v.reshape(-1,v.shape[-1]).mean(0),v.reshape(-1,v.shape[-1]).std(0,unbiased=False).clamp_min(1e-5)) for v in train[:2]]
    train=normalize(train,stats);val=normalize(val,stats)
    model=TEGPlanNet(train[0].shape[-1],train[1].shape[-1],variant)
    path=out/'best.pt'
    if not (out/'complete').exists():
        opt=torch.optim.AdamW(model.parameters(),lr=C['lr'])
        best=math.inf;wait=0;history=[]
        for epoch in range(C['epochs']):
            model.train()
            losses=[]
            for idx in torch.randperm(len(train[0])).split(128):
                opt.zero_grad()
                loss,_=objective(model,[v[idx] for v in train])
                loss.backward();opt.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                vl,g=objective(model,val)
                hit=np.nan
                if g is not None:
                    y=val[3][:,:,0];pick=g[:,:,0].argmax(1)
                    hit=(y[torch.arange(len(y)),pick]>=y.max(1).values-1e-7).float().mean().item()
            history.append(dict(seed=seed,variant=variant,epoch=epoch+1,train_loss=np.mean(losses),val_loss=vl.item(),val_top1=hit))
            save(out/'history.csv',history)
            if vl.item()<best:
                best=vl.item();wait=0
                torch.save(dict(weights=model.state_dict(),stats=stats,variant=variant),path)
            else:wait+=1
            if wait>=C['patience']:break
        if not path.exists():raise ValueError('No valid validation loss')
        (out/'complete').write_text(sha(path))
    assert sha(path)==(out/'complete').read_text()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(saved['weights'])
    return model.eval(),saved['stats']
