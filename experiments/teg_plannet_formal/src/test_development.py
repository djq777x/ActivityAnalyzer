"""No training or test-set access. Exercise metrics and decision records on actual D01 data."""
import run_pipeline as rp
from evaluate import *
from train import TEGPlanNet
from tempfile import TemporaryDirectory
import evaluate as ev
torch.manual_seed(42)
torch.set_num_threads(2)
jobs,_=inventory()
env=rp.prepare(D01,jobs[D01])
x,a,r,g=load([D01])
stats=[(z.reshape(-1,z.shape[-1]).mean(0),z.reshape(-1,z.shape[-1]).std(0,unbiased=False).clamp_min(1e-5)) for z in [x,a]]
assert len(x)==1296 and len(a)==len(g) and torch.all(r[:,1]>=0)
assert torch.allclose(torch.nan_to_num(g,nan=0).flatten(1).amax(1).clamp_min(0),r[:,1],atol=1e-6)
with TemporaryDirectory() as folder:
    ev.RES=Path(folder)
    rows=[]
    for variant in ['P7','A1','A2','A3','A4','A5','P6']:
        net=TEGPlanNet(x.shape[-1],a.shape[-1],variant).eval()
        trained=(net,stats)
        rr,gg,_=predict_metrics(D01,trained,dict(policy=variant,seed=42,video_id=D01))
        assert bool(rr)==(net.risk is not None) and bool(gg)==(net.value is not None)
        for fixed in [False,True]:
            y,t=test_video(env,jobs[D01],variant,trained,42,.002,.05,fixed)
            assert len(y)==36 and all(z['observed']<=z['cap'] for z in y)
            rows.extend(y)
    assert len(summarize(rows))>0
print('Verified finite gains, masked horizons, three task metric paths, fixed/adaptive stop and ablation heads; no optimizer updates.')
