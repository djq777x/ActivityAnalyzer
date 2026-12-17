from llm_candidate_planner import *
import sys,functools
root=Path(os.getenv('ACTIVITY_LOCAL',str(O.parents[1])))/'experiments'
os.chdir(O.parents[1])
sys.path.insert(0,str(O.parent/'teg_plannet_formal/src'))
from decision_policy import *
from teg_plannet import TEGPlanNet
torch.set_num_threads(2)
F=root/'teg_plannet_formal'
L=F/'loo7'
settings=read(L/'settings.csv')
audit=read(L/'cache_check.csv').set_index('video_id')
@functools.lru_cache(None)
def network(v,m):
 row=settings[(settings.video_id==v)&(settings.seed==42)&(settings.policy==m)].iloc[0]
 assert read(L/'folds.csv').query("role=='heldout'").set_index('video_id').loc[v].fold==row.fold
 path=L/'local'/(L/'run_id.txt').read_text().strip()/f'{row.fold}_{m}_42/best.pt'
 assert sha(path)==row.checkpoint
 ck=torch.load(path,map_location='cpu',weights_only=True)
 stats=ck['stats'];net=TEGPlanNet(*(len(x[0]) for x in stats),m)
 net.load_state_dict(ck['weights'])
 return net.eval(),stats,float(row.price),float(row.tol)
def environment(v):
 folder=F/'local'/v
 p=root/'tes_sampler_behavior_integration' if v==D01 else folder/'full'
 pred=p/('full_scan_predictions.csv' if v==D01 else 'full_predictions.csv')
 low=folder/'evidence.csv'
 assert sha(low)==audit.loc[v].evidence and sha(pred)==audit.loc[v].pred
 rt=read(p/'window_runtime.csv')
 if v==D01:rt=rt[rt.method=='Full Scan']
 return Environment(v,read(low),pred,rt)
@torch.inference_mode()
def choose(netinfo,env,s,q,moves,rank,stop):
 net,stats,price,tol=netinfo
 x,a=encode(env,s,q,moves)
 args=[(torch.from_numpy(z)[None]-mu)/sd for z,(mu,sd) in zip((x,a),stats)]
 t=clock();r,g=net(*args);ms=(clock()-t)*1000
 risk,improve=r[0].tolist() if r is not None else (None,None)
 h=min(s['remaining'],2,net.depth)
 vals=g[0,:,h-1]
 j=rank[int((vals[rank]-price*h).argmax())]
 halt=stop and (float(vals[j])<=price*h or risk<=min(tol,C['error_limits'][q[0]]) or improve<=price)
 return j,halt,dict(R=risk,I=improve,G=vals.tolist(),h=h,net_ms=ms,unfiltered=int((vals-price*h).argmax()))

