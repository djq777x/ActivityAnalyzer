"""Formal adapters for the historical five-second tool, V0 Replay and V1 tree."""
from dataset import *
import subprocess,time
sys.path.insert(0,str(V1))
sys.path.insert(0,str(E/'teg_plannet_feasibility_v0'))
sys.path.insert(0,str(E.parent/'src'))
import branch_replay as br
from state_generation import tree
from scipy.optimize import linear_sum_assignment
Replay=br.Replay
from tes_sampler.math_sampling import uniform,norm
import cv2
def evidence(video,path):
    v=video.stem
    if path.exists():
        d=read(path)
        assert len(d)==120 and d.window_id.tolist()==list(range(120)) and np.isfinite(d[['G','C']]).all().all()
        return d
    w=read(SEPT/'results/september_window_scores.csv')
    g=w[w.video_id==v].sort_values('window_id')
    clip_scores=read(E/'tes_sampler_v0/clip_window_scores.csv')
    c=clip_scores[clip_scores.video_id==v].sort_values('window_id')
    start=time.perf_counter()
    if len(g)==120 and len(c)==120:
        stored=read(E/'tes_sampler_v2_math/window_evidence.csv.gz')
        stored=stored[(stored.video_id==v)&(stored['query']=='walking')].sort_values('window_id')
        assert np.allclose(stored.G,norm(g.global_score)) and np.allclose(stored.C,norm(c.walking))
        logs=read(E/'tes_sampler_b5_final_ablation/dataset_validation.csv').set_index('video_id').loc[v]
        d=stored[['window_id','G','C']].copy()
        d['source_seconds']=logs.historical_global_s+logs.historical_clip_wall_s
    else:
        import torch,clip
        from PIL import Image
        from global_activity import preprocess,compute_global,make_roi
        pt=Path(os.environ['TEG_CLIP'])
        assert sha(pt)==json.loads((E/'tes_sampler_v0/config.json').read_text())['weight_sha256']
        device='cuda' if torch.cuda.is_available() else 'cpu'
        model,prep=clip.load(str(pt),device=device,jit=False)
        model.eval()
        cfg=json.loads((SEPT/'experiment_config.json').read_text())
        from expert import pts
        times,end=pts(video)
        targets=np.arange(0,600,.2) if not len(g) else np.empty(0)
        ct=(np.arange(120)[:,None]*5+[.5,2.5,4.5]).flatten()
        gi=np.searchsorted(times,targets);ci=np.searchsorted(times,ct)
        wanted=sorted(set(gi)|set(ci))
        assert wanted[-1]<len(times) and max(times[ci]-ct)<.2
        cmd=[os.environ['TEG_FFMPEG'],'-v','error','-xerror','-protocol_whitelist','file,subfile','-f','mpeg','-i',f'subfile,,end,{end},,:{video}','-vf','scale=640:360:flags=area','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        # Separate native-resolution CLIP stream, no pre-resize before CLIP transform.
        cmd.remove('scale=640:360:flags=area');cmd.remove('-vf')
        frames=subprocess.Popen(cmd,stdout=subprocess.PIPE)
        prev=None;diff=[[] for _ in range(120)];batch=[];values=[]
        with torch.inference_mode():
            text=torch.nn.functional.normalize(model.encode_text(clip.tokenize(['Sheep walking']).to(device)).float(),dim=1)
            try:
                for i,t in enumerate(times):
                    raw=frames.stdout.read(1440*2560*3)
                    if len(raw)!=1440*2560*3:raise ValueError(f'Unexpected EOF at {t}')
                    if i not in wanted:continue
                    frame=np.frombuffer(raw,np.uint8).reshape(1440,2560,3)
                    if i in gi:
                        gray=preprocess(frame,cfg)
                        if prev is not None:diff[int(t//5)].append(compute_global(prev,gray,make_roi(gray.shape,cfg),cfg)[0]['global_score'])
                        prev=gray
                    if i in ci:
                        batch.append(prep(Image.fromarray(frame[:,:,::-1])))
                        if len(batch)==12:
                            z=torch.nn.functional.normalize(model.encode_image(torch.stack(batch).to(device)).float(),dim=1)
                            values.extend((z@text.T).flatten().cpu().tolist());batch.clear()
                assert not frames.stdout.read(1) and frames.wait()==0
            finally:
                if frames.poll() is None:frames.kill()
        global_raw=g.global_score.to_numpy() if len(g)==120 else np.array([np.mean(x) for x in diff])
        d=pd.DataFrame(dict(window_id=np.arange(120),G=norm(global_raw),C=norm(np.array(values).reshape(120,3).mean(1)),source_seconds=time.perf_counter()-start))
    assert np.isfinite(d[['G','C']]).all().all()
    save(path,d);return d

class Environment:
    def __init__(self,v,low,pred,rt):
        self.v=v;self.low=low
        self.g=low.G.to_numpy();self.c=low.C.to_numpy()
        br.scores=(self.g+self.c)/2
        self.scores=br.scores
        self.rt=rt.set_index('window_id').sort_index()
        assert self.rt.index.tolist()==list(range(120))
        data=read(pred)
        assert data.pred.isin(['Walking','Feeding','Standing','Lying']).all() and data.walking_probability.between(0,1).all()
        assert ((data.start_s>=data.window_id*5)&(data.end_s<=data.window_id*5+5)&(data.start_s<data.end_s)).all()
        assert np.array_equal(data.groupby('window_id').size().reindex(range(120),fill_value=0),self.rt.behavior_calls)
        self.cache={i:[] for i in range(120)}
        for x in data.itertuples(index=False):self.cache[x.window_id].append(x)
    def root(self,k):
        b=br.Branch.__new__(br.Branch);b.k=k
        e=b.env=Replay.__new__(Replay)
        e.cfg=br.CFG;e.scores=self.scores;e.limit=k;e.history=[];e.seen=set();e.stale=set();e.revealed=[]
        e._Replay__cache=self.cache
        b.s=e.state()
        return b
    def select(self,m,k):
        if m=='P8':return list(range(120))
        ids=list(map(int,uniform(120,k if m=='P0' else k//2)))
        while len(ids)<k:
            if m in ('P1','P2'):
                v=(self.c if m=='P1' else self.scores).copy();v[ids]=-np.inf;i=int(v.argmax())
            else:i=br.plan.explore(set(ids),self.scores)[0]
            ids.append(i)
        return ids
    def seed(self,m,n,k):
        b=self.root(k)
        for i in self.select(m,n):b=b.child((i,'Seed'))
        return b

def match(s,gt):
    p=s['events'];n=len(p);y=len(gt)
    a=np.array([x['start'] for x in p]);b=np.array([x['end'] for x in p])
    l=np.array([x[1] for x in gt])[:,None];r=np.array([x[2] for x in gt])[:,None]
    z=np.maximum(0,np.minimum(b,r)-np.maximum(a,l))
    mat=z/(r-l+b-a-z)
    row={'predictions':n,'true_count':y,'count_error':abs(n-y)}
    for t in C['tiou']:
        ii,jj=linear_sum_assignment(-np.where(mat>=t,y+1+mat,0))
        values=[mat[i,j] for i,j in zip(ii,jj) if mat[i,j]>=t]
        tp=len(values);f=2*tp/(n+y) if n+y else 1.
        row['F1_'+str(round(t*100))]=f
        if t==.1:
            unseen=sum(not any(min(h,v)>max(l,u) for u,v in s['runs']) for _,l,h in gt)
            row.update(TP=tp,FP=n-tp,FN=y-tp,unseen=unseen,covered_FN=y-tp-unseen,
                precision=tp/n if n else float(y==0),recall=tp/y if y else 1.,mean_iou=np.mean(values) if values else np.nan)
    return row
def exists(events,q):
    return int(any(min(h,q[2])>max(l,q[1]) for _,l,h in events))
def positive(s,q):return int(any(min(x['end'],q[2])>max(x['start'],q[1]) for x in s['events']))
def loss(s,row,q,gt):
    if q[0]=='count':return row['count_error']/C['count_scale']
    if q[0]=='location':return 1-row['F1_10']
    return float(positive(s,q)!=exists(gt,q))
