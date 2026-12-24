import os,sys
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OMP_NUM_THREADS='1')
import torch
from prepare import *
from PIL import Image
weights=Path(os.getenv('CLIP_PATH',os.environ['LOCALAPPDATA']+'/TEG-PlanNet/ViT-B-32.pt'))
sys.path.insert(0,str(weights.parent/'deps'))
import clip
prompts=['Pigs eating at a feeding trough','Pigs standing','Pigs walking','Pigs lying down']
def setup():
    assert sha(weights)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    net,prep=clip.load(str(weights),device='cuda',jit=False)
    net.eval()
    with torch.inference_mode():
        text=torch.nn.functional.normalize(net.encode_text(clip.tokenize(prompts).cuda()).float())
    return net,prep,text
@torch.inference_mode()
def scan(p,model):
    t=time.perf_counter()
    net,prep,text=model
    ts=np.array(capture_times(p))
    length=ts[-1]+np.median(np.diff(ts))
    n=int(np.ceil(length/5))
    mt=[];imgs=[];zs=[]
    picks=np.searchsorted(ts,np.minimum((np.arange(n)[:,None]*5+[.5,2.5,4.5]).flatten(),ts[-1]))
    video=cv2.VideoCapture(str(p/'color.mp4'))
    prev=None;last=-1
    def flush():
        z=torch.nn.functional.normalize(net.encode_image(torch.stack(imgs).cuda()).float())
        zs.append((z@text.T).cpu().numpy());imgs.clear()
    for i,u in enumerate(ts):
        ok,f=video.read();assert ok
        f=cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA)
        if int(u*5)>last:
            gray=cv2.GaussianBlur(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(5,5),0)
            if prev is not None:
                diff=gray.astype(np.int16)-prev
                active=abs(diff-np.median(diff))>15
                mt.append([int(u//5),active.mean(),np.sort(active.reshape(8,45,8,80).mean((1,3)).ravel())[-3:].mean()])
            prev=gray;last=int(u*5)
        if i in picks:
            sq=Image.new('RGB',(640,640),(123,117,104))
            sq.paste(Image.fromarray(f[:,:,::-1]),(0,140))
            imgs.extend([prep(sq)]*int(sum(picks==i)))
            if len(imgs)>=24:flush()
    video.release()
    if imgs:flush()
    mt=np.array(mt)
    motion=np.array([mt[mt[:,0]==i,1:].mean(0) for i in range(n)])
    features=np.column_stack((motion,np.concatenate(zs).reshape(n,3,4).mean(1)))
    assert np.isfinite(features).all()
    return features,time.perf_counter()-t
if __name__=='__main__':
    model=setup();rows=[]
    for r in csv_rows(out/'split.csv'):
        if r['split']!='test':continue
        p=root/r['date_folder']/r['clip']
        a,s=scan(p,model)
        np.save(local/(p.name+'.npy'),a)
        rows.append(dict(video=p.name,seconds=s,windows=len(a),min_motion=min(a[:,0]),max_motion=max(a[:,0])))
        print(rows[-1])
    write(out/'feature_cost.csv',rows)
