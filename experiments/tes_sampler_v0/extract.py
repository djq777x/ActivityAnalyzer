"""Extract and cache three CLIP frame embeddings per existing valid five-second window."""
import argparse, hashlib, importlib.metadata, json, shutil, sys, time
from pathlib import Path
import av
import re
import numpy as np
import pandas as pd
import psutil
import torch

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8-sig'))
def dump(obj,path):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    temp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def frames(path,targets,model,prep,device):
    index=0; actual=[]; features=[]; batch=[]; errors=[]; decoded=0
    timing=dict(decode=0.,preprocess=0.,image_inference=0.)
    def flush():
        available=shutil.disk_usage(HERE).free
        timing['min_free_bytes']=min(timing.get('min_free_bytes',available),available)
        if available<10.25*2**30:raise RuntimeError('Disk reserve reached')
        start=time.perf_counter()
        arr=model.encode_image(torch.stack(batch).to(device)).float()
        features.extend(torch.nn.functional.normalize(arr,dim=1).cpu().numpy())
        timing['image_inference']+=time.perf_counter()-start
        batch.clear()
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        origin=stream.start_time*stream.time_base
        stream.codec_context.thread_count=4
        for packet in container.demux(stream):
            tic=time.perf_counter()
            try:group=packet.decode()
            except av.FFmpegError as err:
                errors.append(type(err).__name__)
                group=[]
            timing['decode']+=time.perf_counter()-tic
            for frame in group:
                decoded+=1
                if frame.pts is None or frame.is_corrupt:continue
                t=float(frame.pts*frame.time_base-origin)
                if t+1e-7<targets[index]:continue
                if t-targets[index]>.2 or int(t//5)!=int(targets[index]//5):
                    raise ValueError(f'Missing representative frame {targets[index]:.3f}, next PTS {t:.3f}')
                tic=time.perf_counter()
                batch.append(prep(frame.to_image()))
                timing['preprocess']+=time.perf_counter()-tic
                actual.append(t);index+=1
                if len(batch)==12 or index==len(targets):flush()
                if index==len(targets):return np.asarray(features),np.asarray(actual),dict(timing,decoded_frames=decoded,decode_errors=errors)
    raise ValueError(f'Unexpected EOF after {index} samples')

@torch.inference_mode()
def main(a):
    if a.clip_site:sys.path.append(str(a.clip_site))
    import clip
    cfg=read('config.json'); prompts=read('clip_prompts.json')
    disk=lambda:shutil.disk_usage(HERE).free
    started=time.perf_counter();free=disk()
    assert free>=10*2**30 and sha(a.weights)==cfg['weight_sha256']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tic=time.perf_counter();model,prep=clip.load(str(a.weights),device=device,jit=False);model.eval()
    init=time.perf_counter()-tic
    prep_id=re.sub(r' at 0x[0-9A-Fa-f]+','',str(prep))
    tic=time.perf_counter()
    texts=torch.nn.functional.normalize(model.encode_text(clip.tokenize(list(prompts.values())).to(device)).float(),dim=1).cpu().numpy()
    text_time=time.perf_counter()-tic
    pr=pd.read_csv(a.annotations/'annotation_progress.csv').query("review_status=='已完成'")
    sel=pd.read_csv(a.results/'september_pilot_selection.csv').set_index('video_id')
    win=pd.read_csv(a.results/'september_window_scores.csv').query('video_id in @pr.video_id')
    assert len(pr)==7 and len(win)==840 and win.valid.all()
    cache=a.cache;cache.mkdir(exist_ok=True,parents=True)
    logfile=HERE/'clip_extraction_log.json'
    log=json.loads(logfile.read_text(encoding='utf8')) if logfile.exists() else dict(videos={},sessions=[])
    session=dict(device=device,model='OpenAI CLIP ViT-B/32',weight_sha256=cfg['weight_sha256'],source='https://openaipublic.azureedge.net/clip/models/'+cfg['weight_sha256']+'/ViT-B-32.pt',preprocess=prep_id,torch=torch.__version__,clip_package=importlib.metadata.version('clip'),pyav=av.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if device=='cuda' else None,cpu=__import__('platform').processor(),ram_bytes=psutil.virtual_memory().total,initialization_s=init,text_encoding_s=text_time,free_before=free,cached=[],extracted=[])
    log['sessions'].append(session)
    rows=[];all_f=[];all_t=[];all_ids=[]
    for vid in list(pr.video_id)[:1 if a.pilot else 7]:
        assert disk()>10*2**30
        tic=time.perf_counter()
        path=Path(sel.loc[vid,'full_path'])
        if a.video_root:
            matches=list(a.video_root.rglob(sel.loc[vid,'file_name']))
            if len(matches)!=1:raise ValueError('Missing or ambiguous video '+vid)
            path=matches[0]
        g=win[win.video_id==vid].sort_values('start')
        assert np.array_equal(g.start,np.arange(0,600,5))
        targets=(g.start.to_numpy()[:,None]+np.array(cfg['offsets'])).ravel()
        key=hashlib.sha256((cfg['weight_sha256']+str(path.stat().st_size)+str(path.stat().st_mtime_ns)+prep_id).encode()+targets.tobytes()).hexdigest()
        p=cache/(vid+'.npz')
        if p.exists():
            with np.load(p) as z:
                if str(z['key'])!=key:raise ValueError('Cache fingerprint mismatch '+vid)
                f,t=z['features'],z['pts']
            session['cached'].append(vid)
        else:
            try:f,t,metrics=frames(path,targets,model,prep,device)
            except Exception as err:
                log['failure']=dict(video_id=vid,message=str(err).replace(str(path),vid))
                dump(log,logfile);raise
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,features=f,pts=t,key=key);tmp.replace(p)
            log['videos'][vid]=dict(metrics,wall_s=time.perf_counter()-tic,frames=len(t),cache_bytes=p.stat().st_size,max_pts_error_s=float(max(abs(t-targets))),peak_rss_bytes=psutil.Process().memory_info().peak_wset)
            session['extracted'].append(vid)
        assert f.shape==(360,512) and np.isfinite(f).all()
        scores=(f@texts.T).reshape(120,3,-1).mean(axis=1)
        for i,r in enumerate(g.itertuples()):
            rows.append(dict(video_id=vid,window_id=r.window_id,start=r.start,end=r.end,**dict(zip(prompts,scores[i]))))
        all_f.append(f.reshape(120,3,512));all_t.append(t.reshape(120,3));all_ids.append(vid)
        dump(log,logfile);print(vid,len(t),flush=True)
    pd.DataFrame(rows).to_csv(HERE/'clip_window_scores.csv',index=False)
    if not a.pilot:
        np.savez_compressed(cache/'clip_frame_features.npz',features=np.stack(all_f),pts=np.stack(all_t),video_ids=all_ids,offsets=cfg['offsets'],text_features=texts,classes=list(prompts))
    session.update(total_s=time.perf_counter()-started,free_after=disk(),peak_rss_bytes=psutil.Process().memory_info().peak_wset,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0)
    dump(log,logfile)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('weights','results','annotations','cache'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip-site',type=Path);p.add_argument('--video-root',type=Path);p.add_argument('--pilot',action='store_true')
    main(p.parse_args())

