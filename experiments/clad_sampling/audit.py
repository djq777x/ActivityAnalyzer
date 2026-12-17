from pathlib import Path
import os, json, hashlib, re, subprocess, time, itertools
import numpy as np
import pandas as pd
import cv2
from global_activity import preprocess,compute_global,make_roi

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CLAD_ROOT','C:/CLAD_Experiment'))
DATA=ROOT/'datasets/CLAD'
OUT=HERE/'results'
CACHE=ROOT/'cache/CLAD'
CFG=json.loads((HERE/'motion.json').read_text())
CLOCK=time.perf_counter
RULES={'eating':r'eat(?:s|ing)?|ate','drinking':r'drink(?:s|ing)?|drank|sip(?:s|ping)?',
       'pouring':r'pour(?:s|ing|ed)?|poring|poors','stirring':r'stir(?:s|ring|red)?','walking':r'walk(?:s|ing|ed)?'}
def label(s):
    s=re.sub(r'^\s*\([^)]*\)\s*','',s)
    s=re.sub('[^a-z ]',' ',s.lower()).strip()
    s=re.sub(r'^(?:(?:the|a|person|man|woman|subject|he|she|is|then|starts|to)\s+)+','',s)
    return next((k for k,r in RULES.items() if re.match('(?:'+r+r')\b',s)),'other')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
    return h.hexdigest()
def save(name,df):
    tmp=OUT/(name+'.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(OUT/name)
def cached(path,**kw):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    tmp.replace(path)
def atomic_json(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,default=lambda x:x.item()),encoding='utf8')
    tmp.replace(path)
def probe(p,sha):
    file=CACHE/(sha+'.stream.json')
    if file.exists():return json.loads(file.read_text(encoding='utf8'))
    t=CLOCK()
    import av
    with av.open(str(p)) as f:
        stream=f.streams.video[0]
        s=dict(nb_frames=stream.frames,duration=float(stream.duration*stream.time_base),width=stream.width,height=stream.height,avg_frame_rate=str(stream.average_rate))
    n=int(s['nb_frames']);d=float(s['duration'])
    if n<2 or not np.isfinite(d) or d<5:raise ValueError('invalid stream metadata')
    m=dict(width=int(s['width']),height=int(s['height']),duration=d,frames=n,fps=n/d,
           container_rate=s['avg_frame_rate'],probe_s=CLOCK()-t)
    atomic_json(file,m)
    return m

def decode(p,m):
    """One decode. Only convert frames needed by motion or CLIP."""
    import av
    t=CLOCK()
    n=int(m.duration//5)
    targets=(np.arange(n)[:,None]*5+[.5,2.5,4.5]).ravel()
    gi=ci=0
    pts=[];frames=[];prev=None;motion=0.;diff=[[] for _ in range(n)]
    with av.open(str(p)) as video:
        stream=video.streams.video[0]
        stream.thread_count=4
        stream.thread_type='AUTO'
        for frame in video.decode(stream):
            if frame.pts is None or frame.is_corrupt or (frame.width,frame.height)!=(m.width,m.height):
                raise ValueError(f'{p.name}: bad frame {len(pts)}')
            if not pts:first=frame.pts
            u=float((frame.pts-first)*frame.time_base)
            if pts and u<=pts[-1]:raise ValueError('non-monotonic PTS '+p.name)
            pts.append(u)
            mg=gi<n*25 and u>=gi/5
            im=ci<len(targets) and u>=targets[ci]
            if not (im or mg):continue
            x=frame.to_ndarray(format='bgr24')
            if im:
                if int(u//5)!=ci//3:raise ValueError('CLIP timestamp '+p.name)
                frames.append(x[:,:,::-1].copy());ci+=1
            if mg:
                if u-gi/5>=.2:raise ValueError('motion gap '+p.name)
                a=CLOCK()
                gray=preprocess(x,CFG)
                if prev is not None:diff[int(u//5)].append(compute_global(prev,gray,make_roi(gray.shape,CFG),CFG)[0]['global_score'])
                prev=gray;gi+=1
                motion+=CLOCK()-a
    if len(pts)!=m.frames or ci!=3*n or gi!=25*n or not 0<m.duration-pts[-1]<=max(.2,2/m.fps):
        raise ValueError(f'{p.name}: frames {len(pts)}/{m.frames}, targets {gi}/{ci}, duration {m.duration}')
    if not np.allclose(pts,np.arange(m.frames)/25,atol=1e-5,rtol=0):raise ValueError('PTS not 25 Hz '+p.name)
    rgb=np.stack(frames)
    if rgb[:,:,:,1].mean()>2*(rgb[:,:,:,0].mean()+rgb[:,:,:,2].mean()):raise ValueError('color error '+p.name)
    return dict(pts=np.r_[pts,m.duration],rgb=rgb,G=np.array([np.mean(d) for d in diff]),
                decode_probe_s=CLOCK()-t-motion+m.probe_s,motion_s=motion)

def prepare(v,p,md):
    m=md.loc[v]
    key=m.sha256+'-'+'win01'+digest(HERE/'global_activity.py')[:10]+digest(HERE/'motion.json')[:8]
    path=CACHE/(key+'.npz')
    legacy=CACHE/(m.sha256+'-e0801a0c1d2e9c28088497e375e624.npz')
    if not path.exists() and legacy.exists():
        with np.load(legacy) as z:
            if (int(z['frames'])==m.frames and float(z['duration'])==m.duration and
                    len(z['G'])==int(m.duration//5) and 'rgb' in z.files):
                path=legacy
                print('V1 preprocess cache',v)
    if not path.exists():
        print('DECODE',v,flush=True)
        # Store sampled frames only. Use lossless compression for larger inputs.
        tmp=path.with_suffix('.part')
        store=np.savez_compressed if m.width*m.height>640*480 else np.savez
        with tmp.open('wb') as f:store(f,**decode(p,m))
        tmp.replace(path)
    with np.load(path) as z:
        pts=z['pts']
        if len(pts)!=m.frames+1 or np.any(np.diff(pts)<=0) or pts[-1]!=m.duration:raise ValueError('invalid PTS cache')
        for key in ['motion_s','decode_probe_s']:md.loc[v,key]=float(z[key])
        md.loc[v,'max_gap_s']=np.diff(pts).max()
    return path,pts


def union(xs):
    z=[]
    for a,b in sorted(xs):
        if z and a<=z[-1][1]:z[-1][1]=max(b,z[-1][1])
        else:z.append([a,b])
    return z
def length(xs):return sum(b-a for a,b in union(xs))
def consensus(df,raters):
    spans={r:union(zip(g.start,g.end)) for r,g in df.groupby('rater')}
    pairs=[]
    for a,b in itertools.combinations(raters,2):
        x,y=spans.get(a,[]),spans.get(b,[])
        u=length(x+y)
        if u:pairs.append((length(x)+length(y)-u)/u)
    edges=sorted(set(t for v in spans.values() for ab in v for t in ab))
    chunks=[]
    for a,b in zip(edges,edges[1:]):
        count=sum(any(l<=a and b<=r for l,r in v) for v in spans.values())
        chunks.append((a,b,count))
    return chunks,np.mean(pairs) if pairs else np.nan,len(pairs)
def audit():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    videos=sorted(p for p in (DATA/'videos/Videos').iterdir() if p.suffix.lower()=='.mp4')
    dirs={p.name.casefold():p for p in (DATA/'annotations/Annotations').iterdir() if p.is_dir()}
    errors=[];rows=[];meta=[];files=[];paths={};raters={}
    if len({v.stem.casefold() for v in videos})!=62 or len(videos)!=62 or len(dirs)!=62 or {v.stem.casefold() for v in videos}!=set(dirs):errors.append('视频与目录不一一匹配 '+str(set(dirs)^{v.stem.casefold() for v in videos}))
    parser_hash=digest(HERE/'audit.py')[:12]
    for key,d in sorted(dirs.items()):
        v=next((p.stem for p in videos if p.stem.casefold()==key),d.name)
        raters[v]=[]
        for f in sorted(d.rglob('*')):
            if not f.is_file() or not re.fullmatch(r'annot.*\.txt',f.name,re.I):continue
            files.append(f);r=str(f.relative_to(d));raters[v].append(r)
            row_cache=CACHE/(digest(f)+'-'+parser_hash+'.labels.json')
            if row_cache.exists():
                rows.extend(dict(video=v,rater=r,**item) for item in json.loads(row_cache.read_text(encoding='utf8')))
                continue
            start=len(rows);bad=len(errors)
            try:
                for i,line in enumerate(f.read_text(encoding='utf-8-sig').splitlines(),1):
                    if not line.strip():continue
                    try:
                        raw,a,b=line.rsplit(',',2)
                        a,b=int(a),int(b)
                        if not raw.strip() or a<1:raise ValueError()
                        rows.append(dict(video=v,rater=r,line=i,raw=raw,a=a,b=b,task=label(raw)))
                    except Exception:errors.append(f'{v}/{r}:{i} {line!r}')
                if len(errors)==bad:
                    atomic_json(row_cache,[{k:x[k] for k in ['line','raw','a','b','task']} for x in rows[start:]])
            except Exception as e:errors.append(str(e))
        if not raters[v]:errors.append(v+' 无标注文件')
    if len(files)!=440 or len(list((DATA/"annotations/Annotations").rglob("IDs_of_Involved_Subjects.txt")))!=62:errors.append('文件数 '+str(len(files)))
    df=pd.DataFrame(rows,columns='video rater line raw a b task'.split())
    save('label_mapping.csv',df[['raw','task']].drop_duplicates())
    df['span_frames_inclusive']=df.b-df.a+1
    save('annotation_statistics.csv',df.groupby(['raw','task'],as_index=False).agg(rows=('a','size'),videos=('video','nunique'),frames=('span_frames_inclusive','sum')))
    manifest=HERE/'alignment.csv'
    df['status']=np.where(df.b<df.a,'reversed','ok')
    proof=pd.read_csv(manifest).set_index('video') if manifest.exists() else None
    if proof is not None and not proof.index.is_unique:errors.append('重复的时间轴记录')
    missing=[]
    for p in videos:
        v=p.stem
        try:
            sha=digest(p)
            m=probe(p,sha)
            paths[v]=p
            g=df[df.video==v]
            m.update(video=v,sha256=sha,min_frame=g.a.min(),max_frame=g.b.max(),raters=len(raters.get(v,[])))
            meta.append(m)
            if g.empty:raise ValueError('无有效标注')
            if proof is None or v not in proof.index:
                missing.append(v)
                continue
            q=proof.loc[v]
            if q.sha256!=sha or m['frames']!=q.frames or abs(m['fps']-25)>1e-6 or not q.source:raise ValueError('时间轴证据不符')
            def index(x):
                if v=='video_25':return np.minimum(x,1500)*4+np.maximum(x-1500,0)*2
                return x*int(q.step)
            a=index(g.a-1);b=index(g.b)
            if (a>=m['frames']).any():raise ValueError('起点越界')
            df.loc[g.index[b>m['frames']],'status']='end_outside'
            df.loc[g.index,'start']=a
            df.loc[g.index,'end']=np.minimum(b,m['frames'])
            m.update(step=q.step,source=q.source,mode='identity')
        except Exception as e:errors.append(v+' '+repr(e))
    md=pd.DataFrame(meta)
    save('video_metadata.csv',md)
    save('annotation_records.csv',df.rename(columns={'start':'first_index','end':'stop_index'}))
    note=f'# CLAD 快检\n\n视频 {len(videos)}，目录 {len(dirs)}，文件 {len(files)}，标注 {len(df)}。仅探测流信息，特征阶段逐帧校验。\n\n'
    report=OUT/'dataset_audit.md'
    if missing:note+='缺 verified_timeline.csv 映射 '+str(len(missing))+' 条。仅可预选窗口，不计指标。\n'+', '.join(missing)+'\n'
    report.write_text(note+'\n'.join(errors),encoding='utf8')
    if errors:raise SystemExit('数据错误 '+str(errors[:3]))
    md=md.set_index('video')
    if missing:raise ValueError('missing alignment')
    save('annotation_exceptions.csv',df[df.status!='ok'])
    df=df[df.status!='reversed'].copy()
    # Merge in original frame indices. A strictly increasing time map preserves intersections.
    events=[];agreement=[]
    for (v,c),g in df[df.task!='other'].groupby(['video','task']):
        chunks,iou,n=consensus(g,raters[v])
        agreement.append(dict(video=v,task=c,mean_pair_frame_iou=iou,pairs=n))
        for rule,k in [('majority',len(raters[v])//2+1),('two',2)]:
            for a,b in union([(a,b) for a,b,count in chunks if count>=k]):
                events.append(dict(video=v,task=c,start=a,end=b,rule=rule,votes=k))
    ev=pd.DataFrame(events,columns='video task start end rule votes'.split())
    save('agreement.csv',pd.DataFrame(agreement))
    counts=ev[ev.rule=='majority'].groupby('task').video.agg(['size','nunique'])
    tasks=sorted(counts[(counts['size']>=10)&(counts['nunique']>=5)].index)
    report.write_text(note+'每文件一票，同类先取并集，严格过半的连续区间为事件。另算至少两票。两人均未标时不计帧 IoU。主任务至少 10 事件和 5 视频。\n\n'+counts.to_string()+'\n\n入选 '+str(tasks),encoding='utf8')
    print('FIXED TASKS',counts,tasks,flush=True)
    if not tasks:raise SystemExit('无满足条件的任务')
    return md,paths,ev,tasks,df

def seconds(v,md,pts,table):
    m=md.loc[v]
    g=table[table.video==v].copy()
    for col in ['start','end']:
        idx=g[col].to_numpy(dtype=int)
        g[col+'_index']=idx
        g[col]=pts[idx] if m['mode']=='identity' else idx/m.original_fps
    if not ((g.start>=0)&(g.end>g.start)&(g.end<=m.duration+1e-6)).all():raise ValueError('time conversion '+v)
    g['seconds']=g.end-g.start
    return g


