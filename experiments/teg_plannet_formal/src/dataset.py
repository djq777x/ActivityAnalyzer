from pathlib import Path
import os,sys,hashlib,json,math
import pandas as pd
import numpy as np
E=Path('experiments').resolve()
H=Path(__file__).resolve().parents[1]
C=json.loads((H/'experiment_config.json').read_text())
DATA=H/'data';RES=H/'results';REPORT=H/'reports'
LOCAL=Path(os.environ.get('TEG_CACHE',H/'local')).resolve()
for path in [DATA,RES,REPORT,LOCAL,H/'figures']:path.mkdir(exist_ok=True,parents=True)
tools=Path(os.environ.get('LOCALAPPDATA',str(LOCAL)))/'TEG-PlanNet'
os.environ.setdefault('TEG_CLIP',str(tools/'ViT-B-32.pt'))
os.environ.setdefault('TEG_CLIP_SITE',str(tools/'deps'))
VIDEOS=Path(os.environ.get('TEG_VIDEO_ROOT','D:/djq/9月'))
ANN=Path(os.environ.get('TEG_ANNOTATIONS',VIDEOS))
SEPT=E/'september_pilot'
BEH=E/'tes_sampler_behavior_integration'
V1=E/'teg_plannet_branch_value_v1'
D01='D01_20260913072532'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def save(path,rows):
    tmp=path.with_suffix('.part')
    pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(path)
def read(p):return pd.read_csv(p)
def tasks(unknown):
    return [('location',0,600),('count',0,600)]+[('existence',a,a+60) for a in range(0,600,60) if not any(min(a+60,h)>max(a,l) for l,h in unknown)]
def inventory():
    catalog=read(SEPT/'results/september_pilot_selection.csv').set_index('video_id')
    hist=read(SEPT/'event_evaluation_7/event_coverage_results.csv')
    keys=['video_id','event_id','event_class','start_time','end_time']
    hist=hist[keys].drop_duplicates()
    assert hist.event_id.is_unique and len(hist)==111 and sum(hist.event_class=='uncertain')==1
    assert sum(hist.event_class=='walking')==66
    if (VIDEOS/'event_coverage_results.csv').exists():
        other=read(VIDEOS/'event_coverage_results.csv')[keys].drop_duplicates()
        pd.testing.assert_frame_equal(hist.sort_values('event_id').reset_index(drop=True),other.sort_values('event_id').reset_index(drop=True))
    old=set(hist.video_id)
    assert len(old)==7
    files={}
    for p in VIDEOS.rglob('D??_202609*.mp4'):
        if p.stem in files:raise ValueError('Ambiguous source '+p.stem)
        files[p.stem]=p
    # Names and slots are frozen before any label or model evaluation.
    manifest=DATA/'split_manifest.csv'
    split=read(H/'frozen_cohort.csv')
    assert split.video_id.nunique()==len(split)==20
    assert set(split[split.split=='test'].video_id).isdisjoint(catalog.index)
    assert set(split[split.split!='test'].camera_prefix).isdisjoint({'D16'})
    assert split.split.value_counts().to_dict()==dict(train=12,val=4,test=4)
    split['source_group']=split.video_id
    save(manifest,split)
    raw=read(ANN/'events.csv') if (ANN/'events.csv').exists() else None
    progress=read(ANN/'annotation_progress.csv') if (ANN/'annotation_progress.csv').exists() else None
    videos=[];labels=[];jobs=[];ready={};hashes=set()
    for r in split.itertuples():
        v=r.video_id;p=files.get(v)
        key=dict(slot=r.slot,video_id=v,split=r.split)
        duration=r.duration_sec
        size=r.file_size_bytes
        actual=p.stat().st_size if p else None
        exported=False
        if p and actual!=size:
            from mapped_video import mapping
            link=mapping(p)
            if link is None or link.file!=p.name or link.bytes!=actual:p=None
            else:exported=True
        stamp=''
        if p:
            # Hash only the bounded input prefix for source grouping.
            with p.open('rb') as f:stamp=hashlib.sha256(f.read(4*1024**2)).hexdigest()
            if stamp in hashes:raise ValueError('Duplicate recording prefix: '+v)
            hashes.add(stamp)
        videos.append(dict(**key,file_name=v+'.mp4' if v else '',available=bool(p),bytes=size,duration_s=duration,
            metadata_MiB=round(size/2**20,1),local_bytes=actual,mapped_export=exported,
            global_archive=v in catalog.index,clip_archive=v in old,expert_archive=v==D01,prefix_hash=stamp))
        group=hist[hist.video_id==v];status='archived' if v in old else 'missing'
        try:
            if v and raw is not None and progress is not None and v in set(progress.video_id):
                g=progress[progress.video_id==v]
                assert len(g)==1
                a=g.iloc[0]
                if a.review_status=='已完成':
                    assert json.loads(a.reviewed_intervals)==[[0,600]] and not json.loads(a.unassessable_intervals) and not json.loads(a.open_events)
                    z=raw[raw.video_id==v][keys]
                    assert len(z)==a.event_count and z.event_id.is_unique and z.event_class.notna().all()
                    assert not z.duplicated(['event_class','start_time','end_time']).any()
                    assert ((z.start_time>=0)&(z.end_time<=600)&(z.end_time>z.start_time)).all()
                    if v in old:pd.testing.assert_frame_equal(group.sort_values('event_id').reset_index(drop=True),z.sort_values('event_id').reset_index(drop=True),check_dtype=False)
                    group=z;status='verified'
                elif v in old:status='conflict'
        except Exception as ex:status='conflict'
        walk=group[group.event_class=='walking'].sort_values('start_time')
        unknown=list(group[group.event_class=='uncertain'][['start_time','end_time']].itertuples(index=False,name=None))
        valid=status in ['verified','archived']
        labels.append(dict(**key,status=status,Walking=len(walk) if valid else None,uncertain=len(unknown) if valid else None,review='0-600s',need='original CSV pair' if status=='archived' else '' if status=='verified' else 'X-AnyLabeling review'))
        if valid:
            gt=list(walk[['event_id','start_time','end_time']].itertuples(index=False,name=None))
            for task,l,h in tasks(unknown):
                intervals=[(a,b) for _,a,b in gt if min(h,b)>max(l,a)]
                jobs.append(dict(**key,task=task,behavior='Walking',start=l,end=h,answer=json.dumps(intervals if task=='location' else len(intervals) if task=='count' else bool(intervals))))
            if p:ready[v]=(p,r.split,gt,tasks(unknown))
    save(DATA/'video_manifest.csv',videos);save(DATA/'annotation_manifest.csv',labels)
    save(DATA/'missing_videos.csv',[x for x in videos if not x['available']] or pd.DataFrame(columns=videos[0]))
    save(DATA/'annotation_queue.csv',[x for x in labels if x['need']] or pd.DataFrame(columns=labels[0]))
    save(DATA/'new_annotation_list.csv',[x for x in labels if x['status']=='missing'] or pd.DataFrame(columns=labels[0]))
    save(DATA/'task_dataset.csv',jobs)
    return ready,all(x['status']=='verified' for x in labels)
