"""Independent checks and descriptive analyses after the frozen benchmark."""
from run import *
def analyze():
    raw=pd.read_csv(OUT/'per_video_results.csv',float_precision='round_trip')
    win=pd.read_csv(OUT/'selected_windows.csv')
    meta=pd.read_csv(OUT/'video_metadata.csv')
    ev=pd.read_csv(OUT/'normalized_events.csv',float_precision='round_trip')
    cfg=json.loads((OUT/'experiment_config.json').read_text())
    tasks=cfg['tasks']
    assert len(raw)==62*len(tasks)*len(B)*8
    keys=['video','task','method','seed','budget']
    assert not raw.duplicated(keys).any()
    assert raw.groupby(['video','budget']).k.nunique().max()==1
    assert (raw.k==np.floor(raw.duration*raw.budget/5)).all()
    assert not win.duplicated(keys+['window']).any()
    assert ((win.end-win.start)==5).all() and (win.start==win.window*5).all()
    groups={k:list(g.window) for k,g in win.groupby(keys)}
    majority=ev[(ev.rule=='majority')&ev.task.isin(tasks)]
    events={k:list(zip(g.start,g.end)) for k,g in majority.groupby(['video','task'])}
    sums=[]
    for x in raw.itertuples():
        key=tuple(getattr(x,k) for k in keys)
        ids=groups.get(key,[])
        assert x.k==len(ids) and len(ids)*5==x.sampled_s and all(i>=0 and i*5+5<=x.duration for i in ids)
        gt=events.get((x.video,x.task),[])
        v=np.array([sum(max(0,min(r,5*i+5)-max(l,5*i)) for i in ids)/(r-l) for l,r in gt])
        assert len(gt)==x.events and np.count_nonzero(v)==x.hit and abs(v.sum()-x.covered)<1e-7
        if x.method=='E6':assert ids[:x.k//2]==groups.get((x.video,x.task,'E5',0,x.budget),[])[:x.k//2]
    assert len(win)==raw.k.sum()
    for name,subset in [('all',raw),('without_25',raw[raw.video!='video_25']),('unit_step',raw[raw.video.isin(meta[meta.step==1].video)])]:
        s=summarize(subset,[])
        s['subset']=name;sums.append(s)
    save('timeline_sensitivity.csv',pd.concat(sums))
    save('video_summary.csv',summarize(raw,['video']))
    tasksum=majority.groupby('task').agg(events=('video','size'),videos=('video','nunique'),seconds=('seconds','sum'),median_s=('seconds','median')).reset_index()
    save('class_statistics.csv',tasksum)
    b=raw.groupby(['budget','method','seed']).agg(null_seconds=('negative_s','sum'),seconds=('sampled_s','sum')).reset_index()
    b['fraction']=b.null_seconds/b.seconds
    save('negative_summary.csv',b)
    print(tasksum.to_string(index=False))
    print('verified',len(raw),len(win),len(majority),'seconds',meta.duration.sum(),'frames',meta.frames.sum())
    print('CPU decode / movement',meta.decode_probe_s.sum(),meta.motion_s.sum())
    print('CLIP images',raw.groupby('video').clip_s.first().sum())
    print('no positives',62-majority.video.nunique(),'empty queries',62*len(tasks)-len(events))
    print('zero k',raw.drop_duplicates(['video','budget']).query('k==0').groupby('budget').size())
    print('IoU',pd.read_csv(OUT/'agreement.csv').query('task in @tasks').groupby('task').mean_pair_frame_iou.mean())
    print('pilot',cfg['pilot'],'batch',cfg['batch'])
if __name__=='__main__':analyze()
