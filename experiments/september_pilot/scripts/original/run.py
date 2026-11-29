from pathlib import Path
import sys,json,time,shutil,itertools,collections
import pandas as pd
base=Path.cwd()
out=base/'outputs'
sys.path.insert(0,str(base/'work/ActivityAnalyzer'))
from src.config import load_config
m=pd.read_csv(Path.home()/'Desktop/September_video_metadata.csv')
m=m[m.probe_status.eq('OK') & m.duration_sec.ge(600)].drop_duplicates('video_id').copy()
m['dt']=pd.to_datetime(m.video_id.str.extract(r'_(\d{14})')[0],format='%Y%m%d%H%M%S')
m['date']=m.dt.dt.date
counts=collections.Counter()
selected=[]
for cam,g in m.groupby('camera_prefix_from_filename'):
    g=g[g.full_path.map(lambda p:Path(p).is_file())]
    def score(pair):
        a,b=pair
        return (sum(x.intersects_planned_period=='YES' for x in pair),a.date!=b.date,any(5<=x.dt.hour<12 for x in pair) and any(x.dt.hour>=18 for x in pair),-sum(counts[x.date] for x in pair),sum(min(x.overlap_with_planned_period_sec,600) for x in pair))
    pair=max(itertools.combinations(g.itertuples(),2),key=score)
    for x in pair:
        counts[x.date]+=1
        selected.append(dict(video_id=x.video_id,file_name=x.file_name,camera_prefix=cam,recording_date=str(x.date),recording_start=str(x.dt),duration_sec=x.duration_sec,full_path=x.full_path,analysis_start_sec=0,analysis_end_sec=600,planned_overlap_recording_sec=x.overlap_with_planned_period_sec,selection_reason='按录像与计划时段交集、日期及早晚覆盖选择；密度与遮挡待盲审'))
s=pd.DataFrame(selected)
s.to_csv(out/'september_pilot_selection.csv',index=False,encoding='utf-8-sig')
ann=s[['video_id','camera_prefix','recording_date']].copy()
for k in 'event_id event_class start_time end_time sheep_id visibility occlusion annotation_confidence notes'.split():ann[k]=''
ann.to_csv(out/'event_annotation_template.csv',index=False,encoding='utf-8-sig')
cfg=load_config(dict(review_count=0,random_review_count=0,methods=['global','local','fusion'],export_clips=False,export_preview=False,research_scope='September pilot without optical flow',video_root=str(Path(s.full_path[0]).parents[1])))
(out/'experiment_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
print(s[['video_id','recording_date']].to_string(index=False),flush=True)
from src.experiment_manager import run_experiment
for r in s.itertuples():
    free=shutil.disk_usage('C:/').free
    if free<10*2**30:raise RuntimeError('C disk low')
    tic=time.perf_counter()
    folder=Path(run_experiment(r.full_path,cfg,str(base/'work/runs'),600))
    result=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    print(r.video_id,time.perf_counter()-tic,result['windows'],result['valid_seconds'],result['frame_counts'],flush=True)
    if result['valid_seconds']<595 or result['runtime'].get('optical_flow',0):raise RuntimeError('Acceptance check failed')

