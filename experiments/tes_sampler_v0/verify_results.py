"""Independently recompute selections, threshold counts and cached CLIP scores without video reads."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def main(cache, reference, results):
    clip=pd.read_csv(HERE/'clip_window_scores.csv')
    start=time.perf_counter()
    with np.load(cache) as z:
        features=z['features'];pts=z['pts'];names=z['classes'];ids=z['video_ids']
        replay=(features.reshape(-1,512)@z['text_features'].T).reshape(7,120,3,len(names)).mean(axis=2)
    cache_seconds=time.perf_counter()-start
    expected=np.arange(0,600,5)[:,None]+[.5,2.5,4.5]
    assert np.all(pts-expected>=-1e-7) and np.all(pts-expected<=.2)
    assert np.allclose(np.linalg.norm(features,axis=3),1,atol=1e-5)
    for i,vid in enumerate(ids):
        np.testing.assert_allclose(replay[i],clip[clip.video_id==vid].sort_values('start')[names],atol=4e-6)
    pd.DataFrame(dict(video_id=np.repeat(ids,360),window_id=np.tile(np.repeat(np.arange(120),3),7),target_s=np.tile(expected.ravel(),7),pts_s=pts.ravel())).to_csv(HERE/'frame_timestamps.csv',index=False,float_format='%.6f')
    selections=pd.read_csv(HERE/'selected_windows.csv.gz')
    assert not selections.duplicated(['method','budget','query','video_id','window_id']).any()
    for (method,budget,query,vid),g in selections.groupby(['method','budget','query','video_id']):
        assert len(g)==round(120*budget)
    events=pd.read_csv(HERE/'event_coverage.csv.gz'); known=pd.read_csv(reference/'event_coverage_results.csv')
    known=known[(known.event_class!='uncertain') & (known.budget==1)][['video_id','event_id','event_class','start_time','end_time']]
    assert len(known)==110 and known.event_id.is_unique
    selections=selections.sort_values('start')
    count=0
    for (method,budget,query,vid),g in selections.groupby(['method','budget','query','video_id']):
        subset=known[(known.video_id==vid)&(known.event_class==query)]
        expected_rows=events[(events.video_id==vid)&(events['query']==query)&(events.method==method)&(events.budget==budget)].set_index('event_id')
        assert len(expected_rows)==len(subset)
        starts=g.start.to_numpy();ends=g.end.to_numpy()
        for e in subset.itertuples():
            seconds=np.maximum(0,np.minimum(e.end_time,ends)-np.maximum(e.start_time,starts)).sum()
            assert abs(expected_rows.loc[e.event_id,'covered_s']-seconds)<1e-6
            count+=1
    logs=json.loads((results/'experiment_log.json').read_text(encoding='utf8'))
    m={r['video_id']:r['runtime']['total_wall'] for r in logs['runs'] if r['video_id'] in ids}
    assert len(m)==7
    data=dict(cached_npz_projection_s=cache_seconds,verified_event_rows=count,selected_window_rows=len(selections),cache_bytes=cache.stat().st_size,feature_shape=list(features.shape),max_pts_delay_s=float(np.max(pts-expected)),historical_motion_pipeline_s=sum(m.values()),historical_motion_by_video=m)
    (HERE/'verification_log.json').write_text(json.dumps(data,indent=2),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('cache','reference','results'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();main(a.cache,a.reference,a.results)
