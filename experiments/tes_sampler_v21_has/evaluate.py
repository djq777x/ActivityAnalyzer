"""Evaluate already frozen selections with verified official annotations."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent/'tes_sampler_v2_math'
GROUP = ['video_id','query','method','k','phase']
KEY = ['method','k','phase','seed']
BASE = {'B1':'Uniform','B6':'CLIP','B7':'CLIP+Uniform','V1':'V1','HAS-Window':'HAS-Window'}
FIELDS = ['n','hit','hit25','hit50','sum_cov','windows','seconds']


def summarize(df, keys):
    agg = df.groupby(keys,as_index=False)[FIELDS].sum()
    for col,field in [('recall','hit'),('r25','hit25'),('r50','hit50'),('coverage','sum_cov')]:
        agg[col] = agg[field]/agg.n.replace(0,np.nan)
    return agg


def main(annotations):
    tic = perf_counter()
    ref = json.loads((V2/'runtime.json').read_text())
    for name,sha in ref['annotation_sha256'].items():
        assert hashlib.sha256((annotations/name).read_bytes()).hexdigest()==sha
    review = pd.read_csv(annotations/'annotation_progress.csv').query("review_status=='已完成'")
    assert len(review)==7 and all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) for r in review.itertuples())
    events = pd.read_csv(annotations/'events.csv')
    events = events[events.video_id.isin(review.video_id) & (events.event_class!='uncertain')]
    assert len(events)==110 and events.event_id.is_unique
    sel = pd.read_csv(HERE/'selections.csv.gz')
    assert set(sel.video_id)==set(review.video_id)
    bins = np.arange(120)*5000
    rows, increments, detail = [], [], []
    for (vid,q),g in sel.groupby(GROUP[:2]):
        ev = events[(events.video_id==vid)&(events.event_class==q)]
        left,right = [np.rint(ev[c].to_numpy()*1000).astype(int) for c in ['start_time','end_time']]
        dur = right-left
        mat = np.maximum(0,np.minimum(right[:,None],bins+5000)-np.maximum(left[:,None],bins))
        assert (dur>0).all() and np.array_equal(mat.sum(1),dur)
        for (method,k,phase),group in g.groupby(GROUP[2:]):
            key = dict(video_id=vid,query=q,method=method,k=k,phase=phase,seed=0)
            assert group.window_id.nunique()==len(group)==k
            stages = group.stage.to_numpy()
            ids = group.window_id.to_numpy()
            h = np.zeros(len(ev),int)
            for block,mask in [('backbone',stages=='backbone'),('global',stages=='global'),
                    ('local_direct',~np.isin(stages,['backbone','global','fallback'])),('fallback',stages=='fallback')]:
                add = mat[:,ids[mask]].sum(1)
                increments.append(dict(**key,stage=block,windows=mask.sum(),new_hit=((h==0)&(add>0)).sum(),
                                       added_cov_sum=(add/dur).sum(),added_overlap_ms=add.sum()))
                h += add
            assert np.array_equal(h,mat[:,ids].sum(1)) and (h<=dur).all()
            rows.append(dict(**key,n=len(ev),hit=(h>0).sum(),hit25=(4*h>=dur).sum(),hit50=(2*h>=dur).sum(),
                             sum_cov=(h/dur).sum(),windows=k,seconds=5*k))
            if phase==0.5 and method in ['A0','A1','A3','UniformPhase']:
                for e,c in zip(ev.itertuples(),h/dur):
                    detail.append(dict(video_id=vid,query=q,event_id=e.event_id,start=e.start_time,end=e.end_time,
                                       k=k,method=method,coverage=c))
    per = pd.DataFrame(rows)
    historic = pd.read_csv(V2/'by_video.csv.gz')
    control = historic[historic.method.isin(BASE)].copy()
    control['method'] = control.method.map(BASE)
    control['k'] = (control.budget*120).round().astype(int)
    control['phase'] = 0.5
    allrows = pd.concat([per,control[per.columns]],ignore_index=True)
    metrics = summarize(allrows,KEY)
    assert (metrics.n==110).all() and (metrics.seconds==metrics.k*42*5).all()
    v2 = pd.read_csv(V2/'event_metrics.csv').query("method=='V2' and average=='micro'").sort_values('budget')
    a0 = metrics.query("method=='A0'").sort_values('k')
    assert np.allclose(v2[FIELDS],a0[FIELDS]) and a0.hit.tolist()==[41,58,80,102]
    uni = metrics.query("method=='UniformPhase' and phase==0.5").sort_values('k')
    assert np.allclose(uni[FIELDS],metrics.query("method=='Uniform'").sort_values('k')[FIELDS])
    metrics.to_csv(HERE/'metrics.csv',index=False)
    summarize(allrows,KEY+['query']).to_csv(HERE/'by_class.csv',index=False,na_rep='NA')
    att = pd.DataFrame(increments).groupby(['method','k','phase','stage'],as_index=False)[['windows','new_hit','added_cov_sum','added_overlap_ms']].sum()
    att['mean_coverage_increment'] = att.added_cov_sum/110
    att.to_csv(HERE/'attribution.csv',index=False)
    cols = ['hit','hit25','hit50','coverage']
    sweep = metrics[metrics.method.isin(['UniformPhase','A1','A2','A3','A4'])].groupby(['method','k'])[cols].agg(['mean','min','max'])
    sweep.columns = ['_'.join(c) for c in sweep.columns]
    sweep.to_csv(HERE/'phase_control.csv')
    dd = pd.DataFrame(detail).pivot(index=['video_id','query','event_id','start','end','k'],columns='method',values='coverage').reset_index()
    dd[(dd.A3==0)|(dd.A3<dd.A1)|(dd.A3<dd.UniformPhase)].to_csv(HERE/'failure_cases.csv',index=False)
    alloc = pd.read_csv(HERE/'allocation.csv.gz')
    overview = alloc.query("phase==0.5").groupby(['method','k']).agg(
        backbone=('backbone','sum'),global_windows=('global_windows','sum'),local=('local','sum'),
        fallback=('fallback','sum'),mean_H=('H_A','mean'),mean_run_s=('mean_run_s','mean'),
        mean_max_run_s=('max_run_s','mean'),dynamic_mean=('dynamic_dpp_count','mean'),
        dynamic_min=('dynamic_dpp_count','min'),dynamic_max=('dynamic_dpp_count','max'),mean_ms=('selection_ms','mean'))
    overview.to_csv(HERE/'allocation_summary.csv',na_rep='NA')
    fig,axes = plt.subplots(1,3,figsize=(11,3.6))
    primary = metrics.query("phase==0.5")
    for label in ['Uniform','A0','A1','A2','A3','A4','A5']:
        m = primary[primary.method==label].sort_values('k')
        for ax,y in zip(axes,['hit','hit50','coverage']):
            ax.plot(m.k/1.2,m[y],marker='.',label=label,linewidth=2 if label=='A3' else 1)
    for ax,title in zip(axes,['Events discovered (of 110)','Events at 50% coverage','Mean event coverage']):
        ax.set(xlabel='Budget (%)',title=title,xticks=[5,10,20,40])
    axes[-1].legend(fontsize=7,ncol=2)
    fig.tight_layout()
    fig.savefig(HERE/'stage_a.png',dpi=145)
    (HERE/'evaluation_runtime.json').write_text(json.dumps(dict(seconds=perf_counter()-tic,
        denominator=110,a0_reference_verified=True,uniform_reference_verified=True,
        annotations_sha256=ref['annotation_sha256']),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations',required=True,type=Path)
    main(parser.parse_args().annotations)
