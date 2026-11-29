"""Evaluate the frozen seven-video cohort from CSV only. Run from a fresh output directory."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES='running walking eating resting mounting mounting_acceptance following uncertain'.split()
METHODS=['B1','B2','B3','B5']
BUDGETS=[.05,.1,.2,.4]

def merged_length(intervals):
    total=end=0
    for a,b in sorted(intervals):
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total

def analyze(results, annotations, out):
    out.mkdir(parents=True,exist_ok=True)
    def read(name,folder=results):
        return pd.read_csv(folder/name)
    def save(rows,name):
        df=pd.DataFrame(rows)
        df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',na_rep='NA')
        return df
    prog=read('annotation_progress.csv',annotations).query("review_status=='已完成'")
    ids=list(prog.video_id)
    assert len(ids)==len(set(ids))==7
    # Freeze this cohort: refuse to silently apply these simplified masks to other data.
    for r in prog.itertuples():
        assert json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) and not json.loads(r.open_events)
    e=read('events.csv',annotations).query('video_id in @ids').copy()
    e['a']=(e.start_time*1000).round().astype(int)
    e['b']=(e.end_time*1000).round().astype(int)
    assert e.event_id.is_unique and not e.duplicated(['video_id','event_class','a','b']).any()
    assert ((e.a>=0)&(e.b<=600000)&(e.a<e.b)).all() and e.event_class.isin(CLASSES).all()
    assert all((e.video_id==r.video_id).sum()==r.event_count for r in prog.itertuples())
    w=read('september_window_scores.csv').query('video_id in @ids').sort_values(['video_id','start']).reset_index(drop=True)
    s=read('september_sampling_results.csv').query('video_id in @ids')
    for vid in ids:
        g=w[w.video_id==vid]
        assert g.valid.all() and np.array_equal(g.start,np.arange(0,600,5)) and np.array_equal(g.end,g.start+5)
    assert not w.duplicated(['video_id','window_id']).any()
    assert set(s.method)=={'B0',*METHODS} and not s.duplicated(['video_id','window_id','method','budget']).any()
    bound=s.merge(w[['video_id','window_id','start','end']],on=['video_id','window_id'],validate='many_to_one')
    assert len(bound)==len(s) and (bound.start_x==bound.start_y).all() and (bound.end_x==bound.end_y).all()
    valid_sec=(w.end-w.start).sum()
    stats=[]; flags=[]
    for level,groups in [('all',[('all',ids)]),('camera_prefix',[(k,[v for v in ids if v.startswith(k+'_')]) for k in sorted({v.split('_')[0] for v in ids})]),('video',[(v,[v]) for v in ids])]:
        for key,vids in groups:
            for cls in CLASSES:
                g=e[e.event_class.eq(cls)&e.video_id.isin(vids)]
                dur=(g.b-g.a)/1000
                union=sum(merged_length(zip(x.a,x.b)) for _,x in g.groupby('video_id'))/1000
                frac=union/(len(vids)*600)
                stats.append(dict(level=level,group=key,event_class=cls,event_count=len(g),video_count=len(vids),valid_seconds=len(vids)*600,cumulative_seconds=dur.sum(),union_seconds=union,time_fraction=frac,mean_seconds=dur.mean(),min_seconds=dur.min(),max_seconds=dur.max()))
                if level=='video':
                    if frac>=.9:flags.append(f'{key} · {cls}：同类并集 {union:.3f} 秒（{frac:.1%}），请确认场景级持续边界。')
                    if dur.sum()>union+.0001:flags.append(f'{key} · {cls}：同类事件存在部分重叠，累计 {dur.sum():.3f} 秒，并集 {union:.3f} 秒。')
    stats=save(stats,'annotation_statistics')
    detail=[]; summary=[]; missed=[]
    # Millisecond intersections. Different events may overlap; each has its own matrix row.
    intersect=np.maximum(0,np.minimum(e.b.to_numpy()[:,None],(1000*w.end.to_numpy()).astype(int))-np.maximum(e.a.to_numpy()[:,None],(1000*w.start.to_numpy()).astype(int)))
    intersect*=e.video_id.to_numpy()[:,None]==w.video_id.to_numpy()
    duration=(e.b-e.a).to_numpy()
    assert np.array_equal(intersect.sum(axis=1),duration)
    idx=pd.MultiIndex.from_frame(w[['video_id','window_id']])
    masks={}
    for budget,method in [(1,'B0')]+[(b,m) for b in BUDGETS for m in METHODS]:
        selected=s[(s.method==method)&(s.budget==budget)]
        mask=idx.isin(pd.MultiIndex.from_frame(selected[['video_id','window_id']]))
        assert len(selected)==mask.sum() and all(selected.groupby('video_id').size().reindex(ids)==int(budget*120))
        mat=intersect[:,mask]
        hits=mat.sum(axis=1)
        masks[budget,method]=hits
        for cls in ['all_confirmed']+CLASSES:
            target=(e.event_class.ne('uncertain') if cls=='all_confirmed' else e.event_class.eq(cls)).to_numpy()
            n=int(target.sum())
            h=hits[target]; d=duration[target]
            hn=[int((h>0).sum()),int((4*h>=d).sum()),int((2*h>=d).sum())]
            positive=int((mat[target]>0).any(axis=0).sum())
            summary.append(dict(method=method,budget=budget,event_class=cls,reference=method=='B0',annotated_events=n,evaluable_events=n,hit_any=hn[0],hit_25=hn[1],hit_50=hn[2],recall_any=hn[0]/n if n else None,recall_25=hn[1]/n if n else None,recall_50=hn[2]/n if n else None,mean_event_coverage=np.mean(h/d) if n else None,positive_windows=positive,selected_windows=int(mask.sum()),window_precision=positive/mask.sum(),selected_seconds=5*mask.sum(),effective_seconds=valid_sec,actual_budget=5*mask.sum()/valid_sec))
        for i,r in enumerate(e.itertuples()):
            detail.append(dict(video_id=r.video_id,event_id=r.event_id,event_class=r.event_class,start_time=r.start_time,end_time=r.end_time,method=method,budget=budget,evaluable_seconds=duration[i]/1000,covered_seconds=hits[i]/1000,coverage=hits[i]/duration[i],hit_any=hits[i]>0,hit_25=4*hits[i]>=duration[i],hit_50=2*hits[i]>=duration[i]))
    for b in BUDGETS:
        for i,r in enumerate(e.itertuples()):
            if r.event_class=='uncertain' or any(masks[b,m][i]>0 for m in METHODS[1:]):continue
            weights=intersect[i]
            record=dict(budget=b,video_id=r.video_id,event_id=r.event_id,event_class=r.event_class,start_time=r.start_time,end_time=r.end_time,duration_sec=duration[i]/1000,overlap_windows=int((weights>0).sum()),B0_hit=True)
            for m in METHODS:record[m+'_hit']=bool(masks[b,m][i])
            for score in ['global_score','local_topk','global_norm','local_norm','fusion_score']:
                record[score]=np.average(w[score],weights=weights)
            missed.append(record)
    sums=pd.DataFrame(summary)
    overall=save(sums[sums.event_class=='all_confirmed'],'event_recall_by_budget')
    by=save(sums[sums.event_class!='all_confirmed'],'event_recall_by_class')
    save(detail,'event_coverage_results')
    miss=save(missed,'missed_events')
    extra=e[e.event_class=='uncertain']
    flags.extend(f'{r.video_id} · {r.event_id}：uncertain {r.start_time:.3f}–{r.end_time:.3f} 秒，单列。' for r in extra.itertuples())
    quality=['# 人工标注质量核查','7/14 条已完成，合计 4,200 秒；各条从 0 至 600 秒完整审核且 120 个窗口均有效。未纳入 D15。四个文件名前缀为 D01、D02、D03、D07。其余录像全部排除。',f'共 {len(e)} 条场景级事件区间，其中 {len(extra)} 条类别不确定。进度表计数与事件表一致。不可判读区间、未结束事件、重复事件编号、同类同区间重复、负值、逆序和越界时间均为零。各类累计时长、并集占比、均值和极值，以及按前缀和录像的分布见 annotation_statistics.csv。跨类重叠允许，占比之和可超过 100%。','## 供人工核查','以下保留原始边界，长事件也可能是真实的场景级持续行为。']+['- '+x for x in flags]
    (out/'annotation_quality_report.md').write_text('\n\n'.join(quality)+'\n',encoding='utf8')
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    def finish(name):
        plt.tight_layout();plt.savefig(figures/(name+'.png'),dpi=145);plt.close()
    counts=stats[stats.level=='all'].set_index('event_class').event_count
    ax=counts.plot.barh(color='#28766e',figsize=(7,4));ax.bar_label(ax.containers[0]);ax.set(xlabel='Scene-level event intervals',ylabel='');finish('class_counts')
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
    for ax,k,title in zip(axes,['recall_any','recall_25','recall_50'],['Any overlap','Coverage ≥25%','Coverage ≥50%']):
        for m in METHODS:
            g=overall[overall.method==m]; ax.plot(g.budget*100,g[k],'o-',label=m)
        ax.set(title=title,xlabel='Budget (%)',xticks=[5,10,20,40],ylim=(-.02,1.02))
    axes[0].set_ylabel('Event recall');axes[-1].legend();finish('recall_curves')
    g=by[(by.budget==.1)&(by.evaluable_events>0)&(by.event_class!='uncertain')]
    ax=g.pivot(index='event_class',columns='method',values='recall_any').plot.barh(figsize=(7,5));ax.set(xlabel='Event recall (any overlap, 10% budget)',ylabel='',xlim=(0,1.12));finish('class_comparison')
    tab=miss.groupby(['budget','event_class']).size().unstack(fill_value=0).reindex(BUDGETS,fill_value=0)
    tab.index=[f'{b:.0%}' for b in tab.index];ax=tab.plot.bar(stacked=True,rot=0,figsize=(7,4));ax.set(ylabel='Confirmed events missed by B2, B3 and B5',xlabel='Budget');finish('common_misses')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('results','annotations','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();analyze(a.results,a.annotations,a.out)
