"""Independent budget/interval checks, global-vs-local event attribution and presentation figures."""
import argparse,json,time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from select_windows import HERE,save
from evaluate import aggregate
def main(ann):
    t=time.perf_counter()
    r=lambda name:pd.read_csv(HERE/name)
    s=r('selected_windows.csv.gz');a=r('budget_allocations.csv');den=r('sampling_density.csv.gz')
    keys=['video_id','query','method','seed','budget']
    for row in a.itertuples():
        spans=json.loads(row.intervals)
        assert all(x<y for x,y in spans) and sum(y-x for x,y in spans)==600*row.budget
        assert row.kg+row.kl==round(row.budget*120)
    for _,g in den.groupby(['video_id','query','budget','method']):
        assert g.capacity.sum()==120 and g.final.sum()==round(g.budget.iloc[0]*120)
        assert (g['final']<=g.capacity).all() and (g.explore<=g['final']).all()
    assert not s.duplicated(keys+['window_id']).any()
    ev=pd.read_csv(ann/'events.csv')
    ref=r('by_video.csv.gz')
    rows=[]
    for (vid,q,b),g in s[s.method=='V2'].groupby(['video_id','query','budget']):
        event=ev[(ev.video_id==vid)&(ev.event_class==q)]
        def hits(ids):
            left=np.rint(event.start_time.to_numpy()*1000).astype(int)[:,None]
            right=np.rint(event.end_time.to_numpy()*1000).astype(int)[:,None]
            return (np.maximum(left,ids*5000)<np.minimum(right,(ids+1)*5000)).any(axis=1)
        k=len(g);u=hits(np.floor((np.arange(k)+.5)*120/k).astype(int))
        explore=hits(g[g.phase=='uniform'].window_id.to_numpy())
        full=hits(g.window_id.to_numpy())
        actual=ref[(ref.video_id==vid)&(ref['query']==q)&(ref.method=='V2')&(ref.budget==b)].iloc[0]
        assert actual.hit==full.sum()
        rows.append(dict(video_id=vid,query=q,budget=b,uniform_hits=u.sum(),explore_hits=explore.sum(),V2_hits=full.sum(),new_from_local=(full&~explore).sum(),V2_only=(full&~u).sum(),uniform_only=(~full&u).sum()))
    save(rows,'exploration_attribution.csv')
    save(aggregate(ref,['method','seed','budget','video_id']),'video_summary.csv.gz')
    m=r('event_metrics.csv').query("average=='micro'")
    p=HERE/'figures';p.mkdir(exist_ok=True)
    def finish(name):
        plt.tight_layout();plt.savefig(p/(name+'.png'),dpi=145);plt.close()
    for names,metric in [(['B1','V1','V2','HalfFull','HalfFacility','ResidualCRITIC'],'recall'),(['B1','V1','V2','HalfFull','HalfFacility','ResidualCRITIC'],'r50')]:
        z=m[m.method.isin(names)].pivot_table(index='budget',columns='method',values=metric)
        ax=z.plot(marker='o',figsize=(6.7,3.8));ax.set(xlabel='Budget per query',ylabel='Micro recall' if metric=='recall' else 'Recall at 50% event coverage');finish(metric)
    z=a[a.method=='V2'].groupby('budget')[['kg','kl']].sum()
    z.div(z.sum(axis=1),axis=0).rename(columns={'kg':'Uniform exploration','kl':'Local selection'}).plot.bar(stacked=True,color=['#406b85','#db8935'],rot=0)
    plt.ylabel('Share of selected windows');plt.xlabel('Budget per query');finish('allocation')
    z=r('feature_redundancy.csv')
    ax=z.pivot(index='video_id',columns='budget',values='topk_iou').plot.barh(figsize=(7,4))
    ax.set(xlabel='Global vs local top-k temporal IoU',ylabel='');finish('redundancy')
    z=r('by_class.csv')
    ax=z[(z.budget==.1)&z.method.isin(['V1','V2','B1','ResidualCRITIC'])].pivot_table(index='query',columns='method',values='recall').plot.barh(figsize=(6,4))
    ax.set(xlabel='Event recall at 10% budget',ylabel='');finish('class_recall')
    log=json.loads((HERE/'runtime.json').read_text());log['independent_checks_and_plots_s']=time.perf_counter()-t
    (HERE/'runtime.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,required=True)
    main(p.parse_args().annotations)
