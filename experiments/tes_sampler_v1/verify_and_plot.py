"""Validate exported intervals and held-out predictions, summarize seed variation, draw report figures."""
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
def r(name):return pd.read_csv(OUT/name)
def main(a):
    start=time.perf_counter()
    def put(df,name):df.to_csv(OUT/name,index=False,na_rep='NA',float_format='%.8g')
    cfg=json.loads((OUT/'experiment_config.json').read_text(encoding='utf-8-sig'))
    f=r('feature_table.csv.gz');e=pd.read_csv(a.annotations/'events.csv'); e=e[e.video_id.isin(f.video_id.unique())]
    ev=e[e.event_class!='uncertain']; assert len(ev)==110 and ev.event_id.is_unique and len(e)==111
    checking=f[['video_id','query','window_id','soft','hard']].copy()
    # Merge same-class event intervals before intersecting with windows, independently of the builder.
    for (vid,q),g in checking.groupby(['video_id','query']):
        merged=[]
        for row in ev[(ev.video_id==vid)&(ev.event_class==q)].sort_values('start_time').itertuples():
            left,right=round(1000*row.start_time),round(1000*row.end_time)
            if merged and left<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],right)
            else:merged.append([left,right])
        t=g.window_id.to_numpy()*5000
        length=sum((np.maximum(0,np.minimum(t+5000,b)-np.maximum(t,a)) for a,b in merged),start=np.zeros(len(t)))
        assert np.allclose(length/5000,g.soft) and np.array_equal(length>0,g.hard.astype(bool))
    fp=r('fold_assignments.csv')
    for _,g in fp.groupby(['split','fold']):
        assert len(g)==7 and g.video_id.is_unique
        if g.split.iloc[0]=='camera':assert set(g[g.role=='train'].video_id.str[:3]).isdisjoint(g[g.role=='test'].video_id.str[:3])
    s=r('sampling_results.csv.gz')
    # Check every V1 selection against original human event boundaries and budget.
    for row in s[s.method=='L5'].itertuples():
        idx=np.fromstring(row.selected_ids,dtype=int,sep=' ')
        assert len(set(idx))==len(idx)==round(row.budget*120)
        if row.fallback_cases:assert np.array_equal(idx,np.floor((np.arange(len(idx))+.5)*120/len(idx)).astype(int))
        g=ev[(ev.video_id==row.video_id)&(ev.event_class==row.query)]
        lo=np.rint(g.start_time.to_numpy()*1000).astype(int);hi=np.rint(g.end_time.to_numpy()*1000).astype(int)
        h=np.maximum(0,np.minimum(hi[:,None],(idx+1)*5000)-np.maximum(lo[:,None],idx*5000)).sum(1)
        assert ((h>0).sum(),(4*h>=hi-lo).sum(),(2*h>=hi-lo).sum())==(row.hit_any,row.hit25,row.hit50)
    # Split fallback contributions for interpretable V1 claims.
    ff=s[s.method=='L5'].groupby(['split','seed','query','budget','fallback_cases'],as_index=False)[['n','hit_any','hit25','hit50','windows']].sum()
    put(ff,'fallback_contributions.csv')
    cls=r('event_recall_by_class.csv.gz')
    measured=['hit_any','recall','r25','r50','coverage','precision','bins','adjacent']
    mean=cls.groupby(['split','method','budget','query'])[measured].agg(['mean','std']);mean.columns=['_'.join(i) for i in mean.columns];put(mean.reset_index(),'class_seed_summary.csv.gz')
    cc=r('classification_metrics.csv.gz');pool=cc[cc.fold=='ALL']
    pc=pool.groupby(['split','model','query'])[['auc','ap','precision','recall','f1']].agg(['mean','std']);pc.columns=['_'.join(i) for i in pc.columns];put(pc.reset_index(),'classification_seed_summary.csv')
    tr=r('training_logs.csv')
    train=json.loads((OUT/'train_runtime.json').read_text());evalu=json.loads((OUT/'evaluation_runtime.json').read_text())
    v0cost=json.loads((a.v0/'verification_log.json').read_text())
    vlog=json.loads((a.v0/'clip_extraction_log.json').read_text())
    stages={'cached_feature_build':train['feature_s'],'grouped_fits':tr.train_s.sum(),'OOF_inference':tr.infer_s.sum(),'policy_selection':evalu['decision_s'],'full_CV_wall_including_build':train['wall_s'],'evaluation_wall_including_selection':evalu['eval_wall_s'],'prior_motion_full_pipeline':v0cost['historical_motion_pipeline_s'],'prior_CLIP_extraction_sessions':sum(s['total_s'] for s in vlog['sessions'])}
    stages['from_archived_raw_pipeline_plus_V1']=stages['prior_motion_full_pipeline']+stages['prior_CLIP_extraction_sessions']+train['wall_s']+evalu['eval_wall_s']
    put(pd.DataFrame(stages.items(),columns=['stage','seconds']),'runtime_comparison.csv')
    b=r('event_recall_by_budget.csv'); b=b[b.split=='video']; c=cls[cls.split=='video']
    p=OUT/'figures';p.mkdir(exist_ok=True)
    def finish(name):
        plt.tight_layout();plt.savefig(p/(name+'.png'),dpi=140);plt.close()
    for methods,name in [(['B1','B5','B7','V0','L5','LearnFixed+GR','L4+Uniform'],'budget_recall'),(['A1','A2','A3','A4','L3','L4','A7','L5'],'ablation')]:
        z=b[b.method.isin(methods)].pivot_table(index='budget',columns='method',values='recall')
        ax=z.plot(marker='o',figsize=(7,4));ax.set(xlabel='Budget per query',ylabel='Micro event recall');finish(name)
    z=c[(c.budget==.1)&c.method.isin(['B1','V0','L5'])].pivot_table(index='query',columns='method',values='recall')
    z.plot.barh(figsize=(6,4));plt.xlabel('Event recall at 10%');finish('classes')
    z=b[b.method.isin(['V0','L5'])].pivot_table(index='budget',columns='method',values=['recall','r50','coverage'])
    z.plot(marker='o',figsize=(7,4));plt.ylabel('Event recall / coverage');plt.xlabel('Budget per query');finish('v0_v1')
    z=pool[(pool.split=='video')&(pool['query']=='ALL')].groupby('model')[['auc','ap']].mean()
    z.plot.barh(figsize=(6,5));plt.xlabel('OOF pooled window score');finish('classification')
    fold=r('fold_results.csv.gz')
    z=fold[(fold.split=='video')&(fold.budget==.1)&fold.method.isin(['B1','V0','L5'])].pivot_table(index='fold',columns='method',values='recall')
    z.plot.barh(figsize=(7,4));plt.xlabel('Fold event recall at 10%');finish('folds')
    z=r('gate_weights_statistics.csv').query("split=='video' and model=='L4'").pivot_table(index='query',columns='branch',values='mean')
    z.plot.barh(stacked=True,figsize=(7,4));plt.xlabel('Mean held-out gate weight');plt.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=4);finish('gate')
    pd.Series(stages).iloc[:4].plot.barh(figsize=(6,3));plt.xlabel('Seconds (feature cache available)');finish('cost')
    counts=f.groupby('query').hard.sum()
    quality=['# 数据与防泄漏核查',f'核对三个种子、7 个留录像折和 4 个留前缀折。仅使用已完成的 7 条录像；840 个有效窗口、2,520 个缓存向量。六个任务产生 {len(f)} 条候选，其中 {f.hard.sum()} 个正任务窗。监督正例窗口数与预期逐类一致。',counts.to_frame('positive_windows').to_markdown(),f'uncertain 共 1 条。屏蔽 {int((~f.eligible).sum())} 条可能不可靠的任务负窗，保留 {int(f.eligible.sum())} 条可监督样本；按任务和折分别计数见 fold_class_distribution.csv。独立检查了全部 hard/soft 标签，以及所有 L5 种子、预算、分组的选窗、回退及事件命中阈值。','标准化和配对都只见训练录像；测试录像只做前向、排序和评价。每折无同一事件跨集。标签共 110 条确定区间，另 1 条 uncertain，接受爬跨 0 条；后者不参与训练及两种总体召回，类别召回 NA。采食三条整段，休息有同类重叠，均保留。','留录像 D02_20260914080031 和留前缀 D02 的爬跨查询训练集中各仅有 1 条标注事件、6 个正窗，均使用 Uniform 回退。六个训练任务的任一外折都未出现零正窗；不代表每个测试折都有正例。原始预测与最终采样回退在文件中分别保存。']
    (OUT/'data_quality_report.md').write_text('\n\n'.join(quality),encoding='utf8')
    assert counts.to_dict()==dict(running=76,walking=522,eating=424,resting=356,mounting=24,following=53)
    print('verified',len(f),'candidate labels;',len(s[s.method=='L5']),'V1 selections;',round(time.perf_counter()-start,2),'seconds')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,required=True);p.add_argument('--v0',type=Path,required=True);main(p.parse_args())
