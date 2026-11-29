from pathlib import Path
import json,shutil
import pandas as pd
o=Path('outputs')
s=pd.read_csv(o/'september_pilot_selection.csv')
runs=[]; tables={}
for p in sorted(Path('work/runs').glob('*/summary.json')):
    j=json.loads(p.read_text(encoding='utf8'))
    rec=s.loc[s.full_path.eq(j['video'])].iloc[0]
    runs.append(dict(video_id=rec.video_id,**j))
    for name in ['activity_windows','candidate_windows','strategy_comparison','strategy_overlaps']:
        frame=pd.read_csv(p.parent/(name+'.csv'))
        frame=frame.assign(video_id=rec.video_id,camera_prefix=rec.camera_prefix,recording_date=rec.recording_date,full_path=rec.full_path)
        tables.setdefault(name,[]).append(frame)
def save(df,name):
    df.to_csv(o/(name+'.csv'),index=False,encoding='utf-8-sig')
def report(name,txt):
    (o/name).write_text(txt,encoding='utf8')
done={k:pd.concat(v,ignore_index=True) for k,v in tables.items()}
if done:
    w=done['activity_windows']
    a=done['candidate_windows']
    c=done['strategy_comparison']
    ov=done['strategy_overlaps']
    assert not a.method.eq('B4').any() and w.flow_mean.isna().all() and w.flow_norm.isna().all()
    assert c.selected_duration.le(c.target_duration+1e-7).all()
    assert (w.loc[w.valid,'fusion_score']-(w.global_norm+w.local_norm)[w.valid]/2).abs().max()<1e-6
    save(w.drop(columns=[i for i in w if i.startswith('flow_')]),'september_window_scores')
    save(a,'september_sampling_results')
    save(c,'september_method_comparison')
    save(ov,'september_method_overlap')
    memberships=a[a.method.ne('B0')].copy()
    memberships['policy']=memberships.method+'@'+memberships.budget.map('{:.0%}'.format)
    review=w[['video_id','camera_prefix','recording_date','full_path','window_id','start','end','valid']].merge(memberships.groupby(['video_id','window_id']).policy.agg(','.join).reset_index(),how='left')
    review['manual_notes']=''
    save(review,'candidate_window_review')
meta=pd.read_csv(Path.home()/'Desktop/September_video_metadata.csv')
space=shutil.disk_usage('C:/').free
size=sum(f.stat().st_size for r in runs for f in (Path('work/runs')/r['experiment_id']).rglob('*') if f.is_file())
elapsed=sum(r['runtime']['total_wall'] for r in runs)
seconds=sum(r['analysis_seconds'] for r in runs)
log=dict(optical_flow=False,source_tree='ab9d0b569ae1c2cbf111ae307181837d5ae4da26',disk_free_before_bytes=24291631104,disk_free_at_report_bytes=space,completed=len(runs),stopped_setup_runs=1,failed_runs=len(list(Path('work/runs').glob('*/logs/error.txt'))),run_output_bytes=size,runs=runs)
report('experiment_log.json',json.dumps(log,ensure_ascii=False,indent=2))
if runs:
    b=elapsed/seconds
    lines=['# 九月羊场运动采样实验','全程不使用光流。B0 为完整有效时间参考。以下数字仅计有完整 summary 的运行。','',f'完成 {len(runs)}/14 段，共 {seconds/60:g} 分钟，{len(w)} 个窗口，其中 {int(w.valid.sum())} 个有效。实测总墙钟时间 {elapsed:.1f} 秒，每分钟录像 {60*b:.2f} 秒。','', '|录像|解码帧|采样帧|有效秒|窗口|耗时秒|峰值内存 MiB|','|---|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        fc=r['frame_counts']
        lines.append(f"|{r['video_id']}|{fc['decoded_frames']}|{fc['sampled_frames']}|{r['valid_seconds']}|{r['windows']}|{r['runtime']['total_wall']:.1f}|{r['peak_parent_rss_mb']:.1f}|")
    lines+=['','## 采样结果','以下为每段同预算下选中时间的交并比，跨录像取算术平均。',ov.pivot_table(index=['method_a','method_b'],columns='budget',values='temporal_iou').round(3).to_string(),'','10% 预算下，按前缀统计三种运动策略选中窗口的平均起始秒。较早的均值也可能来自分位截断后同分优先选早窗。',a[a.budget.eq(.1)].pivot_table(index='camera_prefix',columns='method',values='start').round(1).to_string(),'','按录像日期统计同一指标。日期和前缀没有完全交叉，差异不能单独归因于日期。',a[a.budget.eq(.1)].pivot_table(index='recording_date',columns='method',values='start').round(1).to_string(),'','Global 统计亮度补偿后的全图运动像素占比。Local 取 8×8 网格中最活跃三格的平均，局部噪声也可得到高分。Fusion 使用六月等权重平均两项归一化得分。上述差异支持针对不同时间段审核，发现真实事件的能力仍需人工验证。','',f'实验前 C 盘 {24291631104/2**30:.2f} GiB，汇总时 {space/2**30:.2f} GiB。每个完整运行目录平均 {size/len(runs)/2**20:.2f} MiB。模块计时和解码事件数量见 experiment_log.json。初次配置核查中主动停止一次，未计入耗时。']
    if len(runs)==14:
        lines+=['','## 扩展测算',f'同机串行，按当前实测速率线性外推，10 小时约 {10*b:.2f} 计算小时，17 小时约 {17*b:.2f} 小时。338 条元数据合计 {meta.duration_sec.sum()/3600:.2f} 录像小时，对应约 {meta.duration_sec.sum()/3600*b:.2f} 计算小时。长视频的窗口日志写入成本可能非线性。',f'若每条仍取 10 分钟，40–50 条约需 {40*elapsed/14/3600:.2f}–{50*elapsed/14/3600:.2f} 小时。逐视频运行目录约 {40*size/14/2**20:.0f}–{50*size/14/2**20:.0f} MiB，另预留汇总表空间。先对这 140 分钟完成全范围事件标注，再根据事件频次按前缀、日期与时段分层扩样。']
    report('experiment_summary.md','\n\n'.join(lines[:4])+'\n'+'\n'.join(lines[4:]))
