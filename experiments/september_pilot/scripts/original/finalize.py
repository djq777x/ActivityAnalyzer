from pathlib import Path
import json
import pandas as pd
o=Path('outputs')
w=pd.read_csv(o/'september_window_scores.csv')
c=pd.read_csv(o/'september_sampling_results.csv')
cost=json.loads((o/'experiment_log.json').read_text(encoding='utf8'))
s=pd.read_csv(o/'september_pilot_selection.csv')
group=c[c.method.ne('B0')].copy()
group['minute_bin']=group.start.floordiv(60).astype(int)
dist=group.groupby(['video_id','camera_prefix','recording_date','method','budget','minute_bin']).size().rename('windows').reset_index()
dist.to_csv(o/'september_sampling_time_distribution.csv',encoding='utf-8-sig',index=False)
lines=['','## 运行与审核说明','在 C 盘工作区部署源码，未修改六月配置。Python 3.11.7 虚拟环境复用系统包，PyAV 17.1.0 与六月锁定版本相同。三个针对禁用方法、融合输入和时间区间合并的原项目测试通过；含光流的整套测试未运行。没有转码、候选视频或审核帧导出。初次核查于 275 秒安全停止，随后关闭内置审核行生成并从头计时。',f'元数据共有 338 条。选择表包含 {len(s)} 个互异视频，横跨 {s.recording_date.nunique()} 个日期。七个前缀分别有早晚样本，D13 两条来自同一天。每条取开头 600 秒。选择时优先整条录像与计划时段相交，实际密度、个体身份与遮挡待人工审核。',f'当前完整运行共记录 {sum(r["decode_event_count"] for r in cost["runs"])} 条解码/时间轴事件。实际解码 {sum(r["frame_counts"]["decoded_frames"] for r in cost["runs"]):,} 帧，采样 {sum(r["frame_counts"]["sampled_frames"] for r in cost["runs"]):,} 帧。','', '完整时间轴审核使用 full_range_annotation_review.csv，完成审核并确定事件边界后填写 event_annotation_template.csv。candidate_window_review.csv 在全时间轴上列出策略命中情况，空白 policy 表示所有有限预算策略均未选中。september_sampling_time_distribution.csv 按原始视频相对分钟统计选中窗数，未出现的组合计零。','']
ov=pd.read_csv(o/'september_method_overlap.csv')
q=ov[ov.budget.eq(.1)].groupby(['method_a','method_b']).temporal_iou.mean()
lines+=[f'在 10% 预算下，Global 与 Local 的平均时间 IoU 为 {q["B2","B3"]:.3f}，Uniform 与 Fusion 为 {q["B1","B5"]:.3f}。三种运动策略的共同候选适合检查明显活动；优先复核策略分歧和均未入选区域，有助于区分运动信号互补与共同漏检。以上数据无法判断哪种策略真实事件召回更高。']
p=o/'experiment_summary.md'
txt=p.read_text(encoding='utf8').split('## 运行与审核说明')[0].rstrip()
import re
txt=re.sub(r'(?m)^((?:budget |method |camera_prefix |recording_date |method_a |B[1235] |D\d\d |2026-| {4,})[^\n]*(?:\n(?:budget |method |camera_prefix |recording_date |method_a |B[1235] |D\d\d |2026-| {4,})[^\n]*)*)',lambda m:'```text\n'+m[0]+'\n```',txt)
p.write_text(txt+'\n'+'\n\n'.join(lines),encoding='utf8')
