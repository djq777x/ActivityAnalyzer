"""从已验收的三次真实实验汇总阶段报告，绝不填造缺失实验。"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.validate_outputs import validate
ROOT=Path(__file__).resolve().parents[1]
RUNS={'60秒':ROOT/'outputs/real60/20261128_212645_d7abca62','10分钟':ROOT/'outputs/real600/20261128_212752_3bfd3e3b','完整录像':ROOT/'outputs/full/20261128_213342_fd726f88'}

def table(df):
 def val(x):
  if isinstance(x,float):return ('%.5f'%x).rstrip('0').rstrip('.')
  return str(x).replace('|','/').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])
def union_duration(intervals):
 merged=[]
 for start,end in sorted(intervals):
  if merged and start<=merged[-1][1]+1e-7:merged[-1][1]=max(merged[-1][1],end)
  else:merged.append([start,end])
 return sum(e-s for s,e in merged)

def main():
 summaries={}; overview=[]; analysis={};cost=[];clipstats=[]
 for label,d in RUNS.items():
  assert json.loads((d/'progress.json').read_text(encoding='utf-8'))['state']=='complete'
  receipt=validate(d);(d/'validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
  s=json.loads((d/'summary.json').read_text(encoding='utf-8'));summaries[label]=s
  hv=json.loads((d/'heatmap_verification.json').read_text(encoding='utf-8'));assert hv['verified']
  w=pd.read_csv(d/'activity_windows.csv');c=pd.read_csv(d/'candidate_windows.csv');r=pd.read_csv(d/'review_candidates.csv')
  overview.append({'实验':label,'视频秒数':s['analysis_seconds'],'有效窗口':int(w.valid.sum()),'总窗口':len(w),'解码帧':s['frame_counts']['decoded_frames'],'采样帧':s['frame_counts']['sampled_frames'],'帧对':s['frame_counts']['analyzed_frame_pairs'],'流水线耗时秒':s['runtime']['total_wall'],'热力图核验秒':hv['seconds'],'峰值内存MiB':s['peak_parent_rss_mb'],'B类窗口':s['global_low_local_high_window_count'],'审核记录':len(r)})
  cost.append({'实验':label,**{k:s['runtime'].get(k,0) for k in ['decode','preprocess','global_difference','local_grid','optical_flow','normalization_fusion','candidate_selection','clip_export','visualization']}})
  unique=r.drop_duplicates('clip_path');clipstats.append({'实验':label,'审核引用条数':len(r),'唯一片段数':len(unique),'引用时长之和秒':(r.actual_end-r.actual_start).sum(),'唯一文件时长之和秒':(unique.actual_end-unique.actual_start).sum(),'源时间轴合并导出覆盖秒':union_duration(zip(unique.actual_start,unique.actual_end))})
  valid=w[w.valid.astype(bool)];grids=np.array([json.loads(x) for x in valid.grid_scores]);k=3
  concentration=np.sort(grids,axis=1)[:,-k:].sum(axis=1)/np.maximum(grids.sum(axis=1),1e-12)
  ratio=valid.local_topk/valid.global_score.replace(0,np.nan)
  correlations=valid[['global_score','local_topk','flow_mean']].corr().to_dict()
  analysis[label]={'score_correlations':correlations,'top3_mean_grid_concentration_median':float(np.median(concentration)),'local_topk_to_global_ratio_median':float(ratio.median()),'B_window_count':int(valid.global_low_local_high.sum()),'review_category_counts':{kind:int((r.category==kind).sum()) for kind in ['A','B','C','D','E','RANDOM']}}
  (d/'exploratory_analysis.json').write_text(json.dumps(analysis[label],ensure_ascii=False,indent=2),encoding='utf-8')
 full=RUNS['完整录像'];w=pd.read_csv(full/'activity_windows.csv');r=pd.read_csv(full/'review_candidates.csv');comp=pd.read_csv(full/'strategy_comparison.csv');overlap=pd.read_csv(full/'strategy_overlaps.csv');s=summaries['完整录像']
 compare=comp[['method','budget','window_count','merged_interval_count','selected_duration','coverage_ratio']].copy()
 b=w.loc[w.global_low_local_high.astype(bool),['window_id','start','end','global_score','local_topk','flow_mean','global_norm','local_norm']]
 cases=r.loc[r.category.isin(['B','C','E']),['category','candidate_id','start','end','global_score','local_topk','flow_mean']].head(12)
 ov=overlap.loc[(overlap.method_a=='B2')&(overlap.method_b.isin(['B3','B4','B5']))]
 counts=pd.DataFrame([{'实验':k,**v['review_category_counts']} for k,v in analysis.items()])
 corr=analysis['完整录像']['score_correlations']['global_score']['local_topk'];concentration=analysis['完整录像']['top3_mean_grid_concentration_median']
 lines=['# ActivityAnalyzer 阶段性真实实验报告','', '日期：2026-11-28（Asia/Shanghai）。项目为纯 Python 命令行，已取消全部界面。','', '## 数据来源与实验定位','原始录像：E:\\djq\\JIANKONG\\D01_20260625201121.mp4。目录共8个六月D01原始视频，本次选最长文件。视频流时长2779.057秒（46分19.057秒），2560×1440，标称25 FPS，HEVC；扩展名为mp4，实际MPEG-PS封装。原视频只读，三次验收均核对大小与mtime未变化。','用户说明六月数据曾用于RT-DETR和RA-TMFNet训练。本次仅作原型验证和探索性基线，不构成最终论文独立测试结果；九月8机位资料尚未用于任何实验。','', '## 已完成的验证','27项自动测试通过，另5个子用例通过；包含运动/照度/ROI/光流、分位阈值并列、硬预算、完整时间轴随机抽样、暂停、正常停止、硬终止及恢复一致性。另实际验证该MPEG-PS源在299.8秒续读获得299.827、300.027、300.227秒采样，未跳过请求时刻。','合成数据只用于工程正确性验证，保存在单独目录，未混入下列表格。60秒、10分钟及整段按此顺序运行，均完成独立输出验收。',table(pd.DataFrame(overview)),'','解码帧数包含解码器预读/预滚；采样帧数包含首个预热帧；实际统计帧对独立记录。无整视频图像加载或预导出。','', '## 方法、参数及公平性','统一使用640×360等比边界、5 FPS、8×8网格、5秒窗口、Top-K=3、运动像素阈值15、种子42、全图ROI。Farneback独立计算。融合权重全局/局部各0.5。每种方法使用相同有效时间范围与不可分析窗口掩码。','原始评分独立以q05/q95缩放，常量退化处理与低q30/高q75规则见各实验config.json和normalization_thresholds.json。B类必须同时全局低和局部高；没有为获得正例放宽阈值。归一化使用完整分析范围，是离线描述性基线，不能当作无未来信息的在线推断。','B0有效全视频仅作参考；B1等间隔窗口，B2全局，B3局部Top-K，B4全局平均光流，B5融合。排序基于归一化分数，同分按较早窗口优先；q95截断会产生顶部同分，这一取舍可能影响极低预算的候选边界，后续应比较原始评分排序与稳健缩放排序。按合并去重时长严格限制预算，尾窗按实际长度计费，离散窗口不硬凑。','', '## 实测计算成本（秒）',table(pd.DataFrame(cost)),'','各方法列为共享解码、预处理之后的增量计算时间；总耗时另包含日志和导出。父进程CPU时间及内存抽样值在summary.json。完整运行期间进行过少量已完成实验的图像核验，因此这些墙钟耗时不是隔离硬件性能基准。一次本机测量可描述开销，不能替代多次重复计时及置信区间。B5仅归一化/加权计算，并非训练算法。','', '## 完整录像预算与候选分布',table(compare),'','window_count为原始5秒窗口数（尾窗可能不足5秒）；merged_interval_count为相邻窗口合并后的片段数。覆盖比例由实际选中时长/有效时长得到，全部验收未超预算。60秒5%预算3秒小于单个5秒窗口，因此该条件选中0个窗口；这是离散预算结果。','', '## 方法差异',table(ov),'',f'完整录像全局与局部Top-K的Pearson相关系数为{corr:.6f}。窗口平均网格中Top-3运动质量占总网格运动质量的中位数为{concentration:.4f}。这仅描述运动特征空间集中程度，不能解释为少数羊只数量。','全图等面积网格下，全局运动像素比例等于全部64个网格比例的均值；若运动集中于Top-3网格，局部Top-3与全局评分可能近似成固定倍数。因此局部分数原始值更大不代表检出能力提高，需要独立排序、预算差异及人工审核共同验证。','', '## 审核候选与重点B类',table(counts),'',f'完整录像严格B类窗口实际数量为{len(b)}。不足20时不重复填充。',table(b.head(20)) if len(b) else '本配置和此录像未产生严格B类正例，不能据此宣称已经在真实数据上证明“全局遗漏少数个体运动”，也不能推断其他机位不存在此现象。','', '可审核的分歧或相对差异案例：',table(cases) if len(cases) else '没有符合条件的案例。','候选ID可在review_candidates.csv定位对应原视频、片段路径、热力图、原始评分及采样方法。所有人工审核字段保持空白。RANDOM从完整时间轴抽取，包括可能的数据不足窗口。','', '## 导出时长与预算分别统计',table(pd.DataFrame(clipstats)),'','原画质片段使用源压缩包无损重封装，保留2560×1440及HEVC，不重编码；关键帧会使上下文起点提前。用归一化VCL压缩载荷SHA256与源PTS校验实际时间，时间字段不是请求时间的复制。导出仅包含视频轨。重复类别可引用同一个文件，因此记录时长之和不等于文件去重时长，更不等于预算覆盖。热力图最大宽1280，表示窗口平均特征叠加代表帧，颜色按窗口独立缩放。另执行代表帧逐窗口PTS复核，CSV中的heatmap_path指向heatmaps_verified；旧图保留。核验耗时单列，热力图实际帧时刻与后处理源码SHA256见heatmap_verification.json。','', '## 已发现的问题和局限','1. 原始文件扩展名不反映真实封装。早期快速seek导致片段起点后移和校验失败，已改为提前扫描源关键帧、按压缩包复制及载荷核对；失败实验完整保留并加ACCEPTANCE.json标识，不纳入本报告。','2. E盘起始可用空间约3.37GiB，采用原码流复制控制磁盘成本，不牺牲原片画质。低于128MiB剩余空间时停止新增片段并显式报错。','3. 全图包含水印、屋顶、围栏等非目标区域。照度/相位相关抖动标记是启发式，不能替代目标级验证；未人工配置ROI。','4. 各方法输入相同，不含训练检测器或跟踪器；图像运动不等于个体活跃，也不等于采食、行走、卧躺、发情等行为。','5. 单机位单段探索不能支持跨机位/稀有事件泛化结论。没有人工真值，因此未计算Precision、Recall、F1、真实事件召回或行为识别准确率。',f'6. 完整录像解码/时间戳事件记录{s["decode_event_count"]}条，无效区间为{json.dumps(s["invalid_intervals"])}，相关明细均保留。','', '## 后续数据集与TAAS-Net依据','先审核B类（若有）、E类及随机窗口，记录是否真实目标运动、是否少数个体变化、干扰类型与分析价值。保存“无事件”与“无法判断”样本，避免只标注高分区域。人工核验完成前不把候选当标签。','九月8机位到位后，在相同默认配置下复跑，再按独立摄像头/日期划分正式训练、验证、测试集合；先核查时间戳、ROI及光照差异，再分析分布迁移。','候选分歧、空间运动分布、原始/归一化强度、时间变化和单位视频成本为后续任务条件化采样设计提供输入依据。实验结果不预先证明需要或已经实现新的学习算法。','', '## 结果位置']
 lines += [f'- {label}：{d}' for label,d in RUNS.items()]
 lines += ['', '完整运行命令和配置说明见README.md。所有源代码、虚拟环境和输出位于E:\\djq\\ActivityAnalyzer，未修改既有视觉识别项目。']
 (ROOT/'STAGE_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
 manifest={'status':'all_requested_real_runs_validated','runs':{k:str(v) for k,v in RUNS.items()},'summary':overview,'runtime':cost,'clip_statistics':clipstats,'exploratory_analysis':analysis,'tests':{'passed':27,'subtests_passed':5},'report':str(ROOT/'STAGE_REPORT.md')}
 (ROOT/'experiment_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
