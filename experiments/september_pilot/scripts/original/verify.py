import json
from pathlib import Path
import pandas as pd
o=Path('outputs')
log=json.loads((o/'experiment_log.json').read_text(encoding='utf8'))
assert log['completed']==14
w=pd.read_csv(o/'september_window_scores.csv')
assert len(w)==1680 and w.groupby('video_id').size().eq(120).all()
assert not w.duplicated(['video_id','window_id']).any()
comparison=pd.read_csv(o/'september_method_comparison.csv')
sel=pd.read_csv(o/'september_sampling_results.csv')
assert not sel.merge(w[~w.valid],on=['video_id','window_id']).shape[0]
assert len(comparison)==14*17
assert set(sel.method)=={'B0','B1','B2','B3','B5'}
review=pd.read_csv(o/'candidate_window_review.csv')
assert len(review)==len(w)
runs=log['runs']
size=sum(f.stat().st_size for f in o.iterdir() if f.is_file())
mib=(log['run_output_bytes']+size)/14/2**20
lines=['','## 数据质量、预算与容量']
for r in runs:
    if r['invalid_intervals']:
        spans='、'.join(f"{i['start']:g}–{i['end']:g} 秒" for i in r['invalid_intervals'])
        lines.append(f"{r['video_id']} 的无效窗口为 {spans}，可采样 {r['valid_seconds']:g} 秒。所有方法共用同一有效掩码；人工审核时仍应定位原始时间范围，记录可判读性。")
lines+=['D15_20260912184209 在 450.002–456.923 秒的采样时间戳存在间隙。实验调度器曾因临时设置的 595 秒检查而退出。原分析器已成功完成该条录像，保留两个无效窗口，复核后继续运行剩余录像。',f"完成 {len(runs)} 个分析任务，分析器失败 {log['failed_runs']} 个，有无效窗口的录像 {sum(bool(r['invalid_intervals']) for r in runs)} 个。首轮配置核查的中止和调度器退出均未列为视频读取失败。",f'逐视频工件与本轮交付表合计外推，40–50 条各取 10 分钟，新增数据约 {mib*40:.0f}–{mib*50:.0f} MiB，复用当前环境。C 盘可用容量受其他进程影响，估算以文件实际大小为依据。','各预算、各方法合计选中窗数如下。B0 使用 100% 有效时长，另列于比较表。',comparison[comparison.method.ne('B0')].pivot_table(index='budget',columns='method',values='window_count',aggfunc='sum').to_markdown()]
with (o/'experiment_summary.md').open('a',encoding='utf8') as f:f.write('\n\n'.join(lines)+'\n')
print(log['completed'],len(w),w.valid.sum(),log['failed_runs'],mib*40,mib*50)
