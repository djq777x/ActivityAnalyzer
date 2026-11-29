from pathlib import Path
import pandas as pd
out=Path('outputs')
p=out/'september_pilot_selection.csv'
df=pd.read_csv(p)
for cam,part in df.groupby('camera_prefix'):
    for i,r in part.iterrows():
        period='上午' if int(r.recording_start[11:13])<12 else '晚上'
        date='同前缀两条分属不同日期' if part.recording_date.nunique()>1 else 'D13 按计划时段交集优先，两条均来自同日'
        df.at[i,'selection_reason']=f'{cam} 的{period}样本，{date}。整条录像与计划采集时段相交 {r.planned_overlap_recording_sec:g} 秒。未依据运动筛选，羊群密度、遮挡待人工核实。'
df.to_csv(p,index=False,encoding='utf-8-sig')
r=df[['video_id','camera_prefix','recording_date','full_path','analysis_start_sec','analysis_end_sec']].copy()
r['review_status']='待完整观看'
for col in ['reviewer','reviewed_intervals','unassessable_intervals','event_count','density','occlusion','notes']:r[col]=''
r.to_csv(out/'full_range_annotation_review.csv',index=False,encoding='utf-8-sig')
