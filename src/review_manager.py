"""人工审核候选及可恢复的审核表；任何自动评分均非行为标注。"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .segment_selector import SCORES, _method_enabled

REVIEW_FIELDS=['real_target_motion','minority_motion','behavior_change','behavior_category','interference','further_value','notes']
BASE_COLUMNS=['candidate_id','window_id','valid','state','coverage','start','end','clip_start','clip_end','context_start','context_end','category','video_name','video_path','camera_id','global_score','local_topk','flow_mean','global_norm','local_norm','flow_norm','fusion_score','grid_scores','selected_methods','reason','clip_path','heatmap_path','actual_start','actual_end']


def review_candidates(df,candidates,cfg,video_info):
    """A/B/C/D/E及随机审核窗口，不为不足类别重复填充。"""
    if df.empty: return pd.DataFrame(columns=BASE_COLUMNS+REVIEW_FIELDS)
    valid=df.valid.map(lambda x: str(x).lower() in ('true','1','1.0'))
    pool=df.loc[valid].copy()
    count=int(cfg.get('review_count',cfg.get('review_per_class',20)))
    random_count=int(cfg.get('random_review_count',20))
    if count<0 or random_count<0: raise ValueError('审核候选数量不能为负')
    classifications={
        'A': pool.global_high & pool.local_high,
        'B': pool.global_low & pool.local_high,
        'C': pool.global_high & ~pool.local_high & (pool.local_norm<pool.global_norm),
        'D': pool.global_low & pool.local_low,
    }
    ranking={
        'A':pool.global_norm+pool.local_norm,
        'B':pool.local_norm-pool.global_norm,
        'C':pool.global_norm-pool.local_norm,
        'D':-(pool.global_norm+pool.local_norm),
    }
    membership={}
    for row in candidates.itertuples(index=False):
        membership.setdefault(row.window_id,[]).append('%s@%g'%(row.method,row.budget))
    chosen_budget=float(cfg.get('review_disagreement_budget',.1))
    nonreference=candidates.loc[candidates.method.isin(['B2','B3','B4','B5'])]
    available=sorted(nonreference.budget.unique())
    disagreement=pd.Series(0.,index=pool.index)
    actual_budget=None
    if available:
        actual_budget=min(available,key=lambda b:abs(b-chosen_budget))
        sub=nonreference.loc[nonreference.budget==actual_budget]
        methods=[m for m,col in SCORES.items() if _method_enabled(m,cfg) and col in pool and pool[col].notna().any()]; k=len(methods)
        if k>=2:
            frequencies=sub.groupby('window_id').method.nunique()
            fraction=pool.window_id.map(frequencies).fillna(0)/k
            disagreement=4*fraction*(1-fraction)
    classifications['E']=disagreement>=float(cfg.get('review_disagreement_threshold',.5))
    ranking['E']=disagreement
    chosen=[]
    for category,mask in classifications.items():
        group=pool.loc[mask].copy()
        group['_rank']=ranking[category].loc[group.index]
        group=group.sort_values(['_rank','start'],ascending=[False,True]).head(count)
        chosen.extend((category,row) for _,row in group.iterrows())
    rng=np.random.default_rng(int(cfg.get('seed',42)))
    indices=rng.choice(len(df),size=min(random_count,len(df)),replace=False)
    chosen.extend(('RANDOM',df.iloc[int(i)]) for i in sorted(indices))
    before=float(cfg.get('context_before',cfg.get('context_seconds',3)))
    after=float(cfg.get('context_after',cfg.get('context_seconds',3)))
    if before<0 or after<0: raise ValueError('上下文扩展不能为负')
    video_path=str(video_info.get('path',video_info.get('video_path','')))
    video_name=video_info.get('name',video_info.get('filename',Path(video_path).name))
    camera=video_info.get('camera_id',video_info.get('camera',str(video_name).split('_')[0]))
    video_duration=float(video_info.get('duration',video_info.get('duration_seconds',df.end.max())))
    results=[]
    for category,row in chosen:
        uid=hashlib.sha256(('%s|%s|%s|%.9f|%.9f|%s'%(cfg.get('experiment_id',''),video_path,category,row.start,row.end,row.window_id)).encode()).hexdigest()[:16]
        record={field:row.get(field,np.nan) for field in ['window_id','valid','state','coverage','start','end','global_score','local_topk','flow_mean','global_norm','local_norm','flow_norm','fusion_score','grid_scores']}
        record.update(candidate_id='review_'+uid,category=category,video_name=video_name,video_path=video_path,camera_id=camera,
            clip_start=max(0.,float(row.start)-before),clip_end=min(video_duration,float(row.end)+after),
            selected_methods=json.dumps(sorted(set(membership.get(row.window_id,[])))),
            reason=('method disagreement at budget %g'%actual_budget if category=='E' else 'seeded full timeline random sample; includes insufficient data' if category=='RANDOM' else 'heuristic independent global/local quantiles: '+category),
            clip_path='',heatmap_path='',actual_start=np.nan,actual_end=np.nan)
        record['context_start']=record['clip_start']; record['context_end']=record['clip_end']
        record.update({field:'' for field in REVIEW_FIELDS})
        results.append(record)
    return pd.DataFrame(results,columns=BASE_COLUMNS+REVIEW_FIELDS)


def save_reviews(directory,edited):
    """按唯一ID更新人工字段；保留其他候选记录，临时文件+原子替换防止中断损坏。"""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    target=directory/'review_results.csv'
    edited=edited.copy()
    if 'candidate_id' not in edited: raise ValueError('缺少 candidate_id')
    if edited.candidate_id.duplicated().any(): raise ValueError('candidate_id 必须唯一')
    base_path=target if target.exists() else directory/'review_candidates.csv'
    base=pd.read_csv(base_path,keep_default_na=False) if base_path.exists() else edited.copy()
    if 'candidate_id' not in base: base=edited.copy()
    base=base.set_index('candidate_id')
    for field in REVIEW_FIELDS:
        if field not in base: base[field]=''
        base[field]=base[field].astype(object)
    for _,row in edited.iterrows():
        uid=row.candidate_id
        if uid not in base.index:
            base.loc[uid]=[row.get(c,'') for c in base.columns]
        for field in REVIEW_FIELDS:
            if field in edited:
                value=row[field]
                base.at[uid,field]='' if pd.isna(value) else value
    tmp=target.with_suffix('.csv.tmp')
    base.reset_index().to_csv(tmp,index=False,encoding='utf-8-sig')
    os.replace(tmp,target)
    return target
