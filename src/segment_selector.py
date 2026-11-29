"""统一时间窗口、真实时长预算和区间重叠统计。B0不执行密集行为推理。"""
import itertools
import json
import numpy as np
import pandas as pd

CANDIDATE_COLUMNS = ['method','budget','window_id','start','end','duration','score']
COMPARISON_COLUMNS = ['method','budget','target_duration','selected_duration','coverage_ratio','window_count','merged_interval_count','merged_intervals','effective_duration']
OVERLAP_COLUMNS = ['budget','method_a','method_b','intersection_duration','union_duration','temporal_iou','shared_window_count']
SCORES = {'B2':'global_norm','B3':'local_norm','B4':'flow_norm','B5':'fusion_score'}


def merge_intervals(intervals, tolerance=1e-7):
    """只合并重叠或紧邻区间，不跨越缺失视频区间。"""
    merged=[]
    for start,end in sorted((float(a),float(b)) for a,b in intervals if b>a):
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1],end)
        else:
            merged.append([start,end])
    return merged


def interval_duration(intervals):
    return sum(b-a for a,b in merge_intervals(intervals))


def _intersection(a,b):
    a,b=merge_intervals(a),merge_intervals(b)
    i=j=0; total=0.
    while i<len(a) and j<len(b):
        total += max(0.,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1] < b[j][1]: i+=1
        else: j+=1
    return total


def _method_enabled(method,cfg):
    enabled=cfg.get('enabled_methods',cfg.get('methods'))
    if enabled is None: return True
    if isinstance(enabled,dict): enabled=[k for k,v in enabled.items() if v]
    aliases={'B2':('global','global_activity'), 'B3':('local','local_activity'), 'B4':('flow','optical_flow'), 'B5':('fusion','global_local_fusion')}
    enabled=set(enabled)
    return method in enabled or any(x in enabled for x in aliases.get(method,()))


def select_strategies(df,cfg):
    """返回原始候选窗口、策略统计、同预算策略两两时间IoU。不超过真实时长预算。"""
    budgets=sorted(set(float(b) for b in cfg.get('budgets',[.05,.1,.2,.4])))
    if any(not 0 < b <= 1 for b in budgets): raise ValueError('budget 必须在 (0,1]')
    if df.empty:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS),pd.DataFrame(columns=COMPARISON_COLUMNS),pd.DataFrame(columns=OVERLAP_COLUMNS)
    valid = df['valid'].map(lambda x: str(x).lower() in ('true','1','1.0'))
    pool=df.loc[valid & (df.end>df.start)].copy().sort_values('start')
    pool['duration']=pool.end-pool.start
    if len(pool)>1 and np.any(pool.start.to_numpy()[1:] < pool.end.to_numpy()[:-1]-1e-7):
        raise ValueError('输入时间窗口重叠，无法保证统一预算')
    total=float(pool.duration.sum())
    candidates=[]; comparison=[]
    def record(method,budget,selected):
        intervals=merge_intervals(zip(selected.start,selected.end))
        actual=sum(b-a for a,b in intervals)
        target=total*budget
        if actual>target+1e-6: raise AssertionError('候选时长超出预算')
        for _,row in selected.iterrows():
            candidates.append(dict(method=method,budget=budget,window_id=row.window_id,start=float(row.start),end=float(row.end),duration=float(row.duration),score=float(row.get(SCORES.get(method,''),np.nan))))
        comparison.append(dict(method=method,budget=budget,target_duration=target,selected_duration=actual,coverage_ratio=actual/total if total else 0.,window_count=len(selected),merged_interval_count=len(intervals),merged_intervals=json.dumps(intervals),effective_duration=total))
    record('B0',1.,pool)
    common=pool
    if cfg.get('exclude_interference',False) and 'suspected_interference' in common:
        common=common.loc[~common.suspected_interference]
    for budget in budgets:
        limit=total*budget
        # B1固定间隔: 在有效窗口序列上均匀选择，间距和窗口数均写入结果。
        n=min(len(common),int(np.floor(limit/float(common.duration.median())))) if len(common) else 0
        if n:
            indices=np.floor((np.arange(n)+.5)*len(common)/n).astype(int)
            ordered=common.iloc[indices]
        else: ordered=common.iloc[:0]
        chosen=[]; used=0.
        for idx,row in ordered.iterrows():
            if used+row.duration<=limit+1e-8: chosen.append(idx); used+=row.duration
        record('B1',budget,common.loc[chosen])
        for method,score in SCORES.items():
            if not _method_enabled(method,cfg): continue
            usable=common.loc[common[score].notna()] if score in common else common.iloc[:0]
            minimum=cfg.get('selection_min_scores',{}).get(method)
            if minimum is not None: usable=usable.loc[usable[score]>=minimum]
            # 确定性打破同分: 同分先选较早窗口；避免结果依赖DataFrame原顺序。
            usable=usable.sort_values([score,'start'],ascending=[False,True]) if len(usable) else usable
            chosen=[]; used=0.
            for idx,row in usable.iterrows():
                if used+row.duration <= limit+1e-8:
                    chosen.append(idx); used+=row.duration
            record(method,budget,common.loc[chosen])
    cand=pd.DataFrame(candidates,columns=CANDIDATE_COLUMNS)
    comp=pd.DataFrame(comparison,columns=COMPARISON_COLUMNS)
    overlaps=[]
    for budget in budgets:
        methods=comp.loc[comp.budget==budget,'method'].tolist()
        methods=[m for m in methods if m!='B0']
        for a,b in itertools.combinations(methods,2):
            sa=cand.loc[(cand.budget==budget)&(cand.method==a)]; sb=cand.loc[(cand.budget==budget)&(cand.method==b)]
            ia=list(zip(sa.start,sa.end)); ib=list(zip(sb.start,sb.end))
            intersection=_intersection(ia,ib); union=interval_duration(ia+ib)
            overlaps.append(dict(budget=budget,method_a=a,method_b=b,intersection_duration=intersection,union_duration=union,temporal_iou=intersection/union if union else np.nan,shared_window_count=len(set(sa.window_id)&set(sb.window_id))))
    return cand,comp,pd.DataFrame(overlaps,columns=OVERLAP_COLUMNS)
