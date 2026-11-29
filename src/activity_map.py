"""完整时间轴的独立评分归一化和启发式活跃状态（不是行为真值）。"""
import json
import numpy as np
import pandas as pd
from .segment_selector import _method_enabled


def _numeric(df, name):
    return pd.to_numeric(df[name], errors='coerce') if name in df else pd.Series(np.nan, index=df.index, dtype=float)


def _valid(series):
    if series.dtype == bool:
        return series.fillna(False)
    return series.map(lambda x: str(x).strip().lower() in ('true', '1', '1.0')).fillna(False)


def finalize_windows(df, cfg):
    """保留所有原始窗口；不同量纲分别归一化，静止/常量序列不标为高活跃。"""
    out = df.copy()
    if 'valid' not in out:
        out['valid'] = False
    out['valid'] = _valid(out['valid'])
    if 'duration' not in out:
        out['duration'] = _numeric(out, 'end') - _numeric(out, 'start')
    quantiles = cfg.get('normalization_quantiles', [cfg.get('normalization_low', .05), cfg.get('normalization_high', .95)])
    low_q = float(cfg.get('q_low', cfg.get('quantile_low', .3)))
    high_q = float(cfg.get('q_high', cfg.get('quantile_high', .75)))
    if not (0 <= quantiles[0] < quantiles[1] <= 1 and 0 <= low_q < high_q <= 1):
        raise ValueError('分位数必须满足 0 <= low < high <= 1')
    thresholds = {}
    # 融合基线需要全局与局部两种输入；其余禁用方法不参与状态判断。
    active = {
        "global": _method_enabled("B2", cfg) or _method_enabled("B5", cfg),
        "local": _method_enabled("B3", cfg) or _method_enabled("B5", cfg),
        "flow": _method_enabled("B4", cfg),
    }
    for raw, norm, prefix in [('global_score','global_norm','global'), ('local_topk','local_norm','local'), ('flow_mean','flow_norm','flow')]:
        values = _numeric(out, raw).where(out.valid & active[prefix])
        if raw not in out:
            out[raw] = np.nan
        usable = values.dropna()
        if usable.empty:
            normalized = pd.Series(np.nan, index=out.index)
            bottom = top = lo = hi = None
        else:
            bottom, top = map(float, usable.quantile(quantiles))
            # 若大多数为静止，q95可能为0；回退到最大值以保留稀疏运动。
            if top - bottom <= 1e-12:
                bottom, top = float(usable.min()), float(usable.max())
            normalized = ((values-bottom)/(top-bottom)).clip(0,1) if top-bottom > 1e-12 else values*0
            lo, hi = map(float, normalized.dropna().quantile([low_q,high_q]))
        out[norm] = normalized
        out[prefix+'_low'] = normalized.notna() & (normalized <= (lo if lo is not None else -1))
        out[prefix+'_high'] = normalized.notna() & (normalized >= (hi if hi is not None else 2)) & (normalized > max(0., lo if lo is not None else 0.)) & (values > float(cfg.get(prefix+'_activity_floor', 1e-9)))
        thresholds[prefix] = dict(raw_normalization_low=bottom, raw_normalization_high=top, normalized_low=lo, normalized_high=hi)
    wg = float(cfg.get('fusion_global_weight', .4))
    wl = float(cfg.get('fusion_local_weight', .6))
    weights = cfg.get('fusion_weights')
    if weights is not None:
        wg, wl = (weights.get('global', .4), weights.get('local', .6)) if isinstance(weights,dict) else weights
    if wg < 0 or wl < 0 or wg+wl <= 0:
        raise ValueError('融合权重必须非负且总和大于0')
    out['fusion_score'] = (out.global_norm*wg + out.local_norm*wl)/(wg+wl) if _method_enabled('B5', cfg) else np.nan
    out['global_low_local_high'] = out.valid & out.global_low & out.local_high
    out['suspected_interference'] = _numeric(out,'interference_fraction').fillna(0) >= float(cfg.get('interference_threshold',cfg.get('interference_fraction_threshold',.3)))
    out['state'] = 'medium_activity'
    enabled = [name for name, flag in active.items() if flag]
    if enabled:
        low = out[[name+'_low' for name in enabled]].all(axis=1)
        high = out[[name+'_high' for name in enabled]].all(axis=1)
        # 完整全局-局部基线的状态与既有实验保持一致，独立光流仍单独输出。
        if active['global'] and active['local']:
            low = out.global_low & out.local_low
            high = out.global_high & out.local_high
        out.loc[low, 'state'] = 'low_activity'
        out.loc[high, 'state'] = 'high_activity'
    out.loc[out.global_low_local_high, 'state'] = 'global_low_local_high'
    out.loc[out.suspected_interference, 'state'] = 'suspected_interference'
    unavailable = ~out.valid | (out[['global_norm','local_norm','flow_norm']].notna().sum(axis=1) == 0)
    out.loc[unavailable, 'state'] = 'insufficient_data'
    out.attrs['thresholds'] = thresholds
    out.attrs['heuristic_only'] = True
    out.attrs['state_features'] = [x for x in ['global','local'] if active[x]] if active['global'] and active['local'] else enabled
    return out
