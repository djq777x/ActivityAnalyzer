"""可解释无训练全局/局部加权融合；属于基线而非创新网络。"""
from __future__ import annotations

import numpy as np


def normalize_scores(values, lower_quantile=.05, upper_quantile=.95):
    """逐方法稳健分位数归一化，并返回可复现实验的上下界。

    无效值保持 NaN；恒定序列置 0，避免静止视频被排名归一化为高活跃。
    """
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Invalid normalization quantiles")
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    result = np.full(arr.shape, np.nan)
    if not finite.any():
        return result, {'lower': None, 'upper': None}
    lo, hi = np.quantile(arr[finite], [lower_quantile, upper_quantile])
    # 极稀疏运动可能落在 q95 之外，回退到完整范围以免抹去少数活动。
    if hi <= lo + 1e-12:
        lo, hi = float(arr[finite].min()), float(arr[finite].max())
    if hi <= lo + 1e-12:
        result[finite] = 0.0
    else:
        result[finite] = np.clip((arr[finite] - lo) / (hi - lo), 0, 1)
    return result, {'lower': float(lo), 'upper': float(hi)}


def fuse_scores(global_normalized, local_normalized, config):
    """只融合各自归一化后的评分，不直接混合不同量纲。"""
    wg = float(config.get('fusion_global_weight', .4))
    wl = float(config.get('fusion_local_weight', .6))
    if not np.isfinite([wg, wl]).all() or wg < 0 or wl < 0 or wg + wl <= 0:
        raise ValueError("Fusion weights must be finite, nonnegative, with positive sum")
    g, l = np.asarray(global_normalized, dtype=float), np.asarray(local_normalized, dtype=float)
    if g.shape != l.shape:
        raise ValueError("Global and local feature shapes differ")
    return (wg*g + wl*l) / (wg+wl)


class SamplingPolicy:
    """未来任务条件化采样策略接口；当前不实现任何训练网络。"""
    def select(self, windows, budget_seconds, task_features=None):
        raise NotImplementedError("Implement a policy accepting window and optional task features")
