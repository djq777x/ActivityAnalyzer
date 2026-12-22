"""局部网格运动基线：ROI 外区域不会稀释局部活动评分。"""
from __future__ import annotations

import numpy as np


def grid_statistics(values, mask, config):
    """网格平均值及有效像素数；不完整 ROI 网格仅按有效像素计分。"""
    h, w = values.shape
    rows = int(config.get('grid_rows', 8))
    cols = int(config.get('grid_cols', 8))
    if not (1 <= rows <= h and 1 <= cols <= w):
        raise ValueError("Grid dimensions must fit analysis image")
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    scores, counts, bounds = [], [], []
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = int(ys[r]), int(ys[r+1]), int(xs[c]), int(xs[c+1])
            m = mask[y0:y1, x0:x1].astype(bool)
            n = int(np.count_nonzero(m))
            counts.append(n)
            scores.append(float(values[y0:y1, x0:x1][m].mean()) if n else 0.0)
            bounds.append({'row': r, 'col': c, 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
                           'normalized_bbox': [x0/w, y0/h, x1/w, y1/h]})
    return np.asarray(scores), np.asarray(counts), bounds


def compute_local(diff, motion, mask, config):
    """局部主评分为运动像素比例；同时保留各网格平均绝对帧差。"""
    scores, counts, bounds = grid_statistics(motion.astype(np.float32), mask, config)
    intensity, _, _ = grid_statistics(diff.astype(np.float32), mask, config)
    valid = counts > 0
    k = int(config.get('topk', 3))
    if k < 1:
        raise ValueError("topk must be positive")
    vals = scores[valid]
    if len(vals) == 0:
        raise ValueError("No valid ROI grid cells")
    active = (scores >= float(config.get('active_grid_threshold', .02))) & valid & (scores > 0)
    regions = [dict(bounds[i], score=float(scores[i]), intensity=float(intensity[i]))
               for i in np.flatnonzero(active)]
    regions.sort(key=lambda r: (-r['score'], r['row'], r['col']))
    topk = float(np.sort(vals)[-min(k, len(vals)):].mean())
    return {
        'local_max': float(vals.max()), 'local_topk': topk, 'local_score': topk,
        'local_variance': float(vals.var()), 'active_grid_ratio': float(active.sum() / valid.sum()),
        'grid_scores': scores.tolist(), 'grid_intensities': intensity.tolist(),
        'grid_valid_pixels': counts.tolist(), 'significant_regions': regions,
    }
