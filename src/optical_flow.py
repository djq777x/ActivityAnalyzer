"""独立 Farneback 稠密光流基线；原始幅值单位为像素/采样帧对。"""
from __future__ import annotations

import cv2
import numpy as np
from .local_activity import grid_statistics


def compute_flow(prev, gray, mask, config):
    """对全画面求光流，在 ROI 内统计；不假定优于帧差基线。"""
    if prev.shape != gray.shape or mask.shape != gray.shape:
        raise ValueError("Frame/ROI shapes differ")
    if not np.any(mask):
        raise ValueError("ROI is empty")
    flow = cv2.calcOpticalFlowFarneback(
        prev, gray, None,
        float(config.get('flow_pyr_scale', .5)), int(config.get('flow_levels', 3)),
        int(config.get('flow_winsize', 15)), int(config.get('flow_iterations', 3)),
        int(config.get('flow_poly_n', 5)), float(config.get('flow_poly_sigma', 1.2)), 0)
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
    if not np.isfinite(magnitude[mask]).all():
        raise ValueError("Non-finite optical flow output")
    scores, counts, _ = grid_statistics(magnitude, mask, config)
    vals = scores[counts > 0]
    k = int(config.get('topk', 3))
    if k < 1:
        raise ValueError("topk must be positive")
    topk = float(np.sort(vals)[-min(k, len(vals)):].mean())
    threshold = float(config.get('flow_motion_threshold', 1.0))
    bins = int(config.get('flow_direction_bins', 8))
    if bins < 1 or threshold < 0:
        raise ValueError("Invalid flow threshold or direction bins")
    # 方向直方图按幅值加权，极小流量视作数值噪声；结果和为 1 或全零。
    significant = mask & (magnitude > max(threshold, 1e-6))
    histogram, _ = np.histogram(angle[significant], bins=bins, range=(0, 2*np.pi),
                               weights=magnitude[significant])
    histogram = histogram.astype(np.float64)
    if histogram.sum() > 0:
        histogram /= histogram.sum()
    return {
        'flow_mean': float(magnitude[mask].mean()),
        'flow_local_max': float(vals.max()), 'flow_topk': topk, 'flow_score': topk,
        'flow_significant_ratio': float(np.mean(magnitude[mask] > threshold)),
        'flow_direction_histogram': histogram.tolist(), 'flow_grid_scores': scores.tolist(),
    }
