"""无训练灰度帧差基线；运动分数不代表行为类别。"""
from __future__ import annotations

import cv2
import numpy as np


def preprocess(frame, config):
    """等比例缩放到分析边界，灰度转换后可选高斯平滑。"""
    if frame is None or frame.size == 0:
        raise ValueError("Empty frame")
    width = int(config.get('width', 640))
    height = int(config.get('height', 360))
    if min(width, height) < 1:
        raise ValueError("Analysis dimensions must be positive")
    h, w = frame.shape[:2]
    scale = min(width / w, height / h, 1.0)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    reduced = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != (w, h) else frame
    gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY) if reduced.ndim == 3 else reduced.copy()
    kernel = int(config.get('gaussian_kernel', 5))
    if kernel < 0 or (kernel > 0 and kernel % 2 == 0):
        raise ValueError("gaussian_kernel must be 0 or a positive odd integer")
    if kernel > 1:
        gray = cv2.GaussianBlur(gray, (kernel, kernel), float(config.get('gaussian_sigma', 0)))
    return np.ascontiguousarray(gray, dtype=np.uint8)


def make_roi(shape, config):
    """ROI 使用归一化 [x,y] 多边形坐标；未指定时使用全画面。"""
    h, w = shape[:2]
    polygon = config.get('roi')
    if polygon is None or polygon == []:
        return np.ones((h, w), dtype=bool)
    if isinstance(polygon, dict):
        polygon = polygon.get('polygon', [])
    points = np.asarray(polygon, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("ROI needs at least three normalized [x,y] vertices")
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError("ROI coordinates must be finite values in [0,1]")
    points = np.rint(points * np.array([w - 1, h - 1])).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    if mask.sum() < 4:
        raise ValueError("ROI contains fewer than four pixels")
    return mask.astype(bool)


def compute_global(prev, gray, mask, config):
    """保留原始帧差并以中位亮度偏移补偿整体光照；抖动仅标记。"""
    if prev.shape != gray.shape or gray.ndim != 2 or mask.shape != gray.shape:
        raise ValueError("Frame/ROI shapes differ")
    mask = mask.astype(bool)
    if not np.any(mask):
        raise ValueError("ROI is empty")
    threshold = float(config.get('motion_threshold', 15))
    if not 0 <= threshold <= 255:
        raise ValueError("motion_threshold must lie in [0,255]")
    signed = gray.astype(np.int16) - prev.astype(np.int16)
    offset = float(np.median(signed[mask]))
    raw_diff = np.abs(signed).astype(np.uint8)
    raw_ratio = float(np.mean(raw_diff[mask] > threshold))
    compensation = offset if config.get('illumination_compensation', True) else 0.0
    diff = np.clip(np.abs(signed.astype(np.float32) - compensation), 0, 255).astype(np.uint8)
    diff[~mask] = 0
    motion = (diff > threshold) & mask
    illumination = abs(offset) >= float(config.get('illumination_threshold', 20))
    # 大范围、同向亮度跳变常见于光照或红外切换，不把局部运动判定为某种行为。
    same_sign = float(max(np.mean(signed[mask] > threshold), np.mean(signed[mask] < -threshold)))
    illumination = illumination or (same_sign >= float(config.get('illumination_area_ratio', .7)))
    dx = dy = response = 0.0
    if config.get('detect_camera_shake', True) and min(gray.shape) >= 8:
        # 使用 ROI 和汉宁窗减少画面边界对平移估计的影响。
        a = prev.astype(np.float32) * mask
        b = gray.astype(np.float32) * mask
        hann = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(a, b, hann)
        if not np.isfinite([dx, dy, response]).all():
            dx = dy = response = 0.0
    displacement = float(np.hypot(dx, dy))
    shake = (response >= float(config.get('shake_min_response', .25)) and
             float(config.get('shake_threshold', 1.0)) <= displacement <= float(config.get('shake_max_shift', 20.0)))
    ratio = float(np.mean(motion[mask]))
    intensity = float(np.mean(diff[mask]))
    features = {
        'global_ratio': ratio, 'global_intensity': intensity, 'global_score': ratio,
        'global_raw_ratio': raw_ratio, 'global_raw_intensity': float(np.mean(raw_diff[mask])),
        'brightness_offset': offset, 'illumination_change': bool(illumination),
        'shake_suspected': bool(shake), 'camera_shift_x': float(dx), 'camera_shift_y': float(dy),
        'camera_shift_response': float(response), 'roi_pixels': int(np.count_nonzero(mask)),
    }
    return features, diff, motion
