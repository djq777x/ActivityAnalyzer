"""Shared constants, data loading and metric helpers for the Sheep15 VLM baseline."""
import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(r"D:/djq/video")
JSON_PATH = DATA_DIR / "sheep_project(16).json"
REF_DIR = ROOT / "reference" / "remote_workstation_formal"
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"
FRAME_DIR = ROOT / "frame_cache"
FRAME_META = FRAME_DIR / "frame_meta.csv"

CLASSES = ["eating", "standing", "walking", "lying"]
CLASS_CN = {"eating": "采食", "standing": "站立", "walking": "行走", "lying": "躺卧"}
BEHAVIOR_DESC = {
    "eating": "采食（eating）：羊只低头吃草料、吃地上的饲料或把头伸入饲槽采食",
    "standing": "站立（standing）：羊只四肢着地站立，基本不移动，且不是采食姿态",
    "walking": "行走（walking）：羊只在行走、迈步或明显移动位置",
    "lying": "躺卧（lying）：羊只身体卧在地面上休息（趴卧或侧卧）",
}
K_LABEL = {12: "10%", 24: "20%", 48: "40%"}
K_OF = {"10%": 12, "20%": 24, "40%": 48}
FRAME_OFFSETS = (0.5, 2.5, 4.5)
WINDOW_SEC = 5.0
BLOCK_WINDOWS = 6
N_BLOCKS = 20
CAMERA_OF = {}


def load_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def load_project():
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def load_videos():
    d = load_project()
    return {v["filename"][:-4]: v for v in d["videos"]}


def roi_points(camera):
    d = load_project()
    for r in d["rois"]:
        if r["camera"] == camera:
            return r["points"]
    raise KeyError(camera)


def load_windows():
    """Window quality table from the frozen workstation formal experiment."""
    import pandas as pd
    df = pd.read_csv(REF_DIR / "windows.csv")
    return {(r.video, int(r.window)): bool(r.valid) for r in df.itertuples()}


def valid_windows_by_video():
    w = load_windows()
    out = {}
    for (v, i), ok in sorted(w.items()):
        out.setdefault(v, [])
        if ok:
            out[v].append(i)
    return out


def load_ground_truth():
    """Scene events after the frozen exclusion rule (events touching invalid windows dropped)."""
    d = load_project()
    valid = load_windows()
    id_to_video = {v["id"]: v["filename"][:-4] for v in d["videos"]}
    roi_to_video = {}
    video_cam = {v["filename"][:-4]: v["camera"] for v in d["videos"]}
    events = []
    for e in d["events"]:
        vid = id_to_video[e["video"]]
        start, end = float(e["start"]), float(e["end"])
        # event touching an invalid window is excluded (frozen formal rule)
        bad = False
        for w in range(120):
            if not valid.get((vid, w), True):
                ws, we = 5.0 * w, 5.0 * w + 5.0
                if min(end, we) - max(start, ws) > 1e-9:
                    bad = True
                    break
        if bad:
            continue
        events.append({"video": vid, "class": e["class"], "start": start, "end": end,
                       "event_id": e["id"], "excluded": False})
    return events


def gt_by_query():
    """(video, class) -> {present, count, intervals}"""
    events = load_ground_truth()
    q = {}
    for v in load_videos():
        for c in CLASSES:
            q[(v, c)] = {"intervals": [], "present": False, "count": 0}
    for e in events:
        if e["class"] in CLASSES and (e["video"], e["class"]) in q:
            q[(e["video"], e["class"])]["intervals"].append((e["start"], e["end"]))
    for k, val in q.items():
        val["intervals"].sort()
        val["present"] = len(val["intervals"]) > 0
        val["count"] = len(val["intervals"])
    return q


def load_sampling():
    """Frozen Uniform and TES-V2 window selections for 15 videos, 4 classes, 3 budgets."""
    import pandas as pd
    df = pd.read_csv(REF_DIR / "sampling.csv")
    df = df[(df["method"].isin(["Uniform", "TES-V2"])) & (df["task"].isin(CLASSES)) & (df["seed"] == 0)]
    out = {}
    for r in df.itertuples():
        ids = sorted(set(int(x) for x in ast.literal_eval(r.ids)))
        out[(r.video, r.task, r.method, int(r.k))] = ids
    return out


def merge_intervals(intervals, touch_tol=1e-6):
    result = []
    for s, e in sorted((float(a), float(b)) for a, b in intervals if b > a):
        if result and s <= result[-1][1] + touch_tol:
            result[-1] = (result[-1][0], max(result[-1][1], e))
        else:
            result.append((s, e))
    return result


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match_intervals(pred, gt, thr):
    """One-to-one maximum-cardinality matching maximising total IoU secondarily."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not pred or not gt:
        return 0, []
    m = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            m[i, j] = iou(g, p)
    valid = m >= thr
    score = np.where(valid, len(gt) + 1 + m, 0.0)
    ii, jj = linear_sum_assignment(-score)
    pairs = [(int(i), int(j), float(m[i, j])) for i, j in zip(ii, jj) if valid[i, j]]
    return len(pairs), pairs
