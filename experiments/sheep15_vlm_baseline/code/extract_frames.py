"""Extract 3 frames per 5s window (0.5/2.5/4.5 s) with ROI overlay into frame_cache."""
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, FRAME_DIR, FRAME_META, FRAME_OFFSETS, JSON_PATH, ROOT, DATA_DIR,
                    load_videos, load_windows, roi_points)

W, H, Q = 1280, 720, 85


def extract_video(video):
    cam = load_videos()[video]["camera"]
    valid = load_windows()
    pts = np.array(roi_points(cam), dtype=np.float32)
    out_dir = FRAME_DIR / video
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(DATA_DIR / (video + ".mp4")))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    t0 = time.time()
    for w in range(120):
        if not valid.get((video, w), True):
            continue
        for k, off in enumerate(FRAME_OFFSETS):
            t = w * 5.0 + off
            idx = int(round(t * fps))
            if idx >= n_frames:
                idx = n_frames - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            fname = f"w{w:03d}_{k}.jpg"
            if not ok:
                rows.append([video, cam, w, k, round(t, 3), "", idx, 0, 0, ""])
                continue
            pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            p = (pts * [W, H]).astype(np.int32)
            cv2.polylines(small, [p], True, (0, 0, 255), 3)
            path = out_dir / fname
            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, Q])
            rows.append([video, cam, w, k, round(t, 3), round(pos_s, 3), idx, 1, path.stat().st_size, str(path)])
    cap.release()
    return video, rows, round(time.time() - t0, 2)


if __name__ == "__main__":
    only = sys.argv[1:] or None
    videos = [v for v in sorted(load_videos()) if not only or v in only]
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    meta = FRAME_DIR / "meta"
    meta.mkdir(exist_ok=True)
    todo = [v for v in videos if not (meta / (v + ".json")).exists()]
    print("to extract", len(todo), "videos", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(extract_video, v): v for v in todo}
        for fut in as_completed(futs):
            v, rows, sec = fut.result()
            (meta / (v + ".json")).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print("done", v, len(rows), "rows", sec, "s", flush=True)
    # merge metadata
    all_rows = []
    for v in sorted(load_videos()):
        p = meta / (v + ".json")
        if p.exists():
            all_rows.extend(json.loads(p.read_text(encoding="utf-8")))
    with open(FRAME_META, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "camera", "window", "frame_k", "requested_t", "actual_pos_s", "frame_idx", "ok", "bytes", "path"])
        w.writerows(all_rows)
    print("meta rows", len(all_rows), "failed", sum(1 for r in all_rows if not r[7]))
