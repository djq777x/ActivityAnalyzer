"""Run frozen YOLOv8n and window-scoped ByteTrack on the real capture timeline."""
import os
os.environ.update(MKL_THREADING_LAYER="SEQUENTIAL",OMP_NUM_THREADS="1",YOLO_OFFLINE="true")
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import torch
from ultralytics import YOLO, __version__
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT
import yaml




def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            digest.update(data)
    return digest.hexdigest()


def capture_times(clip):
    times = [datetime.fromisoformat(row) for row in (clip / "times.txt").read_text().splitlines() if row.strip()]
    seconds = [(item - times[0]).total_seconds() for item in times]
    if len(seconds) != 1800 or any(a >= b for a, b in zip(seconds, seconds[1:])):
        raise ValueError("Capture timestamp alignment failure")
    return seconds


def infer_clip(model, clip, inventory, output, device, tracker_args, provenance):
    frames = capture_times(clip)
    video = clip / "color.mp4"
    if sha(video) != inventory["color_sha256"]:
        raise ValueError("Clip changed since inventory was generated")
    key = inventory["date_folder"] + "/" + inventory["clip"]
    out = output / key
    out.mkdir(parents=True, exist_ok=True)
    status = out / "run.json"
    if status.exists():
        prior = json.loads(status.read_text())
        if prior["provenance"] != provenance:
            raise ValueError("Cache fingerprint changed")
        return prior
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode {key}")
    active_window = -1
    raw_count = Counter()
    measured_inference = 0.0
    measured_tracking = 0.0
    start = time.perf_counter()
    try:
        with (out / "ap.part").open("w", newline="") as raw_out, (out / "tracks.part").open("w", newline="") as track_out:
            raw, tracks = csv.writer(raw_out), csv.writer(track_out)
            raw.writerow(["frame_id", "timestamp", "class_id", "confidence", "x1", "y1", "x2", "y2"])
            tracks.writerow(["video_id", "frame_id", "timestamp", "track_id", "behavior", "confidence",
                             "x1", "y1", "x2", "y2", "window_id"])
            for offset in range(0, len(frames), 16):
                images = []
                for index in range(offset, min(offset+16, len(frames))):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"Decoder failed for {key} at {index}")
                    images.append(frame)
                t0 = time.perf_counter()
                predictions = model.predict(images, device=device, imgsz=640, seed=42,
                                            conf=0.001, iou=0.7, verbose=False)
                if device != "cpu":
                    torch.cuda.synchronize()
                measured_inference += time.perf_counter() - t0
                if len(predictions) != len(images):
                    raise RuntimeError("Wrong detector batch length")
                for index, result in enumerate(predictions, offset):
                    stamp = frames[index]
                    window = int(stamp // 5)
                    boxes = result.boxes.cpu().numpy()
                    if index % 3 == 0:
                        raw.writerows([index, stamp, int(cat), score, *coords] for coords, score, cat
                                      in zip(boxes.xyxy, boxes.conf, boxes.cls))
                    selection = boxes[boxes.conf >= 0.25]
                    raw_count["frames_with_boxes"] += bool(len(selection))
                    raw_count["boxes"] += len(selection)
                    if window != active_window:
                        tracker = BYTETracker(tracker_args, frame_rate=6)
                        active_window = window
                    t1 = time.perf_counter()
                    tracked = tracker.update(selection, images[index-offset])
                    measured_tracking += time.perf_counter() - t1
                    for x1, y1, x2, y2, identity, score, category, _ in tracked:
                        tracks.writerow([key, index, stamp, int(identity), model.names[int(category)],
                                         score, x1, y1, x2, y2, window])
                        raw_count["track_rows"] += 1
            if cap.read()[0]:
                raise RuntimeError("Frames remain after exhausting timestamps")
    finally:
        cap.release()
    (out / "ap.part").replace(out / "ap.csv")
    (out / "tracks.part").replace(out / "tracks.csv")
    record = dict(provenance=provenance, video_id=key, frames=len(frames),
                  inference_seconds=measured_inference, tracking_seconds=measured_tracking,
                  end_to_end_seconds=time.perf_counter()-start, **raw_count)
    temporary = status.with_suffix(".part")
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(status)
    return record


