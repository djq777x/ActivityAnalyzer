"""Evaluate annotated frames, window-local tracks and scene evidence independently."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from datetime import datetime
import hashlib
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


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def box(row):
    return tuple(float(row[key]) for key in ["x1", "y1", "x2", "y2"])


def ground_grid(path):
    objects = json.loads(path.read_text(encoding="utf-8-sig"))["objects"]
    ids = [item["id"] for item in objects]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate annotation identity")
    grid = [[] for _ in range(600)]
    for track in objects:
        records = track["frames"]
        keys = np.array([row["frameNumber"] for row in records])
        if keys.min() < 0 or keys.max() > 599 or not np.all(np.diff(keys) > 0):
            raise ValueError("Invalid annotation indices")
        for sample, index in enumerate(np.searchsorted(keys, range(600), side="right") - 1):
            if index < 0:
                continue
            row = records[index]
            if not row["visible"] or not row["isGroundTruth"] or not row.get("behaviour"):
                continue
            fields = ["x", "y", "width", "height"]
            coords = np.array([row["bbox"][name] for name in fields], dtype=float)
            if index + 1 < len(keys) and records[index+1]["visible"] and records[index+1]["isGroundTruth"]:
                next_box = np.array([records[index+1]["bbox"][name] for name in fields], dtype=float)
                coords += (sample-keys[index]) / (keys[index+1]-keys[index]) * (next_box - coords)
            x, y, width, height = coords
            if width > 0 and height > 0:
                grid[sample].append((str(track["id"]), row["behaviour"], (x,y,x+width,y+height)))
    return grid, len(objects)


def spatial(first, second):
    a, b = np.asarray(first)[:,None,:], np.asarray(second)[None,:,:]
    intersection = np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(axis=-1)
    union = (a[...,2:]-a[...,:2]).prod(axis=-1)+(b[...,2:]-b[...,:2]).prod(axis=-1)-intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)


def match(scores, threshold):
    eligible = scores >= threshold
    i, j = linear_sum_assignment(-(eligible*(min(scores.shape)+1)+scores))
    return [(a,b) for a,b in zip(i,j) if eligible[a,b]]


def prf(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


