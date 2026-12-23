"""Audit independent footage, manual labels and official archive member identities."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from statistics import median
import subprocess
import tarfile

SESSION_CLIP = re.compile(r"(\d{4}-\d{2}-\d{2}--\d{2}:\d{2}:\d{2})/(\d{6})")
OFFICIAL_FILES = {"tracklets.npy", "behaviour_15.npy", "behaviour_20.npy", "behaviour_25.npy"}


def checksum(path):
    hash_object = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            hash_object.update(block)
    return hash_object.hexdigest()


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def scan_archive(path, keys):
    matches = {key: Counter() for key in keys}
    prediction_members = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            filename = PurePosixPath(member.name).name
            if filename not in OFFICIAL_FILES:
                continue
            prediction_members += 1
            match = SESSION_CLIP.search(member.name)
            if match and match.groups() in matches:
                matches[match.groups()][filename] += 1
    return matches, prediction_members


def probe(path, ffprobe):
    payload = subprocess.check_output([
        str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path)
    ])
    return json.loads(payload)["streams"][0]


def inspect(annotation, ffprobe):
    clip_dir = annotation.parent
    item = json.loads(annotation.read_text(encoding="utf-8-sig"))
    session, clip = SESSION_CLIP.search(item["fullVideoFilePath"]).groups()
    if clip != clip_dir.name:
        raise ValueError(f"Clip identity mismatch for {clip}")
    timeline = [datetime.fromisoformat(line) for line in
                (clip_dir / "times.txt").read_text().splitlines() if line.strip()]
    steps = [(b-a).total_seconds() for a, b in zip(timeline, timeline[1:])]
    if any(step <= 0 for step in steps):
        raise ValueError(f"Non-increasing capture timestamps for {clip}")
    objects = item["objects"]
    counts = Counter()
    frame_indices = []
    for track in objects:
        for frame in track["frames"]:
            index = frame["frameNumber"]
            if not isinstance(index, int) or not 0 <= index*3 < len(timeline):
                raise ValueError(f"Ground truth frame outside capture timeline for {clip}")
            frame_indices.append(index)
            if frame["isGroundTruth"] and frame["visible"]:
                counts[frame.get("behaviour") or "(unset)"] += 1
    row = dict(date_folder=clip_dir.parent.name, session=session, clip=clip,
               capture_first=timeline[0].isoformat(), capture_last=timeline[-1].isoformat(),
               capture_frames=len(timeline), real_span_seconds=(timeline[-1]-timeline[0]).total_seconds(),
               median_delta_seconds=median(steps), largest_delta_seconds=max(steps),
               ground_truth_tracks=len(objects), max_manual_frame=max(frame_indices))
    for stream_name in ["color", "depth"]:
        path = clip_dir / f"{stream_name}.mp4"
        info = probe(path, ffprobe)
        row.update({f"{stream_name}_{key}": info.get(key) for key in
                    ("width", "height", "avg_frame_rate", "nb_read_frames", "duration")})
        row[f"{stream_name}_timeline_count_match"] = int(info["nb_read_frames"]) == len(timeline)
        row[f"{stream_name}_sha256"] = checksum(path)
    return row, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = sorted(args.annotated.glob("*/*/output.json"))
    if len(annotations) != 12:
        parser.error(f"Expected 12 annotated clips, found {len(annotations)}")
    rows, behavior = [], []
    for annotation in annotations:
        row, counts = inspect(annotation, args.ffprobe)
        rows.append(row)
        behavior.extend(dict(session=row["session"], clip=row["clip"], label=label,
                             visible_annotation_records=count)
                        for label, count in sorted(counts.items()))
    keys = {(row["session"], row["clip"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate source identities")
    matches, member_count = scan_archive(args.archive, keys) if args.archive else ({}, None)
    for row in rows:
        key = row["session"], row["clip"]
        row["archive_status"] = ("not_inspected" if key not in matches else
                                 "candidate_member_found" if matches[key]["behaviour_20.npy"] == 1
                                 else "missing_or_duplicate")
        row["behaviour20_member_count"] = matches[key]["behaviour_20.npy"] if key in matches else None
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "clip_audit.csv", rows)
    write_csv(args.output / "manual_records.csv", behavior)
    (args.output / "audit_status.json").write_text(json.dumps({
        "clips": len(rows), "archive_inspected": args.archive is not None,
        "prediction_members": member_count, "archive_frame_and_timestamp_alignment_verified": False,
        "formal_evaluation_allowed": False,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
