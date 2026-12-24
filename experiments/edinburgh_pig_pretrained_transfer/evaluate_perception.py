"""Evaluate annotated frames, window-local tracks and scene evidence independently."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception import capture_times

MAPPING = {"Lying":"lying", "Sleeping":"sleep", "Investigating":"investigating",
           "Eating":"eat", "Walking":"walk"}
TARGETS = list(MAPPING.values())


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


def ap(records, gt_count):
    if not gt_count:
        return None
    ordered = sorted(records, key=lambda p: -p[0])
    tp = np.cumsum([p[1] for p in ordered])
    if not len(tp):
        return 0.0
    recalls = tp / gt_count
    precisions = tp / np.arange(1, len(tp)+1)
    envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    values = np.zeros(101)
    positions = np.searchsorted(recalls, np.linspace(0,1,101))
    keep = positions < len(tp)
    values[keep] = envelope[positions[keep]]
    return float(values.mean())


def intervals(mask, boundaries):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(boundaries[edges[::2]], boundaries[edges[1::2]]))


def time_pairs(first, second, threshold):
    if not first or not second:
        return 0
    a, b = np.asarray(first)[:,None,:], np.asarray(second)[None,:,:]
    inter = np.maximum(0, np.minimum(a[...,1], b[...,1])-np.maximum(a[...,0], b[...,0]))
    union = (a[...,1]-a[...,0])+(b[...,1]-b[...,0])-inter
    return len(match(inter/union, threshold))


def track_events(rows, times):
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_id"], row["window_id"], row["track_id"]].append(row)
    for (video, window, track), records in groups.items():
        run = []
        def close(part):
            tail = int(part[-1]["frame_id"])
            end = times[tail+1] if tail+1<len(times) else times[tail]+float(np.median(np.diff(times)))
            return dict(video_id=video, window_id=window, track_id=track,
                        event_id=f"{video}:{window}:{track}:{part[0]['frame_id']}",
                        behavior=part[0]["behavior"], start_time=part[0]["timestamp"],
                        end_time=min(end,5*(int(window)+1)),
                        mean_confidence=float(np.mean([float(r["confidence"]) for r in part])))
        for record in records:
            if run and (record["behavior"]!=run[-1]["behavior"] or int(record["frame_id"])!=int(run[-1]["frame_id"])+1):
                yield close(run)
                run=[]
            run.append(record)
        if run:
            yield close(run)


def evaluate(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.predictions/"model_run.json").read_text())
    names = {int(key):value for key,value in meta["names"].items()}
    thresholds = np.arange(50,96,5)/100
    category_counts, confusion = Counter(), Counter()
    detections = defaultdict(list)
    per_video, events, latency, identity_results, statistics, identities = [], [], [], [], [], []
    run_files = sorted(args.predictions.glob("*/*/run.json"))
    if len(run_files) != 12:
        raise ValueError("Expected 12 real-prediction caches")
    for run in run_files:
        metrics = json.loads(run.read_text())
        key = metrics["video_id"]
        source = args.annotated / key
        times=capture_times(source)
        bound=np.r_[times[::3],times[-1]+np.median(np.diff(times))]
        grid, expected = ground_grid(source/"output.json")
        raw = defaultdict(list)
        for row in csv_rows(run.with_name("ap.csv")):
            name=names[int(row["class_id"])]
            raw[int(row["frame_id"])].append((MAPPING.get(name,name), box(row), float(row["confidence"])))
        track_rows=csv_rows(run.with_name("tracks.csv"))
        tracked=defaultdict(list)
        for row in track_rows:
            frame=int(row["frame_id"])
            assert abs(float(row["timestamp"])-times[frame])<1e-6 and int(row["window_id"])==int(times[frame]//5)
            tracked[frame].append((row["track_id"], MAPPING.get(row["behavior"],row["behavior"]), box(row)))
        write(run.with_name("track_events.csv"), list(track_events(track_rows,times)))
        valid=np.array([len(frame)==expected for frame in grid])
        gmask={c:np.zeros(600,dtype=bool) for c in TARGETS}
        pmask={c:np.zeros(600,dtype=bool) for c in TARGETS}
        pair_counts=defaultdict(Counter)
        totals=defaultdict(Counter)
        local_counts=Counter()
        all_labels=sorted({ref[1] for frame in grid for ref in frame})
        for sample, ground in enumerate(grid):
            if not valid[sample]:
                continue
            frame=sample*3
            preds=raw[frame]
            selected=[row for row in preds if row[2]>=0.25]
            paired=match(spatial([r[2] for r in ground],[r[1] for r in selected]),.5) if ground and selected else []
            left={a for a,_ in paired};right={b for _,b in paired}
            confusion.update((ground[a][1],selected[b][0]) for a,b in paired)
            confusion.update((ref[1],"(missed)") for i,ref in enumerate(ground) if i not in left)
            confusion.update(("(background)",row[0]) for i,row in enumerate(selected) if i not in right)
            local_tracks=tracked[frame]
            window=int(times[frame]//5)
            totals[window].update(ground=len(ground),predicted=len(local_tracks))
            if ground and local_tracks:
                comparison=spatial([r[2] for r in ground],[r[2] for r in local_tracks])
                for i,j in zip(*np.nonzero(comparison>=.5)):
                    pair_counts[window][ground[i][0],local_tracks[j][0]]+=1
            for label in TARGETS:
                truth=[r[2] for r in ground if r[1]==label]
                proposed=sorted((r for r in preds if r[0]==label),key=lambda r:-r[2])
                confident=[r[1] for r in proposed if r[2]>=.25]
                gmask[label][sample]=bool(truth)
                pmask[label][sample]=any(row[1]==label for row in local_tracks)
                correct=len(match(spatial(truth,confident),.5)) if truth and confident else 0
                local_counts.update({(label,"tp"):correct,(label,"fp"):len(confident)-correct,
                                     (label,"fn"):len(truth)-correct,(label,"gt"):len(truth)})
                matrix=spatial([r[1] for r in proposed],truth) if truth and proposed else np.zeros((len(proposed),len(truth)))
                for k, threshold in enumerate(thresholds):
                    used=np.zeros(len(truth),dtype=bool)
                    for row, prediction in zip(matrix,proposed):
                        scores=np.where(used,-1,row)
                        found=len(scores)>0 and scores.max()>=threshold
                        if found:
                            used[scores.argmax()]=True
                        detections[label,k].append((prediction[2],found))
        for window,count in totals.items():
            pairs=pair_counts[window]
            a,b=sorted({x[0] for x in pairs}), sorted({x[1] for x in pairs})
            matrix=np.array([[pairs[x,y] for y in b] for x in a])
            tp=0
            if matrix.size:
                i,j=linear_sum_assignment(-matrix)
                tp=int(matrix[i,j].sum())
            identity_results.append(dict(video_id=key,window_id=window,IDTP=tp,
                                         IDFP=count["predicted"]-tp,IDFN=count["ground"]-tp))
        for label in TARGETS:
            per_video.append(dict(video_id=key,behavior=label,scored_frames=int(valid.sum()),
                                  **prf(*(local_counts[label,m] for m in ("tp","fp","fn")))))
            gt=intervals(gmask[label],bound); pred=intervals(pmask[label],bound)
            for threshold in (.1,.3,.5):
                n=time_pairs(gt,pred,threshold)
                events.append(dict(video_id=key,behavior=label,tiou=threshold,reference=len(gt),
                                   predicted=len(pred),**prf(n,len(pred)-n,len(gt)-n)))
        for label in all_labels:
            counts=np.array([sum(ref[1]==label for ref in frame) if keep else 0
                             for frame,keep in zip(grid,valid)])
            segments=intervals(counts>0,bound)
            statistics.append(dict(video_id=key,behavior=label,instances=int(counts.sum()),
                                   events=len(segments),scene_seconds=sum(end-start for start,end in segments),
                                   instance_seconds=float(counts@np.diff(bound)),scored_frames=int(valid.sum())))
        category_counts.update(local_counts)
        latency.append({k:v for k,v in metrics.items() if k!="provenance"} |
                       {"inference_fps":metrics["frames"]/metrics["inference_seconds"],
                        "end_to_end_fps":metrics["frames"]/metrics["end_to_end_seconds"]})
        print(key, int(valid.sum()), len(track_rows), flush=True)
    classifiers=[]
    for label in TARGETS:
        aps=[ap(detections[label,k],category_counts[label,"gt"]) for k in range(len(thresholds))]
        classifiers.append(dict(behavior=label,AP50=aps[0],AP50_95=float(np.mean(aps)),
                                **prf(*(category_counts[label,m] for m in ("tp","fp","fn")))))
    total=prf(*(sum(x[m] for x in classifiers) for m in ("tp","fp","fn")))
    identities=[sum(row[key] for row in identity_results) for key in ["IDTP","IDFP","IDFN"]]
    write(output/"tracking_metrics.csv",[dict(method="window_scoped_IDF1_IoU50",
          IDTP=identities[0],IDFP=identities[1],IDFN=identities[2],IDF1=prf(*identities)["f1"],
          HOTA="",HOTA_status="not_measured")])
    write(output/"tracking_by_window.csv",identity_results)
    write(output/"per_class_metrics.csv",classifiers)
    write(output/"behavior_detection_metrics.csv",[dict(labels=len(TARGETS),mAP50=np.mean([x["AP50"] for x in classifiers]),
          mAP50_95=np.mean([x["AP50_95"] for x in classifiers]),Macro_F1=np.mean([x["f1"] for x in classifiers]),
          Micro_F1=total["f1"],**total)])
    write(output/"per_video_metrics.csv",per_video)
    write(output/"event_detection_metrics.csv",events)
    write(output/"annotation_statistics.csv",statistics)
    write(output/"inference_latency.csv",latency)
    write(output/"confusion_counts.csv",[dict(ground=a,predicted=b,count=n) for (a,b),n in sorted(confusion.items())])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("annotated","predictions","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    evaluate(parser.parse_args())


if __name__=="__main__":
    main()
