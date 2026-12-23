"""Input, selection and frame-extraction audit."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, DATA_DIR, FRAME_DIR, JSON_PATH, REF_DIR, RESULT_DIR, ROOT, load_ground_truth,
                    load_project, load_sampling, load_videos, load_windows, valid_windows_by_video)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024) if limit is None else f.read(min(1024 * 1024, limit))
            if not b:
                break
            h.update(b)
            if limit is not None:
                limit -= len(b)
                if limit <= 0:
                    break
    return h.hexdigest()


def main():
    out = {}
    d = load_project()
    out["json_sha256"] = sha256(JSON_PATH)
    out["json_reference_sha256_from_workstation_md"] = "a31881422523cd24efc3757e841f8474fbfe624c664f0d05beb37dfbffbf584a"
    out["n_videos_json"] = len(d["videos"])
    out["n_events_raw"] = len(d["events"])
    raw_counts = pd.Series([e["class"] for e in d["events"]]).value_counts().to_dict()
    out["raw_event_counts"] = raw_counts
    ev = load_ground_truth()
    out["n_events_after_invalid_window_exclusion"] = len(ev)
    out["event_counts_after_exclusion"] = pd.Series([e["class"] for e in ev]).value_counts().to_dict()
    out["events_4class_after_exclusion"] = int(sum(1 for e in ev if e["class"] in CLASSES))
    w = load_windows()
    out["windows_total"] = len(w)
    out["windows_valid"] = int(sum(w.values()))
    out["invalid_windows"] = [[k[0], k[1]] for k, v in w.items() if not v]
    vw = valid_windows_by_video()
    out["valid_windows_by_video"] = {k: len(v) for k, v in vw.items()}
    # sampling audit
    sm = load_sampling()
    rows = []
    for (video, task, method, k), ids in sm.items():
        rows.append({"video": video, "task": task, "method": method, "k": k, "n": len(ids),
                     "valid_in_set": sum(1 for x in ids if w.get((video, x), False)),
                     "unique": len(set(ids))})
    sdf = pd.DataFrame(rows)
    out["sampling_rows"] = int(len(sdf))
    out["sampling_n_mismatch"] = int((sdf.n != sdf.k).sum())
    out["sampling_invalid_selected"] = int((sdf.n != sdf.valid_in_set).sum())
    out["sampling_duplicate_in_row"] = int((sdf.unique != sdf.n).sum())
    # uniform identical across tasks
    uni = sm
    same = True
    for video in vw:
        for k in (12, 24, 48):
            sets = [tuple(sm[(video, t, "Uniform", k)]) for t in CLASSES]
            if len(set(sets)) != 1:
                same = False
    out["uniform_identical_across_tasks"] = same
    # frame meta
    fm_path = FRAME_DIR / "frame_meta.csv"
    if fm_path.exists():
        fm = pd.read_csv(fm_path)
        fm["ok"] = fm.ok.astype(bool)
        out["frame_rows"] = int(len(fm))
        out["frame_failed"] = int((~fm.ok).sum())
        good = fm[fm.ok].copy()
        good["err"] = good.actual_pos_s - good.requested_t
        out["frame_pos_err_mean_s"] = float(good.err.mean())
        out["frame_pos_err_max_abs_s"] = float(good.err.abs().max())
        out["frame_pos_err_p95_abs_s"] = float(good.err.abs().quantile(0.95))
        out["frame_bytes_total"] = int(good.bytes.sum())
    # remote source mapping hash comparison for local files
    ref_map = REF_DIR / "source_mapping.csv"
    if ref_map.exists():
        rm = pd.read_csv(ref_map)
        mism = []
        for r in rm.itertuples(index=False):
            p = DATA_DIR / (r.video + ".mp4")
            if not p.exists():
                mism.append([r.video, "missing"])
            else:
                # hash entire file for small files; all are <150MB so fine
                h = sha256(p)
                if h != r.sha256:
                    mism.append([r.video, "sha_mismatch", h, r.sha256])
        out["remote_source_mapping_mismatches"] = mism
    (RESULT_DIR / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:3500])


if __name__ == "__main__":
    main()
