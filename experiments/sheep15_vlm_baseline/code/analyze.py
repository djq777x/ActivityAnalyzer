"""Generate breakdown tables and case lists from evaluated outputs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULT_DIR, load_videos


def metrics_from_tasks(g):
    ex = g[g.task == "existence"]
    co = g[g.task == "count"]
    lo = g[g.task == "location"]
    actual = ex.actual.values
    pb = ex.pred_binary.values
    tp = int(((pb == 1) & (actual == 1)).sum())
    fp = int(((pb == 1) & (actual == 0)).sum())
    fn = int(((pb == 0) & (actual == 1)).sum())
    pn, gn = int(pd.to_numeric(lo.pred, errors="coerce").sum()), int(pd.to_numeric(lo.actual, errors="coerce").sum())
    tp01, tp03, tp50 = int(lo.tp.sum()), int(lo.tp30.sum()), int(lo.tp50.sum())
    return {
        "n": len(ex), "accuracy": ex.correct.mean(),
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "refusal_rate": ex.refused.mean(),
        "count_mae": co.AE.mean(), "count_exact_rate": co.correct.mean(),
        "loc_f1_01": 2 * tp01 / (pn + gn) if pn + gn else np.nan,
        "loc_f1_03": 2 * tp03 / (pn + gn) if pn + gn else np.nan,
        "loc_f1_05": 2 * tp50 / (pn + gn) if pn + gn else np.nan,
        "duration_mae_s": lo.occupied_error.mean(),
        "tsr": g.correct.mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(RESULT_DIR))
    args = ap.parse_args()
    d = Path(args.dir)
    pred = pd.read_csv(d / "predictions.csv")
    tasks = pd.read_csv(d / "per_task_scores.csv")
    videos = load_videos()
    cam = {v: videos[v]["camera"] for v in videos}
    pred["camera"] = pred.video.map(cam)
    tasks["camera"] = tasks.video.map(cam)

    rows = []
    for (m, b, c), g in tasks.groupby(["method", "budget", "behavior"]):
        r = {"method": m, "budget": b, "behavior": c}
        r.update(metrics_from_tasks(g))
        rows.append(r)
    pd.DataFrame(rows).to_csv(d / "by_class.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (m, b, c), g in tasks.groupby(["method", "budget", "camera"]):
        r = {"method": m, "budget": b, "camera": c}
        r.update(metrics_from_tasks(g))
        rows.append(r)
    pd.DataFrame(rows).to_csv(d / "by_camera.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (v, m, b, c), g in tasks.groupby(["video", "method", "budget", "behavior"]):
        r = {"video": v, "method": m, "budget": b, "behavior": c}
        r.update(metrics_from_tasks(g))
        rows.append(r)
    pd.DataFrame(rows).to_csv(d / "per_video_class.csv", index=False, encoding="utf-8-sig")

    # cost / utilisation totals
    eff = pd.read_csv(d / "efficiency.csv")
    tot = {"total_calls": int(eff.total_calls.sum()), "total_windows": int(eff.total_windows.sum()),
           "total_frames": int(eff.total_frames.sum()), "total_prompt_tokens": int(eff.total_prompt_tokens.sum()),
           "total_completion_tokens": int(eff.total_completion_tokens.sum()),
           "total_tokens": int(eff.total_tokens.sum()),
           "total_model_latency_s": float(eff.total_model_latency_s.sum()),
           "by_method": eff.groupby("method")[["total_calls", "total_frames", "total_tokens", "total_model_latency_s"]].sum().to_dict("index")}
    (d / "cost_totals.json").write_text(json.dumps(tot, ensure_ascii=False, indent=2), encoding="utf-8")

    # case list: for each method/budget, pick representative correct/wrong/refusal examples
    cases = []
    base = pred[["video", "behavior", "method", "budget", "presence_pred", "presence_truth", "count_pred",
                 "count_truth", "intervals_pred", "intervals_gt", "total_tokens", "n_windows", "n_frames"]].copy()
    for r in base.itertuples(index=False):
        refused = r.presence_pred == "证据不足"
        correct = (not refused) and ((r.presence_pred == "是") == bool(r.presence_truth))
        kind = "refusal" if refused else ("correct_positive" if correct and r.presence_truth else
                                         ("correct_negative" if correct else "error"))
        cases.append({**r._asdict(), "kind": kind,
                      "count_error": abs(int(r.count_pred) - int(r.count_truth))})
    cdf = pd.DataFrame(cases)
    cdf.to_csv(d / "cases.csv", index=False, encoding="utf-8-sig")
    print("written breakdowns and cases", len(cdf))


if __name__ == "__main__":
    main()
