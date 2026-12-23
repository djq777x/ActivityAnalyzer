"""Evaluate VLM baseline predictions against scene annotations and existing agent outputs."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, K_LABEL, RESULT_DIR, ROOT, REF_DIR, gt_by_query, load_ground_truth,
                    load_sampling, load_videos, match_intervals, merge_intervals)
from vlm_parse import parse_response

EXIST_POLICIES = {"Uniform": "VLM-Uniform", "TES-V2": "VLM-TES", "Full": "VLM-Dense"}
AGENT_MAP = {"Uniform": "Existing-Uniform", "TES-V2": "Existing-TES", "Full": "Existing-Full"}
BUDGETS = ["10%", "20%", "40%", "100%"]


def positive_windows_from_record(rec, parsed=None):
    if parsed is None:
        parsed = parse_response(rec.get("raw_text", ""))
    obs = set(int(w) for w in rec["windows"])
    if parsed.get("presence") != "是":
        return set(), parsed
    # 1) prefer evidence timestamps
    ev_ws = set()
    for t in parsed.get("evidence") or []:
        try:
            tt = float(t)
        except Exception:
            continue
        w = int(math.floor((tt + 1e-6) / 5.0))
        if w in obs:
            ev_ws.add(w)
    if ev_ws:
        return ev_ws, parsed
    # 2) event intervals intersected with observed 5s windows
    iv_ws = set()
    for s, e in parsed.get("events") or []:
        for w in obs:
            a, b = 5.0 * w, 5.0 * w + 5.0
            if min(e, b) - max(s, a) > 0.01:
                iv_ws.add(w)
    if iv_ws:
        return iv_ws, parsed
    # 3) positive but no timing evidence: mark all observed windows in block
    return set(obs), parsed


def runs_to_intervals(ws):
    ws = sorted(int(w) for w in ws)
    out = []
    for w in ws:
        if out and w == out[-1][1] // 5:
            out[-1] = (out[-1][0], (w + 1) * 5.0)
        else:
            out.append((w * 5.0, (w + 1) * 5.0))
    return [[float(a), float(b)] for a, b in out]


def load_records():
    p = RESULT_DIR / "vlm_responses.jsonl"
    recs = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                r["parsed"] = parse_response(r.get("raw_text", ""))
                r["parse_ok"] = bool(r["parsed"].get("parse_ok"))
                recs[r["id"]] = r
    return recs


def aggregate(recs, videos=None):
    gt = gt_by_query()
    groups = defaultdict(list)
    for r in recs.values():
        if videos and r["video"] not in videos:
            continue
        groups[(r["video"], r["behavior"], r["method"], r["budget"])].append(r)
    rows = []
    task_rows = []
    for (video, behavior, method, budget), rs in sorted(groups.items()):
        rs.sort(key=lambda x: x["block"])
        pos_w = set()
        states = []
        obs_w = set()
        confs = []
        prompt_tok = comp_tok = 0
        latency = 0.0
        n_calls = 0
        n_attempts = 0
        ok_blocks = 0
        refusal_blocks = 0
        failed_blocks = 0
        for r in rs:
            w, pr = positive_windows_from_record(r)
            pos_w |= w
            obs_w |= set(int(x) for x in r["windows"])
            states.append(pr.get("presence"))
            if pr.get("presence") == "是":
                ok_blocks += 1
            elif pr.get("presence") == "否":
                ok_blocks += 1
            elif pr.get("presence") == "证据不足":
                refusal_blocks += 1
            else:
                failed_blocks += 1
            if pr.get("confidence") is not None:
                confs.append(float(pr["confidence"]))
            n_calls += 1
            n_attempts += len(r.get("attempts") or [])
            latency += float(r.get("latency_s") or 0.0)
            u = r.get("usage") or {}
            prompt_tok += int(u.get("prompt_tokens") or 0)
            comp_tok += int(u.get("completion_tokens") or 0)
        if pos_w:
            presence = "是"
        elif all(s == "否" for s in states):
            presence = "否"
        else:
            presence = "证据不足"
        intervals = runs_to_intervals(pos_w) if presence == "是" else []
        count_pred = len(intervals)
        g = gt[(video, behavior)]
        rows.append({
            "video": video, "behavior": behavior, "method": method, "budget": budget,
            "presence_pred": presence, "presence_truth": bool(g["present"]),
            "count_pred": count_pred, "count_truth": g["count"],
            "intervals_pred": json.dumps(intervals), "intervals_gt": json.dumps(g["intervals"]),
            "n_blocks_expected": None, "n_blocks_called": n_calls, "n_windows": len(obs_w),
            "n_frames": sum(int(r.get("n_frames") or 0) for r in rs),
            "n_calls": n_calls, "n_attempts": n_attempts,
            "prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "total_tokens": prompt_tok + comp_tok,
            "model_latency_sum_s": round(latency, 3), "confidence_max": max(confs) if confs else None,
            "blocks_positive": sum(1 for r in rs if r["parsed"].get("presence") == "是"),
            "blocks_negative": sum(1 for r in rs if r["parsed"].get("presence") == "否"),
            "blocks_refused": refusal_blocks, "blocks_failed": failed_blocks,
            "parse_notes": json.dumps({str(k): int(v) for k, v in pd.Series([r["parsed"].get("parse_note") for r in rs]).value_counts().items()}),
        })

    pred_df = pd.DataFrame(rows)

    # per-task rows and metrics
    for r in pred_df.itertuples(index=False):
        gt_int = [tuple(x) for x in json.loads(r.intervals_gt)]
        pr_int = [tuple(x) for x in json.loads(r.intervals_pred)]
        refused = r.presence_pred == "证据不足"
        # existence
        tpres = bool(r.presence_truth)
        ppres = r.presence_pred == "是"
        correct = (r.presence_pred != "证据不足") and (ppres == tpres)
        task_rows.append({"video": r.video, "behavior": r.behavior, "method": r.method, "budget": r.budget,
                          "task": "existence", "actual": int(tpres), "pred": r.presence_pred,
                          "pred_binary": int(ppres), "answered": int(not refused), "correct": int(correct),
                          "loss": int(not correct), "AE": np.nan, "sq": np.nan,
                          "tp": np.nan, "pred_n": np.nan, "gt_n": np.nan, "occupied_error": np.nan,
                          "refused": int(refused)})
        # count
        ae = abs(r.count_pred - r.count_truth)
        task_rows.append({"video": r.video, "behavior": r.behavior, "method": r.method, "budget": r.budget,
                          "task": "count", "actual": r.count_truth, "pred": r.count_pred,
                          "pred_binary": np.nan, "answered": int(not refused), "correct": int(ae == 0),
                          "loss": ae / 8.0, "AE": ae, "sq": ae * ae,
                          "tp": np.nan, "pred_n": np.nan, "gt_n": np.nan, "occupied_error": np.nan,
                          "refused": int(refused)})
        # location
        for iou_thr, key in [(0.1, "tp"), (0.3, "tp30"), (0.5, "tp50")]:
            tp, _ = match_intervals(pr_int, gt_int, iou_thr)
            if iou_thr == 0.1:
                tp0 = tp
        dur_err = abs(sum(b - a for a, b in pr_int) - sum(b - a for a, b in gt_int))
        f1_01 = (2 * tp0 / (len(pr_int) + len(gt_int))) if (len(pr_int) + len(gt_int)) > 0 else 1.0
        task_rows.append({"video": r.video, "behavior": r.behavior, "method": r.method, "budget": r.budget,
                          "task": "location", "actual": len(gt_int), "pred": len(pr_int),
                          "pred_binary": np.nan, "answered": int(not refused),
                          "correct": int(f1_01 >= 0.9), "loss": 1.0 - f1_01,
                          "AE": np.nan, "sq": np.nan, "tp": tp0,
                          "tp30": match_intervals(pr_int, gt_int, 0.3)[0],
                          "tp50": match_intervals(pr_int, gt_int, 0.5)[0],
                          "pred_n": len(pr_int), "gt_n": len(gt_int), "occupied_error": dur_err,
                          "refused": int(refused)})
    task_df = pd.DataFrame(task_rows)
    return pred_df, task_df


def summarize(pred_df, task_df):
    out = []
    for (method, budget), grp in task_df.groupby(["method", "budget"]):
        ex = grp[grp.task == "existence"]
        co = grp[grp.task == "count"]
        lo = grp[grp.task == "location"]
        tp = int((ex.pred_binary == 1).sum() & 0)  # placeholder
        actual_pos = ex.actual.sum()
        pred_pos = ex.pred_binary.sum()
        correct = ex.correct.sum()
        tp = int(((ex.pred_binary == 1) & (ex.actual == 1)).sum())
        fp = int(((ex.pred_binary == 1) & (ex.actual == 0)).sum())
        fn = int(((ex.pred_binary == 0) & (ex.actual == 1)).sum())
        tn = int(((ex.pred_binary == 0) & (ex.actual == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
        answered = ex.answered.sum()
        answered_acc = correct / answered if answered else np.nan
        coverage = answered / len(ex) if len(ex) else np.nan
        # location micro
        tp01, tp03, tp50 = lo.tp.sum(), lo.tp30.sum(), lo.tp50.sum()
        pn, gn = lo.pred_n.sum(), lo.gt_n.sum()
        loc_p = tp01 / pn if pn else np.nan
        loc_r = tp01 / gn if gn else np.nan
        loc_f1 = 2 * tp01 / (pn + gn) if pn + gn else np.nan
        p30 = tp03 / pn if pn else np.nan
        r30 = tp03 / gn if gn else np.nan
        f30 = 2 * tp03 / (pn + gn) if pn + gn else np.nan
        p50 = tp50 / pn if pn else np.nan
        r50 = tp50 / gn if gn else np.nan
        f50 = 2 * tp50 / (pn + gn) if pn + gn else np.nan
        refused_all = grp.refused.mean()
        ans_mask = grp.refused == 0
        ans_acc_all = grp.loc[ans_mask, "correct"].mean() if ans_mask.any() else np.nan
        overall_correct = grp.correct.mean()
        out.append({
            "method": method, "budget": budget, "n_queries": len(grp), "existence_n": len(ex),
            "accuracy": correct / len(ex), "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "answer_coverage": coverage, "refusal_rate": 1 - coverage, "answered_accuracy": answered_acc,
            "count_mae": co.AE.mean(), "count_rmse": math.sqrt(co.sq.mean()), "count_exact_rate": co.correct.mean(),
            "count_over": int(((co.pred - co.actual) > 0).sum()), "count_under": int(((co.pred - co.actual) < 0).sum()),
            "count_pos_mae": co.loc[co.actual > 0, "AE"].mean() if (co.actual > 0).any() else np.nan,
            "loc_precision_01": loc_p, "loc_recall_01": loc_r, "loc_f1_01": loc_f1,
            "loc_f1_03": f30, "loc_f1_05": f50,
            "loc_tp_01": int(tp01), "loc_tp_03": int(tp03), "loc_tp_05": int(tp50),
            "loc_pred_n": int(pn), "loc_gt_n": int(gn),
            "loc_success_rate": lo.correct.mean(), "duration_mae_s": lo.occupied_error.mean(),
            "overall_refusal_rate_all_tasks": refused_all,
            "answered_accuracy_all_tasks": ans_acc_all,
            "overall_correct_completion": overall_correct,
            "tsr": overall_correct,
        })
    return pd.DataFrame(out)


def efficiency_summary(pred_df):
    out = []
    for (method, budget), g in pred_df.groupby(["method", "budget"]):
        out.append({"method": method, "budget": budget, "queries": len(g),
                    "mean_windows": g.n_windows.mean(), "mean_frames": g.n_frames.mean(),
                    "total_frames": int(g.n_frames.sum()), "total_windows": int(g.n_windows.sum()),
                    "total_calls": int(g.n_calls.sum()), "mean_calls": g.n_calls.mean(),
                    "total_attempts": int(g.n_attempts.sum()),
                    "mean_prompt_tokens": g.prompt_tokens.mean(), "total_prompt_tokens": int(g.prompt_tokens.sum()),
                    "total_completion_tokens": int(g.completion_tokens.sum()),
                    "mean_total_tokens": g.total_tokens.mean(), "total_tokens": int(g.total_tokens.sum()),
                    "mean_model_latency_s": g.model_latency_sum_s.mean(),
                    "total_model_latency_s": g.model_latency_sum_s.sum(),
                    "refused_queries": int((g.presence_pred == "证据不足").sum())})
    return pd.DataFrame(out)


def existing_agent_tables(videos):
    rec = pd.read_csv(REF_DIR / "recognition.csv")
    rec = rec[rec.video.isin(videos)]
    rows = []
    for r in rec.itertuples(index=False):
        rows.append({"video": r.video, "behavior": r.target, "policy": r.policy, "k": int(r.k), "task": r.task,
                     "used": r.used, "loss": r.loss, "success": int(r.success), "actual": r.actual, "pred": r.pred,
                     "tp": r.tp, "tp30": r.tp30, "tp50": r.tp50, "occupied_error": r.occupied_error,
                     "AE": r.AE, "sq": r.sq})
    raw = pd.DataFrame(rows)
    # Full: keep one copy per video/target/task (all k duplicates are identical)
    full = raw[raw.policy == "Full"].drop_duplicates(["video", "behavior", "task"]) if len(raw) else raw
    uni_tes = raw[raw.policy.isin(["Uniform", "TES-V2"])].copy()
    uni_tes["budget"] = uni_tes.k.map({12: "10%", 24: "20%", 48: "40%"})
    full["budget"] = "100%"
    df = pd.concat([uni_tes, full], ignore_index=True)
    out = []
    for (policy, budget), g in df.groupby(["policy", "budget"]):
        ex = g[g.task == "existence"]
        co = g[g.task == "count"]
        lo = g[g.task == "location"]
        # derive binary prediction from success and truth
        actual = (ex.actual > 0).astype(int).values
        success = ex.success.values
        pred_bin = np.where(success == 1, actual, 1 - actual)
        tp = int(((pred_bin == 1) & (actual == 1)).sum())
        fp = int(((pred_bin == 1) & (actual == 0)).sum())
        fn = int(((pred_bin == 0) & (actual == 1)).sum())
        tn = int(((pred_bin == 0) & (actual == 0)).sum())
        pn, gn = int(lo.pred.sum()), int(lo.actual.sum())
        tp01, tp03, tp50 = int(lo.tp.sum()), int(lo.tp30.sum()), int(lo.tp50.sum())
        out.append({
            "policy": policy, "budget": budget, "method": AGENT_MAP[policy],
            "accuracy": success.mean(), "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            "count_mae": co.AE.mean(), "count_rmse": math.sqrt(co.sq.mean()),
            "count_exact_rate": (co.AE == 0).mean(),
            "loc_f1_01": 2 * tp01 / (pn + gn) if pn + gn else np.nan,
            "loc_f1_03": 2 * tp03 / (pn + gn) if pn + gn else np.nan,
            "loc_f1_05": 2 * tp50 / (pn + gn) if pn + gn else np.nan,
            "loc_tp_01": tp01, "loc_pred_n": pn, "loc_gt_n": gn,
            "loc_success_rate": lo.success.mean(), "duration_mae_s": lo.occupied_error.mean(),
            "answer_coverage": 1.0, "refusal_rate": 0.0, "answered_accuracy": success.mean(),
            "overall_correct_completion": g.success.mean(),
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--tag", default="all")
    args = ap.parse_args()
    recs = load_records()
    videos = set(args.videos) if args.videos else set(load_videos())
    pred_df, task_df = aggregate(recs, videos)
    summary = summarize(pred_df, task_df)
    eff = efficiency_summary(pred_df)
    outdir = RESULT_DIR / args.tag if args.tag != "all" else RESULT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(outdir / "predictions.csv", index=False, encoding="utf-8-sig")
    task_df.to_csv(outdir / "per_task_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(outdir / "summary.csv", index=False, encoding="utf-8-sig")
    eff.to_csv(outdir / "efficiency.csv", index=False, encoding="utf-8-sig")
    ex_agent = existing_agent_tables(sorted(videos))
    ex_agent.to_csv(outdir / "existing_agent_summary.csv", index=False, encoding="utf-8-sig")
    print("predictions", len(pred_df), "task rows", len(task_df))
    cols = ["method", "budget", "accuracy", "count_mae", "loc_f1_01", "loc_f1_03", "loc_f1_05", "refusal_rate", "overall_correct_completion"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nExisting agent:")
    print(ex_agent[["method", "budget", "accuracy", "count_mae", "loc_f1_01", "loc_f1_03", "loc_f1_05", "overall_correct_completion"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nEfficiency:")
    print(eff[["method", "budget", "mean_windows", "mean_frames", "total_calls", "mean_total_tokens", "mean_model_latency_s"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
