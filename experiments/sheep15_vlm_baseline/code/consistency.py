"""Consistency between VLM predictions and the frozen specialized full-scan agent.

The full scan is a reference prediction, not ground truth. Only existence (binary)
and event-count consistency can be computed because the frozen recognition tables
do not expose interval-level predictions.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REF = ROOT / "reference" / "remote_workstation_formal"
DISP = {"Dense": "VLM-Dense", "Uniform": "VLM-Uniform", "TES-V2": "VLM-TES"}


def kappa(a, b):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return np.nan
    po = (a == b).mean()
    pa1, pb1 = a.mean(), b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if abs(1 - pe) < 1e-12:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def main():
    pred = pd.read_csv(R / "predictions.csv")
    rec = pd.read_csv(REF / "recognition.csv")
    full = rec[rec.policy == "Full"].drop_duplicates(["video", "target", "task"])
    ex = full[full.task == "existence"][["video", "target", "actual", "pred", "success"]].copy()
    ex["ex_positive"] = (ex["pred"] > 0).astype(int)
    ex["vlm_positive_ref"] = (ex["actual"] > 0).astype(int)
    ex = ex.rename(columns={"target": "behavior"})
    df = pred.merge(ex[["video", "behavior", "ex_positive", "vlm_positive_ref"]], on=["video", "behavior"], how="left")
    assert df.ex_positive.notna().all(), "missing full-scan rows"
    rows = []
    for (method, budget), g in df.groupby(["method", "budget"]):
        ans = g[g.presence_pred != "证据不足"].copy()
        vp = (ans.presence_pred == "是").astype(int).values
        ep = ans.ex_positive.astype(int).values
        both_pos = int(((vp == 1) & (ep == 1)).sum())
        vlm_only = int(((vp == 1) & (ep == 0)).sum())
        ex_only = int(((vp == 0) & (ep == 1)).sum())
        both_neg = int(((vp == 0) & (ep == 0)).sum())
        vc = ans.count_pred.astype(float).values
        # existing full-scan count predictions come from the count task rows
        ex_cnt = full[full.task == "count"][["video", "target", "pred"]].rename(
            columns={"target": "behavior", "pred": "ex_count"})
        ans = ans.merge(ex_cnt, on=["video", "behavior"], how="left")
        vc = ans.count_pred.astype(float).values
        ec = ans.ex_count.astype(float).values
        rho = pd.Series(vc).corr(pd.Series(ec), method="pearson") if len(vc) > 2 else np.nan
        spear = pd.Series(vc).corr(pd.Series(ec), method="spearman") if len(vc) > 2 else np.nan
        rows.append({
            "method": DISP.get(method, method), "budget": budget,
            "n_answered": len(ans), "n_refused": len(g) - len(ans),
            "exist_agreement": (vp == ep).mean() if len(ans) else np.nan,
            "cohen_kappa": kappa(vp, ep),
            "both_positive": both_pos, "vlm_only_positive": vlm_only,
            "existing_only_positive": ex_only, "both_negative": both_neg,
            "mean_abs_count_diff": np.abs(vc - ec).mean() if len(ans) else np.nan,
            "count_pearson": rho, "count_spearman": spear,
            "count_exact_agree": (vc == ec).mean() if len(ans) else np.nan,
        })
    out = pd.DataFrame(rows)
    out.to_csv(R / "consistency_vs_fullscan.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
