"""Post-hoc per-category analysis of saved frame predictions (no model, no GPU).
Groups come from the official DoTA annotations: accident_name, ego_involve, night.
Primary frame set = Simple-TAD (frame_id >= 15). AUC within a group uses only that group's videos (their normal and
anomalous frames). 95% CIs: video-level bootstrap (videos resampled with replacement within the group).
P/R/F1 use the validation-selected threshold stored in final_metrics_<tag>.json (never re-tuned on test).

  python tools/per_class_analysis.py --split test --tag best
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = "outputs/r2plus1d_scratch"


def boot_auc(df, n_boot, rng):
    vids = df.video_id.unique()
    by = {v: g for v, g in df.groupby("video_id")}
    ys = {v: g.ground_truth.to_numpy() for v, g in by.items()}
    ss = {v: g.anomaly_score.to_numpy() for v, g in by.items()}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(vids, len(vids), replace=True)
        y = np.concatenate([ys[v] for v in pick]); s = np.concatenate([ss[v] for v in pick])
        if 0 < y.sum() < len(y):
            out.append(roc_auc_score(y, s))
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def metrics(df, thr, n_boot, rng):
    y, s = df.ground_truth.to_numpy(), df.anomaly_score.to_numpy()
    r = {"videos": df.video_id.nunique(), "frames": len(df), "pos_rate": y.mean()}
    if 0 < y.sum() < len(y):
        r["auc"] = roc_auc_score(y, s); r["ap"] = average_precision_score(y, s)
        lo, hi = boot_auc(df, n_boot, rng); r["auc_ci_lo"], r["auc_ci_hi"] = lo, hi
    p = s >= thr; tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    r["precision"] = tp / max(1, tp + fp); r["recall"] = tp / max(1, tp + fn)
    r["f1"] = 2 * r["precision"] * r["recall"] / max(1e-12, r["precision"] + r["recall"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "validation"]); ap.add_argument("--tag", default="best")
    ap.add_argument("--anno", default="data/DoTA/dataset/annotations"); ap.add_argument("--min-frame", type=int, default=15)
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pred = pd.read_csv(f"{OUT}/predictions/{a.split}/{a.split}_predictions_{a.tag}.csv.gz")
    thr = json.load(open(f"{OUT}/reports/final_metrics_{a.tag}.json"))["validation"]["simpletad_t>=15"]["threshold"]
    meta = []
    for v in pred.video_id.unique():
        d = json.load(open(os.path.join(a.anno, f"{v}.json")))
        meta.append({"video_id": v, "accident_name": d["accident_name"], "ego": "ego" if d["ego_involve"] else "non-ego",
                     "time": "night" if d["night"] else "day"})
    df = pred[pred.frame_id >= a.min_frame].merge(pd.DataFrame(meta), on="video_id", how="left")
    assert df.accident_name.notna().all()
    rng = np.random.default_rng(a.seed)
    rows = [{"grouping": "overall", "group": "all", **metrics(df, thr, a.boot, rng)}]
    for col in ["accident_name", "ego", "time"]:
        for g, sub in df.groupby(col):
            rows.append({"grouping": col, "group": g, **metrics(sub, thr, a.boot, rng)})
    for (g, e), sub in df.groupby(["accident_name", "ego"]):
        rows.append({"grouping": "accident_name x ego", "group": f"{g} / {e}", **metrics(sub, thr, a.boot, rng)})
    res = pd.DataFrame(rows)
    path = f"{OUT}/reports/per_class_{a.split}_{a.tag}.csv"
    res.to_csv(path, index=False, float_format="%.5f")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(res.round(4).to_string(index=False))
    print(f"threshold (from validation) = {thr:.4f}; wrote {path}")


if __name__ == "__main__":
    main()
