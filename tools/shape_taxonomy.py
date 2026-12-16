"""All score-curve error shapes per test video (one threshold per model, max TPR-FPR), and where the lost AUC comes from.  PYTHONPATH=. python tools/shape_taxonomy.py"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); F = {"MOVAD": "outputs/external/movad/v4_2.csv.gz", "baseline": "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz"}; keep = set(pd.read_csv(F["MOVAD"]).video_id)
def longest(a):
    b = c = 0
    for v in a: c = c + 1 if v else 0; b = max(b, c)
    return b
for m, f in F.items():
    d = pd.read_csv(f); d = d[(d.frame_id >= 4) & d.video_id.isin(keep)].sort_values(["video_id", "frame_id"]).reset_index(drop=True); s, e = (d.video_id.map(lambda v: meta[v][k]).to_numpy() for k in ("anomaly_start", "anomaly_end")); t, x = d.frame_id.to_numpy(), d.anomaly_score.to_numpy()
    y = (t >= s) & (t < e); fp, tp, th = roc_curve(y, x); d["a"] = x >= th[np.argmax(tp - fp)]; R = []
    for v, g in d.groupby("video_id"):
        S, E = meta[v]["anomaly_start"], meta[v]["anomaly_end"]; a = g.set_index("frame_id").a; q = a.loc[S:E - 1].to_numpy(); n = np.nan
        if not len(q): continue
        miss = q.mean() < .2; on = np.flatnonzero(q); pre, post = a.loc[:S - 11].to_numpy(), a.loc[E + 15:].to_numpy(); b5, a5 = a.loc[S - 5:S - 1].to_numpy(), a.loc[E:E + 4].to_numpy(); nf = len(pre) + len(post); floor = (pre.sum() + post.sum()) / nf > .5 if nf >= 10 else n
        R.append({"ego": meta[v]["anomaly_class"].startswith("ego"), "missed": miss, "rises late >=0.5s": (not miss) and on[0] >= 5, "rises early (on all 0.5s before)": b5.all() if len(b5) == 5 else n, "switches off late (on all 0.5s after)": a5.all() if len(a5) == 5 else n,
                  "switches off early (off all last 0.5s)": (not miss) and not q[-5:].any() if len(q) >= 10 else n, "drops out in the middle >=0.5s": (not miss) and longest(~q[on[0]:on[-1] + 1]) >= 5 if len(on) else False, "false peak far away >=0.5s": (max(longest(pre), longest(post)) >= 5 and not floor) if nf >= 10 else n, "high floor": floor})
    r = pd.DataFrame(R); err = r.drop(columns="ego"); print(f"\n{m}  ({len(r)} videos)   all | ego | non-ego")
    for c in err: print(f"  {c:40s}", *[f"{100 * q[c].astype(float).mean():.0f}%" for q in (r, r[r.ego], r[~r.ego])])
    k = (err.fillna(False).astype(bool)).sum(axis=1); print("  shapes per video: none %.0f%%, one %.0f%%, two or more %.0f%%" % tuple(100 * np.array([(k == 0).mean(), (k == 1).mean(), (k > 1).mean()])))
    # lost AUC = share of (accident, normal) pairs in the wrong order, split by where the frame is; each row sums to the same total
    ego = d.video_id.map(lambda v: meta[v]["anomaly_class"].startswith("ego")).to_numpy(); L = 100 * (1 - roc_auc_score(y, x)); P = y.sum(); N = (~y).sum(); sp, sn = np.sort(x[y]), np.sort(x[~y])
    lp = np.zeros(len(x)); lp[y] = 1 - (np.searchsorted(sn, x[y], "left") + np.searchsorted(sn, x[y], "right")) / 2 / N; ln = np.zeros(len(x)); ln[~y] = (P - np.searchsorted(sp, x[~y], "left") + 0.) ; ln[~y] = 1 - (2 * P - np.searchsorted(sp, x[~y], "left") - np.searchsorted(sp, x[~y], "right")) / 2 / P
    print(f"  lost AUC {L:.1f} points. By normal frame:", {z: f"{100 * ln[q].sum() / N:.1f} ({100 * q.sum() / N:.0f}% of frames)" for z, q in {"<=1s before": (t < s) & (t >= s - 10), "<=1s after": (t >= e) & (t < e + 10), "far before": t < s - 10, "far after": t >= e + 10}.items()})
    A = y & (t < s + 10); B = y & ~A & (t >= e - 5); print("    By accident frame:", {z: f"{100 * lp[q].sum() / P:.1f} ({100 * q.sum() / P:.0f}%)" for z, q in {"first 1s": A, "last 0.5s": B, "middle": y & ~A & ~B}.items()}, "| ego/non-ego:", {z: f"{100 * lp[y & q].sum() / P:.1f} ({100 * (y & q).sum() / P:.0f}%)" for z, q in {"ego": ego, "non-ego": ~ego}.items()})
