"""Misordered (accident, normal) pairs: is the normal frame too high, the accident frame too low, or both (relative to the threshold max TPR-FPR)?  PYTHONPATH=. python tools/lost_auc_blame.py"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_curve
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); keep = set(pd.read_csv("outputs/external/movad/v4_2.csv.gz").video_id)
def bad(p, n):      # number of misordered pairs, ties 0.5
    n = np.sort(n); return (len(n) * len(p) - (np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).sum() / 2)
for m, f in (("baseline", "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz"), ("MOVAD", "outputs/external/movad/v4_2.csv.gz")):
    d = pd.read_csv(f); d = d[(d.frame_id >= 4) & d.video_id.isin(keep)]; s, e = (d.video_id.map(lambda v: meta[v][k]).to_numpy() for k in ("anomaly_start", "anomaly_end")); t, x = d.frame_id.to_numpy(), d.anomaly_score.to_numpy(); y = (t >= s) & (t < e)
    a, b, h = roc_curve(y, x); hi = x >= h[np.argmax(b - a)]; T = y.sum() * (~y).sum() / 100; far = ~y & ((t < s - 10) | (t >= e + 10)); near = ~y & ~far; first = y & (t < s + 10)
    print(f"\n{m}: lost {bad(x[y], x[~y]) / T:.1f} | alarm rate: far normal {hi[far].mean():.2f}, near normal {hi[near].mean():.2f}; accident frames below threshold {(~hi[y]).mean():.2f}")
    for nm, q in (("far normal", far), ("near normal", near)):
        print(f"  {nm:12s} total {bad(x[y], x[q]) / T:.1f} | normal above & accident below {bad(x[y & ~hi], x[q & hi]) / T:.1f} | both above {bad(x[y & hi], x[q & hi]) / T:.1f} | both below {bad(x[y & ~hi], x[q & ~hi]) / T:.1f} || with accident frames of the first 1 s {bad(x[first], x[q]) / T:.1f}, later {bad(x[y & ~first], x[q]) / T:.1f}")
