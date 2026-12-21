"""F1 (boundaries) and F2 (non-ego) for several models on the SAME videos and frames (t >= 4, accident = start <= t < end), 95% video bootstrap.
  python tools/f1_compare.py name=pred.csv.gz ..."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from src.stream.metrics import pm_auc
from scipy.stats import rankdata
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); d = None
names = [a.split("=")[0] for a in sys.argv[1:]]
for a in sys.argv[1:]:
    n, f = a.split("=", 1); x = pd.read_csv(f)[["video_id", "frame_id", "anomaly_score"]].rename(columns={"anomaly_score": n}); d = x if d is None else d.merge(x, on=["video_id", "frame_id"])
d = d[d.frame_id >= 4].reset_index(drop=True); vid, vn = pd.factorize(d.video_id); t = d.frame_id.to_numpy()
s, e = (np.array([meta[v][k] for v in vn])[vid] for k in ("anomaly_start", "anomaly_end")); ego = np.array([meta[v]["anomaly_class"].startswith("ego") for v in vn])[vid]
y = (t >= s) & (t < e); pre, post = (t < s), (t >= e)
G = {"all normal": ~y, "far before": t < s - 20, "0-2 s before": pre & (t >= s - 20), "0-2 s after": post & (t < e + 20), "later after": t >= e + 20}
def auc(pos, neg, x, w):                       # weighted AUC, ties 0.5
    k = pos | neg; xs, inv = np.unique(x[k], return_inverse=True); P = np.bincount(inv, w[k] * pos[k], len(xs)); N = np.bincount(inv, w[k] * neg[k], len(xs))
    return float((P * (np.cumsum(N) - N / 2)).sum() / P.sum() / N.sum())
M = {**{g: (y, n) for g, n in G.items()}, "ego": (y & ego, ~y & ego), "non-ego": (y & ~ego, ~y & ~ego)}
X = {n: d[n].to_numpy() for n in names}; X["frame index only"] = None
rng = np.random.default_rng(0); B = [np.bincount(rng.integers(0, len(vn), len(vn)), minlength=len(vn)).astype(float)[vid] for _ in range(300)]; one = np.ones(len(t))
print(len(vn), "videos", len(t), "frames; shares of normal frames:", {g: round(n.sum() / (~y).sum(), 2) for g, n in G.items()})
R = {}
for n in names:
    for m, (p, q) in M.items(): R[n, m] = (auc(p, q, X[n], one), np.array([auc(p, q, X[n], w) for w in B]))
    print(f"{n:12s}", " | ".join(f"{m} {100 * R[n, m][0]:.1f} [{100 * np.quantile(R[n, m][1], .025):.1f}, {100 * np.quantile(R[n, m][1], .975):.1f}]" for m in M), "| position-matched", round(100 * pm_auc(vid, t, y.astype(int), X[n]), 1))
for n in names:
    for g in ("0-2 s before", "0-2 s after", "later after"):
        b = R[n, "far before"][1] - R[n, g][1]; print(f"{n}: far before - {g}: {100 * (R[n, 'far before'][0] - R[n, g][0]):+.1f} [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}]")
    b = R[n, "ego"][1] - R[n, "non-ego"][1]; print(f"{n}: ego - non-ego: {100 * (R[n, 'ego'][0] - R[n, 'non-ego'][0]):+.1f} [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}]")
