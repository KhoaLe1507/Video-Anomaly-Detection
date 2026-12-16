"""Upper bounds: how much AUC is regained if ONE error type were repaired perfectly (labels are used: an oracle, not a method).
PYTHONPATH=. python tools/repair_ceiling.py"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); keep = set(pd.read_csv("outputs/external/movad/v4_2.csv.gz").video_id)
ego = lambda v: json.load(open(f"data/DoTA/dataset/annotations/{v}.json"))["ego_involve"]

def onset(x, y, k=10):                 # first second as good as the mean of the following second
    o = x.copy(); i = np.flatnonzero(y)
    if len(i) > k: o[i[:k]] = np.maximum(x[i[:k]], x[i[k:2 * k]].mean())
    return o
def hold(x, y, late=0):                # score never drops below the mean of the best second so far, until the end (+late frames)
    o = x.copy(); i = np.flatnonzero(y); best = -np.inf
    for j in i:
        a = max(i[0], j - 9)
        if j - a == 9: best = max(best, x[a:j + 1].mean())
        o[j] = max(o[j], best)
    if late and len(i):
        e = i[-1] + 1; o[e:e + late] = np.maximum(o[e:e + late], best)
    return o

for m, f in (("baseline", "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz"), ("MOVAD", "outputs/external/movad/v4_2.csv.gz")):
    d = pd.read_csv(f); d = d[d.video_id.isin(keep)].sort_values(["video_id", "frame_id"]); R = {}; Y = []; T = []; E = []
    for v, g in d.groupby("video_id", sort=False):
        x, t = g.anomaly_score.to_numpy(float), g.frame_id.to_numpy(); y = (t >= meta[v]["anomaly_start"]) & (t < meta[v]["anomaly_end"])
        on = onset(x, y)
        for k, o in {"as is": x, "onset": on, "hold": hold(x, y), "hold, released 1 s late": hold(x, y, 10), "onset+hold": hold(on, y), "onset+hold, released 1 s late": hold(on, y, 10)}.items(): R.setdefault(k, []).append(o)
        Y.append(y); T.append(t); E.append(np.full(len(t), ego(v)))
    y, t, e = map(np.concatenate, (Y, T, E)); q = t >= 4; R = {k: np.concatenate(v) for k, v in R.items()}
    def small(x):                       # non-ego accident frames get the score distribution of ego accident frames (same ranks)
        o = x.copy(); a = q & y & ~e; b = np.sort(x[q & y & e]); r = x[a].argsort().argsort() / max(1, a.sum() - 1)
        o[a] = np.maximum(x[a], np.quantile(b, r)); return o
    R["non-ego like ego"] = small(R["as is"]); R["all three"] = small(R["onset+hold"]); R["all three, released 1 s late"] = small(R["onset+hold, released 1 s late"])
    base = roc_auc_score(y[q], R["as is"][q]) * 100; print("\n" + m)
    for k, o in R.items():
        a = roc_auc_score(y[q], o[q]) * 100; print(f"  {k:32s} {a:5.1f}  {a - base:+.1f}   half-way {base + (a - base) / 2:.1f}")
