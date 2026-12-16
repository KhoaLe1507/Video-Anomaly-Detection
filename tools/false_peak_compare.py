"""Which scene measurements go with false alarms on far normal frames?  PYTHONPATH=. python tools/false_peak_compare.py <feat.csv>"""
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A, roc_curve
from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import QuantileTransformer; from sklearn.model_selection import cross_val_predict, GroupKFold
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); f = pd.read_csv(sys.argv[1]); an = {v: json.load(open(f"data/DoTA/dataset/annotations/{v}.json")) for v in f.video_id.unique()}
f["night"] = f.video_id.map(lambda v: int(an[v]["night"])); f["after"] = (f.frame_id >= f.video_id.map(lambda v: meta[v]["anomaly_end"])).astype(int); f["nonego"] = f.video_id.map(lambda v: int(not meta[v]["anomaly_class"].startswith("ego")))
keep = set(f.video_id); rng = np.random.default_rng(0); cols = ["sideways", "vertical", "motion", "local", "change", "brightness", "contrast", "sharp", "night", "after", "nonego"]
for n, p in (("baseline", "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz"), ("MOVAD", "outputs/external/movad/v4_2.csv.gz")):
    d = pd.read_csv(p); d = d[(d.frame_id >= 4) & d.video_id.isin(keep)]; s, e = (d.video_id.map(lambda v: meta[v][k]) for k in ("anomaly_start", "anomaly_end")); y = (d.frame_id >= s) & (d.frame_id < e); a, b, h = roc_curve(y, d.anomaly_score); d["alarm"] = (d.anomaly_score >= h[np.argmax(b - a)]).astype(int)
    g = f.merge(d[["video_id", "frame_id", "anomaly_score", "alarm"]], on=["video_id", "frame_id"]); vid = pd.factorize(g.video_id)[0]; I = [np.flatnonzero(vid == i) for i in range(vid.max() + 1)]; B = [np.concatenate([I[i] for i in rng.integers(0, len(I), len(I))]) for _ in range(200)]
    print(f"\n{n}: {len(g)} frames, false alarm rate {g.alarm.mean():.3f}")
    for c in cols:
        x, r = g[c].to_numpy(float), g.alarm.to_numpy(); ci = np.quantile([A(r[k], x[k]) for k in B], [.025, .975]); lo, hi = np.quantile(x, [.2, .8])
        rate = (r[x == 0].mean(), r[x == 1].mean()) if c in ("night", "after", "nonego") else (r[x <= lo].mean(), r[x >= hi].mean()); print(f"  {c:11s} AUC for predicting an alarm {A(r, x):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | alarm rate lowest 20% (or 0) {rate[0]:.2f} -> highest 20% (or 1) {rate[1]:.2f}")
    X = g[cols[:8]]; print("  all 8 image measurements together, cross-validated AUC", round(A(g.alarm, cross_val_predict(make_pipeline(QuantileTransformer(output_distribution="normal"), LogisticRegression()), X, g.alarm, groups=g.video_id, cv=GroupKFold(5), method="predict_proba")[:, 1]), 3))
    w = g.groupby("video_id").alarm.mean().sort_values(ascending=False); print(f"  share of false alarms coming from the worst 10% / 20% of videos: {w.mul(g.groupby('video_id').size()).sort_values(ascending=False).pipe(lambda q: (q.iloc[:len(q)//10].sum() / q.sum(), q.iloc[:len(q)//5].sum() / q.sum()))}")
