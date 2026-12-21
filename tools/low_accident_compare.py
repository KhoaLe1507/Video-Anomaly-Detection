"""Why are about a third of the accident frames below the threshold?  PYTHONPATH=. python tools/low_accident_compare.py <feat.csv>"""
import json, sys, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A, roc_curve
import statsmodels.api as sm
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); f = pd.read_csv(sys.argv[1]); f["nonego"] = 1 - f.ego; f["no_box"] = (f.n_obj == 0).astype(int); rng = np.random.default_rng(0)
for n, p in (("baseline", "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz"), ("MOVAD", "outputs/external/movad/v4_2.csv.gz")):
    d = pd.read_csv(p); d = d[(d.frame_id >= 4) & d.video_id.isin(set(f.video_id))]; s, e = (d.video_id.map(lambda v: meta[v][k]) for k in ("anomaly_start", "anomaly_end")); y = (d.frame_id >= s) & (d.frame_id < e); a, b, h = roc_curve(y, d.anomaly_score); d["low"] = (d.anomaly_score < h[np.argmax(b - a)]).astype(int)
    g = f.merge(d[["video_id", "frame_id", "low"]], on=["video_id", "frame_id"]); print(f"\n{n}: {len(g)} accident frames, {g.low.mean():.2f} too low")
    for grp, q in (("all", g), ("ego", g[g.ego == 1]), ("non-ego", g[g.ego == 0])):
        print(f" {grp}: too low {q.low.mean():.2f}"); vid = pd.factorize(q.video_id)[0]; I = [np.flatnonzero(vid == i) for i in range(vid.max() + 1)]; B = [np.concatenate([I[i] for i in rng.integers(0, len(I), len(I))]) for _ in range(200)]
        for c in ("change", "motion", "size", "obj_motion", "off_centre"):
            x, r = q[c].to_numpy(float), q.low.to_numpy(); ok = ~np.isnan(x); z = pd.qcut(x[ok], 5, labels=False, duplicates="drop"); ci = np.quantile([A(r[k][ok[k]], -x[k][ok[k]]) for k in B], [.025, .975])
            print(f"   {c:10s} too-low rate by fifth, small -> large:", " ".join(f"{r[ok][z == j].mean():.2f}" for j in range(z.max() + 1)), f"| AUC of 'small value -> too low' {A(r[ok], -x[ok]):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | cuts", np.round(np.quantile(x[ok], [.2, .8]), 2))
    print("  by time since start:", {k: f"{v:.2f}" for k, v in g.groupby(pd.cut(g.since, [-1, .35, .65, .95, 1.5, 2.5, 4, 99], labels=["0-.3", ".3-.6", ".6-.9", "1-1.5", "1.5-2.5", "2.5-4", ">4"])).low.mean().items()}, "| night", g.groupby("night").low.mean().round(2).to_dict(), "| no box", g.groupby(["ego", "no_box"]).low.mean().round(2).to_dict())
    c = g.groupby("cls").low.agg(["mean", "size"]).sort_values("mean"); print("  by class:", {k: f"{r['mean']:.2f}" for k, r in c.iterrows() if r["size"] > 150})
    q = g.dropna(subset=["size", "obj_motion"]).copy(); X = pd.DataFrame({"log size": np.log(q["size"] + .01), "log change": np.log(q.change + .1), "log object motion": np.log(q.obj_motion + .01), "off centre": q.off_centre, "first 0.5 s": (q.since < .5) * 1., "late (>2.5 s)": (q.since > 2.5) * 1., "non-ego": q.nonego * 1., "night": q.night * 1.})
    for c in X: 
        if X[c].nunique() > 2: X[c] = (X[c] - X[c].mean()) / X[c].std()
    m = sm.GEE(q.low, sm.add_constant(X), groups=q.video_id, family=sm.families.Binomial()).fit(); print("  joint model, odds ratio of being too low:", {k: f"{np.exp(m.params[k]):.2f} [{np.exp(m.conf_int().loc[k, 0]):.2f}, {np.exp(m.conf_int().loc[k, 1]):.2f}]" for k in X})
