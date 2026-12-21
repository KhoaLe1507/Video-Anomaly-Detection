"""Is the gain of the past comparison real or a position (clock) shortcut?  PYTHONPATH=. python tools/lag_probe_clock.py <dir>"""
import glob, sys, warnings
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as A; from src.stream.metrics import pm_counts
D = [np.load(f) for f in sorted(glob.glob(sys.argv[1] + "/*.npz")) if not f.endswith("stats.npz")]; V = np.concatenate([[i] * len(d["t"]) for i, d in enumerate(D)]); C = lambda k: np.concatenate([d[k] for d in D])
t, y = C("t"), C("y"); s, e = (np.array([int(d[k]) for d in D])[V] for k in ("start", "end")); g = t % 5 == 4
ck = np.stack([np.minimum(t, c) for c in (5, 10, 20, 30, 40)] + [t], 1) * 1.; X = {k: C(k) for k in ("z", "d5", "d10", "d40")}; H = np.hstack
sets = {"clock": ck, "z": X["z"], "z+clock": H([X["z"], ck]), "z+1s": H([X["z"], X["d10"]]), "z+1s+4s": H([X["z"], X["d10"], X["d40"]]), "z+0.5s+1s+4s": H([X["z"], X["d5"], X["d10"], X["d40"]]), "z+1s+4s+clock": H([X["z"], X["d10"], X["d40"], ck])}
P = {}
for n, x in sets.items():
    p = np.zeros(len(y))
    for r in range(5):
        for tr, te in GroupKFold(5).split(V, y, np.random.RandomState(r).permutation(len(D))[V]):
            q = tr[g[tr]]; p[te] += make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=1000)).fit(x[q], y[q]).decision_function(x[te]) / 5
    P[n] = p
rng = np.random.default_rng(0); B = [np.bincount(rng.integers(0, len(D), len(D)), minlength=len(D)).astype(float) for _ in range(1000)]; K = {n: pm_counts(V[g], t[g], y[g], p[g]) for n, p in P.items()}
pm = lambda n, c=None: 100 * (K[n][0].sum() / K[n][1].sum() if c is None else (c @ K[n][0] @ c) / (c @ K[n][1] @ c)); late = g & (t >= 44)
for n, p in P.items(): print(f"{n:16s} AUC {100 * A(y[g], p[g]):.1f} | position-matched {pm(n):.1f} | only t>=4.4 s {100 * A(y[late], p[late]):.1f} | 0-2 s before, t>=4.4 s {100 * A(np.r_[np.ones((late & (y == 1)).sum()), np.zeros((late & (t < s) & (t >= s - 20)).sum())], np.r_[p[late & (y == 1)], p[late & (t < s) & (t >= s - 20)]]):.1f}")
for a, b in (("z+1s+4s", "z"), ("z+1s+4s", "z+clock"), ("z+1s", "z"), ("z+1s+4s", "z+1s"), ("z+0.5s+1s+4s", "z+1s+4s")):
    d = [pm(a, c) - pm(b, c) for c in B]; print(f"position-matched {a} - {b}: {pm(a) - pm(b):+.1f} [{np.quantile(d, .025):+.1f}, {np.quantile(d, .975):+.1f}]")
