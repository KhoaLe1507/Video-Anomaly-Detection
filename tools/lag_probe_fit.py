"""Which lags help the first second after the accident ends? Cross-validated linear probe (folds by video).  python tools/lag_probe_fit.py <dir>
Frames are sampled densely around the end, so 'all' weights every frame back to the regular 0.5 s grid; the zones use every sampled frame."""
import glob, sys, warnings
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
D = [np.load(f) for f in sorted(glob.glob(sys.argv[1] + "/*.npz")) if not f.endswith("stats.npz")]; V = np.concatenate([[i] * len(d["t"]) for i, d in enumerate(D)]); C = lambda k: np.concatenate([d[k] for d in D])
t, y = C("t"), C("y") == 1; s, e = (np.array([int(d[k]) for d in D])[V] for k in ("start", "end")); grid = t % 5 == 4
X = {k: C(k) for k in ["z"] + [f"{a}{l}" for a in "dp" for l in (3, 5, 10, 40)]}
sets = {"z": ["z"], **{"z+" + "+".join(f"{l / 10:g}s" for l in L): ["z"] + [f"d{l}" for l in L] for L in ((3,), (5,), (10,), (40,), (10, 40), (3, 10, 40), (5, 10, 40), (3, 5, 10, 40))},
        "pooled past 1+4s (no cells)": ["z", "p10", "p40"], "pooled past 0.3+1+4s (no cells)": ["z", "p3", "p10", "p40"]}
P = {}
for n, ks in sets.items():
    x = np.hstack([X[k] for k in ks]); p = np.zeros(len(y))
    for r in range(5):
        for tr, te in GroupKFold(5).split(V, y, np.random.RandomState(r).permutation(len(D))[V]):
            q = tr[grid[tr]]; f = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=1000)).fit(x[q], y[q]); p[te] += f.decision_function(x[te]) / 5
    P[n] = p
pos = y & grid; Z = {"all": ~y & grid, "0-1 s after": (t >= e) & (t < e + 10), "1-2 s after": (t >= e + 10) & (t < e + 20), "0-2 s before": (t < s) & (t >= s - 20), "far": ~y & grid & ((t < s - 20) | (t >= e + 20))}
def auc(q, x, w, pos=pos):
    k = pos | q; xs, i = np.unique(x[k], return_inverse=True); a, b = np.bincount(i, w[k] * pos[k], len(xs)), np.bincount(i, w[k] * q[k], len(xs)); return (a * (np.cumsum(b) - b / 2)).sum() / a.sum() / b.sum()
rng = np.random.default_rng(0); W = [np.ones(len(y))] + [np.bincount(rng.integers(0, len(D), len(D)), minlength=len(D)).astype(float)[V] for _ in range(1000)]
R = {(n, g): np.array([auc(q, P[n], w) for w in W]) * 100 for n in sets for g, q in Z.items()}
on = {"onset 0-0.5 s": y & (t < s + 5), "onset 0.5-1 s": y & (t >= s + 5) & (t < s + 10)}          # these accident frames against all normal frames
for n in sets:
    for g, q in on.items(): R[n, g] = np.array([auc(Z["all"], P[n], w, q) for w in W]) * 100
Z.update(on)
print(len(D), "videos;", {g: int(q.sum()) for g, q in Z.items()}, "accident", int(pos.sum()))
for n in sets: print(f"{n:34s}", " | ".join(f"{g} {R[n, g][0]:.1f}" for g in Z))
for a, b in (("z+1s+4s", "z"), ("z+0.3s+1s+4s", "z+1s+4s"), ("z+0.5s+1s+4s", "z+1s+4s"), ("z+0.3s+0.5s+1s+4s", "z+1s+4s"), ("z+0.3s", "z+1s"), ("z+1s+4s", "pooled past 1+4s (no cells)"), ("z+0.3s+1s+4s", "pooled past 0.3+1+4s (no cells)")):
    print(f"{a} - {b}:", " | ".join(f"{g} {(x := R[a, g] - R[b, g])[0]:+.1f} [{np.quantile(x[1:], .025):+.1f}, {np.quantile(x[1:], .975):+.1f}]" for g in Z))
