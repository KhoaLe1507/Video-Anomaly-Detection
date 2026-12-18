"""Compare frame-only and GRU heads trained on sequences of 16 / 32 / 64 frames (frozen R(2+1)D features, 328 val videos).
Per run: AUC, pm_AUC (t >= 4); seed mean; paired video bootstrap (90%) on seed-averaged scores; drift before the accident."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from src.stream.metrics import pm_auc, paired_bootstrap  # noqa: E402

W = ROOT / "outputs/external/whr"
groups = {"frame (no memory)": [W / f"runs/frame_{s}.npz" for s in range(3)],
          "GRU L=16": [W / f"len/gru_L16_{s}.npz" for s in range(3)],
          "GRU L=32": [W / f"runs/gru_{s}.npz" for s in range(3)],
          "GRU L=64": [W / f"len/gru_L64_{s}.npz" for s in range(3)],
          "GRU L=64, 6 ep (same frames as L=32)": [W / "len/gru_L64_6ep_0.npz"]}


def load(f):
    d = np.load(f)
    k = d["t"] >= 4
    return d["v"][k], d["t"][k], d["y"][k].astype(int), d["p"][k]


def drift(v, t, y, s):
    first = {u: (t[(v == u) & (y == 1)].min() if ((v == u) & (y == 1)).any() else np.inf) for u in np.unique(v)}
    pre = (y == 0) & (t < np.array([first[u] for u in v], dtype=float))
    return spearmanr(s[pre], t[pre]).statistic


S = {}
print(f"{'model':40s} {'AUC':>14s} {'pm_AUC':>14s} {'drift':>6s}")
for name, fs in groups.items():
    fs = [f for f in fs if f.exists()]
    if not fs:
        continue
    runs = [load(f) for f in fs]
    v, t, y = runs[0][:3]
    for r in runs:
        assert (r[1] == t).all() and (r[0] == v).all()
    a = [100 * roc_auc_score(y, r[3]) for r in runs]
    p = [100 * pm_auc(v, t, y, r[3]) for r in runs]
    S[name] = np.mean([r[3] for r in runs], 0)
    print(f"{name:40s} {np.mean(a):6.2f} ±{np.std(a):4.2f}  {np.mean(p):6.2f} ±{np.std(p):4.2f} {drift(v, t, y, S[name]):6.2f}   ({len(fs)} seeds)")


def auc_boot(v, y, s0, s1, n=1000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(v); idx = {i: np.flatnonzero(v == i) for i in u}; g = []
    for _ in range(n):
        f = np.concatenate([idx[i] for i in rng.choice(u, len(u))])
        g.append(roc_auc_score(y[f], s1[f]) - roc_auc_score(y[f], s0[f]))
    return np.quantile(g, [.05, .95])


print("\npaired gains (seed-averaged scores, 90% video bootstrap)")
pairs = [("frame (no memory)", "GRU L=16"), ("GRU L=16", "GRU L=32"), ("GRU L=32", "GRU L=64"), ("GRU L=16", "GRU L=64"),
         ("GRU L=32", "GRU L=64, 6 ep (same frames as L=32)")]
for a, b in pairs:
    if a in S and b in S:
        pm = paired_bootstrap(v, t, y, S[a], S[b], n=1000)
        lo, hi = auc_boot(v, y, S[a], S[b])
        print(f"{a:>20s} -> {b:<38s} AUC {100*(roc_auc_score(y,S[b])-roc_auc_score(y,S[a])):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
              f"   pm {100*pm['gain']:+.2f} [{100*pm['ci'][0]:+.2f}, {100*pm['ci'][1]:+.2f}]")
