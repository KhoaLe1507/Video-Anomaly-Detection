"""Paired comparison of the probe runs, seeds averaged per metric, bootstrap over videos.  python tools/whr_compare.py <dir with {mode}_{seed}.npz> [reference=gru]
Zones: accident frames of the zone against ALL normal frames, or all accident frames against normal frames of the zone. Frames every 0.2 s, t >= 4."""
import glob, os, re, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from src.stream.metrics import pm_counts
D, ref = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gru"; F = {}
for f in sorted(glob.glob(D + "/*.npz")):
    g = re.match(r"(.+)_(\d+)\.npz$", os.path.basename(f)); F.setdefault(g[1], []).append(dict(np.load(f)))
r0 = F[ref][0]; k = r0["t"] >= 4; v, t, y, ego = r0["v"][k], r0["t"][k], r0["y"][k].astype(bool), r0["ego"][r0["v"][k]]; V = v.max() + 1
for q in F.values():
    for x in q: assert (x["v"] == r0["v"]).all() and (x["t"] == r0["t"]).all()
F["encoder score"] = [{"p": r0["enc"]}]
s = np.full(V, 10 ** 6); e = np.full(V, 10 ** 6)
for i in range(V):
    q = t[(v == i) & y]
    if len(q): s[i], e[i] = q[0], q[-1] + 2
S, E = s[v], e[v]; n = ~y
Z = {"AUC": (y, n), "start 0-1 s": (y & (t < S + 10), n), "middle 1-2.5 s": (y & (t >= S + 10) & (t < S + 25), n), "late > 2.5 s": (y & (t >= S + 25), n), "vs 0-1 s after end": (y, n & (t >= E) & (t < E + 10)),
     "vs far normal": (y, n & ((t < S - 10) | (t >= E + 10))), "ego": (y & ego, n & ego), "non-ego": (y & ~ego, n & ~ego)}
rng = np.random.default_rng(0); B = np.vstack([np.ones(V), [np.bincount(rng.integers(0, V, V), minlength=V) for _ in range(1000)]]).astype(float)
def wauc(p, a, b):
    q = a | b; u, i = np.unique(p[q], return_inverse=True); vv, aa = v[q], a[q]; out = []
    for w in B: x = w[vv]; A, N = np.bincount(i, x * aa, len(u)), np.bincount(i, x * ~aa, len(u)); out.append((A * (np.cumsum(N) - N / 2)).sum() / A.sum() / N.sum())
    return np.array(out) * 100
R = {}
for m, runs in F.items():
    R[m] = {z: np.mean([wauc(x["p"][k], a, b) for x in runs], 0) for z, (a, b) in Z.items()}; pm = []
    for x in runs: w, c = pm_counts(v, t, y.astype(int), x["p"][k]); pm.append(np.einsum("bi,ij,bj->b", B, w, B) / np.einsum("bi,ij,bj->b", B, c, B) * 100)
    R[m]["pm AUC"] = np.mean(pm, 0)
C = ["AUC", "pm AUC"] + list(Z)[1:]; print(V, "videos,", {m: len(q) for m, q in F.items()}); print(f"{'':16s}" + " | ".join(C))
for m in R: print(f"{m:16s}" + " | ".join(f"{R[m][c][0]:.1f}" for c in C), "| seeds pm/AUC sd skipped" if len(F[m]) < 2 else "")
for m in R:
    if m != ref: print(f"{m} - {ref}: " + " | ".join(f"{c} {(d := R[m][c] - R[ref][c])[0]:+.1f} [{np.quantile(d[1:], .025):+.1f},{np.quantile(d[1:], .975):+.1f}]" for c in C))
for m, q in F.items():                                                  # how long does a false alarm last? threshold: 10% of the normal frames alarm
    L = []
    for x in q:
        p = x["p"][k]; h = (p > np.quantile(p[n], .9)) & n; ed = np.flatnonzero(np.diff(np.r_[0, h & 1, 0])); L += list((ed[1::2] - ed[::2]) * .2)
    print(f"{m}: mean length of a false alarm {np.mean(L):.2f} s" + (f"; attention on the accident object {np.nanmean([np.nanmean(x['hit']) for x in q]):.2f}" if "hit" in q[0] and not np.isnan(q[0]["hit"]).all() else ""))
