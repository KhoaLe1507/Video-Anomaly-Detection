"""Frame metrics and paired video bootstrap. Plain and position-matched AUC from video-pair win counts (exact, fast)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def pm_counts(video, t, y, s):
    """wins[u,v], pairs[u,v]: accident frame of video u vs normal frame of video v at the same frame index (ties = 0.5)."""
    V = int(video.max()) + 1; wins, pairs = np.zeros((V, V)), np.zeros((V, V))
    o = np.argsort(t, kind="stable"); t, video, y, s = t[o], video[o], y[o], s[o]
    for a, b in zip(*(lambda c: (c[:-1], c[1:]))(np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)])):
        p, n = y[a:b] == 1, y[a:b] == 0
        if p.any() and n.any():
            sp, sn = s[a:b][p], s[a:b][n]; ix = np.ix_(video[a:b][p], video[a:b][n])     # one frame per video at each t
            wins[ix] += (sp[:, None] > sn[None]) + 0.5 * (sp[:, None] == sn[None]); pairs[ix] += 1
    return wins, pairs


def pm_auc(video, t, y, s):
    w, p = pm_counts(video, t, y, s)
    return float(w.sum() / p.sum()) if p.sum() else float("nan")


def paired_bootstrap(video, t, y, s_base, s_new, n=2000, seed=0, level=0.90):
    """Position-matched AUC gain of s_new over s_base, resampling videos."""
    (w0, p), (w1, _) = pm_counts(video, t, y, s_base), pm_counts(video, t, y, s_new)
    rng = np.random.default_rng(seed); V = len(p); d = []
    for _ in range(n):
        c = np.bincount(rng.integers(0, V, V), minlength=V).astype(float)
        d.append((c @ (w1 - w0) @ c) / (c @ p @ c))
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return {"base": w0.sum() / p.sum(), "new": w1.sum() / p.sum(), "gain": (w1 - w0).sum() / p.sum(), "ci": (float(lo), float(hi)), "keep": bool(lo > 0)}


def summarize(video, t, y, s, ego):
    k = t >= 15
    out = {"pm_auc": pm_auc(video, t, y, s), "auc": auc(y, s), "auc_t15": auc(y[k], s[k])}
    for n, m in (("ego", ego), ("nonego", ~ego)):
        out[f"pm_auc_{n}"] = pm_auc(video[m], t[m], y[m], s[m]) if m.any() else float("nan")
    return out
