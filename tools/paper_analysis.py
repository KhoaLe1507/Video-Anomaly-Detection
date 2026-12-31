#!/usr/bin/env python
"""CPU analyses for the paper, from saved per-frame scores only (online, no smoothing). Every interval: 95%, paired bootstrap over videos.

  python tools/paper_analysis.py fuse  A=a.csv.gz B=b.csv.gz ...          VAL only: single models and equal-weight means of their logits (frames t >= 4)
  python tools/paper_analysis.py report OURS=a.csv.gz DAPT-S=b.csv.gz ... frames t >= 15: accident types, ego / non-ego, within-video AUC, delay and false alarms
The first model is the reference. Tables are for reporting; a design is chosen on val only.
"""
import itertools, os, sys

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from movad_scratch.data import movad_labels
from movad_scratch.metrics import load_meta
from score_simpletad import boot_auc
from src.stream.metrics import auc, pm_auc

N = int(os.environ.get("BOOT", 500)); FPS = 10


def load(paths, first):
    M, d = load_meta(), None
    for n, p in paths.items():
        x = pd.read_csv(p); x = x[x.frame_id >= first].rename(columns={"anomaly_score": n})
        assert x[n].notna().all() and not x.duplicated(["video_id", "frame_id"]).any(), p
        d = x if d is None else d.merge(x, on=["video_id", "frame_id"], validate="1:1"); assert len(d) == len(x), f"{p}: other frames"
    L = {v: movad_labels(M[v]) for v in d.video_id.unique()}
    d["y"] = [int(L[v][t]) for v, t in zip(d.video_id, d.frame_id)]; c = d.video_id.map(lambda v: M[v]["anomaly_class"])
    d["ego"] = c.str.startswith("ego"); d["type"] = c.str.split(": ").str[1]; d["start"] = d.video_id.map(lambda v: M[v]["anomaly_start"])
    return d.sort_values(["video_id", "frame_id"], ignore_index=True)


def weights(k, seed=0):
    r = np.random.default_rng(seed); return [np.bincount(r.integers(0, k, k), minlength=k).astype(float) for _ in range(N)]


def ci(z):
    return "[%+.2f, %+.2f]" % tuple(np.quantile(z, [.025, .975]))


def boot(d, a, w):
    v = pd.factorize(d.video_id)[0]; return 100 * np.array(boot_auc(v, d.y.to_numpy(), d[a].to_numpy(), w))


def fuse(d, names):
    assert d.video_id.nunique() == 328, "val only"
    lg = {n: np.log(d[n].clip(1e-6, 1 - 1e-6) / (1 - d[n].clip(1e-6, 1 - 1e-6))) for n in names}
    out = list(names)
    for k in range(2, len(names) + 1):
        for c in itertools.combinations(names, k):
            d["+".join(c)] = sum(lg[n] for n in c) / k; out.append("+".join(c))
    w = weights(328); v = pd.factorize(d.video_id)[0]; late = d[d.frame_id >= 15]; best = max(names, key=lambda n: auc(d.y, d[n])); ref = boot(d, best, w)
    print(f"reference for the difference: {best}\n{'model':34s} AUC   pm_auc t>=15  ego   nonego | AUC minus reference")
    for n in out:
        print(f"{n:34s} %.2f %.2f %.2f %.2f %.2f | %+.2f %s" % (*(100 * x for x in (auc(d.y, d[n]), pm_auc(v, d.frame_id.to_numpy(), d.y.to_numpy(), d[n].to_numpy()), auc(late.y, late[n]),
              auc(d.y[d.ego], d[n][d.ego]), auc(d.y[~d.ego], d[n][~d.ego]))), 100 * (auc(d.y, d[n]) - auc(d.y, d[best])), ci(boot(d, n, w) - ref)), flush=True)


def report(d, names):
    a = names[0]
    print(f"{'group':34s} videos frames " + " ".join(f"{n:>8s}" for n in names) + f" | {a} minus the others")
    groups = [("ALL", d), ("ego", d[d.ego]), ("non-ego", d[~d.ego])] + sorted(d.groupby("type"), key=lambda g: -g[1].video_id.nunique())
    for g, x in groups:
        k = x.video_id.nunique(); w = weights(k); z = {n: boot(x, n, w) for n in names}; s = {n: 100 * auc(x.y, x[n]) for n in names}
        print(f"{g:34s} {k:5d} {len(x):6d} " + " ".join(f"{s[n]:8.2f}" for n in names) + " | " + " ".join(f"{s[a] - s[n]:+.2f} {ci(z[a] - z[n])}" for n in names[1:]), flush=True)
    both = [x for _, x in d.groupby("video_id") if 0 < x.y.sum() < len(x)]; W = {n: np.array([100 * auc(x.y, x[n]) for x in both]) for n in names}
    r = np.random.default_rng(0); I = r.integers(0, len(both), (N, len(both)))
    print(f"\nAUC inside each video, mean over {len(both)} videos with both labels: " + ", ".join(f"{n} {W[n].mean():.2f}" for n in names)
          + " | " + " ".join(f"{W[a].mean() - W[n].mean():+.2f} {ci((W[a] - W[n])[I].mean(1))}" for n in names[1:]))
    print("\nOne threshold per model at the same rate of false alarms on normal frames. Accidents: videos whose accident begins at t >= 15 and lasts >= 1 s here")
    acc = [x for _, x in d.groupby("video_id") if x.start.iloc[0] >= 15 and x.y.sum() >= FPS]
    J = r.integers(0, len(acc), (N, len(acc)))
    for f in (.05, .10, .20):
        F = {}
        for n in names:
            t = np.quantile(d[n][d.y == 0], 1 - f); hit = [np.flatnonzero((x[n] > t) & (x.y == 1)) for x in acc]; on = [np.flatnonzero(x.y == 1)[0] for x in acc]
            dl = F[n] = np.array([(h[0] - o) / FPS if len(h) else np.inf for h, o in zip(hit, on)]); early = np.mean([(x[n].to_numpy()[:o] > t).any() for x, o in zip(acc, on)])
            print(f"false alarm rate {f:.0%} {n:8s} accidents found {np.isfinite(dl).mean():6.1%} | within 0.5 s {(dl <= .5).mean():6.1%} | within 1 s {(dl <= 1).mean():6.1%} | median delay {np.median(dl):.1f} s"
                  f" | accident frames found {(d[n][d.y == 1] > t).mean():6.1%} | videos with an alarm before the accident {early:6.1%}  (n={len(acc)})", flush=True)
        for n in names[1:]:                                              # thresholds fixed, videos resampled
            print(f"    {a} minus {n}: " + " | ".join(f"{k} {100 * z.mean():+.1f} {ci(100 * z[J].mean(1))}" for k, z in (("found", np.isfinite(F[a]) * 1. - np.isfinite(F[n])), ("within 1 s", (F[a] <= 1) * 1. - (F[n] <= 1)))))


if __name__ == "__main__":
    P = dict(x.split("=", 1) for x in sys.argv[2:]); globals()[{"fuse": "fuse", "report": "report"}[sys.argv[1]]](load(P, 4 if sys.argv[1] == "fuse" else 15), list(P))
