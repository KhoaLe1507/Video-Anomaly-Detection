"""Frame-level AUC under MOVAD's protocol, plus the other frame sets used in this project.

  python -m movad_scratch.metrics <predictions.csv[.gz]> ...       columns: video_id, frame_id, anomaly_score
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.stream.metrics import auc, pm_auc
from .data import movad_labels

MOVAD_FIRST = 4      # MOVAD (NF=4) gives no score to frames 0-3


def load_meta(official_dir="data/DoTA/dataset"):
    return {k: v for s in ("train", "val") for k, v in json.load(open(f"{official_dir}/metadata_{s}.json")).items()}


def balanced_log_loss(y, s):
    """Cross-entropy with both classes given the same total weight, as in the training loss. Scores must be probabilities."""
    y, s = np.asarray(y), np.clip(np.asarray(s, np.float64), 1e-7, 1 - 1e-7)
    return (-np.log(s[y == 1]).mean() - np.log(1 - s[y == 0]).mean()) / 2


def evaluate(df, meta):
    """auc_movad: t >= 4, start <= t < end (main number). auc_all: every frame. auc_t15: Simple-TAD's frames.
    pm_auc: only pairs of frames with the same index are compared, so counting frames is worth exactly 0.5."""
    parts = []
    for v, g in df.groupby("video_id"):
        t, lab = g.frame_id.to_numpy(), movad_labels(meta[v])
        assert sorted(t) == list(range(len(t))) and len(t) == len(lab), f"{v}: expected one score per frame"
        parts.append(pd.DataFrame({"v": v, "t": t, "y": lab[t], "s": g.anomaly_score.to_numpy(), "ego": meta[v]["anomaly_class"].startswith("ego")}))
    d = pd.concat(parts, ignore_index=True)
    m, late = d[d.t >= MOVAD_FIRST], d[d.t >= 15]
    out = {"auc_movad": auc(m.y, m.s), "pm_auc": pm_auc(pd.factorize(m.v)[0], m.t.to_numpy(), m.y.to_numpy(), m.s.to_numpy()),
           "auc_all": auc(d.y, d.s), "auc_t15": auc(late.y, late.s),
           "auc_movad_ego": auc(m.y[m.ego], m.s[m.ego]), "auc_movad_nonego": auc(m.y[~m.ego], m.s[~m.ego])}
    out["ap_movad"] = average_precision_score(m.y, m.s)
    if m.s.between(0, 1).all():
        out["loss"] = balanced_log_loss(m.y, m.s)
    return {k: round(float(x), 5) for k, x in out.items()} | {"videos": int(d.v.nunique()), "frames_movad": len(m)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, json.dumps(evaluate(pd.read_csv(p), load_meta()), indent=1))
