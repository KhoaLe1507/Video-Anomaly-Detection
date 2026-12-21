"""Danger check: a two-state filter P_t = P_{t-1}(1-off) + (1-P_{t-1}) on with CONSTANT on/off sees no image at all. What does it score?
PYTHONPATH=. python tools/clock_filter_check.py"""
import json, numpy as np
from sklearn.metrics import roc_auc_score
meta = json.load(open("data/DoTA/dataset/metadata_val.json"))
def seqs(on, off, p0):
    P, Y, T = [], [], []
    for m in meta.values():
        p = p0
        for t in range(m["num_frames"]):
            P.append(p); Y.append(m["anomaly_start"] <= t < m["anomaly_end"]); T.append(t); p = p * (1 - off) + (1 - p) * on
    return map(np.array, (P, Y, T))
for on, off in ((.02, .0), (.02, .02), (.02, .05), (.05, .1)):
    for p0 in (0.0, on / (on + off)):
        P, Y, T = seqs(on, off, p0); q = T >= 4; print(f"on {on} off {off} P0 {p0:.2f}: AUC {roc_auc_score(Y[q], np.round(P[q], 9)) * 100:.1f}")
