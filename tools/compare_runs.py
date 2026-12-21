"""Keep-or-drop test: paired video bootstrap of the position-matched AUC gain between two validation prediction files.
  python tools/compare_runs.py base.csv.gz new.csv.gz"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.stream.metrics import auc, paired_bootstrap, pm_auc

a, b = (pd.read_csv(f)[["video_id", "frame_id", "ground_truth", "anomaly_score"]] for f in sys.argv[1:3])
m = a.merge(b, on=["video_id", "frame_id"], suffixes=("_a", "_b"), validate="1:1")
assert len(m) == len(a) == len(b) and (m.ground_truth_a == m.ground_truth_b).all(), "files do not cover the same frames"
v, t, y, sa, sb = pd.factorize(m.video_id)[0], m.frame_id.to_numpy(), m.ground_truth_a.to_numpy(), m.anomaly_score_a.to_numpy(), m.anomaly_score_b.to_numpy()
r = paired_bootstrap(v, t, y, sa, sb)
for n in (4, 15):
    k = t >= n; print(f"t >= {n:2d}: AUC {auc(y[k], sa[k]):.4f} -> {auc(y[k], sb[k]):.4f} | position-matched {pm_auc(v[k], t[k], y[k], sa[k]):.4f} -> {pm_auc(v[k], t[k], y[k], sb[k]):.4f}")
print(f"{v.max()+1} videos, {len(m)} frames | plain AUC {auc(y,sa):.4f} -> {auc(y,sb):.4f}")
print(f"position-matched AUC {r['base']:.4f} -> {r['new']:.4f} | gain {r['gain']:+.4f}, 90% CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {'KEEP' if r['keep'] else 'DROP'}")
