"""F1 (temporal boundary) metrics of a prediction file. GT start <= t <= end. AUC of accident frames against one group of normal frames.
  python tools/f1_metrics.py pred.csv.gz [...]"""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
for f in sys.argv[1:]:
    d = pd.read_csv(f); M = {v: json.load(open(f'data/DoTA/dataset/annotations/{v}.json')) for v in d.video_id.unique()}
    s, e = (d.video_id.map(lambda v: M[v][k]).to_numpy() for k in ('anomaly_start', 'anomaly_end')); t, p = d.frame_id.to_numpy(), d.anomaly_score.to_numpy()
    acc = (t >= s) & (t <= e); G = {'all normal': ~acc, 'far before (>2 s)': t < s-20, '0-2 s before': (t < s) & (t >= s-20), '0-2 s after': (t > e) & (t <= e+20), 'later after (>2 s)': t > e+20}
    print(f)
    for n, g in G.items(): print(f'  accident vs {n:20s} AUC {A(np.r_[np.ones(acc.sum()), np.zeros(g.sum())], np.r_[p[acc], p[g]]):.4f}  share of normal frames {g.sum()/(~acc).sum():.2f}')
