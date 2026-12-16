"""AUC of ideal boxes with shifted edges, and of real scores dilated or shifted in time (analysis only: some variants use future frames).  PYTHONPATH=. python tools/shape_shift_auc.py"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
meta = json.load(open('data/DoTA/dataset/metadata_val.json')); F = {'MOVAD': 'outputs/external/movad/v4_2.csv.gz', 'baseline': 'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}; keep = set(pd.read_csv(F['MOVAD']).video_id)
for m, f in F.items():
    d = pd.read_csv(f); d = d[(d.frame_id >= 4) & d.video_id.isin(keep)].sort_values(['video_id', 'frame_id']); t = d.frame_id.to_numpy(); s, e = (d.video_id.map(lambda v: meta[v][k]).to_numpy() for k in ('anomaly_start', 'anomaly_end')); y = (t >= s) & (t < e)
    if m == 'MOVAD':
        print('ideal box, edges moved by (start, end) in seconds; minus = earlier')
        for a, b in ((0, 0), (-5, 0), (5, 0), (0, 5), (0, -5), (-5, 5), (-10, 0), (10, 0), (0, 10), (-10, 10), (5, 5), (10, 10)): print(f'  start {a/10:+.1f} end {b/10:+.1f}: {100 * A(y, (t >= s + a) & (t < e + b)):.1f}')
    g = d.groupby('video_id').anomaly_score; x = d.anomaly_score
    fut = lambda k: g.transform(lambda v: v[::-1].rolling(k + 1, min_periods=1).max()[::-1]); past = lambda k: g.transform(lambda v: v.rolling(k + 1, min_periods=1).max())
    sh = lambda k: g.transform(lambda v: v.shift(k).bfill().ffill())
    print(m, 'original', round(100 * A(y, x), 2)); 
    for k in (2, 5, 10): print(f'  {k/10}s: rise earlier (max of next) {100 * A(y, fut(k)):.2f} | switch off later (max of past) {100 * A(y, past(k)):.2f} | both {100 * A(y, np.maximum(fut(k), past(k))):.2f} | whole curve earlier {100 * A(y, sh(-k)):.2f} | whole curve later {100 * A(y, sh(k)):.2f}')
