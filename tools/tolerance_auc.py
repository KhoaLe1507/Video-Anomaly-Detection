"""AUC when normal frames close to the accident are not scored ("don't care" zone). Same videos, t >= 4, accident = start <= t < end.  PYTHONPATH=. python tools/tolerance_auc.py"""
import json, numpy as np, pandas as pd
from scipy.stats import rankdata
meta = json.load(open('data/DoTA/dataset/metadata_val.json')); F = {'MOVAD v4_2': 'outputs/external/movad/v4_2.csv.gz', 'MOVAD v4_1': 'outputs/external/movad/v4_1.csv.gz', 'baseline 1 view': 'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}
d = None
for n, f in F.items():
    x = pd.read_csv(f)[['video_id', 'frame_id', 'anomaly_score']].rename(columns={'anomaly_score': n}); d = x if d is None else d.merge(x)
t = d.frame_id.to_numpy(); s, e = (d.video_id.map(lambda v: meta[v][k]).to_numpy() for k in ('anomaly_start', 'anomaly_end')); y = (t >= s) & (t < e)
def A(q, x): r = rankdata(np.r_[x[y], x[q]]); P = y.sum(); return round(100 * (r[:P].sum() - P * (P + 1) / 2) / P / q.sum(), 2)
Z = {'official': ~y, 'drop 0.5 s before': ~y & ~((t < s) & (t >= s - 5)), 'drop 1 s before': ~y & ~((t < s) & (t >= s - 10)), 'drop 2 s before': ~y & ~((t < s) & (t >= s - 20)), 'drop 1 s after': ~y & ~((t >= e) & (t < e + 10)), 'drop 1 s both': ~y & ~((t < s) & (t >= s - 10)) & ~((t >= e) & (t < e + 10))}
for n, q in Z.items(): print(f'{n:20s} normal frames {q.sum():6d}', {m: float(A(q, d[m].to_numpy())) for m in F})
# is a high score before the start specific to the last second, or present all along?  alarm threshold: 10% of the frames far from any accident
far = (t < s - 30)
for m in F:
    x = d[m].to_numpy(); th = np.quantile(x[far], .9); print(m, 'alarm rate:', {k: round(float((x[q] > th).mean()), 3) for k, q in {'>3 s before': far, '2-3 s': (t < s - 20) & (t >= s - 30), '1-2 s': (t < s - 10) & (t >= s - 20), '0.5-1 s': (t < s - 5) & (t >= s - 10), '0-0.5 s before': (t < s) & (t >= s - 5), '0-0.5 s in': y & (t < s + 5), '0.5-1 s in': y & (t >= s + 5) & (t < s + 10), '1-2 s in': y & (t >= s + 10) & (t < s + 20)}.items()})
