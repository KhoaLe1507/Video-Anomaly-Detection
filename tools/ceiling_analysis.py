"""What would it take to reach 0.90? VALIDATION ONLY, no training. GT: start <= t <= end. Plain AUC, all frames / t>=15.
1 data scaling (best epochs of half-data folds vs full)  2 ensembles / causal smoothing  3 partial oracles  4 error concentration"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.stream.metrics import pm_auc
R = 'outputs/time_vad_scratch/'; AN = 'data/DoTA/dataset/annotations/'
rd = lambda f: pd.read_csv(f)[['video_id', 'frame_id', 'anomaly_score']].sort_values(['video_id', 'frame_id']).reset_index(drop=True)
one = 'predictions/validation/validation_predictions_best.csv.gz'
S = {'full 10-crop': rd(R+'final/predictions/validation_encoder_only_full.csv.gz'), 'full 1 view': rd(R+'encoder_full/'+one),
     'fold0 1 view': rd(R+'encoder_fold0/'+one), 'fold1 1 view': rd(R+'encoder_fold1/'+one), 'baseline 1 view': rd('outputs/r2plus1d_scratch/'+one)}
d = S['full 10-crop']; M = {v: json.load(open(AN+v+'.json')) for v in d.video_id.unique()}
g = lambda k: d.video_id.map(lambda v: M[v][k]).to_numpy()
t, s, e, ego = d.frame_id.to_numpy(), g('anomaly_start'), g('anomaly_end'), g('ego_involve').astype(bool)
y = ((t >= s) & (t <= e)).astype(int); v = pd.factorize(d.video_id)[0]; k = t >= 15
for q in S.values(): assert (q.video_id == d.video_id).all() and (q.frame_id == d.frame_id).all()
lo = {n: np.log(np.clip(q.anomaly_score, 1e-5, 1-1e-5)/(1-np.clip(q.anomaly_score, 1e-5, 1-1e-5))).to_numpy() for n, q in S.items()}
rep = lambda n, q: print(f'  {n:48s} all {A(y,q):.4f}  t>=15 {A(y[k],q[k]):.4f}  pos-matched {pm_auc(v,t,y,q):.4f}')
print('1-2. models and ensembles')
for n, q in lo.items(): rep(n, q)
rep('mean of two half-data folds', lo['fold0 1 view']+lo['fold1 1 view'])
rep('full + baseline (1 view each)', lo['full 1 view']+lo['baseline 1 view'])
allq = sum(lo.values()); rep('all five', allq)
x = lo['full 10-crop']
for w in (3, 5, 10): rep(f'causal mean of last {w} scores', d.assign(x=x).groupby('video_id').x.transform(lambda z: z.rolling(w, 1).mean()).to_numpy())
rep('centered mean of 11 scores (offline)', d.assign(x=x).groupby('video_id').x.transform(lambda z: z.rolling(11, 1, center=True).mean()).to_numpy())
print('3. partial oracles: a fraction f of VIDEOS gets the error removed (mean of 5 draws)')
p = x; V = v.max()+1; far = t < s-20; pool = p[far]; body = p[(y == 1) & ego]
for f in (0, .25, .33, .5, .67, 1):
    r = []
    for sd in range(5):
        rng = np.random.default_rng(sd); sel = rng.random(V)[v] < f; a = p.copy(); b = (y == 0) & ~far & sel; a[b] = rng.choice(pool, b.sum())
        c = a.copy(); m = (y == 1) & ~ego & (rng.random(V)[v] < f); c[m] = np.maximum(c[m], rng.choice(body, m.sum())); r.append([A(y, a), A(y, c), A(y[k], c[k])])
    print(f'  fixed {f:4.0%}: boundaries {np.mean(r,0)[0]:.4f} | + non-ego {np.mean(r,0)[1]:.4f} (t>=15 {np.mean(r,0)[2]:.4f})')
print('4. where it fails: per-video AUC and video-level offsets')
pv = np.array([A(y[v == i], p[v == i]) if 0 < y[v == i].mean() < 1 else np.nan for i in range(V)]); print('  per-video AUC quantiles 10/25/50/75/90', np.nanquantile(pv, [.1, .25, .5, .75, .9]).round(3), ' videos < 0.7:', np.mean(pv < .7).round(3))
keep = ~np.isin(v, np.flatnonzero(pv < .7)); print(f'  AUC without those videos {A(y[keep], p[keep]):.4f}')
