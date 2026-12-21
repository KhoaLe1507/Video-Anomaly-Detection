"""Which score-curve errors do the models make? One global threshold per model (max TPR-FPR). Test videos, t >= 4, accident = start <= t < end.  PYTHONPATH=. python tools/score_shapes.py"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_curve
from scipy.stats import spearmanr
meta = json.load(open('data/DoTA/dataset/metadata_val.json')); F = {'MOVAD': 'outputs/external/movad/v4_2.csv.gz', 'baseline': 'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}
keep = set(pd.read_csv(F['MOVAD']).video_id)
for m, f in F.items():
    d = pd.read_csv(f); d = d[(d.frame_id >= 4) & d.video_id.isin(keep)].sort_values(['video_id', 'frame_id']); d['s'] = d.video_id.map(lambda v: meta[v]['anomaly_start']); d['e'] = d.video_id.map(lambda v: meta[v]['anomaly_end'])
    t, s, e, x = (d[k].to_numpy() for k in ('frame_id', 's', 'e', 'anomaly_score')); y = (t >= s) & (t < e); fp, tp, th = roc_curve(y, x); k = np.argmax(tp - fp); h = th[k]; pr = x.argsort().argsort() / len(x) * 100
    print(f'\n{m}: threshold {h:.3f}, TPR {tp[k]:.2f}, FPR {fp[k]:.2f}'); R = []
    for v, g in d.assign(y=y, a=x >= h).groupby('video_id'):
        S, E = meta[v]['anomaly_start'], meta[v]['anomaly_end']; q = g[g.y]; pre = g[g.frame_id < S - 10]; post = g[g.frame_id >= E]; far = g[(g.frame_id < S - 10) | (g.frame_id >= E + 15)]
        if not len(q): continue
        hit = q[q.a]; p1 = post[post.frame_id < E + 10]
        R.append(dict(ego=meta[v]['anomaly_class'].startswith('ego'), miss=q.a.mean() < .2, late=(hit.frame_id.min() - S >= 5) if len(hit) and q.a.mean() >= .2 else False,
                      n_post=len(p1) >= 8, slow=p1.a.iloc[:5].all() if len(p1) >= 8 else False, n_far=len(far) >= 10, floor=far.a.mean() > .5 if len(far) >= 10 else False))
    r = pd.DataFrame(R)
    for n, q in (('all', r), ('ego', r[r.ego]), ('non-ego', r[~r.ego])):
        print(f'  {n:8s} n={len(q)} missed {q.miss.mean():.2f} | late >=0.5 s {q.late.mean():.2f} | still on for the whole 0.5 s after end {q[q.n_post].slow.mean():.2f} (n={q.n_post.sum()}) | high floor {q[q.n_far].floor.mean():.2f} (n={q.n_far.sum()}) | none {(~(q.miss | q.late | q.slow | q.floor)).mean():.2f}')
    print('  mean score percentile around start:', {f'{a/10:+.1f}s': int(round(pr[(t - s == a)].mean())) for a in (-40, -30, -20, -10, -5, 0, 5, 10, 15, 20)})
    print('  mean score percentile around end:  ', {f'{a/10:+.1f}s': int(round(pr[(t - e == a)].mean())) for a in (-10, -5, -1, 0, 5, 10, 15, 20, 30)})
    pre = t < s - 20; print('  clock shape: mean percentile of normal frames >2 s before the start, by frame index', {f'{a}-{a+10}': int(round(pr[pre & (t >= a) & (t < a + 10)].mean())) for a in range(4, 54, 10)}, 'Spearman', round(spearmanr(t[pre], x[pre])[0], 3))
