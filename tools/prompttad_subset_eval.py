"""Own models on PromptTAD's official small-object subset (minibox_val_split.txt), their frames (3..T-2) and labels (start <= t < end).

Also: is the rebuilt rule (>=2 boxed frames, any GT box < 2667 px inside the accident) the one they used; size x ego table;
paired video bootstrap of (whole test AUC - subset AUC).
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A

AN = 'data/DoTA/dataset/annotations'
SUB = set(open('outputs/time_vad_scratch/reports/prompttad/minibox_val_split.txt').read().split())
P = {'encoder 10-crop': 'outputs/time_vad_scratch/final/predictions/test_encoder_only_full.csv.gz',
     'baseline 1 view': 'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}
for name, f in P.items():
    d = pd.read_csv(f); M = {v: json.load(open(f'{AN}/{v}.json')) for v in d.video_id.unique()}
    rule = set()
    for v, m in M.items():
        fr = [[(o['bbox'][2]-o['bbox'][0])*(o['bbox'][3]-o['bbox'][1]) for o in l['objects']]
              for l in m['labels'][m['anomaly_start']:m['anomaly_end']] if l['objects']]
        if len(fr) >= 2 and min(min(x) for x in fr) < 2667: rule.add(v)
    g = lambda k: d.video_id.map(lambda v: M[v][k])
    d['y'] = (d.frame_id >= g('anomaly_start')) & (d.frame_id < g('anomaly_end'))
    d['ego'] = g('ego_involve'); d['small'] = d.video_id.isin(SUB)
    d = d[(d.frame_id >= 3) & (d.frame_id <= g('num_frames') - 2)]
    auc = lambda x: A(x.y, x.anomaly_score)
    print(f'\n{name}: official subset {len(SUB)}, in test {len(SUB & set(M))}, rule {len(rule)}, both {len(SUB & rule)}')
    print(f'  all {auc(d):.4f}  small {auc(d[d.small]):.4f}  rest {auc(d[~d.small]):.4f}')
    for e in (False, True):
        for s in (True, False):
            x = d[(d.ego == e) & (d.small == s)]
            print(f'  ego={e!s:5} small={s!s:5} videos {x.video_id.nunique():4d}  AUC {auc(x):.4f}')
    G = {v: x[['y', 'anomaly_score', 'small']].to_numpy(float) for v, x in d.groupby('video_id')}
    K = list(G); r = np.random.default_rng(0); B = []
    for _ in range(500):
        x = np.concatenate([G[K[i]] for i in r.integers(0, len(K), len(K))]); s = x[:, 2] == 1
        B.append((A(x[:, 0], x[:, 1]), A(x[s, 0], x[s, 1])))
    B = np.array(B)
    for lab, b in (('all', B[:, 0]), ('small', B[:, 1]), ('all-small', B[:, 0]-B[:, 1])):
        print(f'  95% CI {lab}: {np.percentile(b, 2.5):.4f} .. {np.percentile(b, 97.5):.4f}')
