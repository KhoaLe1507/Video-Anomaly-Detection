"""Clip-position shortcut on DoTA (C1). Content-free score = P(accident | frame index), fitted on TRAIN annotations only.

position-matched AUC: only (accident, normal) pairs taken at the SAME frame index are compared, weighted by pair count.
A content-free position score gets exactly 0.5 by construction. No parameter is tuned on val or test.
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A

AN = 'data/DoTA/dataset/annotations'; R = 'outputs/time_vad_scratch/'
L = lambda v: json.load(open(f'{AN}/{v}.json'))
T = 400; num = np.zeros(T); den = np.zeros(T)
for v in open(R+'splits/train_videos.txt').read().split():
    m = L(v); den[:min(m['num_frames'], T)] += 1; num[m['anomaly_start']:min(m['anomaly_end']+1, T)] += 1
pos = (num+.5)/(den+1.5)

def pm_auc(y, q, t):
    w = a = 0.
    for k in np.unique(t):
        i = t == k; P = y[i].sum(); N = i.sum()-P
        if P and N: a += A(y[i], q[i])*P*N; w += P*N
    return a/w

if __name__ == '__main__':
    print('P(accident | t), t=0,10,..:', np.round(pos[:150:10], 2))
    F = {'val': {'encoder 10-crop': R+'final/predictions/validation_encoder_only_full.csv.gz',
                 'TIME-VAD head A_code': R+'final/predictions/validation_A_code.csv.gz'},
         'test': {'encoder 10-crop': R+'final/predictions/test_encoder_only_full.csv.gz',
                  'TIME-VAD head A_code': R+'final/predictions/test_A_code.csv.gz',
                  'baseline 1 view': 'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}}
    for sp, fs in F.items():
        for name, f in fs.items():
            d = pd.read_csv(f); M = {v: L(v) for v in d.video_id.unique()}
            g = lambda k: d.video_id.map(lambda v: M[v][k]).to_numpy()
            t = d.frame_id.to_numpy(); y = ((t >= g('anomaly_start')) & (t <= g('anomaly_end'))).astype(int); ego = g('ego_involve')
            p = np.clip(d.anomaly_score.to_numpy(float), 1e-5, 1-1e-5); lp = np.log(pos/(1-pos))[np.minimum(t, T-1)]
            c = np.log(p/(1-p))+lp; k = t >= 15
            print(f'\n[{sp}] {name}')
            for lab, q in (('position only', lp), ('model', p), ('model + position', c)):
                print(f'  {lab:18s} AUC all {A(y,q):.4f}  t>=15 {A(y[k],q[k]):.4f} | position-matched all {pm_auc(y,q,t):.4f}  '
                      f't>=15 {pm_auc(y[k],q[k],t[k]):.4f}  ego {pm_auc(y[ego],q[ego],t[ego]):.4f}  non-ego {pm_auc(y[~ego],q[~ego],t[~ego]):.4f}')
