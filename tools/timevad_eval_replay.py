# Replays TIME-VAD's official DoTA evaluation (evaluate_dota.py::test) GT-indexing logic on given per-frame scores.
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
TV = sys.argv[1]; PRED = sys.argv[2]
order = [l.strip().split('/')[-1][:-4] for l in open(f'{TV}/data/DOTA/DOTA_val.list')]
gt_file = np.load(f'{TV}/data/DOTA/test_labels.npy')
d = pd.read_csv(PRED).sort_values(['video_id','frame_id'])
g = {v: x for v, x in d.groupby('video_id')}
gts = [g[v].ground_truth.values for v in order]; sc = [g[v].anomaly_score.values for v in order]
cat = np.concatenate(gts)
print('our GT (DOTA_val.list order) == test_labels.npy :', cat.shape == gt_file.shape and bool((cat == gt_file).all()))
lens = np.array([len(x) for x in gts]); print('videos', len(lens), 'frames', lens.sum(), 'n<50:', (lens < 50).sum())

def frame_process_label(label, length):
    new = np.zeros(length, int); r = np.linspace(0, len(label), length+1, dtype=int)
    for i in range(length):
        if r[i]+1 == r[i+1]: new[i] = label[r[i]]
        elif r[i] != r[i+1]: new[i] = int(1 in set(label[r[i]:r[i+1]]))
        else: new[i] = label[r[i]]
    return new
def process_feat(f, length):
    r = np.linspace(0, len(f), length+1, dtype=int)
    return np.array([f[r[i]:r[i+1]].mean() if r[i] != r[i+1] else f[r[i]] for i in range(length)])

def official(scores_per_video):
    k = 0; new_gt = []; pred = []
    for s in scores_per_video:
        n = len(s); label = gt_file[k:k+n]; k += n
        if len(label) < 50: label = frame_process_label(label, 50)
        if n < 50: pred.extend(process_feat(s, 50))
        else:
            k = 0; k = 1   # exactly what the sliding-window branch does to k
            pred.extend(s)
        new_gt.extend(label)
    return np.array(new_gt), np.array(pred)

bug_gt, bug_pred = official(sc)
print('R(2+1)D scratch  AUC correct GT (all frames): %.4f' % roc_auc_score(cat, np.concatenate(sc)))
print('R(2+1)D scratch  AUC official TIME-VAD eval : %.4f' % roc_auc_score(bug_gt, bug_pred))
# position-only predictors, no video content at all
pos = [np.arange(n, dtype=float) for n in lens]
bg, bp = official(pos); print('frame-index-only predictor, official eval : %.4f   correct GT: %.4f' % (roc_auc_score(bg, bp), roc_auc_score(cat, np.concatenate(pos))))
oracle = [gt_file[1:1+n].astype(float) + 1e-3*np.arange(n) for n in lens]
bg, bp = official(oracle); print('position-lookup predictor gt[1+t] (no video content), official eval: %.4f' % roc_auc_score(bg, bp))
print('label prefix gt[1:120] =', ''.join(map(str, gt_file[1:120])))
print('first video', order[0], 'len', lens[0])
print('---- content-free predictors that mimic sliding-window + positional encoding ----')
def posprof(n, lo=3, hi=47, tail=0.0):
    t = np.arange(n); s = ((t >= lo) & (t <= hi)).astype(float); s[t >= 50] = tail; return s + 1e-6*np.random.rand(n)
np.random.seed(0)
for tail in [0.0, 0.5]:
    bg, bp = official([posprof(n, tail=tail) for n in lens]); print('window-position profile (frames 3..47 high, frames>=50 score=%.1f): official eval AUC %.4f | correct GT AUC %.4f' % (tail, roc_auc_score(bg, bp), roc_auc_score(cat, np.concatenate([posprof(n, tail=tail) for n in lens]))))
# blend: real detector (R2+1D) + positional profile
for w in [0.3, 0.6]:
    mix = [w*posprof(n) + (1-w)*s for n, s in zip(lens, sc)]
    bg, bp = official(mix); print('R(2+1)D blended with position profile w=%.1f: official %.4f | correct %.4f' % (w, roc_auc_score(bg, bp), roc_auc_score(cat, np.concatenate(mix))))
