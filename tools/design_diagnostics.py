"""Zero-training diagnostics used to choose the C2 design. VALIDATION ONLY (the test split is not read).

1. position prior : how much AUC a content-free score P(accident | frame index) gets (fitted on training annotations)
2. oracles        : AUC if one error source were removed (upper bounds, use labels)
3. phase filter   : 3-state left-to-right HMM (before / accident / after) on the saved frame scores.
                    emissions = histogram of the logit per phase, 2-fold CV over validation videos; transitions from train
                    annotations. forward filter = causal, forward-backward = offline.
GT: start <= t <= end.
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from position_prior import pm_auc

AN = 'data/DoTA/dataset/annotations'; R = 'outputs/time_vad_scratch/'
L = lambda v: json.load(open(f'{AN}/{v}.json'))
tr = [L(v) for v in open(R+'splits/train_videos.txt').read().split()]
d = pd.read_csv(R+'final/predictions/validation_encoder_only_full.csv.gz').sort_values(['video_id', 'frame_id']).reset_index(drop=True)
M = {v: L(v) for v in d.video_id.unique()}
g = lambda k: d.video_id.map(lambda v: M[v][k]).to_numpy()
t, s, e, n, ego = d.frame_id.to_numpy(), g('anomaly_start'), g('anomaly_end'), g('num_frames'), g('ego_involve')
y = ((t >= s) & (t <= e)).astype(int); p = d.anomaly_score.to_numpy().astype(float)
ph = np.where(t < s, 0, np.where(t <= e, 1, 2))
def rep(name, q):
    k = t >= 15
    print(f'  {name:52s} all {A(y,q):.4f}  t>=15 {A(y[k],q[k]):.4f}  pos-matched {pm_auc(y,q,t):.4f}  ego {A(y[ego],q[ego]):.4f}  non-ego {A(y[~ego],q[~ego]):.4f}')
print('videos', len(M), 'frames', len(d), 'phase shares', np.bincount(ph)/len(ph)); rep('encoder score', p)

print('1. position prior')
T = 400; num = np.zeros(T); den = np.zeros(T)
for m in tr:
    q = np.arange(m['num_frames']); den[q[q < T]] += 1; num[m['anomaly_start']:min(m['anomaly_end']+1, T)] += 1
pos = (num+.5)/(den+1.5); rep('P(accident | frame index)', pos[np.minimum(t, T-1)])
lg = np.log(np.clip(p, 1e-5, 1-1e-5)/np.clip(1-p, 1e-5, 1)); lp = np.log(pos/(1-pos))[np.minimum(t, T-1)]
for w in (.5, 1): rep(f'encoder logit + {w} x position logit', lg+w*lp)

print('2. oracles (use labels)')
far = (ph == 0) & (t < s-20); rng = np.random.default_rng(0); pool = p[far]
def orc(mask):
    q = p.copy(); q[mask] = rng.choice(pool, mask.sum()); return q
rep('0-2 s before start scored like far-before', orc((ph == 0) & ~far))
rep('0-1 s before start scored like far-before', orc((ph == 0) & (t >= s-10)))
rep('all frames after end scored like far-before', orc(ph == 2))
rep('both', orc((ph == 2) | ((ph == 0) & ~far)))
small = p.copy(); body = p[(ph == 1) & ego]; m = (ph == 1) & ~ego; small[m] = rng.choice(body, m.sum()); rep('non-ego accident frames scored like ego', small)

print('3. phase filter')
vids = np.array(sorted(M)); fold = {v: i % 2 for i, v in enumerate(np.random.default_rng(0).permutation(vids))}
dS = np.mean([m['anomaly_start'] for m in tr]); dA = np.mean([m['anomaly_end']-m['anomaly_start']+1 for m in tr])
print(f'  mean frames before start {dS:.1f}, accident {dA:.1f}')
edges = np.quantile(lg, np.linspace(0, 1, 13)[1:-1]); b = np.digitize(lg, edges)
F = np.array([fold[v] for v in d.video_id]); idx = list(d.groupby('video_id').indices.values())
def emis(f):
    H = np.array([np.bincount(b[(F == f) & (ph == k)], minlength=12)+1. for k in range(3)]); return H/H.sum(1, keepdims=True)
E = {f: emis(1-f) for f in (0, 1)}
def run(alpha, smooth, left_to_right=True):
    h, a = 1/dS, 1/dA
    Tm = np.array([[1-h, h, 0], [0, 1-a, a], [0, 0, 1]]) if left_to_right else np.array([[1-h, h, 0], [a, 1-a, 0], [0, 0, 1]])
    q = np.empty(len(d))
    for ii in idx:
        o = E[F[ii[0]]][:, b[ii]]**alpha; f = np.zeros_like(o); x = np.array([1., 0, 0])
        for j in range(len(ii)):
            x = (x@Tm if j else x)*o[:, j]; x /= x.sum(); f[:, j] = x
        if smooth:
            w = np.ones(3); r = f.copy()
            for j in range(len(ii)-2, -1, -1):
                w = Tm@(o[:, j+1]*w); w /= w.sum(); z = f[:, j]*w; r[:, j] = z/z.sum()
            f = r
        q[ii] = f[1]
    return q
Q = {}
for al in (.1, .2, .35, .5, 1.):
    Q[al] = run(al, False); rep(f'causal filter, alpha={al}', Q[al]); rep(f'offline smoother, alpha={al}', run(al, True))
for al in (.2, .35): rep(f'2-state causal filter (no after-phase), alpha={al}', run(al, False, False))
rk = lambda x: pd.Series(x).rank(pct=True).to_numpy()
for al in (.2, .35): rep(f'rank mean(encoder, causal filter {al})', rk(p)+rk(Q[al]))
