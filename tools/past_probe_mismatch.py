import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
from sklearn.metrics import roc_auc_score as auc
from src.stream.metrics import pm_auc
R = torch.load(sys.argv[1], weights_only=False); print(len(R), "videos", sum(len(r["t"]) for r in R.values()), "frames")
def mism(z, lag, align, sig=.15, sc=10.):
    T, C, H, W = z.shape; z = z.flatten(2).transpose(1, 2); idx = (torch.arange(T) - lag // 5).clamp(min=0); p = z[idx]
    if align:
        g = torch.arange(H).float() / H; xy = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2); d2 = (xy[:, None] - xy[None]).square().sum(-1)
        p = (sc * F.normalize(z, dim=-1) @ F.normalize(p, dim=-1).transpose(1, 2) - d2 / (2 * sig ** 2)).softmax(-1) @ p
    return 1 - F.cosine_similarity(z, p, dim=-1)
for L in ("l3", "l4"):
    al = torch.cat([r[L].float() for r in R.values()]); mu, sd = al.mean((0, 2, 3), keepdim=True), al.std((0, 2, 3), keepdim=True) + 1e-6
    for lag in (10, 40):
        for a in (False, True):
            V, T, Y, S, K = [], [], [], [], []
            for i, r in enumerate(R.values()):
                u = mism((r[L].float() - mu) / sd, lag, a); k = max(1, round(.1 * u.shape[1])); n = len(r["t"])
                V += [i] * n; T += r["t"]; Y += r["y"]; S += u.mean(1).tolist(); K += u.topk(k, 1)[0].mean(1).tolist()
            V, T, Y, S, K = map(np.array, (V, T, Y, S, K)); o = T >= lag
            w = np.mean([auc(Y[q], S[q]) for i in set(V) for q in [(V == i) & o] if len(set(Y[q])) == 2])
            print(f"{L} lag{lag} {'aligned' if a else 'same   '} t>=lag: AUC mean {auc(Y[o], S[o]):.3f} top10% {auc(Y[o], K[o]):.3f} | position-matched {pm_auc(V[o], T[o], Y[o], S[o]):.3f} | within-video {w:.3f} | u normal {S[o & (Y == 0)].mean():.3f} accident {S[o & (Y == 1)].mean():.3f}")
s = np.concatenate([r["s"].numpy() for r in R.values()]); print("old encoder score on the same frames", round(auc(Y, s), 3))
