import sys, os, warnings, numpy as np, torch, torch.nn.functional as F
warnings.filterwarnings("ignore"); sys.path.insert(0, os.getcwd())
from sklearn.metrics import roc_auc_score as auc; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline; from sklearn.model_selection import GroupKFold
R = list(torch.load(sys.argv[1], weights_only=False).values()); X = {k: [] for k in ("z", "same", "aligned", "ema")}; U = {"same": [], "aligned": []}; V, Y, T = [], [], []
al = torch.cat([r["l3"].float() for r in R]); mu, sd = al.mean((0, 2, 3), keepdim=True), al.std((0, 2, 3), keepdim=True) + 1e-6
g = torch.arange(14).float() / 14; xy = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2); d2 = (xy[:, None] - xy[None]).square().sum(-1)
for i, r in enumerate(R):
    z = ((r["l3"].float() - mu) / sd).flatten(2).transpose(1, 2); n = len(z); V += [i] * n; Y += r["y"]; T += r["t"]; f = {"same": [], "aligned": [], "ema": []}; u = {"same": [], "aligned": []}
    for lag in (2, 8):
        p = z[(torch.arange(n) - lag).clamp(min=0)]; q = (10 * F.normalize(z, dim=-1) @ F.normalize(p, dim=-1).transpose(1, 2) - d2 / .045).softmax(-1) @ p
        e = torch.stack([z[0]] + [(z[:t] * (w := torch.exp(-torch.arange(t, 0, -1.) / lag)).view(-1, 1, 1)).sum(0) / w.sum() for t in range(1, n)])
        for k, ref in (("same", p), ("aligned", q), ("ema", e)):
            f[k].append((z - ref).abs().mean(1))
            if k in u: u[k].append((1 - F.cosine_similarity(z, ref, dim=-1)).mean(1, keepdim=True))
    X["z"].append(z.mean(1))
    for k in f: X[k].append(torch.cat(f[k] + u.get(k, []), 1))
X = {k: torch.cat(v).numpy() for k, v in X.items()}; V, Y, T = map(np.array, (V, Y, T))
sets = {"z": X["z"], "z+same": np.hstack([X["z"], X["same"]]), "z+ema": np.hstack([X["z"], X["ema"]]), "z+aligned": np.hstack([X["z"], X["aligned"]]), "same only": X["same"], "ema only": X["ema"], "aligned only": X["aligned"]}
P = {k: 0 for k in sets}
for rep in range(5):
    perm = np.random.RandomState(rep).permutation(len(R))
    for tr, te in GroupKFold(5).split(V, Y, perm[V]):
        for k, x in sets.items():
            if rep == 0: P[k] = P[k] if isinstance(P[k], np.ndarray) else np.zeros(len(Y))
            P[k][te] += make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)).fit(x[tr], Y[tr]).decision_function(x[te]) / 5
rs = np.random.RandomState(0); I = [np.flatnonzero(V == i) for i in range(len(R))]; B = [np.concatenate([I[j] for j in rs.randint(0, len(R), len(R))]) for _ in range(1000)]
print(len(R), "videos"); [print(f"{k:13s} AUC {auc(Y, p):.3f}") for k, p in P.items()]
for a, b in (("z+same", "z"), ("z+ema", "z"), ("z+aligned", "z"), ("z+aligned", "z+same"), ("aligned only", "same only")):
    d = [auc(Y[q], P[a][q]) - auc(Y[q], P[b][q]) for q in B]; print(f"{a} - {b}: {auc(Y, P[a]) - auc(Y, P[b]):+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
