"""Compress the raw features (PCA fitted on training videos) into one array per split + all targets.
  python tools/whr_prepare.py <feature root> [dims per layer=64]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from src.stream.data import load_boxes, cell_targets
root, D = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
F = {k: sorted(f for f in glob.glob(f"{root}/{k}/*.npz") if ".tmp" not in f) for k in ("train", "val")}
rng = np.random.default_rng(0); P = {}
for l in ("l3", "l4"):
    X = []
    for f in rng.permutation(F["train"])[:300]:
        x = np.load(f)[l].astype(np.float32); x = x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1]); X.append(x[rng.integers(0, len(x), 300)])
    X = np.concatenate(X); mu = X.mean(0); w, V = np.linalg.eigh(np.cov((X - mu).T)); V = V[:, ::-1][:, :D]; w = w[::-1]
    P[l] = (mu, V, np.sqrt(w[0])); print(l, f"variance kept {w[:D].sum() / w.sum():.3f}")
for k, fs in F.items():
    N = [len(np.load(f)["t"]) for f in fs]; off = np.r_[0, np.cumsum(N)]; os.makedirs(f"{root}/prep", exist_ok=True)
    A = {l: np.lib.format.open_memmap(f"{root}/prep/{k}_{l}.npy", "w+", np.float16, (int(off[-1]), g, g, D)) for l, g in (("l3", 14), ("l4", 7))}
    M = {n: [] for n in ("t", "y", "s")}; C = np.full((off[-1], 14, 14), -1, np.int8); O = np.full((off[-1], 14, 14), -1, np.int8); vid, ego = [], []
    for j, f in enumerate(fs):
        d = np.load(f); v = os.path.basename(f)[:-4]; a = json.load(open(f"data/DoTA/dataset/annotations/{v}.json")); t = d["t"]; L = a["labels"]
        for l in A: mu, V, sc = P[l]; A[l][off[j]:off[j + 1]] = ((d[l].astype(np.float32).transpose(0, 2, 3, 1) - mu) @ V / sc * 4).astype(np.float16)
        y = np.array([L[i]["accident_id"] > 0 for i in t]); M["t"].append(t); M["y"].append(y); M["s"].append(d["s"]); vid.append(v); ego.append(a["ego_involve"])
        B = load_boxes("data/DoTA/dataset", v); ids = [[o.get("obj_track_id") for o in q["objects"]] for q in L]
        first = next((set(q) for q in ids if q), set())                  # objects of the first frame that has boxes
        for n, i in enumerate(t):
            if not y[n]: C[off[j] + n] = 0
            elif len(B[i]):
                C[off[j] + n] = cell_targets(B[i], (0, 0, 1, 1), False, 14)
                b = B[i][[x in first for x in ids[i]]]
                if len(b): O[off[j] + n] = cell_targets(b, (0, 0, 1, 1), False, 14)
    np.savez(f"{root}/prep/{k}.npz", off=off, vid=vid, ego=ego, cells=C, obj=O, **{n: np.concatenate(x) for n, x in M.items()}); print(k, len(fs), "videos", off[-1], "frames")
