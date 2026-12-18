#!/usr/bin/env python
"""Near-duplicate clips between DADA-2000 and DoTA, from the two 128x128 caches (images only, no labels, no model).

  python tools/find_duplicates.py --dada data/DADA2000/cache_128 --dota data/DoTA/cache_128 --out outputs/cross_dada/duplicates
1. Every frame -> small high-pass grey descriptors of several crops, also mirrored (re-uploads are cropped, re-encoded, watermarked).
2. For each DADA clip: the best DoTA clips by frame similarity (DADA 2 frames/s against DoTA at its full 10 frames/s).
3. Each candidate pair is aligned in time; score = mean similarity over the best common stretch (at least 1.5 s).
   `still` = the same score for the shifted alignment (2 s or more away): high for both means a static scene or the same camera, not the same clip.
Output: pairs.csv (best pairs per DADA clip) and sheets/*.jpg (top pairs side by side) to be judged by eye.
"""
import argparse, glob, os, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

BOXES = [(0, 0, 1, 1), (.06, .06, .94, .94), (.12, .12, .88, .88), (0, .12, 1, .88), (.12, 0, .88, 1)]   # x0 y0 x1 y1
N = 16


def describe(x):
    """uint8 [T,128,128,3] -> float16 [len(BOXES),T,N*N], unit length."""
    g = torch.from_numpy(np.array(x)).float().mean(-1)[:, None]; H, W = g.shape[-2:]; out = []
    for x0, y0, x1, y1 in BOXES:
        c = g[:, :, round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)]
        d = F.interpolate(c, size=(N, N), mode="area")
        d = d - F.avg_pool2d(F.pad(d, (2, 2, 2, 2), mode="replicate"), 5, 1)                  # removes sky/road brightness layout
        d = d / (F.avg_pool2d(F.pad(d ** 2, (2, 2, 2, 2), mode="replicate"), 5, 1).sqrt() + 2)  # local contrast
        out.append(F.normalize(d.flatten(1) - d.flatten(1).mean(1, keepdim=True), dim=1))
    return torch.stack(out).half().numpy()


def job(a):
    p, step = a; torch.set_num_threads(1)
    return describe(np.load(p, mmap_mode="r")[::step])


def load(d, step, nw, limit=None):
    ps = sorted(glob.glob(os.path.join(d, "*.npy")))[:limit]
    with ProcessPoolExecutor(nw) as ex:
        D = list(ex.map(job, [(p, step) for p in ps], chunksize=8))
    return [os.path.basename(p)[:-4] for p in ps], D


def mirror(d):
    return d.reshape(*d.shape[:-1], N, N)[..., ::-1].reshape(d.shape).copy()


def align(q, r, qstep=1, min_len=15):
    """q [Tq,C], r [Tr,C] at 10 fps. Best mean diagonal similarity with at least min_len common frames."""
    S = q @ r.T; Tq, Tr = S.shape; m = min(min_len, Tq, Tr); res = {}
    for o in range(-(Tq - m), Tr - m + 1):
        s = np.diagonal(S, o)
        if len(s) >= m:
            c = np.r_[0, np.cumsum(s)]; w = (c[m:] - c[:-m]) / m; res[o] = (float(w.max()), float(s.mean()), int(w.argmax()) + max(0, -o), len(s))
    o = max(res, key=lambda k: res[k][0]); far = [v[0] for k, v in res.items() if abs(k - o) >= 20]
    return res[o][0], o, res[o][2], res[o][3], res[o][1], max(far) if far else np.nan


def sheet(a, b, row, path):
    A, B = np.load(a, mmap_mode="r"), np.load(b, mmap_mode="r"); q0 = int(row.q_start); ims = []
    for k in np.linspace(0, 14, 5).round().astype(int):
        i, j = min((q0 + k) * 3, len(A) - 1), min(max(q0 + k + int(row.offset), 0), len(B) - 1)
        y = B[j][:, ::-1] if row.mirrored else B[j]
        ims.append(np.concatenate([A[i], y], 0))
    im = Image.fromarray(np.concatenate(ims, 1)).resize((1100, 330)); c = Image.new("RGB", (1100, 350)); c.paste(im, (0, 20))
    ImageDraw.Draw(c).text((4, 4), f"top DADA {row.dada} | bottom DoTA {row.dota} {'mirrored' if row.mirrored else ''} | score {row.score:.3f} shifted {row.still:.3f}", fill="white"); c.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dada", required=True); ap.add_argument("--dota", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--top", type=int, default=5); ap.add_argument("--sheets", type=int, default=80)
    a = ap.parse_args(); os.makedirs(a.out + "/sheets", exist_ok=True); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    qn, Q = load(a.dada, 3, a.workers); rn, R = load(a.dota, 1, a.workers)
    print(f"{len(qn)} DADA, {len(rn)} DoTA clips described in {time.time() - t0:.0f}s", flush=True)
    qi = np.concatenate([np.full(len(range(0, d.shape[1], 5)), i) for i, d in enumerate(Q)]); ri = np.concatenate([np.full(d.shape[1], i) for i, d in enumerate(R)])
    best = np.full((len(qn), len(rn)), -1, np.float32); how = np.zeros((len(qn), len(rn)), np.int16); rit = torch.from_numpy(ri).to(dev)
    for flip in (0, 1):
        for bq in range(len(BOXES)):
            q = torch.from_numpy(np.concatenate([d[bq, ::5] for d in Q]).astype(np.float32)).to(dev)
            for br in range(len(BOXES)):
                if bq and br and bq != br:
                    continue                                                                   # one side cropped, or both alike
                r = np.concatenate([d[br] for d in R]); r = torch.from_numpy((mirror(r) if flip else r).astype(np.float32)).to(dev)
                for i in range(len(qn)):
                    s = (q[torch.from_numpy(np.flatnonzero(qi == i)).to(dev)] @ r.T)
                    top = s.topk(min(3, len(s)), 0).values.mean(0)                             # three frames must agree
                    v = torch.full((len(rn),), -1., device=dev).scatter_reduce(0, rit, top, "amax").cpu().numpy()
                    up = v > best[i]; best[i][up] = v[up]; how[i][up] = flip * 100 + bq * 10 + br
                print(f"mirror {flip} crops {bq}-{br} {time.time() - t0:.0f}s", flush=True)
    rows = []
    for i in range(len(qn)):
        for j in np.argsort(-best[i])[:a.top * 4]:
            h = int(how[i, j]); r = R[j][h % 10]; r = mirror(r) if h >= 100 else r
            sc, o, q0, n, full, still = align(Q[i][h // 10 % 10].astype(np.float32), r.astype(np.float32))
            rows.append((qn[i], rn[j], sc, still, full, o, q0, n, h >= 100, f"{h // 10 % 10}-{h % 10}", float(best[i, j])))
    P = pd.DataFrame(rows, columns=["dada", "dota", "score", "still", "overlap_mean", "offset", "q_start", "overlap", "mirrored", "crops", "frame_sim"])
    P = P.sort_values("score", ascending=False).groupby("dada", sort=False).head(a.top).reset_index(drop=True); P.to_csv(a.out + "/pairs.csv", index=False)
    for k, row in enumerate(P.groupby("dada", sort=False).head(1).head(a.sheets).itertuples()):
        sheet(f"{a.dada}/{row.dada}.npy", f"{a.dota}/{row.dota}.npy", row, f"{a.out}/sheets/{k:03d}.jpg")
    print(P.groupby("dada", sort=False).head(1).head(15).to_string()); print(f"FIND DUPLICATES DONE {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
