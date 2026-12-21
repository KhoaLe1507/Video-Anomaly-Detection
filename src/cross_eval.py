"""Cross-dataset test: a checkpoint trained on DoTA, scored on DADA-2000 without any tuning. Inference only.

  python -m src.cross_eval --ckpt a/best.pth b/best.pth --names enc_full movad_2_lstm --out outputs/cross_dada
Accepts this project's from-scratch checkpoints: R(2+1)D (src.train) and MOVAD-Scratch (movad_scratch.train).
One score per original 30 FPS frame t, seen by the model at its training rate of 10 FPS (frames t, t-3, t-6, ...):
  R(2+1)D        window of num_frames frames, stride 3
  MOVAD-Scratch  the video is read as three interleaved 10 FPS videos (offset 0, 1, 2), each with its own LSTM state
Main frame set "simpletad": index >= 45 (1.5 s), the frames of Simple-TAD's frame_level_anno_val.csv.
"""
import argparse, json, os, time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .data import DoTAWindows, gpu_normalize, load_index
from .model import build_model
from .stream.metrics import auc, pm_auc

STRIDE, FIRST, EDGE = 3, 45, 30          # 30 -> 10 FPS; first scored frame; 1 s around each boundary


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]; M = c["model"]
    if ck.get("origin") == "scratch_run":
        kind, model = "r2plus1d", build_model(M["num_classes"], M.get("embed_dim"), M.get("embed_dropout", 0.0))
    elif ck.get("origin") == "movad_scratch":
        from movad_scratch.model import MOVADScratch
        kind, model = "movad", MOVADScratch(**M)
    else:
        raise SystemExit(f"{path}: not a checkpoint of this project")
    model.load_state_dict(ck["model"])
    return kind, model.to(dev).eval(), c, ck.get("epoch")


@torch.no_grad()
def score_r2plus1d(model, cfg, index, videos, cache, dev, bs, nw):
    D = cfg["data"]
    ds = DoTAWindows(index, videos, cache, num_frames=D["num_frames"], stride=STRIDE * D["frame_stride"], input_size=D["input_size"])
    out, n, t0 = np.empty(len(ds), np.float32), 0, time.time()
    for b, (x, _, k) in enumerate(DataLoader(ds, bs, num_workers=nw, pin_memory=dev.type == "cuda")):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(gpu_normalize(x.to(dev, non_blocking=True)))
        out[k.numpy()] = lg.float().softmax(1)[:, 1].cpu().numpy(); n += len(k)
        if b % 100 == 0:
            print(f"  {n}/{len(ds)} windows, {n / (time.time() - t0):.0f}/s", flush=True)
    return pd.DataFrame({"video_id": np.array(videos)[ds.vidx], "frame_id": ds.t, "anomaly_score": out})


@torch.no_grad()
def score_movad(model, cfg, index, videos, cache, dev, chunk=64):
    from movad_scratch.data import resize
    nf, size, rows, t0 = model.nf, cfg["data"]["input_size"], [], time.time()
    pad = nf - 1 if cfg["data"].get("pad_start", True) else 0      # as in training; without padding the first nf-1 frames of a stream score 0
    for i, v in enumerate(videos):
        arr = resize(np.load(os.path.join(cache, v + ".npy"), mmap_mode="r"), size); s = np.empty(len(arr), np.float32)
        for o in range(min(STRIDE, len(arr))):
            x = arr[o::STRIDE]; n = len(x) - (nf - 1 - pad)
            x = torch.cat([x[:1].expand(pad, -1, -1, -1), x]).permute(1, 0, 2, 3)[None]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                f = [model.short_term(gpu_normalize(x[:, :, a:min(n, a + chunk) + nf - 1].to(dev))) for a in range(0, n, chunk)]
                f = torch.cat(f, 1) if model.mem is None else tuple(torch.cat(z, 1) for z in zip(*f))     # with a memory: (features, tokens)
                p = model.long_term(f)[0].float().softmax(-1)[0, :, 1].cpu().numpy()
            s[o::STRIDE] = np.concatenate([np.zeros(nf - 1 - pad, np.float32), p])
        rows.append(pd.DataFrame({"video_id": v, "frame_id": np.arange(len(s)), "anomaly_score": s}))
        if i % 100 == 0:
            print(f"  {i + 1}/{len(videos)} videos, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def position_scores(index, videos, dota_dir):
    """Content-free control: P(accident | seconds since the clip began), from the DoTA TRAIN annotations only."""
    meta = json.load(open(os.path.join(dota_dir, "metadata_train.json"))); T = 400; num, den = np.zeros(T), np.zeros(T)
    for m in meta.values():
        den[:min(m["num_frames"], T)] += 1; num[m["anomaly_start"]:min(m["anomaly_end"], T)] += 1
    last = np.flatnonzero(den >= 30)[-1]; p = (num + .5) / (den + 1.5)                  # too few long clips after `last`
    return pd.concat([pd.DataFrame({"video_id": v, "frame_id": np.arange(index[v]["num_frames"]),
                      "anomaly_score": p[np.minimum(np.arange(index[v]["num_frames"]) // STRIDE, last)]}) for v in videos], ignore_index=True)


def metrics(df, index):
    parts = []
    for v, g in df.groupby("video_id"):
        m = index[v]; g = g.sort_values("frame_id"); t = g.frame_id.to_numpy(); y = np.asarray(m["labels"])
        assert np.array_equal(t, np.arange(len(y))), f"{v}: expected one score per frame"
        s, e = m["anomaly_start"], m["anomaly_end"]
        edge = (np.minimum(abs(t - s), abs(t - e)) < EDGE) if s >= 0 else np.zeros(len(t), bool)
        parts.append(pd.DataFrame({"v": v, "t": t, "y": y, "s": g.anomaly_score.to_numpy(), "ego": m["ego"], "night": m["night"], "edge": edge}))
    a = pd.concat(parts, ignore_index=True); d = a[a.t >= FIRST]
    assert np.isfinite(a.s).all()
    f = lambda q: auc(q.y, q.s)
    return {"auc": f(d), "ap": float(average_precision_score(d.y, d.s)),
            "pm_auc": pm_auc(pd.factorize(d.v)[0], d.t.to_numpy(), d.y.to_numpy(), d.s.to_numpy()),
            "auc_ego": f(d[d.ego]), "auc_nonego": f(d[~d.ego]), "auc_day": f(d[~d.night]), "auc_night": f(d[d.night]),
            "auc_without_1s_edges": f(d[~d.edge]), "auc_all_frames": f(a), "videos": int(d.v.nunique()), "frames": len(d), "positive_rate": float(d.y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", default=[]); ap.add_argument("--names", nargs="+")
    ap.add_argument("--cache", default="data/DADA2000/cache_128"); ap.add_argument("--dota", default="data/DoTA/dataset")
    ap.add_argument("--split", choices=["test", "train"], default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", help="text file of video ids to drop (for example duplicates of DoTA clips)")
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--limit", type=int, help="first N videos only (pipeline test)")
    a = ap.parse_args(); names = a.names or [os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(c)))) for c in a.ckpt]
    assert len(names) == len(a.ckpt) == len(set(names)), "one unique name per checkpoint"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); index = load_index(a.cache)
    drop = set(open(a.exclude).read().split()) if a.exclude else set()
    videos = sorted(v for v in index if index[v]["subset"] == a.split and v not in drop)[:a.limit]
    missing = [v for v in videos if not os.path.exists(os.path.join(a.cache, v + ".npy"))]
    assert videos and not missing, f"{len(missing)} videos missing from {a.cache}"
    tag = f"{a.split}" + ("_dedup" if a.exclude else "") + (f"_first{a.limit}" if a.limit else "")
    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True); print(f"{len(videos)} {a.split} videos on {dev}"); res = {}
    for name, path in [("position_only", None), *zip(names, a.ckpt)]:
        t0 = time.time(); info = {}
        if path is None:
            df = position_scores(index, videos, a.dota)
        else:
            kind, model, cfg, ep = load_model(path, dev); info = {"ckpt": path, "kind": kind, "epoch": ep}; print(f"== {name} ({kind}, epoch {ep})", flush=True)
            df = score_r2plus1d(model, cfg, index, videos, a.cache, dev, a.batch, a.workers) if kind == "r2plus1d" else \
                score_movad(model, cfg, index, videos, a.cache, dev)
        df.to_csv(os.path.join(a.out, "predictions", f"{tag}_{name}.csv.gz"), index=False)
        res[name] = {**metrics(df, index), **info, "seconds": round(time.time() - t0)}
        print(f"{name}: " + "  ".join(f"{k} {100 * v:.2f}" for k, v in res[name].items() if isinstance(v, float)), flush=True)
        json.dump(res, open(os.path.join(a.out, f"metrics_{tag}.json"), "w"), indent=1)
    print("CROSS EVAL DONE")


if __name__ == "__main__":
    main()
