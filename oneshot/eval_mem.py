"""Score run A + a stage-1 memory (frozen encoder, memory trained on its stored features) on DoTA val/test or DADA-2000 test. Inference only.

  python -m oneshot.eval_mem --run outputs/oneshot/mem/s1_small_L64 --split val|test|dada

The encoder runs on the frames here (stage 1 read the same features from disk, stored in float16). Each output sees the memory's last L
frames only (memory.slide). Online, no smoothing. DADA: as oneshot.eval_dada (three interleaved 10 FPS streams, main set frames >= 45,
zero-shot, DADA/DoTA duplicates not checked). Next to each result: the encoder alone (no memory), which must give run A's numbers again.
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from movad_scratch.metrics import load_meta
from movad_scratch.train import load_config, read_splits
from src.cross_eval import STRIDE, metrics, position_scores
from src.data import load_index
from src.utils import atomic_json
from .eval_dada import Streams
from .mem_data import Frames10
from .mem_train import all_records, encoder, frame_table, load, report, video_feats
from .memory import Memory, grid_dims, slide


@torch.no_grad()
def score(model, mem, L, ds, names, dev):
    rows, rows0 = [], []
    for x, i in DataLoader(ds, batch_size=None, num_workers=4):
        f = video_feats(model, x.to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            d = slide(mem, f["grid"], f["summ"], L)
        n = x.shape[1]
        rows.append(frame_table(names[i], n, f["event"] + d)); rows0.append(frame_table(names[i], n, f["event"]))
    return pd.concat(rows, ignore_index=True), pd.concat(rows0, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--split", required=True, choices=["val", "test", "dada"])
    ap.add_argument("--dada_cache", default="data/DADA2000/cache_128"); ap.add_argument("--limit", type=int, help="first N videos (pipeline test)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(os.path.join(a.run, "config.yaml"), [])
    ck = load(os.path.join(a.run, "checkpoints", "best.pth"))
    assert "memory" in ck, "a stage-1 checkpoint (memory only)"
    model, eck = encoder(cfg, dev)
    mem = Memory(**ck["mem_cfg"], grid_dims=grid_dims(model), summ_dim=model.event.in_features + 1).to(dev)
    mem.load_state_dict(ck["memory"]); mem.eval()
    L, tag, t0 = ck["L"], a.split + (f"_first{a.limit}" if a.limit else ""), time.time()
    out = os.path.join(a.run, "dada" if a.split == "dada" else "")
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True); os.makedirs(os.path.join(a.run, "reports"), exist_ok=True)
    info = {"run": a.run, "memory_epoch": ck["epoch"], "L": L, "encoder": cfg["encoder_snapshot"], "encoder_epoch": eck["epoch"], "online": True, "smoothing": False}
    if a.split == "dada":
        index = load_index(a.dada_cache)
        videos = sorted(v for v in index if index[v]["subset"] == "test")[:a.limit]
        ds = Streams(videos, a.dada_cache, model.size)
        df, df0 = score(model, mem, L, ds, ds.videos, dev)

        def back(d):                                                   # stream frame j of offset o -> original 30 FPS frame 3j+o
            vo = d.video_id.str.rsplit("@", n=1, expand=True)
            d = pd.DataFrame({"video_id": vo[0], "frame_id": d.frame_id * STRIDE + vo[1].astype(int), "anomaly_score": d.anomaly_score})
            return d.sort_values(["video_id", "frame_id"], ignore_index=True)
        df, df0 = back(df), back(df0)
        res = {"model": metrics(df, index), "encoder_alone": metrics(df0, index), "position_only": metrics(position_scores(index, videos, cfg["data"]["official_dir"]), index),
               "note": "zero-shot; DADA/DoTA duplicates not checked"}
    else:
        D = cfg["data"]
        index, splits, meta = load_index(D["cache_dir"]), read_splits(D["split_dir"]), load_meta(D["official_dir"])
        recs = all_records(D, a.split, splits, index)[:a.limit]
        df, df0 = score(model, mem, L, Frames10(recs, model.size), [os.path.basename(r["path"])[:-4] for r in recs], dev)
        res = {"model": report(df, df0, meta)}
    res |= info | {"seconds": round(time.time() - t0)}
    df.to_csv(os.path.join(out, "predictions", f"{tag}_best.csv.gz"), index=False)
    df0.to_csv(os.path.join(out, "predictions", f"{tag}_best_frame.csv.gz"), index=False)
    atomic_json(res, os.path.join(out if a.split == "dada" else os.path.join(a.run, "reports"), f"metrics_{tag}.json" if a.split == "dada" else f"{tag}_metrics.json"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
