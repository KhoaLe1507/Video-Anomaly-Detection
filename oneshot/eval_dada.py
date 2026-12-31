"""DADA-2000 test, zero-shot (no duplicate check against DoTA: report as "chưa kiểm tra trùng"). Inference only.

  python -m oneshot.eval_dada --run outputs/oneshot/dota_cap [--out outputs/oneshot/dota_cap/dada]

As src.cross_eval for the other models: one score per original 30 FPS frame t, seen at the training rate of 10 FPS. The video is read as
three interleaved 10 FPS videos (offset 0, 1, 2); each is scored online by train.score_videos (window ending at the frame; earlier steps of
the first windows for its first frames). Metrics: src.cross_eval.metrics (main set: frames >= 45, as Simple-TAD's DADA annotation).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from movad_scratch.data import resize
from src.cross_eval import STRIDE, metrics, position_scores
from src.data import load_index
from src.jpeg_cache import open_video
from .model import make_model
from .train import score_videos


class Streams(Dataset):
    def __init__(self, videos, cache, size):
        self.items = [(v, o) for v in videos for o in range(STRIDE)]
        self.videos, self.cache, self.size = [f"{v}@{o}" for v, o in self.items], cache, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, o = self.items[i]
        a = open_video(self.cache, v)[o::STRIDE]
        return resize(a, self.size).permute(1, 0, 2, 3).contiguous(), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out"); ap.add_argument("--cache", help="default: cache_128, or cache_256 for models above 128 px")
    ap.add_argument("--dota", default="data/DoTA/dataset"); ap.add_argument("--limit", type=int, help="first N videos (pipeline test)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "dada")
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(a.run, "checkpoints", "best.pth"), map_location="cpu", weights_only=False)
    assert ck.get("origin") in ("oneshot", "oneshot-control-kinetics400"), "a checkpoint of oneshot/train.py"
    model = make_model(ck["config"]["model"]); model.load_state_dict(ck["model"]); model.to(dev).eval()
    a.cache = a.cache or f"data/DADA2000/cache_{128 if model.size <= 128 else 256}"
    index = load_index(a.cache)
    videos = sorted(v for v in index if index[v]["subset"] == "test")[:a.limit]
    tag = "test" + (f"_first{a.limit}" if a.limit else "")
    t0 = time.time()
    parts = os.path.join(out, "parts"); os.makedirs(parts, exist_ok=True); dfs = []      # saved every 100 videos: a lost machine continues from there
    for k in range(0, len(videos), 100):
        v, f = videos[k:k + 100], os.path.join(parts, f"{tag}_epoch{ck['epoch']}_{k:04d}.csv.gz")
        if not os.path.exists(f):
            d = score_videos(model, Streams(v, a.cache, model.size), dev, dev.type == "cuda", workers=4)
            d.to_csv(f + ".tmp", index=False, compression="gzip"); os.replace(f + ".tmp", f)
        dfs.append(pd.read_csv(f)); assert set(dfs[-1].video_id.str.rsplit("@", n=1).str[0]) == set(v), f"{f} holds other videos"
        print(f"{min(k + 100, len(videos))}/{len(videos)} videos, {(time.time() - t0) / 60:.0f} min", flush=True)
    df = pd.concat(dfs, ignore_index=True)
    vo = df.video_id.str.rsplit("@", n=1, expand=True)
    df = pd.DataFrame({"video_id": vo[0], "frame_id": df.frame_id * STRIDE + vo[1].astype(int), "anomaly_score": df.anomaly_score})
    df = df.sort_values(["video_id", "frame_id"], ignore_index=True)
    df.to_csv(os.path.join(out, "predictions", f"{tag}_best.csv.gz"), index=False)
    res = {"model": {**metrics(df, index), "run": a.run, "epoch": ck["epoch"], "seconds": round(time.time() - t0)},
           "position_only": metrics(position_scores(index, videos, a.dota), index), "note": "zero-shot; DADA/DoTA duplicates not checked"}
    json.dump(res, open(os.path.join(out, f"metrics_{tag}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
