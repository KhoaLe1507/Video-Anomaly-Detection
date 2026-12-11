"""Frame-level anomaly scores for one video given as a folder of frames (any resolution, sorted by name).
  python -m src.infer --ckpt outputs/r2plus1d_scratch/checkpoints/best.pth --frames data/DoTA/dota/frames/<vid>/images --out scores.csv
Output CSV: frame_id, filename, timestamp (s at 10 FPS), anomaly_score. Window for frame t = [t-T+1..t], frame 0 repeated
for the first T-1 frames (same as training/evaluation).
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .data import gpu_normalize
from .model import build_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=10.0); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    assert ck.get("origin") == "scratch_run"
    D = ck["config"]["data"]; T, S, cache_size = D["num_frames"], D["input_size"], 128
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(ck["config"]["model"]["num_classes"]).to(dev).eval(); model.load_state_dict(ck["model"])
    files = sorted(f for f in os.listdir(a.frames) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    frames = []
    for f in files:  # same preprocessing as tools/build_cache.py: full frame -> 128x128 bicubic, then -> 112 bilinear
        with Image.open(os.path.join(a.frames, f)) as im:
            im.draft("RGB", (cache_size * 2, cache_size * 2))
            frames.append(np.asarray(im.convert("RGB").resize((cache_size, cache_size), Image.BICUBIC)))
    x_all = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
    x_all = F.interpolate(x_all, size=(S, S), mode="bilinear", antialias=True, align_corners=False).clamp(0, 255).round().to(torch.uint8)
    scores = []
    for s in range(0, len(files), a.batch):
        ts = range(s, min(len(files), s + a.batch))
        clips = torch.stack([x_all[np.clip(np.arange(t - T + 1, t + 1), 0, None)].permute(1, 0, 2, 3) for t in ts]).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            scores.append(torch.softmax(model(gpu_normalize(clips)).float(), 1)[:, 1].cpu())
    sc = torch.cat(scores).numpy()
    pd.DataFrame({"frame_id": np.arange(len(files)), "filename": files, "timestamp": np.arange(len(files)) / a.fps,
                  "anomaly_score": sc}).to_csv(a.out, index=False)
    print(f"wrote {len(files)} frame scores to {a.out}")


if __name__ == "__main__":
    main()
