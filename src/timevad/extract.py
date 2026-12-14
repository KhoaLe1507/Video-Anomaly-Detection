"""Stage 2 of TIME-VAD-scratch: per-frame 10-crop features from the from-scratch encoder.

Replaces TIME-VAD's offline CLIP ViT-L/14-336 feature extraction (frozen backbone, 10-crop, 768-d per frame).
For frame t the encoder sees the window [t-7..t] (frame 0 repeated for t<7), so a "frame feature" is causal.
10 crops = 4 corners + center (112 px from the 128 px cache), each also horizontally flipped.

Output per video: <out>/<video>.npy, float16 [T, 10, 768] (the exact layout TIME-VAD's Dataset loads),
plus <out>/encoder_scores.csv.gz: the encoder's own P(accident) per frame (mean over crops), for the ablation
"encoder alone, no TIME-VAD head".

  python -m src.timevad.extract --ckpt <encoder best.pth> --videos <list.txt> --out <dir>
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..data import MEAN, STD, load_index
from ..model import build_model, forward_embed
from .common import NCROPS, read_list


class RawWindows(Dataset):
    """(video, t) -> uint8 window [3, T, 128, 128] of frames [t-T+1 .. t] (clamped at 0)."""

    def __init__(self, cache_dir, videos, index, num_frames=8):
        self.cache_dir, self.videos, self.T = cache_dir, videos, num_frames
        self.n = [len(index[v]["labels"]) for v in videos]
        self.vidx = np.repeat(np.arange(len(videos)), self.n); self.t = np.concatenate([np.arange(k) for k in self.n])
        self._mm = {}

    def __len__(self):
        return len(self.t)

    def __getitem__(self, k):
        v, t = int(self.vidx[k]), int(self.t[k])
        m = self._mm.get(v)
        if m is None:
            m = self._mm[v] = np.load(os.path.join(self.cache_dir, self.videos[v] + ".npy"), mmap_mode="r")
        idx = np.clip(np.arange(t - self.T + 1, t + 1), 0, None)
        clip = torch.from_numpy(np.ascontiguousarray(m[idx]))            # T,H,W,3
        return clip.permute(3, 0, 1, 2), v, t                             # 3,T,H,W uint8


def ten_crop(x, size=112):
    """x: [B,3,T,H,W] -> [B*10,3,T,size,size]  (order per sample: TL,TR,BL,BR,C, then the same flipped)."""
    H, W = x.shape[-2:]
    c = [(0, 0), (0, W - size), (H - size, 0), (H - size, W - size), ((H - size) // 2, (W - size) // 2)]
    crops = [x[..., y:y + size, z:z + size] for y, z in c]
    crops += [cr.flip(-1) for cr in crops]
    return torch.stack(crops, 1).flatten(0, 1)


def load_encoder(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck.get("origin") == "scratch_run", "encoder checkpoint must come from this repo's from-scratch training"
    M = ck["config"]["model"]
    assert M["pretrained"] is False and M.get("embed_dim"), "need a from-scratch encoder with an embedding head"
    model = build_model(M["num_classes"], M["embed_dim"], M.get("embed_dropout", 0.0))
    model.load_state_dict(ck["model"])
    return model.to(device).eval().to(memory_format=torch.channels_last_3d), ck


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--videos", required=True, nargs="+")
    ap.add_argument("--out", required=True); ap.add_argument("--cache-dir", default="data/DoTA/cache_128")
    ap.add_argument("--batch", type=int, default=96, help="windows per batch (x10 crops)")
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True                      # fixed input shapes: pick the fastest 3D-conv kernels
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    videos = sorted({v for f in a.videos for v in read_list(f)})
    if a.limit: videos = videos[:a.limit]
    todo = [v for v in videos if not os.path.exists(os.path.join(a.out, v + ".npy"))]
    print(f"[extract] {len(videos)} videos, {len(videos) - len(todo)} already done, {len(todo)} to do -> {a.out}", flush=True)
    model, ck = load_encoder(a.ckpt, device)
    num_frames = ck["config"]["data"]["num_frames"]
    amp = device.type == "cuda"
    mean, std = MEAN.to(device), STD.to(device)
    rows = []
    if todo:
        ds = RawWindows(a.cache_dir, todo, load_index(a.cache_dir), num_frames)
        dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True,
                        prefetch_factor=4 if a.workers else None)
        buf = {}; t0 = time.time(); done_w = 0
        for x, v, t in dl:
            x = x.to(device, non_blocking=True)
            x = ten_crop(x).float().div_(255.0).sub_(mean).div_(std).contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                e, logits = forward_embed(model, x)
            e = e.float().view(-1, NCROPS, e.shape[-1]).cpu().numpy().astype(np.float16)
            p = torch.softmax(logits.float(), 1)[:, 1].view(-1, NCROPS).mean(1).cpu().numpy()
            for i, (vi, ti) in enumerate(zip(v.tolist(), t.tolist())):
                b = buf.setdefault(vi, {"f": np.zeros((ds.n[vi], NCROPS, e.shape[-1]), np.float16),
                                         "p": np.zeros(ds.n[vi], np.float32), "seen": 0})
                b["f"][ti] = e[i]; b["p"][ti] = p[i]; b["seen"] += 1
                if b["seen"] == ds.n[vi]:                    # video complete -> atomic write, free memory
                    name = todo[vi]; tmp = os.path.join(a.out, name + ".tmp.npy")
                    np.save(tmp, b["f"]); os.replace(tmp, os.path.join(a.out, name + ".npy"))
                    np.save(os.path.join(a.out, name + ".enc_score.npy"), b["p"]); del buf[vi]
            done_w += len(t)
            if done_w % (a.batch * 200) < a.batch:
                r = done_w / (time.time() - t0)
                print(f"[extract] {done_w}/{len(ds)} windows | {r:.0f} windows/s ({r * NCROPS:.0f} clips/s) | "
                      f"eta {(len(ds) - done_w) / r / 60:.1f} min", flush=True)
        assert not buf, f"incomplete videos: {len(buf)}"
        print(f"[extract] done {len(ds)} windows in {(time.time() - t0) / 60:.1f} min", flush=True)
    for v in videos:   # encoder-alone scores for all requested videos
        p = np.load(os.path.join(a.out, v + ".enc_score.npy"))
        rows.append(pd.DataFrame({"video_id": v, "frame_id": np.arange(len(p)), "encoder_score": p}))
    pd.concat(rows).to_csv(os.path.join(a.out, "encoder_scores.csv.gz"), index=False, compression="gzip")


if __name__ == "__main__":
    main()
