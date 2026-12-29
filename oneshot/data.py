"""Two windows of the same video per item (one ending in the accident, one ending in normal driving), at 10 FPS, from DoTA and filtered CAP-DATA."""
import json
import math
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from movad_scratch.data import movad_labels, resize
from src.jpeg_cache import open_video

DOTA_W, DOTA_H = 1280, 720


def dota_boxes(videos, official_dir, cache):
    """{video: {frame: [n,4] boxes in 0..1}} of the accident frames."""
    if os.path.exists(cache):
        b = pickle.load(open(cache, "rb"))
        if set(videos) <= set(b):
            return b
    b = {}
    for v in videos:
        d = json.load(open(os.path.join(official_dir, "annotations", v + ".json")))
        b[v] = {l["frame_id"]: np.clip(np.array([o["bbox"] for o in l["objects"]], np.float32) / [DOTA_W, DOTA_H, DOTA_W, DOTA_H], 0, 1).astype(np.float32)
                for l in d["labels"] if l["accident_id"] and l["objects"]}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(b, open(cache, "wb"))
    return b


def records(index, videos, cache_dir, boxes):
    return [{"path": os.path.join(cache_dir, v + ".npy"), "y": movad_labels(index[v]), "ego": int(bool(index[v]["ego"])), "stride": 1, "boxes": boxes[v], "src": 0} for v in videos]


def cap_records(cap_dir, frames="frames_128"):
    """<cap_dir>/index.json, written by tools/build_cap_cache.py filter. Labels are given for every stored frame; stride 3 = 30 FPS."""
    return [{"path": os.path.join(cap_dir, frames, v + ".npy"), "y": np.array(m["labels"], np.int64), "ego": m["ego"], "stride": m["stride"], "boxes": {}, "src": 1}
            for v, m in json.load(open(os.path.join(cap_dir, "index.json")))["videos"].items()]


class Pairs(Dataset):
    def __init__(self, recs, n_items, frames=16, size=112, crop_scale=(0.6, 1.0), crop_ratio=(0.75, 4 / 3), hflip=0.5, speed=1.0, erase=0.0, shake=0.0):
        self.F, self.size, self.scale, self.ratio, self.hflip, self.n = frames, size, crop_scale, crop_ratio, hflip, n_items
        self.speed, self.erase, self.shake = speed, erase, shake
        self.recs = [r for r in recs if len(r["y"]) >= (frames - 1) * r["stride"] + 1]
        self.dropped = len(recs) - len(self.recs)
        self.len10 = np.array([(r["y"] >= 0).sum() / r["stride"] for r in self.recs])                    # usable labelled frames at 10 FPS
        self.set_epoch(0)

    def set_epoch(self, seed):
        """Videos are drawn in proportion to their labelled length (as frames are in the AUC), with as few repeats as possible."""
        g = np.random.default_rng(seed)
        c = np.cumsum(self.len10 / self.len10.sum())
        self.items = np.searchsorted(c, (np.arange(self.n) + g.random()) / self.n).clip(max=len(c) - 1)
        g.shuffle(self.items)

    def __len__(self):
        return self.n

    def _end(self, r, want, lo):
        e = np.flatnonzero(r["y"][lo:] == want)
        return lo + (int(random.choice(e)) if len(e) else random.randrange(len(r["y"]) - lo))

    def _crop(self, b):
        """A crop that keeps at least 70% of the area of every accident object seen in the two windows."""
        for _ in range(12):
            a, q = random.uniform(*self.scale), math.exp(random.uniform(*np.log(self.ratio)))
            w, h = math.sqrt(a * q), math.sqrt(a / q)
            if w > 1 or h > 1:
                continue
            x, y = random.uniform(0, 1 - w), random.uniform(0, 1 - h)
            if len(b):
                iw = np.minimum(b[:, 2], x + w) - np.maximum(b[:, 0], x)
                ih = np.minimum(b[:, 3], y + h) - np.maximum(b[:, 1], y)
                if (iw.clip(0) * ih.clip(0) < 0.7 * (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).any():
                    continue
            return x, y, w, h
        return 0.0, 0.0, 1.0, 1.0

    def _back(self, r):
        """Frames before the window end, oldest first. Speed changes only for 30 FPS clips, which have real frames in between; at 10 FPS
        it would have to repeat or skip frames."""
        s = r["stride"]
        if s > 1 and self.speed > 1:
            s = min(s * math.exp(random.uniform(-1, 1) * math.log(self.speed)), (len(r["y"]) - 1) / (self.F - 1))
        return np.floor(np.arange(self.F - 1, -1, -1) * s + 1e-6).astype(int)

    def _hole(self, b):
        """A gray rectangle (2-10% of the image) away from all accident objects, the same in both windows: it carries no hint about the class."""
        for _ in range(12):
            a, q = random.uniform(0.02, 0.10), math.exp(random.uniform(-0.7, 0.7))
            w, h = math.sqrt(a * q), math.sqrt(a / q)
            x, y = random.uniform(0, 1 - w), random.uniform(0, 1 - h)
            if not ((np.minimum(b[:, 2], x + w) > np.maximum(b[:, 0], x)) & (np.minimum(b[:, 3], y + h) > np.maximum(b[:, 1], y))).any():
                return x, y, w, h

    def __getitem__(self, k):
        r = self.recs[self.items[k]]
        arr, T, back = open_video(*os.path.split(r["path"][:-4])), self.F, self._back(r)      # .npy, or .jpgs of the 256 px caches
        fr = [self._end(r, want, back[0]) - back for want in (1, 0)]
        seen = [r["boxes"][t] for f in fr for t in f if t in r["boxes"]]
        seen = np.concatenate(seen) if seen else np.zeros((0, 4))
        x, y, w, h = self._crop(seen)
        hole = self._hole(seen) if len(seen) and random.random() < self.erase else None       # no boxes: the object could be hit, so no hole
        shake = random.random() < self.shake                         # both windows, so that shaking does not give the class away
        H, W = arr.shape[1:3]
        x0, y0 = int(round(x * W)), int(round(y * H))
        x1, y1 = max(x0 + 8, int(round((x + w) * W))), max(y0 + 8, int(round((y + h) * H)))
        flip, n, clips, ys, place = random.random() < self.hflip, self.size // 8, [], [], []
        for f in fr:
            d = np.zeros((T, 2), int)
            if shake:                                                # a decaying jolt at a random moment, up to 5% of the image
                i = np.arange(T) - random.randrange(T)
                d = np.round((i >= 0)[:, None] * np.exp(-i.clip(0) / 3)[:, None] * np.random.uniform(-0.05, 0.05, (T, 2)) * [W, H]).astype(int)
                c = np.stack([arr[q][np.clip(np.arange(y0, y1) + v, 0, H - 1)][:, np.clip(np.arange(x0, x1) + u, 0, W - 1)] for q, (u, v) in zip(f, d)])
            else:
                c = arr[f][:, y0:y1, x0:x1].copy()
            if hole:
                hx, hy, hw, hh = hole
                c[:, max(0, int(hy * H) - y0):max(0, int((hy + hh) * H) - y0), max(0, int(hx * W) - x0):max(0, int((hx + hw) * W) - x0)] = 110
            clips.append(resize(np.ascontiguousarray(c[:, :, ::-1]) if flip else c, self.size))
            t = f[1::2]                                              # a step is labelled by the last frame it sees
            ys.append(r["y"][t])
            m = np.zeros((T // 2, n, n), np.float32)
            for i, q in enumerate(t):
                for b in r["boxes"].get(int(q), ()):
                    bx = (np.array([b[0], b[2]]) * W - x0 - d[2 * i + 1, 0]) / (x1 - x0) * n
                    by = (np.array([b[1], b[3]]) * H - y0 - d[2 * i + 1, 1]) / (y1 - y0) * n
                    g = np.arange(n)
                    cx, cy = (np.minimum(bx[1], g + 1) - np.maximum(bx[0], g)).clip(0), (np.minimum(by[1], g + 1) - np.maximum(by[0], g)).clip(0)
                    m[i] = np.maximum(m[i], cy[:, None] * cx[None])
            place.append(m[:, :, ::-1].copy() if flip else m)
        return (torch.stack(clips).permute(0, 2, 1, 3, 4), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(place)).flatten(2),
                torch.tensor(r["ego"]), torch.tensor(r["src"]))


class Whole(Dataset):
    def __init__(self, videos, cache_dir, size, stride=1):
        self.videos, self.dir, self.size, self.stride = list(videos), cache_dir, size, stride

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        return resize(open_video(self.dir, self.videos[i])[::self.stride], self.size).permute(1, 0, 2, 3).contiguous(), i


def color(x, strength, blur=0.0):
    """uint8 [V,2,3,T,S,S] on the GPU -> float 0..1. One draw of brightness, contrast, saturation, gamma, hue tint per video: both windows look alike."""
    x = x.float() / 255
    if blur:                                                         # light 3x3 blur (objects are ~15 px wide), both windows alike
        a = (torch.rand(x.shape[0], 1, 1, 1, 1, 1, device=x.device) * 0.25) * (torch.rand(x.shape[0], 1, 1, 1, 1, 1, device=x.device) < blur)
        for dim in (-1, -2):
            n = x.shape[dim]
            i = torch.arange(n, device=x.device)
            x = (1 - 2 * a) * x + a * (x.index_select(dim, (i - 1).clamp(min=0)) + x.index_select(dim, (i + 1).clamp(max=n - 1)))
    if not strength:
        return x
    r = lambda n=1: (torch.rand(x.shape[0], 1, n, 1, 1, 1, device=x.device) * 2 - 1) * strength
    mean = x.mean((1, 2, 3, 4, 5), keepdim=True)
    x = ((x - mean) * (1 + r()) + mean) * (1 + r()) * (1 + r(3) / 4)
    g = x.mean(2, keepdim=True)
    sat = torch.where(torch.rand(x.shape[0], 1, 1, 1, 1, 1, device=x.device) < 0.1, torch.zeros((), device=x.device), 1 + r())
    return (g + (x - g) * sat).clamp(1e-4, 1) ** torch.exp(r() / 2)
