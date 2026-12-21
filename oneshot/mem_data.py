"""Clips of consecutive frames (10 FPS) for the memory: stored features (stage 1) or frames (stage 2), drawn the same way."""
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from movad_scratch.data import resize

MIN_FRAMES = 17                       # windows 0 and 1 (frames 0..16) must exist


def y10(r):
    return r["y"][::r["stride"]]


def n10(r):
    return (len(r["y"]) - 1) // r["stride"] + 1


def key(r):
    return f"{r['src']}_{os.path.basename(r['path'])[:-4]}"


class ClipSampler:
    """A clip is L consecutive frames from frame 1 on (frame 0 has no feature). Videos are drawn in proportion to their labelled length.
    A target frame is drawn by kind: in the accident (weighted toward its late part: weight 1 + frames since onset / late), in the `after`
    frames following it (the memory must learn when to stop), or before it; the clip ends there, or, when the video has fewer than L frames
    before it, starts at frame 1 and ends later (DoTA and CAP videos have 77 frames on average, so most clips hold most of a video). The
    loss covers every frame of the clip; age_weights keeps the position in the clip from telling the class."""

    def __init__(self, recs, L, accident=0.5, after=0.25, after_frames=60, late=16):
        self.recs = [r for r in recs if n10(r) >= MIN_FRAMES]
        self.dropped = len(recs) - len(self.recs)
        self.L, self.pa, self.pf, self.after, self.late = L, accident, after, after_frames, late
        self.ys = [y10(r) for r in self.recs]
        w = np.array([(y >= 0).sum() for y in self.ys], float)
        self.cum = np.cumsum(w / w.sum())

    def draw(self, rng):
        """-> (record index, first frame s, last frame e); e - s + 1 = min(L, frames - 1)."""
        i = min(int(np.searchsorted(self.cum, rng.random())), len(self.recs) - 1)
        y = self.ys[i]
        n, acc, u, e = len(y), np.flatnonzero(y == 1), rng.random(), None
        if len(acc) and u < self.pa:
            p = 1 + (acc - acc[0]) / self.late
            e = int(rng.choice(acc, p=p / p.sum()))
        elif len(acc) and u < self.pa + self.pf:
            c = np.arange(acc[-1] + 1, min(n, acc[-1] + 1 + self.after))
            c = c[y[c] == 0]
            e = int(rng.choice(c)) if len(c) else None
        else:
            c = np.flatnonzero((y == 0) & (np.arange(n) < (acc[0] if len(acc) else n)) & (np.arange(n) >= 1))
            e = int(rng.choice(c)) if len(c) else None
        if e is None:
            e = int(rng.choice(np.flatnonzero((y >= 0) & (np.arange(n) >= 1))))
        k = min(self.L, n - 1)
        s = max(1, e - k + 1)
        return i, s, s + k - 1

    def epoch(self, n_items, seed):
        g = np.random.default_rng(seed)
        return [self.draw(g) for _ in range(n_items)]

    def age_weights(self, n=20000, seed=0):
        """[2 sources, L, 2 classes]. Inside every (source, position in the clip) both classes weigh the same, and every (source, position)
        weighs the same: neither the position in the clip nor the source tells the class, so the memory cannot learn that the first frames of
        a clip (at test: of a video) are normal."""
        c = np.zeros((2, self.L, 2))
        for i, s, e in self.epoch(n, seed):
            y, src = self.ys[i][s:e + 1], self.recs[i]["src"]
            for j, q in enumerate(y):
                if q >= 0:
                    c[src, j, q] += 1
        w = np.where(c > 0, 1 / np.maximum(c, 1), 0.0)
        w *= ((c > 0).all(-1, keepdims=True))                          # a position with one class only: no weight (it would teach position)
        return torch.tensor(w / w[w > 0].mean(), dtype=torch.float32)


class FeatClips(Dataset):
    """Stage 1: stored features. -> grid [L,49,d] float16, summ [L,latent+1], y [L] (-1 = padding or unknown), src."""

    def __init__(self, sampler, feats_dir):
        self.sp, self.dir, self.items = sampler, feats_dir, []

    def set_epoch(self, n_items, seed):
        self.items = self.sp.epoch(n_items, seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s, e = self.items[k]
        r, L = self.sp.recs[i], self.sp.L
        base = os.path.join(self.dir, key(r))
        g = torch.from_numpy(np.ascontiguousarray(np.load(base + ".grid.npy", mmap_mode="r")[s:e + 1]))
        m = torch.from_numpy(np.ascontiguousarray(np.load(base + ".summ.npy", mmap_mode="r")[s:e + 1]))
        y = torch.from_numpy(self.sp.ys[i][s:e + 1].astype(np.int64))
        pad = L - len(y)
        if pad:
            g, m = F_pad(g, pad), F_pad(m, pad)
            y = torch.cat([y, torch.full((pad,), -1)])
        return g, m, y, torch.tensor(r["src"])


def F_pad(x, pad):
    return torch.cat([x, x.new_zeros((pad, *x.shape[1:]))])


def safe_crop(b, scale, ratio):
    """A crop that keeps at least 70% of the area of every accident object (as data.Pairs._crop)."""
    for _ in range(12):
        a, q = random.uniform(*scale), math.exp(random.uniform(*np.log(ratio)))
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


class FrameClips(Dataset):
    """Stage 2: frames of a clip and the 15 before it (all from frame 0 when the clip starts before frame 15, so that the online rule for
    frames 1..14 can be followed). One crop, flip and (on the GPU) color draw per clip.
    -> X uint8 [3,M,S,S], a0, ts [n], y [n], place [n,cells], ego, src."""

    def __init__(self, sampler, size=112, crop_scale=(0.6, 1.0), crop_ratio=(0.75, 4 / 3), hflip=0.5, augment=True):
        self.sp, self.size, self.scale, self.ratio, self.hflip, self.aug, self.items = sampler, size, crop_scale, crop_ratio, hflip, augment, []

    set_epoch, __len__ = FeatClips.set_epoch, FeatClips.__len__

    def __getitem__(self, k):
        i, s, e = self.items[k]
        r = self.sp.recs[i]
        a0 = s - 15 if s >= 15 else 0
        b = e if a0 else max(e, 16)
        arr = np.load(r["path"], mmap_mode="r")
        ts = np.arange(s, e + 1)
        seen = [r["boxes"][int(t)] for t in ts if int(t) in r["boxes"]]
        seen = np.concatenate(seen) if seen else np.zeros((0, 4))
        x, y, w, h = safe_crop(seen, self.scale, self.ratio) if self.aug else (0.0, 0.0, 1.0, 1.0)
        H, W = arr.shape[1:3]
        x0, y0 = int(round(x * W)), int(round(y * H))
        x1, y1 = max(x0 + 8, int(round((x + w) * W))), max(y0 + 8, int(round((y + h) * H)))
        st = r["stride"]
        c = arr[a0 * st:b * st + 1:st][:, y0:y1, x0:x1]
        flip = self.aug and random.random() < self.hflip
        X = resize(np.ascontiguousarray(c[:, :, ::-1]) if flip else np.ascontiguousarray(c), self.size).permute(1, 0, 2, 3).contiguous()
        n = self.size // 8
        place = np.zeros((len(ts), n, n), np.float32)
        g = np.arange(n)
        for j, t in enumerate(ts):
            for bb in r["boxes"].get(int(t), ()):
                bx = (np.array([bb[0], bb[2]]) * W - x0) / (x1 - x0) * n
                by = (np.array([bb[1], bb[3]]) * H - y0) / (y1 - y0) * n
                cx, cy = (np.minimum(bx[1], g + 1) - np.maximum(bx[0], g)).clip(0), (np.minimum(by[1], g + 1) - np.maximum(by[0], g)).clip(0)
                place[j] = np.maximum(place[j], cy[:, None] * cx[None])
        if flip:
            place = place[:, :, ::-1].copy()
        return (X, a0, torch.from_numpy(ts), torch.from_numpy(self.sp.ys[i][s:e + 1].astype(np.int64)), torch.from_numpy(place).flatten(1),
                torch.tensor(r["ego"]), torch.tensor(r["src"]))


def as_list(batch):
    return batch


class Frames10(Dataset):
    """Whole videos at 10 FPS for scoring and feature extraction. -> uint8 [3,n,S,S], index."""

    def __init__(self, recs, size):
        self.recs, self.size = recs, size

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        a = np.load(r["path"], mmap_mode="r")[::r["stride"]]
        return resize(a, self.size).permute(1, 0, 2, 3).contiguous(), i
