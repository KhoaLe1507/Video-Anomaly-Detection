"""Sequences of consecutive DoTA frames. One epoch = every labelled train frame once (minus the incomplete last batch).

Each video is cut into chunks of L frames at a random offset that changes every epoch. An item also carries the NF-1 frames
before the chunk (frame 0 repeated if there is none), so that every one of its L windows is complete.
Crop and flip are drawn once per sequence: MOVAD's released code flips each frame independently, which destroys motion.
"""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def movad_labels(meta):
    """MOVAD's ground truth (`gt_cls_target`): anomaly_start <= t < anomaly_end."""
    t = np.arange(meta["num_frames"])
    return ((t >= meta["anomaly_start"]) & (t < meta["anomaly_end"])).astype(np.int64)


def class_weights(labels, L, balance_age, clip=10.0):
    """[L,2] loss weights by age (position in the chunk) and class. Both classes get the same total weight.

    balance_age=True does it separately at every age, so that the number of frames seen so far does not predict the class
    and the LSTM gains nothing from counting frames. balance_age=False: the same two weights at every age."""
    cnt = np.zeros((L, 2))
    for y in labels:
        t, o = np.arange(len(y))[:, None], np.arange(L)[None]
        age = np.where(t < o, t, (t - o) % L)                        # all L offsets are equally likely
        for c in (0, 1):
            cnt[:, c] += np.bincount(age[y == c].ravel(), minlength=L)
    if not balance_age:
        cnt = np.repeat(cnt.sum(0, keepdims=True), L, 0)
    p = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return torch.from_numpy(np.minimum(0.5 / np.clip(p, 1e-6, None), clip).astype(np.float32))


def resize(clip, size):
    """uint8 [T,H,W,3] -> uint8 [T,3,size,size]."""
    x = torch.from_numpy(np.array(clip)).permute(0, 3, 1, 2)
    if x.shape[-2:] == (size, size):
        return x
    x = F.interpolate(x.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.clamp_(0, 255).round_().to(torch.uint8)


class Sequences(Dataset):
    def __init__(self, index, videos, cache_dir, nf, L, size, crop_scale=(0.5, 1.0), crop_ratio=(0.75, 4 / 3), hflip=0.5, pad_start=True):
        """pad_start=False: windows that would need copies of frame 0 are not used, so nothing marks the start of a video."""
        self.videos, self.cache_dir, self.nf, self.L, self.size = list(videos), cache_dir, nf, L, size
        self.first = 0 if pad_start else nf - 1
        self.crop_scale, self.crop_ratio, self.hflip = crop_scale, crop_ratio, hflip
        self.labels = [movad_labels(index[v]) for v in self.videos]
        self.set_epoch(0)

    def set_epoch(self, seed):
        rng = random.Random(seed)
        self.items = []
        for i, y in enumerate(self.labels):
            o = rng.randrange(self.L)
            if len(y) <= self.first:
                continue
            cuts = [self.first] + list(range(self.first + (o or self.L), len(y), self.L)) + [len(y)]
            self.items += [(i, a, b) for a, b in zip(cuts, cuts[1:])]

    def __len__(self):
        return len(self.items)

    def _crop(self, H, W):
        for _ in range(10):
            area = H * W * random.uniform(*self.crop_scale)
            ar = np.exp(random.uniform(*np.log(self.crop_ratio)))
            w, h = int(round((area * ar) ** .5)), int(round((area / ar) ** .5))
            if 0 < w <= W and 0 < h <= H:
                return random.randint(0, W - w), random.randint(0, H - h), w, h
        return 0, 0, W, H

    def __getitem__(self, k):
        i, a, b = self.items[k]
        arr = np.load(os.path.join(self.cache_dir, self.videos[i] + ".npy"), mmap_mode="r")
        lo = max(0, a - self.nf + 1)
        x0, y0, w, h = self._crop(*arr.shape[1:3])
        clip = arr[lo:b, y0:y0 + h, x0:x0 + w]
        if random.random() < self.hflip:
            clip = clip[:, :, ::-1]
        x = resize(clip, self.size)
        pre, post = self.nf - 1 - (a - lo), self.L - (b - a)         # repeat frame 0 before; padding after is masked (label -1)
        x = torch.cat([x[:1].expand(pre, -1, -1, -1), x, x[-1:].expand(post, -1, -1, -1)])
        y = np.full(self.L, -1, np.int64)
        y[:b - a] = self.labels[i][a:b]
        return x.permute(1, 0, 2, 3).contiguous(), torch.from_numpy(y)


class WholeVideos(Dataset):
    """Evaluation: the complete clip, full frame, one view, with NF-1 copies of frame 0 in front."""

    def __init__(self, videos, cache_dir, nf, size, pad_start=True):
        self.videos, self.cache_dir, self.nf, self.size = list(videos), cache_dir, nf, size
        self.pad = nf - 1 if pad_start else 0

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        x = resize(np.load(os.path.join(self.cache_dir, self.videos[i] + ".npy"), mmap_mode="r"), self.size)
        return torch.cat([x[:1].expand(self.pad, -1, -1, -1), x]).permute(1, 0, 2, 3).contiguous(), i
