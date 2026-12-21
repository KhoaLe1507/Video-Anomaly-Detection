"""Random sub-sequences of DoTA clips with per-frame phase and per-cell box targets.

Targets come from labels[t].accident_id > 0 (start <= t < end), boxes from labels[t].objects[].bbox (1280x720 pixels).
Boxes go through exactly the same crop and flip as the frames. They are a training target only, never a model input.
"""
import json, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

FRAME_WH = (1280.0, 720.0)
STRIDE = 16                      # encoder output stride: 112 px -> 7x7 cells, 224 px -> 14x14


def phases_of(labels):
    lab = np.asarray(labels) > 0
    p = np.where(lab, 1, 2).astype(np.int64)
    p[:np.flatnonzero(lab)[0] if lab.any() else len(lab)] = 0
    return p


def load_boxes(official_dir, vid):
    """list over frames of float arrays [n,4] = x1,y1,x2,y2 normalized to [0,1]."""
    lab = json.load(open(os.path.join(official_dir, "annotations", vid + ".json")))["labels"]
    s = np.array(FRAME_WH * 2, np.float32)
    return [np.asarray([o["bbox"] for o in l["objects"]], np.float32).reshape(-1, 4) / s for l in lab]


def age_phase_weights(phases, L, n_phases=3, clip=10.0, balance=True):
    """Class weights w[age, phase], age = position inside the sampled sequence, for start ~ U{0..n-L}.

    A random start alone does not hide the clock: P(before | age) falls from 0.72 at age 0 to about 0.09 at age 40.
    w = target / P(phase | age) gives every age the same weighted class mix, so age carries no information for the loss.
    The target mix is 0.5 during / 0.5 normal, the normal half being split by the overall before/after frequency.
    balance=False: ordinary inverse-frequency class weights, the same at every age (ablation)."""
    cnt = np.zeros((L, 3))
    for p in phases:
        m = max(1, len(p) - L + 1)
        oh = np.eye(3)[p]; c = np.concatenate([np.zeros((1, 3)), oh.cumsum(0)])
        for a in range(min(L, len(p))):
            cnt[a] += (c[a + m] - c[a]) / m
    tot = cnt.sum(0)
    if n_phases == 2:
        cnt = np.stack([cnt[:, 0] + cnt[:, 2], cnt[:, 1]], 1); target = np.array([.5, .5])
    else:
        target = np.array([.5 * tot[0] / (tot[0] + tot[2]), .5, .5 * tot[2] / (tot[0] + tot[2])])
    if not balance:
        cnt = np.repeat(cnt.sum(0, keepdims=True), L, 0)
    return np.minimum(target / np.clip(cnt / cnt.sum(1, keepdims=True), 1e-6, None), clip).astype(np.float32)


def cell_targets(boxes, crop, flip, grid=7, thr=0.3):
    """boxes normalized to the full frame, crop = (x0,y0,w,h) normalized. Returns int8 [grid,grid]:
    1 covered by / covering an accident object, 0 background, -1 ambiguous (ignored)."""
    out = np.zeros((grid, grid), np.int8)
    e = np.arange(grid + 1) / grid
    for x1, y1, x2, y2 in boxes:
        x1, x2 = (x1 - crop[0]) / crop[2], (x2 - crop[0]) / crop[2]
        y1, y2 = (y1 - crop[1]) / crop[3], (y2 - crop[1]) / crop[3]
        if flip:
            x1, x2 = 1 - x2, 1 - x1
        area = (x2 - x1) * (y2 - y1)
        ix = np.clip(np.minimum(x2, e[1:]) - np.maximum(x1, e[:-1]), 0, None)
        iy = np.clip(np.minimum(y2, e[1:]) - np.maximum(y1, e[:-1]), 0, None)
        inter = iy[:, None] * ix[None]
        if area <= 0 or inter.sum() < 0.25 * area:          # object mostly outside the crop
            out[(inter > 0) & (out == 0)] = -1; continue
        r = inter / min(area, 1 / grid ** 2)
        pos = r >= thr
        pos[np.unravel_index(inter.argmax(), inter.shape)] = True
        out[(r > 0) & ~pos & (out == 0)] = -1
        out[pos] = 1
    return out


class DoTASequences(Dataset):
    """train: `repeats` random sequences of L frames per video and epoch. eval: the whole clip, one item per video."""

    def __init__(self, index, videos, cache_dir, official_dir=None, L=48, size=112, train=False, repeats=1,
                 crop_scale=(0.5, 1.0), crop_ratio=(0.75, 4 / 3), hflip=0.5, boxes=False):
        self.videos, self.cache_dir, self.official_dir = list(videos), cache_dir, official_dir
        self.grid = size // STRIDE
        self.L, self.size, self.train, self.repeats = L, size, train, repeats if train else 1
        self.crop_scale, self.crop_ratio, self.hflip, self.use_boxes = crop_scale, crop_ratio, hflip, boxes
        self.labels = [np.asarray(index[v]["labels"], np.int64) for v in self.videos]
        self.phases = [phases_of(l) for l in self.labels]
        self.boxes = [load_boxes(official_dir, v) for v in self.videos] if boxes else None

    def __len__(self):
        return len(self.videos) * self.repeats

    def _crop(self, H, W):
        for _ in range(10):
            area = H * W * random.uniform(*self.crop_scale)
            ar = np.exp(random.uniform(np.log(self.crop_ratio[0]), np.log(self.crop_ratio[1])))
            w, h = int(round((area * ar) ** .5)), int(round((area / ar) ** .5))
            if 0 < w <= W and 0 < h <= H:
                return random.randint(0, W - w), random.randint(0, H - h), w, h
        return 0, 0, W, H

    def __getitem__(self, k):
        i = k % len(self.videos); n = len(self.labels[i])
        arr = np.load(os.path.join(self.cache_dir, self.videos[i] + ".npy"), mmap_mode="r")
        s, m = (random.randint(0, max(0, n - self.L)), min(n, self.L)) if self.train else (0, n)
        T = self.L if self.train else n
        clip = np.ascontiguousarray(arr[s:s + m]); H, W = clip.shape[1:3]
        x0, y0, w, h, flip = 0, 0, W, H, False
        if self.train:
            x0, y0, w, h = self._crop(H, W); flip = random.random() < self.hflip
            clip = clip[:, y0:y0 + h, x0:x0 + w]
            if flip:
                clip = clip[:, :, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = x.clamp_(0, 255).round_().to(torch.uint8)
        if m < T:                                                  # short clips: repeat last frame, masked out below
            x = torch.cat([x, x[-1:].expand(T - m, -1, -1, -1)])
        phase = np.zeros(T, np.int64); phase[:m] = self.phases[i][s:s + m]
        cells = np.full((T, self.grid, self.grid), -1, np.int8)
        if self.use_boxes:
            crop = (x0 / W, y0 / H, w / W, h / H)
            for a in range(m):
                if phase[a] != 1:
                    cells[a] = 0
                elif len(self.boxes[i][s + a]):                   # 21.5% of train accident frames have no box: left at -1
                    c = cell_targets(self.boxes[i][s + a], crop, flip, self.grid)
                    if (c == 1).any():
                        cells[a] = c
        return {"x": x.permute(1, 0, 2, 3).contiguous(), "phase": torch.from_numpy(phase), "cells": torch.from_numpy(cells),
                "t": torch.arange(s, s + T), "length": m, "video": i}
