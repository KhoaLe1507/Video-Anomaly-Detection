"""Unlabeled clip sampling for MAE pretraining + GPU-side augmentation.

One sample = one random 16-frame clip (consecutive frames, 10 FPS) of one video; labels are never read.
Workers only slice the uint8 cache (cheap); crop/resize/flip/normalize run batched on the GPU via roi_align.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.ops import roi_align

# normalization constants (ImageNet statistics as used by VideoMAE / Simple-TAD; constants, not weights)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


def read_list(path):
    return [l.strip() for l in open(path) if l.strip()]


class ClipDataset(Dataset):
    """Index k -> (video k % n_videos, random clip). `fixed_seed` makes clip choice deterministic (eval)."""

    def __init__(self, videos, cache_dir, num_frames=16, stride=1, fixed_seed=None, clips_per_video=1):
        self.videos, self.cache_dir, self.T, self.s = list(videos), cache_dir, num_frames, stride
        self.fixed_seed, self.cpv = fixed_seed, clips_per_video
        self._mm = {}

    def __len__(self):
        return len(self.videos) * self.cpv

    def _arr(self, i):
        m = self._mm.get(i)
        if m is None:
            m = self._mm[i] = np.load(os.path.join(self.cache_dir, self.videos[i] + ".npy"), mmap_mode="r")
        return m

    def __getitem__(self, k):
        i = k % len(self.videos)
        arr = self._arr(i); n = arr.shape[0]
        span = (self.T - 1) * self.s + 1
        if self.fixed_seed is not None:
            rng = np.random.default_rng(self.fixed_seed * 1_000_003 + k)
            start = int(rng.integers(0, max(1, n - span + 1)))
        else:
            start = int(np.random.randint(0, max(1, n - span + 1)))
        idx = np.clip(np.arange(start, start + span, self.s), 0, n - 1)     # short video: repeat last frame
        return torch.from_numpy(np.ascontiguousarray(arr[idx])), i          # uint8 [T,H,W,3]


class StreamSampler(Sampler):
    """Endless stream of epochs (a fresh permutation of n per epoch), sharded per rank, resumable at a global step.
    Global sample g = perm_{g // n}[g % n]; rank r of world w with per-GPU batch b takes, at step s,
    samples s*w*b + r*b ... + b - 1."""

    def __init__(self, n, rank, world, batch, seed, start_step=0):
        self.n, self.rank, self.world, self.b, self.seed, self.start = n, rank, world, batch, seed, start_step

    def _perm(self, e):
        return np.random.default_rng(self.seed + 7919 * e).permutation(self.n)

    def __iter__(self):
        step, cache = self.start, {}
        while True:
            g0 = step * self.world * self.b + self.rank * self.b
            for g in range(g0, g0 + self.b):
                e = g // self.n
                if e not in cache:
                    cache = {e: self._perm(e)}
                yield int(cache[e][g % self.n])
            step += 1

    def __len__(self):  # not meaningful for an endless stream
        return 2**62


def random_boxes(B, H, W, scale, ratio, device, gen=None):
    """Temporally consistent RandomResizedCrop boxes [B,4] (x1,y1,x2,y2) in pixels."""
    area = H * W * torch.empty(B, device=device).uniform_(*scale, generator=gen)
    logr = torch.empty(B, device=device).uniform_(np.log(ratio[0]), np.log(ratio[1]), generator=gen)
    ar = torch.exp(logr)
    w = torch.sqrt(area * ar).clamp(8, W); h = torch.sqrt(area / ar).clamp(8, H)
    x0 = torch.rand(B, device=device, generator=gen) * (W - w); y0 = torch.rand(B, device=device, generator=gen) * (H - h)
    return torch.stack([x0, y0, x0 + w, y0 + h], 1)


def gpu_clip_transform(x_u8, size, train, scale=(0.4, 1.0), ratio=(0.75, 4 / 3), hflip=0.5, gen=None):
    """uint8 [B,T,H,W,3] (on GPU) -> normalized float [B,3,T,size,size].
    train: random resized crop (same box for all frames of a clip) + horizontal flip; eval: full frame resize."""
    B, T, H, W, _ = x_u8.shape
    x = x_u8.permute(0, 1, 4, 2, 3).reshape(B * T, 3, H, W).float().div_(255.0)
    if train:
        boxes = random_boxes(B, H, W, scale, ratio, x.device, gen)
    else:
        boxes = torch.tensor([[0.0, 0.0, W, H]], device=x.device).expand(B, 4)
    rois = torch.cat([torch.arange(B * T, device=x.device, dtype=x.dtype)[:, None],
                      boxes.repeat_interleave(T, 0)], 1)
    out = roi_align(x, rois, output_size=(size, size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    out = out.view(B, T, 3, size, size).permute(0, 2, 1, 3, 4)          # B,3,T,S,S
    if train and hflip > 0:
        flip = torch.rand(B, device=x.device, generator=gen) < hflip
        out = torch.where(flip[:, None, None, None, None], out.flip(-1), out)
    return (out - MEAN.to(out.device)) / STD.to(out.device)
