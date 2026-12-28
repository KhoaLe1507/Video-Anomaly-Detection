"""DoTA window dataset over the uint8 frame cache.

Sample (video v, frame t) -> clip of frames [t-(T-1)*s, ..., t] (clamped at 0 = replicate first frame),
target = official per-frame label of frame t (labels[t].accident_id > 0).
"""
import json, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .jpeg_cache import open_video

MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)   # normalization constants only
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def load_index(cache_dir):
    return json.load(open(os.path.join(cache_dir, "index.json")))["videos"]


def make_splits(index, official_dir, val_fraction, seed, out_dir=None):
    """Official train -> train/val by VIDEO (no window of one video in both). Official val -> test."""
    tr = [l.strip() for l in open(os.path.join(official_dir, "train_split.txt")) if l.strip()]
    te = [l.strip() for l in open(os.path.join(official_dir, "val_split.txt")) if l.strip()]
    rng = random.Random(seed)
    tr_sorted = sorted(tr); rng.shuffle(tr_sorted)
    n_val = int(round(len(tr_sorted) * val_fraction))
    val, train = sorted(tr_sorted[:n_val]), sorted(tr_sorted[n_val:])
    assert not set(val) & set(train) and not set(te) & set(tr)
    splits = {"train": train, "val": val, "test": sorted(te)}
    for k, v in splits.items():
        assert all(x in index for x in v), f"{k}: video missing from cache"
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for k, v in splits.items():
            open(os.path.join(out_dir, f"{k}_videos.txt"), "w").write("\n".join(v) + "\n")
    return splits


class DoTAWindows(Dataset):
    def __init__(self, index, videos, cache_dir, num_frames=8, stride=1, input_size=112, train=False,
                 crop_scale=(0.5, 1.0), crop_ratio=(0.75, 4 / 3), hflip=0.5, min_t=0):
        self.cache_dir, self.T, self.s, self.size, self.train = cache_dir, num_frames, stride, input_size, train
        self.crop_scale, self.crop_ratio, self.hflip = crop_scale, crop_ratio, hflip
        self.videos = list(videos)
        self.labels = [np.asarray(index[v]["labels"], np.int64) for v in self.videos]
        # flat sample table: (video_idx, t)
        vi, tt = [], []
        for i, lab in enumerate(self.labels):
            ts = np.arange(min_t, len(lab))
            vi.append(np.full(len(ts), i, np.int32)); tt.append(ts.astype(np.int32))
        self.vidx = np.concatenate(vi); self.t = np.concatenate(tt)
        self.targets = np.array([self.labels[v][t] for v, t in zip(self.vidx, self.t)], np.int64)
        self._mm = {}

    def __len__(self):
        return len(self.t)

    def _video(self, i):
        m = self._mm.get(i)
        if m is None:
            m = open_video(self.cache_dir, self.videos[i])
            self._mm[i] = m
        return m

    def frame_indices(self, t):
        return np.clip(np.arange(t - (self.T - 1) * self.s, t + 1, self.s), 0, None)

    def __getitem__(self, k):
        v, t = int(self.vidx[k]), int(self.t[k])
        arr = self._video(v)
        idx = self.frame_indices(t)
        clip = np.ascontiguousarray(arr[idx])            # [T,H,W,3] uint8
        H, W = clip.shape[1:3]
        if self.train:                                    # temporally consistent RandomResizedCrop
            for _ in range(10):
                area = H * W * random.uniform(*self.crop_scale)
                ar = np.exp(random.uniform(np.log(self.crop_ratio[0]), np.log(self.crop_ratio[1])))
                w, h = int(round((area * ar) ** 0.5)), int(round((area / ar) ** 0.5))
                if 0 < w <= W and 0 < h <= H:
                    break
            else:
                w, h = W, H
            y0, x0 = random.randint(0, H - h), random.randint(0, W - w)
            clip = clip[:, y0:y0 + h, x0:x0 + w]
            if random.random() < self.hflip:
                clip = clip[:, :, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).float()   # T,3,h,w
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = x.clamp_(0, 255).round_().to(torch.uint8).permute(1, 0, 2, 3).contiguous()  # 3,T,S,S uint8
        return x, int(self.targets[k]), k


def gpu_normalize(x_uint8, train=False, jitter=0.0):
    """uint8 [B,3,T,H,W] on GPU -> normalized float. Per-clip brightness/contrast jitter (same for all frames)."""
    x = x_uint8.float().div_(255.0)
    if train and jitter > 0:
        B = x.shape[0]
        b = 1 + (torch.rand(B, 1, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        c = 1 + (torch.rand(B, 1, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
        x = ((x - mean) * c + mean) * b
        x = x.clamp_(0, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


class EpochShardSampler(torch.utils.data.Sampler):
    """Reproducible per-epoch shuffle, sharded across DDP ranks, resumable from a batch offset."""

    def __init__(self, n, rank, world, seed, samples_per_epoch=None, batch_size=1):
        self.n, self.rank, self.world, self.seed = n, rank, world, seed
        self.per_epoch = samples_per_epoch or n
        self.per_epoch -= self.per_epoch % (world * batch_size)  # equal #batches on every rank
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch, skip_samples=0):
        self.epoch, self.skip = epoch, skip_samples

    def __iter__(self):
        g = np.random.default_rng(self.seed + self.epoch)
        perm = g.permutation(self.n)
        if self.per_epoch > self.n:
            perm = np.concatenate([perm, g.integers(0, self.n, self.per_epoch - self.n)])
        mine = perm[: self.per_epoch][self.rank::self.world]
        return iter(mine[self.skip:].tolist())

    def __len__(self):
        return self.per_epoch // self.world - self.skip
