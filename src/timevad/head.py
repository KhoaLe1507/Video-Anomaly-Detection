"""TIME-VAD head: training bags and sliding-window inference, using the official model unchanged.

Inference reproduces evaluate_dota.py::test exactly, except for its ground-truth indexing:
  * T >= 50: windows [s, s+50) for s = 0..T-50, stride 1. The first window gives the scores of frames 0..49; every
    later window gives the score of its last frame (s+49).
  * T < 50: the video is resampled to 50 segments with the official process_feat. The 50 scores are mapped back to
    the original frames (frame t takes the score of the one non-empty segment that contains it). The raw 50 scores
    are kept too, to replay the official evaluation.
Scores = the model's per-frame sigmoid output averaged over the 10 crops, i.e. the `scores` the official
Model.forward computes (verified against it in tests/test_timevad_scratch.py).
"""
import numpy as np
import torch

from .common import NUM_SEGMENTS, import_timevad

tv_model, tv_train, tv_utils = import_timevad()
process_feat = tv_utils.process_feat


def build_head(batch_size):
    """Official TIME-VAD Model (DTCA temporal block + 3-layer MLP), xavier init (official weight_init), no checkpoint."""
    return tv_model.Model(n_features=768, batch_size=batch_size, temporal_model="dtca")


def to_segments(feat):
    """[T,10,D] -> [10,50,D] float32 (official Dataset._process_training_features)."""
    f = np.asarray(feat, np.float32).transpose(1, 0, 2)
    return np.stack([process_feat(c, NUM_SEGMENTS) for c in f]).astype(np.float32)


@torch.no_grad()
def window_scores(model, x):
    """x: [W,10,50,D] -> [W,50] = official per-frame scores (mean over crops), model in eval mode."""
    W, nc, t, f = x.shape
    out = model.Aggregate(x.reshape(-1, t, f))
    out = model.drop_out(out)
    s = model.relu(model.fc1(out)); s = model.drop_out(s)
    s = model.relu(model.fc2(s)); s = model.drop_out(s)
    s = model.sigmoid(model.fc3(s))
    return s.view(W, nc, -1).mean(1)


@torch.no_grad()
def video_scores(model, feat, device, chunk=64):
    """feat [T,10,D] (np) -> (per-frame scores [T], raw50 or None)."""
    T = feat.shape[0]
    if T < NUM_SEGMENTS:
        x = torch.from_numpy(to_segments(feat)).unsqueeze(0).to(device)
        s50 = window_scores(model, x)[0].float().cpu().numpy()
        r = np.linspace(0, T, NUM_SEGMENTS + 1, dtype=int)
        per = np.zeros(T, np.float32)
        for i in range(NUM_SEGMENTS):
            if r[i] != r[i + 1]:
                per[r[i]:r[i + 1]] = s50[i]
        return per, s50
    f = torch.from_numpy(np.asarray(feat, np.float32)).to(device)            # T,10,D
    wins = f.unfold(0, NUM_SEGMENTS, 1).permute(0, 1, 3, 2)                 # [T-49, 10, 50, D] (view)
    outs = [window_scores(model, wins[i:i + chunk].contiguous()) for i in range(0, wins.shape[0], chunk)]
    s = torch.cat(outs).float().cpu().numpy()                               # [T-49, 50]
    return np.concatenate([s[0], s[1:, -1]]).astype(np.float32), None


def predict_videos(model, videos, load_feat, device):
    model.eval()
    per, raw50 = {}, {}
    for v in videos:
        p, s50 = video_scores(model, load_feat(v), device)
        per[v] = p
        if s50 is not None:
            raw50[v] = s50
    return per, raw50


def make_bags(videos, load_feat, meta, min_normal=10):
    """Training bags.
    Positive (accident) bag: the whole DoTA train video, resampled to 50 segments.
    Negative (normal) bag: the pre-accident part [0, anomaly_start) of the same videos, if >= min_normal frames.
    TIME-VAD takes its DoTA normal bags from CCD+DAD normal videos. We use only DoTA (see report)."""
    pos, neg = [], []
    for v in videos:
        f = load_feat(v)
        pos.append(to_segments(f))
        s = meta[v]["start"]
        if s >= min_normal:
            neg.append(to_segments(f[:s]))
    return np.stack(pos), np.stack(neg)
