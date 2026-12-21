"""Streaming online detector (proposed method v2): [A] causal R(2+1)D-18, [B] comparison with the past, [C] region pooling, [D] phases.

Input [B,3,T,112,112] -> one prediction per frame. Every module carries an explicit state, so the same code runs a whole
clip at once (training) or frame by frame (deployment), with identical outputs. No pretrained weight is ever downloaded.

Temporal receptive field of the encoder (frames, including the current one):
  rf9    3-tap temporal convs only in the stem and at the entry of layer2/3/4; other temporal convs are 1-tap.
         Closest to the 8-frame window of the earlier encoder: all longer context must come from the memory.
  rf35   every temporal conv 3-tap, dilation 1.
  rf109  strides replaced by dilation (1,1,2,4,8). Covers more than a median DoTA clip (99 frames): the encoder is then
         itself a long memory, so the effect of [B] cannot be isolated. Kept only for comparison.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models.video import r2plus1d_18

PHASES = ("before", "during", "after")
# 17 temporal convs in order: stem, then 4 per stage -> (kernel, dilation)
TEMPORAL = {
    "rf9": [(3 if i in (0, 5, 9, 13) else 1, 1) for i in range(17)],
    "rf35": [(3, 1)] * 17,
    "rf109": [(3, d) for d in [1] + [1] * 4 + [1, 2, 2, 2] + [2, 4, 4, 4] + [4, 8, 8, 8]],
}


class TemporalConv(nn.Conv3d):
    """(k,1,1) conv, stride 1. Causal: left context only, taken from `cache` or by repeating the first frame
    (as if the scene had been static before the first frame). Non-causal: symmetric replicate padding."""

    def __init__(self, cin, cout, k, dilation, causal):
        super().__init__(cin, cout, (k, 1, 1), dilation=(dilation, 1, 1), bias=False)
        self.ctx, self.causal = (k - 1) * dilation, causal

    def forward(self, x, caches=None):
        if self.ctx:
            if self.causal:
                past = caches.get(self) if caches is not None else None
                if past is None:
                    past = x[:, :, :1].expand(-1, -1, self.ctx, -1, -1)
                x = torch.cat([past, x], 2)
                if caches is not None:
                    caches[self] = x[:, :, -self.ctx:]
            else:
                h = self.ctx // 2
                x = torch.cat([x[:, :, :1].expand(-1, -1, h, -1, -1), x, x[:, :, -1:].expand(-1, -1, h, -1, -1)], 2)
        return super().forward(x)


class Encoder(nn.Module):
    """R(2+1)D-18 (random init) without temporal stride: [B,3,T,S,S] -> [B,512,T,S/16,S/16]."""

    def __init__(self, temporal="rf9", causal=True, grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        net = r2plus1d_18(weights=None)
        self.stem, self.layer1, self.layer2, self.layer3, self.layer4 = net.stem, net.layer1, net.layer2, net.layer3, net.layer4
        spec, i = TEMPORAL[temporal], 0
        for parent in list(self.modules()):
            if not isinstance(parent, nn.Sequential):
                continue
            for name, m in list(parent.named_children()):
                if not isinstance(m, nn.Conv3d):
                    continue
                if m.kernel_size == (3, 1, 1):
                    k, d = spec[i]; i += 1
                    new = TemporalConv(m.in_channels, m.out_channels, k, d, causal)
                    nn.init.kaiming_normal_(new.weight, mode="fan_out", nonlinearity="relu")
                    setattr(parent, name, new)
                else:
                    m.stride = (1,) + m.stride[1:]
        assert i == 17, i
        self.receptive_field = 1 + sum((k - 1) * d for k, d in spec)

    def forward(self, x, caches=None):
        def run(m, x):                               # explicit walk so that temporal convs receive the caches
            if isinstance(m, TemporalConv):
                return m(x, caches)
            if isinstance(m, nn.Sequential):
                for c in m:
                    x = run(c, x)
                return x
            if hasattr(m, "conv1"):                  # torchvision BasicBlock
                y = run(m.conv2, run(m.conv1, x))
                return m.relu(y + (x if m.downsample is None else m.downsample(x)))
            return m(x)
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():      # less memory, about 1/3 more time
                x = checkpoint(run, m, x, use_reentrant=False)
            else:
                x = run(m, x)
        return x


def ema_reference(z, taus, state=None):
    """z [B,T,...] -> list of references m[:,t] = weighted mean of z over frames BEFORE t (weights exp(-age/tau), normalized
    by their sum). At the very first frame there is no past: m = z, i.e. zero difference. Returns (refs, state)."""
    z32 = z.float()
    if state is None:
        state = [(torch.zeros_like(z32[:, 0]), 0.0) for _ in taus]
    refs, new = [], []
    for tau, (s, w) in zip(taus, state):
        a, out = math.exp(-1.0 / tau), []
        for t in range(z.shape[1]):
            out.append(s / w if w > 0 else z32[:, t])
            s = a * s + z32[:, t]; w = a * w + 1.0
        refs.append(torch.stack(out, 1)); new.append((s, w))
    return refs, new


class PastComparison(nn.Module):
    """[B] Compare every cell with the scene `lag` frames ago (oldest frame available if the memory is shorter).

    align=True: the past is first re-assembled at the current cell by cross-attention over all past cells, so motion of
      the camera is compensated: a = softmax(scale * cos(Pz, Pk) - dist^2 / (2 sigma^2)), z_hat = a @ past.
      The same projection P is used for query and key, so similar content matches from the first step, and the values are
      the features themselves: z_hat can only be a mixture of what was really seen.
    align=False: z_hat = the same cell `lag` frames ago (ablation: everything equal except the alignment).
    Output per lag: difference z - z_hat and mismatch 1 - cos(z, z_hat). State = features of the last max(lags) frames."""

    def __init__(self, dim, lags, align=True, d_match=64):
        super().__init__()
        self.lags, self.align = tuple(int(l) for l in lags), align
        if align:
            self.match = nn.Linear(dim, d_match, bias=False)
            self.log_scale = nn.Parameter(torch.full((len(self.lags),), math.log(10.0)))
            self.log_sigma = nn.Parameter(torch.full((len(self.lags),), math.log(0.15)))       # in frame widths

    def attention(self, z, past, i):
        """[B,T,R,D] x2 -> [B,T,R,R], rows sum to 1."""
        R = z.shape[2]; n = math.isqrt(R); assert n * n == R, "square grid expected"
        g = torch.arange(n, device=z.device, dtype=torch.float32) / n
        xy = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(R, 2)
        dist2 = (xy[:, None] - xy[None]).square().sum(-1)
        q, k = F.normalize(self.match(z).float(), dim=-1), F.normalize(self.match(past).float(), dim=-1)
        return (self.log_scale[i].exp() * (q @ k.transpose(-1, -2)) - dist2 / (2 * (2 * self.log_sigma[i]).exp())).softmax(-1)

    def forward(self, z, state=None):
        buf = z if state is None else torch.cat([state.to(z.dtype), z], 1)
        n, T = buf.shape[1] - z.shape[1], z.shape[1]; diff, mis = [], []
        for i, lag in enumerate(self.lags):
            past = buf[:, (torch.arange(n, n + T, device=z.device) - lag).clamp(min=0)]
            ref = self.attention(z, past, i).to(z.dtype) @ past if self.align else past
            diff.append(z - ref.to(z.dtype))
            mis.append((1 - F.cosine_similarity(z.float(), ref.float(), dim=-1)).unsqueeze(-1).to(z.dtype))
        return diff + mis, buf[:, -max(self.lags):]


def flip_valid(x, lengths):
    """Reverse the first lengths[b] steps of x [B,T,...]; trailing padding stays at the end. Self-inverse."""
    T = x.shape[1]; t = torch.arange(T, device=x.device)[None]; n = lengths[:, None]
    idx = torch.where(t < n, n - 1 - t, t)
    return x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand_as(x))


class StreamDetector(nn.Module):
    """memory: False | "aligned" (proposed) | "lagged" (same cell, no alignment) | "ema" or True (running averages)."""

    def __init__(self, temporal="rf9", memory="aligned", gru=True, region=True, phases=3, bidirectional=False, causal_encoder=True,
                 dim=128, taus=(10.0, 40.0), topk=0.1, dropout=0.2, grad_checkpoint=False):
        super().__init__()
        assert phases in (2, 3)
        memory = "ema" if memory is True else memory
        assert memory in (False, "aligned", "lagged", "ema"), memory
        self.encoder = Encoder(temporal, causal_encoder, grad_checkpoint)
        self.memory, self.region, self.bi, self.taus, self.topk, self.phases = memory, region, bidirectional, tuple(taus), topk, phases
        self.online = causal_encoder and not bidirectional
        self.proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim))
        self.past = PastComparison(dim, self.taus, memory == "aligned") if memory in ("aligned", "lagged") else None
        n_ref = len(self.taus) * (2 if bidirectional else 1) if memory else 0
        self.cell = nn.Sequential(nn.Linear(dim + n_ref * (dim + (self.past is not None)), dim), nn.GELU(), nn.Dropout(dropout))
        if region:
            self.cell_score = nn.Linear(dim, 1)
            self.pool = nn.Linear(2 * dim, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True) if gru else None
        self.gru_b = nn.GRU(dim, dim, batch_first=True) if gru and bidirectional else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim * (2 if self.gru_b is not None else 1), phases))

    def _pool(self, h):
        g = h.mean(2)
        if not self.region:
            return g, None
        s = self.cell_score(h).squeeze(-1)                       # [B,T,R]
        top, i = s.topk(max(1, round(self.topk * s.shape[2])), dim=2)         # fraction of cells
        r = (h.gather(2, i.unsqueeze(-1).expand(-1, -1, -1, h.shape[-1])) * top.softmax(2).unsqueeze(-1)).sum(2)
        return self.pool(torch.cat([g, r], -1)), s

    def _temporal(self, z, lengths, state):
        """z [B,T,R,D] -> (features, cell logits, state). Memory and GRU start empty when state is None."""
        mem_st, gru_st = state if state is not None else (None, None)
        parts = [z]
        if self.past is not None:
            new, mem_st = self.past(z, mem_st); parts += new
            if self.bi:
                parts += [flip_valid(p, lengths) for p in self.past(flip_valid(z, lengths))[0]]
        elif self.memory:
            refs, mem_st = ema_reference(z, self.taus, mem_st)
            parts += [z - m.to(z.dtype) for m in refs]
            if self.bi:
                refs, _ = ema_reference(flip_valid(z, lengths), self.taus)
                parts += [z - flip_valid(m, lengths).to(z.dtype) for m in refs]
        f, s = self._pool(self.cell(torch.cat(parts, -1)))
        if self.gru is not None:
            u, gru_st = self.gru(f, gru_st)
            if self.gru_b is not None:
                u = torch.cat([u, flip_valid(self.gru_b(flip_valid(f, lengths))[0], lengths)], -1)
            f = u
        return f, s, (mem_st, gru_st)

    def features(self, x, caches=None):
        return self.proj(self.encoder(x, caches).flatten(3).permute(0, 2, 3, 1))      # [B,T,49,dim]

    def forward(self, x, lengths=None, reset_at=None):
        """reset_at: frame at which memory and GRU are emptied (training augmentation, online models only)."""
        z = self.features(x); T = z.shape[1]
        if lengths is None:
            lengths = torch.full((z.shape[0],), T, device=z.device)
        if reset_at and 0 < reset_at < T:
            assert not self.bi
            a, b = self._temporal(z[:, :reset_at], lengths, None), self._temporal(z[:, reset_at:], lengths, None)
            f, s = torch.cat([a[0], b[0]], 1), None if a[1] is None else torch.cat([a[1], b[1]], 1)
        else:
            f, s, _ = self._temporal(z, lengths, None)
        return {"logits": self.head(f).float(), "cells": None if s is None else s.float()}

    @torch.no_grad()
    def step(self, x, state=None):
        """Online inference on the next chunk (usually one frame). Returns (output, state)."""
        assert self.online and not self.training
        caches, mem = state if state is not None else ({}, None)
        f, s, mem = self._temporal(self.features(x, caches), None, mem)
        return {"logits": self.head(f).float(), "cells": s}, (caches, mem)


def during_logit(logits):
    """Log-odds of phase 'during' (class 1). sigmoid(.) = P(during) = the anomaly score."""
    rest = torch.cat([logits[..., :1], logits[..., 2:]], -1)
    return logits[..., 1] - torch.logsumexp(rest, -1)


def build_stream_model(cfg):
    return StreamDetector(**cfg)
