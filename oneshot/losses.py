"""One-stage loss: event + same-scene ranking + place + ego (+ reconstruction, in model.py). Labels: 1 accident, 0 normal, -1 unknown."""
import torch
import torch.nn.functional as F


def event_loss(s, y, src):
    """Binary cross-entropy; inside each source both classes weigh the same, so the source of a clip says nothing about the class."""
    w = torch.zeros_like(s)
    for d in src.unique():
        for c in (0, 1):
            m = (src[:, None] == d) & (y == c)
            w = w + m * ((src == d).sum() / len(src) / 2 / m.sum().clamp(min=1))
    return (F.binary_cross_entropy_with_logits(s, y.clamp(min=0).float(), reduction="none") * w).sum() / w.sum().clamp(min=1e-6)


def rank_loss(s, y):
    """s, y [videos, steps of all windows of that video]. Accident frames must score above normal frames of the SAME video."""
    d = s[:, :, None] - s[:, None, :]
    m = ((y[:, :, None] == 1) & (y[:, None, :] == 0)).float()
    n = m.sum((1, 2))
    return ((F.softplus(-d) * m).sum((1, 2)) / n.clamp(min=1)).sum() / (n > 0).sum().clamp(min=1)


def place_loss(p, target):
    """p [B,T,cells] logits, target [B,T,cells] share of each cell covered by accident objects (all zero: no boxes, ignored)."""
    z = target.sum(-1, keepdim=True)
    ce = -(target / z.clamp(min=1e-6) * p.log_softmax(-1)).sum(-1)
    m = (z[..., 0] > 0).float()
    return (ce * m).sum() / m.sum().clamp(min=1)


def ego_loss(e, y, ego):
    """ego [B]: 1, 0 or -1 (unknown). Only accident frames."""
    m = ((y == 1) & (ego[:, None] >= 0)).float()
    return (F.binary_cross_entropy_with_logits(e, ego[:, None].expand_as(e).clamp(min=0).float(), reduction="none") * m).sum() / m.sum().clamp(min=1)
