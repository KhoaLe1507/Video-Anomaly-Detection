"""Losses of the streaming detector. All take per-frame tensors [B,T] plus a validity mask."""
import torch
import torch.nn.functional as F

from .model import during_logit


def phase_ce(logits, phase, mask, weights):
    """weights [T,C] from age_phase_weights. With 2 outputs, before/after are merged into 'normal'."""
    C = logits.shape[-1]; y = (phase == 1).long() if C == 2 else phase
    w = weights[torch.arange(y.shape[1], device=y.device)[None].expand_as(y), y] * mask
    return (F.cross_entropy(logits.reshape(-1, C), y.reshape(-1), reduction="none") * w.reshape(-1)).sum() / w.sum().clamp(min=1e-6)


def _rank(s, pairs):
    """mean softplus(s_neg - s_pos) over pairs[p,n]."""
    n = pairs.sum()
    if n == 0:
        return s.sum() * 0.0
    return (F.softplus(s[None, :] - s[:, None]) * pairs).sum() / n


def ranking(logits, phase, mask, t, video, window=20):
    """(a) boundary pairs: accident vs normal frame of the same clip, the normal one within `window` frames of the accident;
    (b) position-matched pairs: accident vs normal frame at the SAME frame index in different clips (position cannot help)."""
    B, T = phase.shape
    s = during_logit(logits).reshape(-1); pos = ((phase == 1) & mask).reshape(-1); neg = ((phase != 1) & mask).reshape(-1)
    acc = ((phase == 1) & mask).float()
    near = (F.max_pool1d(acc[:, None], 2 * window + 1, 1, window)[:, 0] > 0).reshape(-1)
    v, tt = video[:, None].expand(B, T).reshape(-1), t.reshape(-1)
    pn = pos[:, None] & neg[None]; same = v[:, None] == v[None]
    return _rank(s, pn & same & near[None]), _rank(s, pn & ~same & (tt[:, None] == tt[None]))


def region_bce(cells, target, mask):
    """Balanced BCE on cells (object cells in accident frames vs all background cells). target -1 = ignored."""
    tg = target.flatten(2); m = mask[..., None]
    l = F.binary_cross_entropy_with_logits(cells, (tg == 1).float(), reduction="none")
    part = lambda sel: (l * sel).sum() / sel.sum().clamp(min=1)
    return 0.5 * part((tg == 1) & m) + 0.5 * part((tg == 0) & m)


def distill(student, teacher, mask, tau=2.0):
    kl = F.kl_div(F.log_softmax(student / tau, -1), F.softmax(teacher / tau, -1), reduction="none").sum(-1)
    return tau ** 2 * (kl * mask).sum() / mask.sum().clamp(min=1)
