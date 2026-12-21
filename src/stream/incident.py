"""Write - hold - release head on per-cell features z [B,T,R,D] (R = n*n cells). Online: frame t only uses frames <= t.

  [B] write    score every cell, pool the top cells -> on_t (accident starts now), w_t (feature of the suspicious region)
  [C] hold     memory m of the accident object; m queries all cells + one whole-frame cell, with a prior around its last position
  [D] release  off_t = MLP(found object, m, match, how far it moved)
  score        P_t = P_{t-1} (1 - off_t) + (1 - P_{t-1}) on_t,   P_{-1} = e_0 (direct evidence of the first frame seen)
The recurrence itself is the RED layer of sound event detection (arXiv 2601.04178).

mode (same cell scoring and pooling everywhere, so that only the temporal part differs):
  frame    no temporal state
  gru      GRU over the pooled whole-frame vector (MOVAD-like memory)
  red      GRU as above, but it predicts on_t / off_t and the score follows the recurrence
  whr      proposed: on_t from [B], off_t from the object memory [C]+[D]
  red_obj  red + object memory: on_t from the scene GRU, off_t from the scene GRU and the object memory
  gru_obj  gru + object memory, one score per frame without the on/off recurrence
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("frame", "gru", "red", "whr", "red_obj", "gru_obj")


def two_state(on, off, p0):
    """on, off: logits [B,T]; p0: logit [B] -> probability [B,T]."""
    on, off, p, out = on.sigmoid(), off.sigmoid(), p0.sigmoid(), []
    for t in range(on.shape[1]):
        p = p * (1 - off[:, t]) + (1 - p) * on[:, t]
        out.append(p)
    return torch.stack(out, 1)


class IncidentHead(nn.Module):
    def __init__(self, d_in, mode="whr", dim=128, grid=14, topk=0.1, dropout=0.2, d_match=64):
        super().__init__()
        assert mode in MODES, mode
        self.mode, self.k, self.grid = mode, max(1, round(topk * grid ** 2)), grid
        self.proj = nn.Sequential(nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.cell_score = nn.Linear(dim, 1)
        self.pool = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout))
        self.direct = nn.Linear(dim, 1)                                   # e_t
        self.obj, self.ctx = mode in ("whr", "red_obj", "gru_obj"), mode in ("red_obj", "gru_obj")
        if mode not in ("frame", "whr"):
            self.gru = nn.GRU(dim, dim, batch_first=True)
        if mode in ("gru", "red"):
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1 if mode == "gru" else 2))
        if self.obj:
            if mode != "gru_obj":
                self.on = nn.Linear(dim, 1)
            self.q, self.key = nn.Linear(dim, d_match, bias=False), nn.Linear(dim, d_match, bias=False)
            self.log_scale, self.log_sigma = nn.Parameter(torch.tensor(math.log(10.0))), nn.Parameter(torch.tensor(math.log(0.25)))
            self.frame_bias = nn.Parameter(torch.zeros(()))               # whole-frame cell: no position, its own bias
            self.upd = nn.GRUCell(dim, dim)
            self.release = nn.Sequential(nn.Linear((3 if self.ctx else 2) * dim + 4, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        g = (torch.arange(grid) + .5) / grid
        self.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2), persistent=False)
        for m in ([self.out[1]] if mode == "red" else [self.on, self.release[-1]] if mode in ("whr", "red_obj") else []):
            nn.init.constant_(m.bias, -3.0)                               # transitions are rare: start from 5% per step

    def forward(self, z, state=None):
        """-> dict(logit or prob per frame, cells, on, off, attn), state. state=None: first frame of a stream."""
        B, T, R, _ = z.shape
        h = self.proj(z); s = self.cell_score(h).squeeze(-1)
        top, i = s.topk(self.k, 2); a = top.softmax(2)
        w = (h.gather(2, i[..., None].expand(-1, -1, -1, h.shape[-1])) * a[..., None]).sum(2)
        f = self.pool(torch.cat([h.mean(2), w], -1)); e = self.direct(f).squeeze(-1)
        out = {"cells": s, "direct": e}
        if self.mode == "frame":
            return out | {"prob": e.sigmoid()}, None
        if self.mode == "gru":
            u, st = self.gru(f, state)
            return out | {"prob": self.out(u).squeeze(-1).sigmoid()}, st
        if self.mode == "red":
            g, p = state if state is not None else (None, e[:, 0].sigmoid())
            u, g = self.gru(f, g); on, off = self.out(u).unbind(-1)
            P = two_state(on, off, torch.logit(p.clamp(1e-6, 1 - 1e-6)))
            return out | {"prob": P, "on": on, "off": off}, (g, P[:, -1])
        st_g = None
        if self.ctx:
            f, st_g = self.gru(f, None if state is None else state[3])
        on = None if self.mode == "gru_obj" else self.on(f).squeeze(-1); xw = (self.xy[i] * a[..., None]).sum(2)          # [B,T,2] position of the suspicious region
        if state is None:
            m, pos, p = w[:, 0], xw[:, 0], e[:, 0].sigmoid()
        else:
            m, pos, p = state[:3]
        cand = torch.cat([h, h.mean(2, keepdim=True)], 2); K = F.normalize(self.key(cand).float(), dim=-1)
        P, offs, att = [], [], []
        for t in range(T):
            dist = (self.xy[None] - pos[:, None]).square().sum(-1) / (2 * (2 * self.log_sigma).exp())
            bias = torch.cat([-dist, self.frame_bias.expand(B, 1)], 1)
            c = (K[:, t] @ F.normalize(self.q(m).float(), dim=-1)[..., None]).squeeze(-1)
            A = (self.log_scale.exp() * c + bias).softmax(-1); r = (A[..., None] * cand[:, t]).sum(1)
            onobj = A[:, :-1].sum(1, keepdim=True)                                    # mass on real cells vs the whole-frame cell
            new = (A[:, :-1] @ self.xy + (1 - onobj) * pos)
            x = torch.cat([r, m, (A * c).sum(1, keepdim=True), onobj, new - pos] + ([f[:, t]] if self.ctx else []), -1)
            off = self.release(x).squeeze(-1)                                         # gru_obj: this output is the score itself
            if on is None:
                p_new = o = off.sigmoid()
            else:
                o = on[:, t].sigmoid(); p_new = p * (1 - off.sigmoid()) + (1 - p) * o
            g = ((1 - p) * o / p_new.clamp(min=1e-6))[:, None]                        # share of P_t that comes from a NEW accident: rewrite memory
            m = (1 - g) * self.upd(r, m) + g * w[:, t]; pos = (1 - g) * new + g * xw[:, t]
            p = p_new; P.append(p); offs.append(off); att.append(A)
        tr = {} if on is None else {"on": on, "off": torch.stack(offs, 1)}
        return out | tr | {"prob": torch.stack(P, 1), "attn": torch.stack(att, 1)}, (m, pos, p, st_g)
