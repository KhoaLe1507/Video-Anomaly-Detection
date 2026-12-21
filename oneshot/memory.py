"""Memory on top of run A's encoder.

Per frame t (t >= 1) the encoder gives, from the window chosen by the online rule of train.score_videos (the window that ends at t;
frames 1..14 use earlier steps of the first two windows): 49 cell tokens and a summary (the 256-d feature in front of the event head and
the event logit). A cell token of the 7x7 grid holds its stage-4 feature (512; stage 4 attends over the whole frame), the mean of its 2x2
stage-3 cells (256; stage 3 attends inside 7x7 windows of the 14x14 grid, so it still describes the region), and the place score of those
4 stage-3 cells (log of the place probability x 196: 0 = uniform), which says where inside the cell the encoder sees the accident. The memory reads them for the last L frames and adds a correction to that frame's event logit. Its last
layer starts at 0, so the model starts exactly as run A.

Stage 1 trains the memory on stored features of the frozen encoder; stage 2 trains it together with stage 4 and the heads (stages 1-3 stay
frozen in both arms).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from movad_scratch.slots import LSTMMemory
from movad_scratch.slots_orig import OriginalSlotMemory

GRID, SUMM = 49, 257
TOP = ("d4.", "s4.", "norm.", "fine.", "up.", "place.", "squeeze.", "feat.", "event.", "ego.")      # trained in stage 2
TRUNK = ("stem", "s1", "d2", "s2", "d3", "s3")                                                     # always frozen


def trunk(model, w):
    """Frozen stages 1-3: [N,3,F,S,S] -> [N,F/2,S/8,S/8,c]. No gradients, eval mode is the caller's job."""
    with torch.no_grad():
        x = model.d3(model.s2(model.d2(model.s1(model.stem(w))))).permute(0, 2, 3, 4, 1)
        for b in model.s3:
            x = b(x)
    return x


def top(model, x):
    """Stage 4 and the heads, as in ConvSwin.forward. -> event [N,8], ego [N,8], place [N,8,cells], f4 [N,8,7,7,d], h [N,8,latent], and the
    stage-3 input x [N,8,14,14,c]."""
    ck = model.ck and model.training and torch.is_grad_enabled()
    y = model.d4(x.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
    for b in model.s4:
        y = checkpoint(b, y, use_reentrant=False) if ck else b(y)
    f4 = model.norm(y)
    B, T = f4.shape[:2]
    z = F.gelu(model.fine(x) + model.up(f4).repeat_interleave(2, 2).repeat_interleave(2, 3))
    place = model.place(z).flatten(2).float()
    near = torch.einsum("btn,btnc->btc", place.softmax(-1).to(z.dtype), z.flatten(2, 3))
    g = model.pool(model.squeeze(f4).flatten(0, 1).permute(0, 3, 1, 2)).flatten(1).view(B, T, -1)
    h = model.feat(torch.cat([g, near], -1))
    return model.event(h)[..., 0].float(), model.ego(h)[..., 0].float(), place, f4, h, x


def grid_dims(model):
    """Parts of a cell token: stage 4, stage 3 (mean of 2x2 cells), place scores of the 4 stage-3 cells."""
    return (model.norm.normalized_shape[0], model.fine[0].normalized_shape[0], 4)


def cell_tokens(f4, f3, place):
    """f4 [n,7,7,d], f3 [n,14,14,c], place logits [n,196] -> [n,49,d+c+4]. Sub-cell order (row, column): 00, 01, 10, 11."""
    n, g = f4.shape[:2]
    s3 = f3.reshape(n, g, 2, g, 2, -1).float().mean((2, 4))
    q = (place.float().log_softmax(-1) + math.log(place.shape[-1])).view(n, g, 2, g, 2).permute(0, 1, 3, 2, 4).reshape(n, g, g, 4)
    return torch.cat([f4.float(), s3, q], -1).flatten(1, 2)


def flip_grid(g, dims):
    """Mirror cell tokens [...,49,d+c+4] left-right: the 7x7 grid and the two columns of sub-cells inside each cell."""
    x = g.unflatten(-2, (7, 7)).flip(-2)
    q = x[..., -4:][..., [1, 0, 3, 2]]
    return torch.cat([x[..., :-4], q], -1).flatten(-3, -2)


def plan(ts, F_):
    """Frames ts (>= 1) -> (window start, step) of the online rule: t >= F-1 the last step of the window ending at t; odd t < F-1 step
    (t-1)/2 of window 0; even t step (t-2)/2 of window 1."""
    assert (ts >= 1).all()
    late = ts >= F_ - 1
    start = torch.where(late, ts - F_ + 1, 1 - ts % 2)
    step = torch.where(late, torch.full_like(ts, F_ // 2 - 1), (ts - 1 - (1 - ts % 2)) // 2)
    return start, step


def frame_feats(model, clips, chunk=128):
    """clips: list of (X [3,M,S,S] normalized frames a0..a0+M-1, a0, ts LongTensor of frames). All windows of all clips go through the
    trunk in chunks, then through the top together (with gradients if enabled). -> per clip a dict of event, ego [n], place [n,cells],
    grid [n,49,d+c+4] (cell_tokens), summ [n,latent+1]."""
    Fr, ws, idx, off = model.frames, [], [], 0
    for X, a0, ts in clips:
        start, step = plan(ts.to(X.device), Fr)
        us, inv = torch.unique(start, return_inverse=True)
        r = (us - a0).tolist()
        assert r[0] >= 0 and r[-1] + Fr <= X.shape[1], (a0, X.shape, r[0], r[-1])
        ws.append(X.unfold(1, Fr, 1)[:, r].permute(1, 0, 4, 2, 3))            # [W,3,F,S,S]
        idx.append((inv + off, step))
        off += len(us)
    w = torch.cat(ws)
    x = torch.cat([trunk(model, w[i:i + chunk]) for i in range(0, len(w), chunk)])
    if torch.is_grad_enabled():
        o = top(model, x)
    else:
        o = [torch.cat(p) for p in zip(*[top(model, x[i:i + chunk]) for i in range(0, len(x), chunk)])]
    out = []
    for i, s in idx:
        ev, eg, pl, f4, h, f3 = (q[i, s] for q in o)
        out.append({"event": ev, "ego": eg, "place": pl, "grid": cell_tokens(f4, f3, pl), "summ": torch.cat([h.float(), ev[:, None]], 1)})
    return out


class Memory(nn.Module):
    """grid [B,T,49,d+c+4], summ [B,T,latent+1] -> correction of the event logit [B,T], state. Tokens: the 49 cells and one summary,
    projected to `dim`, with learned positions. Stage-4 and stage-3 parts are normalized separately (their scales differ); the place
    scores go in as they are, divided by 4. kind: slots_orig (VAD-JEPA's own SG-SlotSSM code) or lstm (control)."""

    def __init__(self, kind="slots_orig", dim=256, grid_dims=(512, 256, 4), summ_dim=SUMM, dropout=0.3, **core):
        super().__init__()
        self.kind, self.dims = kind, tuple(grid_dims)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in self.dims[:-1]])
        self.grid = nn.Linear(sum(self.dims), dim)
        self.summ = nn.Sequential(nn.LayerNorm(summ_dim), nn.Linear(summ_dim, dim))
        self.pos = nn.Parameter(torch.zeros(GRID + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if kind == "slots_orig":
            self.core = OriginalSlotMemory(dim, dropout=dropout, **core)
        elif kind == "lstm":
            self.core = LSTMMemory(dim, GRID + 1, dim=core.get("hidden", 256), layers=core.get("layers", 2), dropout=dropout)
        else:
            raise ValueError(kind)
        nn.init.zeros_(self.core.head[-1].weight); nn.init.zeros_(self.core.head[-1].bias)

    def tokens(self, grid, summ):
        """[...,49,d], [...,latent+1] -> [...,50,dim]. Per frame: a clip can be cut from the tokens of a whole video."""
        parts = grid.float().split(self.dims, -1)
        z = torch.cat([n(q) for n, q in zip(self.norms, parts[:-1])] + [parts[-1] / 4], -1)
        return torch.cat([self.grid(z), self.summ(summ.float())[..., None, :]], -2) + self.pos

    def run(self, tok, state=None):
        out, state = self.core(tok, state)
        return (out[..., 1] - out[..., 0]).float(), state

    def forward(self, grid, summ, state=None):
        return self.run(self.tokens(grid, summ), state)

    def param_groups(self, lr, wd):
        a, b = [], []
        for n, p in self.named_parameters():
            (b if p.ndim <= 1 or n.endswith(".bias") or n == "pos" or "slots_init" in n else a).append(p)
        return [{"params": a, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr, "weight_decay": 0.0}]


@torch.no_grad()
def slide(mem, grid, summ, L, batch=128):
    """grid [m,49,d], summ [m,latent+1] of consecutive frames -> correction [m]. Output j sees inputs max(0, j-L+1)..j only, as in training
    (clips of L frames, empty state at the clip start): the memory cannot count how far into the video a frame is."""
    m = len(summ)
    out = torch.zeros(m, device=summ.device)
    if m == 0:
        return out
    tok = mem.tokens(grid, summ)                                       # once per frame, not once per window
    k = min(L, m)
    out[:k] = mem.run(tok[None, :k])[0][0]
    ar = torch.arange(L, device=summ.device)
    if m > L:                                                          # a video of at most L frames is done in the one pass above
        for c in torch.arange(L, m, device=summ.device).split(batch):
            out[c] = mem.run(tok[c[:, None] - L + 1 + ar])[0][:, -1]
    return out


def set_stage2_trainable(model):
    """Stage 4 and the heads train; stages 1-3, the mask token and the pixel head stay as in run A. -> names of the trained parameters."""
    names = []
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(TOP))
        if p.requires_grad:
            names.append(n)
    return names


def frozen_eval(model):
    """Train mode for the top, eval mode (BatchNorm statistics, no drop path) for the frozen trunk."""
    for n in TRUNK:
        getattr(model, n).eval()
    return model
