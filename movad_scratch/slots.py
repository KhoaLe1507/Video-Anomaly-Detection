"""State-gated SlotSSM memory ("SG-SlotSSM"), written from the description of VAD-JEPA's method in plain PyTorch.

Per frame t:  slots = slots_init
  each block: 1. every slot reads the feature map of frame t (cross-attention)
              2. a gate picks the top-k slots; the others keep slot and SSM state unchanged in this block
              3. the active slots update their SSM state (the only link between frames)
              4. the active slots read all slots (self-attention)
  readout: gated attention pooling over the slots, then an MLP classifier.

Differences from VAD-JEPA's code, all deliberate:
- The SSM follows the Mamba-2 recurrence but needs no CUDA kernels, and is trained through the whole chain
  (they cut the gradient between frames; `bptt: false` does the same).
- On the first frame of a chain only the active slots move. Their code advances all states there, which marks the start of a video.
- The slots read several Swin stages and the change between the two half-windows (class Tokens), with learned positions.
- The memory adds a correction to the frame classifier instead of replacing it (model.py).
- Smaller by default (16 slots x 256, 2 blocks) to stay near the size of the LSTM model.

KNOWN FLAW, not deliberate: `slots` starts with std 1, VAD-JEPA uses 0.02. The gate then sees mostly which slot it is, hardly the frame, and
picks nearly the same slots for every frame, also after training (2_slots_v2: 4 of 16 slots do almost all the work). Kept as it is so that the
finished runs stay reproducible. Use kind: slots_orig (slots_orig.py, their own code) for new runs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedSSM(nn.Module):
    """Mamba-2 style recurrence for [B,T,k] active slots out of K. Inactive slots keep their state bit for bit."""

    def __init__(self, dim, d_state=32, expand=2, head_dim=64, d_conv=4, bptt=True):
        super().__init__()
        self.inner, self.S, self.bptt = dim * expand, d_state, bptt
        assert self.inner % head_dim == 0
        self.H, self.P, self.d_conv = self.inner // head_dim, head_dim, d_conv
        self.inp = nn.Linear(dim, 2 * self.inner + 2 * d_state + self.H, bias=False)
        self.conv = nn.Parameter(torch.empty(self.inner + 2 * d_state, d_conv).uniform_(-d_conv ** -0.5, d_conv ** -0.5))
        self.conv_bias = nn.Parameter(torch.zeros(self.inner + 2 * d_state))
        self.A_log = nn.Parameter(torch.empty(self.H).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))      # inverse softplus
        self.skip = nn.Parameter(torch.ones(self.inner))
        self.norm = nn.RMSNorm(self.inner, eps=1e-5)
        self.out = nn.Linear(self.inner, dim, bias=False)

    def forward(self, x, idx, K, state=None):
        """x [B,T,k,D] input of the active slots, idx [B,T,k] their numbers -> output [B,T,k,D], state."""
        B, T, k, _ = x.shape
        z, u, dt = self.inp(x).split([self.inner, self.inner + 2 * self.S, self.H], -1)
        with torch.autocast(x.device.type, enabled=False):                  # the recurrence runs in float32
            z, u, dt = z.float(), u.float(), F.softplus(dt.float() + self.dt_bias)
            keep = torch.exp(-dt * self.A_log.exp())                        # [B,T,k,H]
            if state is None:
                state = u.new_zeros(B, K, u.shape[-1], self.d_conv - 1), u.new_zeros(B, K, self.H, self.P, self.S)
            past, h = state
            b, ys = torch.arange(B, device=x.device)[:, None], []
            for t in range(T):
                i = (b, idx[:, t])
                if not self.bptt:
                    past, h = past.detach(), h.detach()
                w = torch.cat([past[i], u[:, t, :, :, None]], -1)           # this input after the slot's last active ones
                v, Bt, Ct = F.silu((w * self.conv).sum(-1) + self.conv_bias).split([self.inner, self.S, self.S], -1)
                v = v.view(B, k, self.H, self.P)
                new = h[i] * keep[:, t, :, :, None, None] + (dt[:, t, :, :, None] * v)[..., None] * Bt[:, :, None, None]
                ys.append((torch.einsum("bkhps,bks->bkhp", new, Ct)).flatten(2) + self.skip * v.flatten(2))
                past, h = past.index_put(i, w[..., 1:]), h.index_put(i, new)
            y = self.norm(torch.stack(ys, 1) * F.silu(z))
        return self.out(y), (past, h)


class SlotBlock(nn.Module):
    def __init__(self, dim, in_dim, top_k, heads, eps_random, **ssm):
        super().__init__()
        self.top_k, self.eps_random = top_k, eps_random
        self.inp = nn.Linear(in_dim, dim, bias=False)
        self.n_slot, self.n_ref, self.n_time, self.n_space = (nn.LayerNorm(dim) for _ in range(4))
        self.cross, self.mix = (nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(2))
        self.gate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1, bias=False))
        self.ssm = GatedSSM(dim, **ssm)

    def forward(self, slots, ref, state=None):
        """slots [B,T,K,D], ref [B,T,N,C]. All frames at once: only the SSM links them."""
        B, T, K, D = slots.shape
        kv = self.n_ref(self.inp(ref)).flatten(0, 1)
        seen = slots + self.cross(self.n_slot(slots).flatten(0, 1), kv, kv, need_weights=False)[0].view(B, T, K, D)
        score = self.gate(seen).squeeze(-1).float()
        pick = score
        if self.training and self.eps_random > 0:                           # now and then random slots, so that none dies
            rnd = torch.rand(B, T, 1, device=score.device) < self.eps_random
            pick = torch.where(rnd, torch.rand_like(score), score)
        idx = pick.topk(self.top_k, -1).indices                             # [B,T,k]
        ix = idx[..., None].expand(-1, -1, -1, D)
        p = score.softmax(-1).gather(-1, idx)[..., None]
        ste = (1 + p - p.detach()).to(seen.dtype)                           # value 1; carries the gradient to the gate
        old, x = slots.gather(2, ix), seen.gather(2, ix)
        y, state = self.ssm(self.n_time(x), idx, K, state)
        x = x + y.to(x.dtype)
        mem = self.n_space(slots.scatter(2, ix, x.to(slots.dtype)))
        x = x + self.mix(self.n_space(x).flatten(0, 1), mem.flatten(0, 1), mem.flatten(0, 1), need_weights=False)[0].view_as(x)
        self.last_idx = idx.detach()
        return slots.scatter(2, ix, (old + (x - old) * ste).to(slots.dtype)), state


class Tokens(nn.Module):
    """Stage outputs [N,C,2,h,w] -> tokens [N,n,dim]. Stage 3 (14x14) was built by attention inside 7x7 windows, so its cells still
    describe regions; stage 4 (7x7) attends to the whole frame. motion: also the difference between the newer and older half-window."""

    def __init__(self, dims, grids, dim, motion=True):
        super().__init__()
        self.motion, k = motion, 2 if motion else 1
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(k * c), nn.Linear(k * c, dim)) for c in dims])
        self.pos = nn.ParameterList([nn.Parameter(torch.zeros(dim, g, g)) for g in grids])

    def forward(self, maps):
        out = []
        for x, proj, pos in zip(maps, self.proj, self.pos):
            x = x.float()                                                   # small differences: not in bfloat16
            f = torch.cat([x.mean(2), x[:, :, -1] - x[:, :, 0]], 1) if self.motion else x.mean(2)
            p = pos if pos.shape[-2:] == f.shape[-2:] else F.interpolate(pos[None], f.shape[-2:], mode="bilinear", align_corners=False)[0]
            out.append(proj(f.flatten(2).transpose(1, 2)) + p.flatten(1).T)
        return torch.cat(out, 1)


class LSTMMemory(nn.Module):
    """Control for SlotMemory: the same tokens, flattened so that positions stay distinct (as MOVAD does), then an LSTM."""

    def __init__(self, in_dim, tokens, dim=256, layers=2, squeeze=32, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, squeeze), nn.Flatten(2), nn.LayerNorm(tokens * squeeze), nn.Linear(tokens * squeeze, dim),
                                 nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(dim))
        self.rnn = nn.LSTM(dim, dim, layers, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 2))
        for p in self.rnn.parameters():
            nn.init.orthogonal_(p) if p.ndim == 2 else nn.init.zeros_(p)

    def forward(self, ref, state=None):
        h, state = self.rnn(self.inp(ref), state)
        return self.head(h), state


class SlotMemory(nn.Module):
    """Tokens [B,T,N,C] -> logits [B,T,2], state."""

    def __init__(self, in_dim, num_slots=16, dim=256, blocks=2, top_k=4, heads=4, d_state=32, eps_random=0.05, bptt=True,
                 pool_hidden=128, dropout=0.3):
        super().__init__()
        assert 0 < top_k <= num_slots
        self.slots = nn.Parameter(torch.randn(num_slots, dim))
        self.blocks = nn.ModuleList([SlotBlock(dim, in_dim, top_k, heads, eps_random, d_state=d_state, bptt=bptt) for _ in range(blocks)])
        self.pool_norm, self.pool_v = nn.LayerNorm(dim), nn.Linear(dim, pool_hidden)
        self.pool_u, self.pool_w = nn.Linear(dim, pool_hidden), nn.Linear(pool_hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 2))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight, gain=math.sqrt(2))

    def forward(self, ref, state=None):
        B, T = ref.shape[:2]
        state = state or [None] * len(self.blocks)
        s, new = self.slots.expand(B, T, -1, -1), []
        for blk, st in zip(self.blocks, state):
            s, st = blk(s, ref, st)
            new.append(st)
        h = self.pool_norm(s)
        a = self.pool_w(torch.tanh(self.pool_v(h)) * torch.sigmoid(self.pool_u(h))).softmax(2)
        return self.head((a * s).sum(2)), new
