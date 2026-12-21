"""MOVAD-Scratch: short-term memory (conv + Video Swin) -> reducer -> long-term memory (LSTM) -> frame score.

Same data flow as MOVAD (Rossi et al., ICASSP 2024), resized so that it can be trained from random init:
  window of NF frames ending at t -> 4-stage backbone -> AdaptiveAvgPool (1,6,6) -> linear -> LSTM -> linear -> 2 classes
Each backbone stage is "conv" or "swin". At equal width both block types have about 12*d^2 weights, so the three layouts
(conv conv swin swin / all conv / all swin) are comparable in size. No pretrained weight is ever loaded.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .slots import LSTMMemory, SlotMemory, Tokens
from .slots_orig import OriginalSlotMemory


def drop_path(x, p, training):
    if not training or p == 0:
        return x
    keep = torch.rand(x.shape[0], *[1] * (x.dim() - 1), device=x.device) >= p
    return x * keep.to(x.dtype) / (1 - p)


class ConvBlock(nn.Module):
    """Residual pre-activation (2+1)D convolution: 3x3 in space, then 3 in time."""

    def __init__(self, dim, dp=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm3d(dim), nn.ReLU(), nn.Conv3d(dim, dim, (1, 3, 3), padding=(0, 1, 1), bias=False),
                               nn.BatchNorm3d(dim), nn.ReLU(), nn.Conv3d(dim, dim, (3, 1, 1), padding=(1, 0, 0), bias=False))
        self.dp = dp

    def forward(self, x):
        return x + drop_path(self.f(x), self.dp, self.training)


class WindowAttention(nn.Module):
    """Joint space-time attention in windows of T x w x w with a 3D relative position bias, as in Video Swin."""

    def __init__(self, dim, heads, window, max_t):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros((2 * max_t - 1) * (2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)
        c = torch.stack(torch.meshgrid(*[torch.arange(n) for n in (max_t, window, window)], indexing="ij")).flatten(1)
        r = c[:, :, None] - c[:, None]
        i = ((r[0] + max_t - 1) * (2 * window - 1) + r[1] + window - 1) * (2 * window - 1) + r[2] + window - 1
        self.register_buffer("rel", i, persistent=False)

    def forward(self, x, mask=None):                                 # x [windows, N, C], mask [windows, 1, N, N] additive
        n, N, C = x.shape
        q, k, v = self.qkv(x).view(n, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        m = self.bias[self.rel[:N, :N]].permute(2, 0, 1)[None].to(q.dtype)
        m = m.expand(n, -1, -1, -1) if mask is None else m + mask.to(q.dtype)
        return self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=m).transpose(1, 2).reshape(n, N, C))


class SwinBlock(nn.Module):
    """Video Swin block. The clip is short, so a window always covers all time steps and only space is shifted."""

    def __init__(self, dim, heads, window=7, shift=0, max_t=8, dp=0.0):
        super().__init__()
        self.w, self.shift, self.dp = window, shift, dp
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window, max_t)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def _split(self, x):                                             # [B,T,H,W,C] -> [B*nw, T*w*w, C]
        B, T, H, W, C = x.shape
        w = self.w
        return x.reshape(B, T, H // w, w, W // w, w, C).permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, T * w * w, C)

    def _mask(self, T, H, W, ph, pw, s, device):
        """Additive mask: a token attends only to tokens of the same image region, and never to padding."""
        g = torch.zeros(1, T, H, W, 1, device=device)
        if ph:
            g[:, :, H - ph:] = -1
        if pw:
            g[:, :, :, W - pw:] = -1
        if s:
            g = torch.roll(g, (-s, -s), (2, 3))
            r, k = torch.zeros_like(g), 0
            for a in (slice(0, H - self.w), slice(H - self.w, H - s), slice(H - s, H)):
                for b in (slice(0, W - self.w), slice(W - self.w, W - s), slice(W - s, W)):
                    r[:, :, a, b] = k
                    k += 1
            g = torch.where(g < 0, g, r)
        g = self._split(g).squeeze(-1)
        ok = (g[:, None] == g[:, :, None]) & (g[:, None] >= 0)
        ok = ok | torch.eye(g.shape[1], dtype=torch.bool, device=device)        # padding sees itself: no all-masked row
        return torch.zeros(ok.shape, device=device).masked_fill(~ok, -1e4)[:, None]

    def _attend(self, x):
        B, T, H, W, C = x.shape
        w = self.w
        ph, pw = -H % w, -W % w
        H2, W2 = H + ph, W + pw
        s = self.shift if min(H2, W2) > w else 0                     # one window covers the grid: nothing to shift
        if ph or pw:
            x = F.pad(x, (0, 0, 0, pw, 0, ph))
        if s:
            x = torch.roll(x, (-s, -s), (2, 3))
        m = self._mask(T, H2, W2, ph, pw, s, x.device).repeat(B, 1, 1, 1) if (s or ph or pw) else None
        x = self.attn(self._split(x), m)
        x = x.view(B, H2 // w, W2 // w, T, w, w, C).permute(0, 3, 1, 4, 2, 5, 6).reshape(B, T, H2, W2, C)
        if s:
            x = torch.roll(x, (s, s), (2, 3))
        return x[:, :, :H, :W]

    def forward(self, x):                                            # [B,C,T,H,W] in and out
        x = x.permute(0, 2, 3, 4, 1)
        x = x + drop_path(self._attend(self.n1(x)), self.dp, self.training)
        x = x + drop_path(self.mlp(self.n2(x)), self.dp, self.training)
        return x.permute(0, 4, 1, 2, 3)


class ChannelLayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)


class Down(nn.Module):
    """Halve the grid. Towards a Swin stage: patch merging (2x2). Towards a conv stage: 3x3 convolution."""

    def __init__(self, cin, cout, kind, t_stride):
        super().__init__()
        self.kind = kind
        if kind == "swin":
            self.norm = ChannelLayerNorm(cin)
            self.conv = nn.Conv3d(cin, cout, (t_stride, 2, 2), stride=(t_stride, 2, 2), bias=False)
        else:
            self.norm = nn.Sequential(nn.BatchNorm3d(cin), nn.ReLU())
            self.conv = nn.Conv3d(cin, cout, (t_stride, 3, 3), stride=(t_stride, 2, 2), padding=(0, 1, 1), bias=False)

    def forward(self, x):
        x = self.norm(x)
        if self.kind == "swin" and (x.shape[-1] % 2 or x.shape[-2] % 2):
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2))
        return self.conv(x)


class Backbone(nn.Module):
    """Short-term memory. [N,3,NF,S,S] -> [N,dims[-1],NF/2,S/(8*stem_stride),...]. Time is halved before stage 3."""

    def __init__(self, stages, dims, depths, heads, nf, stem_stride, window, drop_path_rate, grad_checkpoint):
        super().__init__()
        assert len(stages) == 4 and set(stages) <= {"conv", "swin"} and nf % 2 == 0
        self.grad_checkpoint = grad_checkpoint
        s, d = stem_stride, dims[0]
        if stages[0] == "swin":                                      # patch embedding
            self.stem = nn.Conv3d(3, d, (1, s, s), stride=(1, s, s))
        else:
            self.stem = nn.Sequential(nn.Conv3d(3, d // 2, (1, 7, 7), stride=(1, s, s), padding=(0, 3, 3), bias=False), nn.BatchNorm3d(d // 2),
                                      nn.ReLU(), nn.Conv3d(d // 2, d, (3, 1, 1), padding=(1, 0, 0), bias=False))
        rates, k = torch.linspace(0, drop_path_rate, sum(depths)).tolist(), 0
        self.downs, self.stages = nn.ModuleList(), nn.ModuleList()
        for i, kind in enumerate(stages):
            self.downs.append(nn.Identity() if i == 0 else Down(dims[i - 1], dims[i], kind, 2 if i == 2 else 1))
            self.stages.append(nn.ModuleList(
                [ConvBlock(dims[i], rates[k + j]) if kind == "conv" else
                 SwinBlock(dims[i], heads[i], window, window // 2 if j % 2 else 0, nf, rates[k + j]) for j in range(depths[i])]))
            k += depths[i]
        self.norm = ChannelLayerNorm(dims[-1]) if stages[-1] == "swin" else nn.Sequential(nn.BatchNorm3d(dims[-1]), nn.ReLU())
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, keep=()):
        """keep: numbers of the stages whose outputs are returned as well (4 = after the final norm)."""
        x, kept = self.stem(x), {}
        for i, (down, blocks) in enumerate(zip(self.downs, self.stages), 1):
            x = down(x)
            for b in blocks:
                # recomputing a conv block would update its BatchNorm statistics twice, so only Swin blocks are checkpointed
                ck = self.grad_checkpoint and self.training and isinstance(b, SwinBlock)
                x = checkpoint(b, x, use_reentrant=False) if ck else b(x)
            kept[i] = x
        x = kept[4] = self.norm(x)
        return (x, [kept[i] for i in keep]) if keep else x


class MOVADScratch(nn.Module):
    def __init__(self, stages=("conv", "conv", "swin", "swin"), dims=(64, 128, 256, 512), depths=(2, 2, 6, 2), heads=(2, 4, 8, 16), nf=4,
                 stem_stride=2, window=7, drop_path=0.1, grad_checkpoint=False, reduce_dim=64, latent=256, lstm_cells=2, dropout=0.3, memory=None):
        """memory: {kind: slots|slots_orig|lstm, stages: [3, 4], motion, size, dim, ...settings of SlotMemory or LSTMMemory}. The frame classifier
        stays as trained in step 1 and the memory adds a correction to its logits that starts at 0: the model starts as the encoder."""
        super().__init__()
        self.nf, self.lstm_cells = nf, lstm_cells
        self.backbone = Backbone(stages, dims, depths, heads, nf, stem_stride, window, drop_path, grad_checkpoint)
        self.squeeze = nn.Conv3d(dims[-1], reduce_dim, 1)            # keeps MOVAD's 6x6 layout without its 38M-weight linear layer
        self.pool = nn.AdaptiveAvgPool3d((1, 6, 6))
        self.norm1, self.lin1 = nn.LayerNorm(36 * reduce_dim), nn.Linear(36 * reduce_dim, latent)
        self.rnn_norm = nn.LayerNorm(latent)
        self.rnn = nn.LSTM(latent, latent, lstm_cells, batch_first=True) if lstm_cells else None
        self.lin2, self.lin3 = nn.Linear(latent, latent), nn.Linear(latent, 2)
        self.drop = nn.Dropout(dropout)
        for m in (self.lin1, self.lin2, self.lin3):                  # as in the MOVAD code
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if self.rnn is not None:
            for p in self.rnn.parameters():
                nn.init.orthogonal_(p) if p.ndim == 2 else nn.init.zeros_(p)
        self.mem = self.frame_logits = None
        if memory:
            assert not lstm_cells, "either memory or lstm_cells"
            c = dict(memory)
            kind, self.keep, motion, size, dim = c.pop("kind"), tuple(c.pop("stages")), c.pop("motion"), c.pop("size"), c.pop("dim")
            grids = [size // stem_stride // 2 ** (i - 1) for i in self.keep]
            core = {"slots": lambda: SlotMemory(dim, dim=dim, dropout=dropout, **c),
                    "slots_orig": lambda: OriginalSlotMemory(dim, dropout=dropout, **c),          # VAD-JEPA's own code
                    "lstm": lambda: LSTMMemory(dim, sum(g * g for g in grids), dim=dim, dropout=dropout, **c)}[kind]()
            self.mem = nn.ModuleDict({"tokens": Tokens([dims[i - 1] for i in self.keep], grids, dim, motion), "core": core})
            nn.init.zeros_(self.mem["core"].head[-1].weight); nn.init.zeros_(self.mem["core"].head[-1].bias)

    def train(self, mode=True):
        """With a memory, batches hold few videos (4 x 60 frames): BatchNorm then keeps the statistics learned in step 1."""
        super().train(mode)
        if mode and self.mem is not None:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm3d):
                    m.eval()
        return self

    def short_term(self, clip):
        """[B,3,L+NF-1,H,W] -> [B,L,latent]: one feature per frame, from the window of NF frames that ends there.
        With a memory: (that, its tokens [B,L,n,dim])."""
        w = clip.unfold(2, self.nf, 1)                               # [B,3,L,H,W,NF]
        B, L = w.shape[0], w.shape[2]
        w = w.permute(0, 2, 1, 5, 3, 4).flatten(0, 1)
        x, maps = self.backbone(w, self.keep) if self.mem is not None else (self.backbone(w), None)
        x = self.pool(self.squeeze(x)).flatten(1)
        f = self.drop(F.relu(self.lin1(self.norm1(x)))).view(B, L, -1)
        return f if maps is None else (f, self.mem["tokens"](maps).unflatten(0, (B, L)))

    def long_term(self, f, state=None):
        if self.mem is not None:
            f, tokens = f
            extra, state = self.mem["core"](tokens, state)
            self.frame_logits = self.lin3(self.drop(F.relu(self.lin2(self.rnn_norm(f))))).float()
            return self.frame_logits + extra.float(), state
        f = self.rnn_norm(f)
        if self.rnn is not None:
            f, state = self.rnn(f, state)
        return self.lin3(self.drop(F.relu(self.lin2(f)))), state

    def forward(self, clip, state=None):
        return self.long_term(self.short_term(clip), state)[0].float()

    @torch.no_grad()
    def step(self, frame, state=None):
        """Online use: one new normalized frame [B,3,H,W] -> (P(accident) [B], state). state = (last NF-1 frames, LSTM state)."""
        assert not self.training
        x = frame[:, :, None]
        past, mem = state if state is not None else (x.expand(-1, -1, self.nf - 1, -1, -1), None)
        clip = torch.cat([past, x], 2)
        logits, mem = self.long_term(self.short_term(clip), mem)
        return logits[:, -1].float().softmax(-1)[:, 1], (clip[:, :, 1:], mem)

    def param_groups(self, lr, backbone_lr, weight_decay):
        groups = {}
        for n, p in self.named_parameters():
            no_wd = p.ndim <= 1 or n.endswith("attn.bias") or n.startswith("mem.tokens.pos") or n in ("mem.core.slots", "mem.core.temporal.slots_init")
            # with a memory the frame classifier is pretrained too and gets the small learning rate
            old = n.startswith("backbone.") if self.mem is None else not n.startswith("mem.")
            groups.setdefault((old, 0.0 if no_wd else weight_decay), []).append(p)
        return [{"params": ps, "lr": backbone_lr if bb else lr, "weight_decay": wd} for (bb, wd), ps in groups.items()]
