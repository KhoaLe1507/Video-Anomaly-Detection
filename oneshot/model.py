"""Causal Conv-Swin for online accident detection, random init, trained in one stage.

16 frames in, 8 steps out. Step k sees frames 0..2k+1 of the window only, so every step is an online prediction and is trained on its own label.
Training-only outputs: ego/other, where the accident is, and the pixels of masked patches (a second, masked forward pass).
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PATCH = 16                                                           # masked / reconstructed patches; equals the stride of stage 4


def drop_path(x, p, training):
    if not training or p == 0:
        return x
    keep = torch.rand(x.shape[0], *[1] * (x.dim() - 1), device=x.device) >= p
    return x * keep.to(x.dtype) / (1 - p)


class CausalTime(nn.Module):
    """3-tap temporal convolution over the present and the two frames before it."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, (3, 1, 1), bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 0, 0, 0, 2, 0)))


class ConvBlock(nn.Module):
    def __init__(self, dim, dp):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm3d(dim), nn.ReLU(), nn.Conv3d(dim, dim, (1, 3, 3), padding=(0, 1, 1), bias=False),
                               nn.BatchNorm3d(dim), nn.ReLU(), CausalTime(dim, dim))
        self.dp = dp

    def forward(self, x):
        return x + drop_path(self.f(x), self.dp, self.training)


class SwinBlock(nn.Module):
    """Video Swin block [B,T,H,W,C]: windows of all T steps x w x w with 3D relative bias; a token attends to its own and earlier steps."""

    def __init__(self, dim, heads, grid, T, w=7, shift=0, dp=0.0):
        super().__init__()
        assert grid % w == 0
        self.h, self.w, self.s, self.dp = heads, w, shift if grid > w else 0, dp
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.bias = nn.Parameter(torch.zeros((2 * T - 1) * (2 * w - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(T), torch.arange(w), torch.arange(w), indexing="ij")).flatten(1)
        r = c[:, :, None] - c[:, None]
        self.register_buffer("rel", ((r[0] + T - 1) * (2 * w - 1) + r[1] + w - 1) * (2 * w - 1) + r[2] + w - 1, persistent=False)
        ok = (c[0][None, :] <= c[0][:, None])[None].expand((grid // w) ** 2, -1, -1).clone()             # [windows, query, key]
        if self.s:                                                   # after the cyclic shift a window may hold up to 4 separate regions
            i = torch.arange(grid)
            z = (i >= grid - w).long() + (i >= grid - self.s).long()
            g = (z[:, None] * 3 + z[None])[None, :, :, None].expand(T, -1, -1, -1)
            g = self.split(g[None])[0, ..., 0]
            ok &= g[:, :, None] == g[:, None, :]
        self.register_buffer("block", ~ok, persistent=False)

    def split(self, x):                                              # [B,T,H,W,C] -> [B, windows, T*w*w, C]
        B, T, H, W, C = x.shape
        w = self.w
        return x.reshape(B, T, H // w, w, W // w, w, C).permute(0, 2, 4, 1, 3, 5, 6).reshape(B, -1, T * w * w, C)

    def attend(self, x):
        B, T, H, W, C = x.shape
        w, s = self.w, self.s
        x = self.split(torch.roll(x, (-s, -s), (2, 3)) if s else x)
        nw, N = x.shape[1:3]
        q, k, v = self.qkv(x).view(B * nw, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)           # 4-D: the fused kernels refuse 5-D input
        m = self.bias[self.rel[:N, :N]].permute(2, 0, 1)[None].to(q.dtype).masked_fill(self.block[:, None, :N, :N], -1e4)    # [nw,h,N,N]
        m = m[None].expand(B, -1, -1, -1, -1).reshape(B * nw, self.h, N, N)                            # one window: a view, not a copy
        x = self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=m).transpose(1, 2).reshape(B, nw, N, C))
        x = x.view(B, H // w, W // w, T, w, w, C).permute(0, 3, 1, 4, 2, 5, 6).reshape(B, T, H, W, C)
        return torch.roll(x, (s, s), (2, 3)) if s else x

    def forward(self, x):
        x = x + drop_path(self.attend(self.n1(x)), self.dp, self.training)
        return x + drop_path(self.mlp(self.n2(x)), self.dp, self.training)


class Merge(nn.Module):
    """Patch merging (2x2 in space, t in time) into a Swin stage. [B,C,T,H,W] -> the same layout."""

    def __init__(self, cin, cout, t):
        super().__init__()
        self.norm, self.conv = nn.LayerNorm(cin), nn.Conv3d(cin, cout, (t, 2, 2), stride=(t, 2, 2), bias=False)

    def forward(self, x):
        return self.conv(self.norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3))


class ConvSwin(nn.Module):
    patch = PATCH
    place_pool = True                                                # False (ablation): plain average instead of the place map, same parameters

    def __init__(self, frames=16, size=112, dims=(64, 128, 256, 512), depths=(2, 2, 6, 2), heads=(8, 16), drop_path_rate=0.2, dropout=0.3, latent=256,
                 grad_checkpoint=False):
        super().__init__()
        assert frames % 2 == 0 and size % (PATCH * 7) == 0
        self.frames, self.steps, self.size, self.ck = frames, frames // 2, size, grad_checkpoint
        a, b, c, d = dims
        dp = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stem = nn.Sequential(nn.Conv3d(3, a // 2, (1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False), nn.BatchNorm3d(a // 2), nn.ReLU(), CausalTime(a // 2, a))
        self.s1 = nn.Sequential(*[ConvBlock(a, dp.pop(0)) for _ in range(depths[0])])
        self.d2 = nn.Sequential(nn.BatchNorm3d(a), nn.ReLU(), nn.Conv3d(a, b, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False))
        self.s2 = nn.Sequential(*[ConvBlock(b, dp.pop(0)) for _ in range(depths[1])])
        self.d3, g = Merge(b, c, 2), size // 8
        self.s3 = nn.ModuleList([SwinBlock(c, heads[0], g, self.steps, shift=3 * (i % 2), dp=dp.pop(0)) for i in range(depths[2])])
        self.d4 = Merge(c, d, 1)
        self.s4 = nn.ModuleList([SwinBlock(d, heads[1], g // 2, self.steps, shift=3 * (i % 2), dp=dp.pop(0)) for i in range(depths[3])])
        self.norm = nn.LayerNorm(d)
        # heads. The place map is learned from boxes, and what it points at is pooled into the decision: no boxes are needed at test time
        self.fine, self.up, self.place = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, latent)), nn.Linear(d, latent), nn.Linear(latent, 1)
        self.squeeze, self.pool = nn.Linear(d, 64), nn.AdaptiveAvgPool2d(7)
        self.feat = nn.Sequential(nn.LayerNorm(49 * 64 + latent), nn.Linear(49 * 64 + latent, latent), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(latent, latent), nn.ReLU(), nn.Dropout(dropout))
        self.event, self.ego = nn.Linear(latent, 1), nn.Linear(latent, 1)
        self.mask_rgb, self.pixels = nn.Parameter(torch.zeros(3)), nn.Linear(d, 2 * PATCH * PATCH * 3)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def backbone(self, x):
        """[B,3,T,S,S] -> stage 3 [B,T/2,S/8,S/8,c], stage 4 [B,T/2,S/16,S/16,d]."""
        return self.tail(self.s2(self.d2(self.s1(self.stem(x)))))

    def tail(self, x):
        """Stages 3 and 4, from the convolutional stage 2."""
        left = (len(self.s3) + len(self.s4) if self.ck is True else int(self.ck)) if self.training else 0

        def run(b, z):                                               # grad_checkpoint: true = every Swin block, n = the first n. Less memory, more time, same gradients
            nonlocal left
            left -= 1
            return checkpoint(b, z, use_reentrant=False) if left >= 0 else b(z)
        x = self.d3(x).permute(0, 2, 3, 4, 1)
        for b in self.s3:
            x = run(b, x)
        y = self.d4(x.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
        for b in self.s4:
            y = run(b, y)
        return x, self.norm(y)

    def forward(self, x):
        """-> event logits [B,steps], ego logits [B,steps], place logits [B,steps,cells of stage 3]."""
        f3, f4 = self.backbone(x)
        z = self.fuse(f3, f4)
        place = self.place(z).flatten(2).float()
        return *self.judge(f4, z, place), place

    def fuse(self, f3, f4):
        """Both stages on the 14x14 grid, for the place map and for what is pooled at it."""
        return F.gelu(self.fine(f3) + self.up(f4).repeat_interleave(2, 2).repeat_interleave(2, 3))

    def judge(self, f4, z, place):
        """-> event logits, ego logits [B,steps] from the whole view and the features at the place map."""
        B, T = f4.shape[:2]
        w = place.softmax(-1) if self.place_pool else torch.full_like(place, 1 / place.shape[-1])
        near = torch.einsum("btn,btnc->btc", w.to(z.dtype), z.flatten(2, 3))
        g = self.pool(self.squeeze(f4).flatten(0, 1).permute(0, 3, 1, 2)).flatten(1).view(B, T, -1)
        h = self.feat(torch.cat([g, near], -1))
        return self.event(h)[..., 0].float(), self.ego(h)[..., 0].float()

    @contextlib.contextmanager
    def frozen_bn(self):
        """Masked images must not enter the running statistics used at test time."""
        bn = [m for m in self.modules() if isinstance(m, nn.BatchNorm3d)]
        old = [m.momentum for m in bn]
        for m in bn:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, o in zip(bn, old):
                m.momentum = o

    def reconstruct(self, x, ratio):
        """Loss of predicting masked patches of self.patch pixels (the same places in all frames, as in VideoMAE), each patch normalized to mean 0, std 1."""
        mx, hit = self.mask(x, ratio, self.patch)
        with self.frozen_bn():
            p = self.pixels(self.backbone(torch.where(mx, self.mask_rgb.to(x.dtype)[None, :, None, None, None], x))[1]).float()   # [B,T/2,n,n,2*P*P*3]
        return self.patch_loss(p, x, hit, self.patch)

    @staticmethod
    def mask(x, ratio, P):
        """-> pixel mask [B,1,1,S,S], patch mask [B,n,n]."""
        B, n = len(x), x.shape[-1] // P
        k = round(ratio * n * n)
        m = torch.zeros(B, n * n, dtype=torch.bool, device=x.device).scatter_(1, torch.rand(B, n * n, device=x.device).argsort(1)[:, :k], True).view(B, n, n)
        return m.repeat_interleave(P, 1).repeat_interleave(P, 2)[:, None, None], m

    @staticmethod
    def patch_loss(p, x, m, P):
        B, _, T, S, _ = x.shape
        n = S // P
        with torch.no_grad():
            t = x.float().view(B, 3, T // 2, 2, n, P, n, P).permute(0, 2, 4, 6, 3, 5, 7, 1).flatten(4)
            t = (t - t.mean(-1, keepdim=True)) / (t.var(-1, keepdim=True) + 1e-4).sqrt()
        sel = m[:, None].expand(-1, T // 2, -1, -1)
        return F.mse_loss(p[sel], t[sel])

    def param_groups(self, lr, wd):
        a, b = [], []
        for n, p in self.named_parameters():
            (b if p.ndim <= 1 or n.endswith(".bias") else a).append(p)
        return [{"params": a, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr, "weight_decay": 0.0}]


def make_model(M):
    """Model of a config's model section: Conv-Swin, the R(2+1)D-18 trunk with the same heads (model.arch: r2plus1d), or run A3 for 224 px (a3)."""
    M = dict(M)
    arch = M.pop("arch", "convswin")
    if M.pop("place_pool", True) is False:
        assert arch in ("convswin", "r2plus1d")
        m = make_model({"arch": arch, **M}); m.place_pool = False
        return m
    if arch == "dapt-s":                                             # pre-trained control only
        from .dapt import DaptS
        return DaptS(**M)
    if arch == "a3":
        from .pyramid import PyramidSwin
        return PyramidSwin(**M)
    if arch == "r2plus1d":
        from .r2plus1d import R2Plus1D
        return R2Plus1D(**M)
    return ConvSwin(**M)
