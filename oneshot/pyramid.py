"""Run A3: Conv-Swin rebuilt for 224 px input. Same recipe, losses, outputs and heads as ConvSwin (model.py), random init, online.

Why: run A at 224 px (the 112 px network on a larger image) gained on small accident objects and lost on larger ones, so its AUC did not move
(docs/RUN_A3.md). There stage 4 is 14x14 and its 7x7 windows see a quarter of the frame. Here:
  112, 56, 28   convolutions, causal in time                             fine detail and small motion
  28x28         Swin, 7x7 windows                                        small objects keep several tokens
  14x14, 7x7    attention over the whole frame and all earlier steps     what the 7x7 windows of run A saw at 112 px, on a finer grid
  heads         place map and place pooling on 28x28, from all three levels; global summary from 7x7
Time is halved once, at the entry of the 28x28 Swin stage: step k sees frames 0..2k+1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .model import CausalTime, ConvBlock, ConvSwin, Merge, SwinBlock


def down(cin, cout):
    return nn.Sequential(nn.BatchNorm3d(cin), nn.ReLU(), nn.Conv3d(cin, cout, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False))


class PyramidSwin(ConvSwin):
    patch = 32                                                       # masked patches = stride of the last stage, the share of the image they had in run A
    eval_windows = 48                                                # windows at once when scoring

    def __init__(self, frames=16, size=224, dims=(32, 64, 128, 192, 256, 512), depths=(1, 2, 1, 2, 6, 2), heads=(6, 8, 16), windows=(7, 14, 7),
                 drop_path_rate=0.2, dropout=0.3, latent=256, grad_checkpoint=False):
        nn.Module.__init__(self)
        assert frames % 2 == 0 and size % 224 == 0
        self.frames, self.steps, self.size, self.ck, T = frames, frames // 2, size, grad_checkpoint, frames // 2
        a, b, c, d, e, f = dims
        dp = torch.linspace(0, drop_path_rate, sum(depths)).tolist()

        def conv(dim, n):
            return [ConvBlock(dim, dp.pop(0)) for _ in range(n)]

        def swin(dim, n, h, g, w):
            return nn.ModuleList([SwinBlock(dim, h, g, T, w=w, shift=(w // 2) * (i % 2), dp=dp.pop(0)) for i in range(n)])
        self.conv = nn.Sequential(nn.Conv3d(3, a, (1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False), nn.BatchNorm3d(a), nn.ReLU(), CausalTime(a, a),
                                  *conv(a, depths[0]), down(a, b), *conv(b, depths[1]), down(b, c), *conv(c, depths[2]))
        self.halve = nn.Sequential(nn.BatchNorm3d(c), nn.ReLU(), nn.Conv3d(c, d, (2, 1, 1), stride=(2, 1, 1), bias=False))
        g = size // 8
        self.s28 = swin(d, depths[3], heads[0], g, windows[0])
        self.m14, self.s14 = Merge(d, e, 1), swin(e, depths[4], heads[1], g // 2, windows[1])
        self.m7, self.s7 = Merge(e, f, 1), swin(f, depths[5], heads[2], g // 4, windows[2])
        self.norm = nn.LayerNorm(f)
        self.f28, self.f14, self.f7 = (nn.Sequential(nn.LayerNorm(q), nn.Linear(q, latent)) for q in (d, e, f))
        self.place, self.squeeze, self.pool = nn.Linear(latent, 1), nn.Linear(f, 64), nn.AdaptiveAvgPool2d(7)
        self.feat = nn.Sequential(nn.LayerNorm(49 * 64 + latent), nn.Linear(49 * 64 + latent, latent), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(latent, latent), nn.ReLU(), nn.Dropout(dropout))
        self.event, self.ego = nn.Linear(latent, 1), nn.Linear(latent, 1)
        self.mask_rgb, self.pixels = nn.Parameter(torch.zeros(3)), nn.Linear(f, 2 * self.patch ** 2 * 3)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def levels(self, x):
        """[B,3,T,S,S] -> [B,T/2,g,g,C] at g = S/8, S/16, S/32."""
        n = len(self.s28) + len(self.s14) + len(self.s7)
        left = (n if self.ck is True else int(self.ck)) if self.training else 0

        def run(blocks, z):
            nonlocal left
            z = z.permute(0, 2, 3, 4, 1)
            for b in blocks:
                left -= 1
                z = checkpoint(b, z, use_reentrant=False) if left >= 0 else b(z)
            return z, z.permute(0, 4, 1, 2, 3)
        a, x = run(self.s28, self.halve(self.conv(x)))
        b, x = run(self.s14, self.m14(x))
        c, _ = run(self.s7, self.m7(x))
        return a, b, self.norm(c)

    def backbone(self, x):                                           # what reconstruct() reads
        a, _, c = self.levels(x)
        return a, c

    def forward(self, x):
        """-> event logits [B,steps], ego logits [B,steps], place logits [B,steps,cells of S/8]."""
        a, b, c = self.levels(x)
        B, T = a.shape[:2]

        def up(t, n):
            return t.repeat_interleave(n, 2).repeat_interleave(n, 3)
        z = F.gelu(self.f28(a) + up(self.f14(b), 2) + up(self.f7(c), 4))
        place = self.place(z).flatten(2).float()
        near = torch.einsum("btn,btnc->btc", place.softmax(-1).to(z.dtype), z.flatten(2, 3))
        g = self.pool(self.squeeze(c).flatten(0, 1).permute(0, 3, 1, 2)).flatten(1).view(B, T, -1)
        h = self.feat(torch.cat([g, near], -1))
        return self.event(h)[..., 0].float(), self.ego(h)[..., 0].float(), place
