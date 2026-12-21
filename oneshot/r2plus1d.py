"""Causal R(2+1)D-18 in place of the Conv-Swin trunk: the CNN baseline trained with run A's recipe (data, losses, augmentation, schedule).

Only the trunk differs from ConvSwin: same input (16 frames, 112 px), same outputs (8 online steps, stage 3 at 14x14, stage 4 at 7x7), same heads.
R(2+1)D-18 as Tran et al. 2018 / torchvision r2plus1d_18: (1,7,7)+(3,1,1) stem with 45 middle channels, 4 stages of 2 basic blocks
(64, 128, 256, 512), each 3x3x3 convolution factored into a spatial (1,3,3) and a temporal (3,1,1) one, with the middle width that keeps the
parameter count of the 3D convolution. Changes, all needed for the online setting or for an equal recipe:
  - every temporal convolution is causal (pads the past only);
  - time is halved once, at the entry of stage 3 (16 frames -> 8 steps, step k ends at frame 2k+1), where Conv-Swin halves it; torchvision
    halves it in stages 2, 3 and 4, which would leave 2 steps;
  - drop path on the residual branches (rate 0.2 as Conv-Swin's), so that the regularization of the recipe is the same.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ConvSwin, drop_path


class Conv2Plus1D(nn.Sequential):
    """(1,3,3) spatial conv -> BN -> ReLU -> causal (3,1,1) temporal conv. Temporal stride 2: output k sees inputs up to 2k+1."""

    def __init__(self, cin, cout, mid, s=1, t=1):
        super().__init__(nn.Conv3d(cin, mid, (1, 3, 3), stride=(1, s, s), padding=(0, 1, 1), bias=False), nn.BatchNorm3d(mid), nn.ReLU(inplace=True),
                         nn.Conv3d(mid, cout, (3, 1, 1), stride=(t, 1, 1), bias=False))
        self.t = t

    def forward(self, x):
        x = self[2](self[1](self[0](x)))
        return self[3](F.pad(x, (0, 0, 0, 0, 2 if self.t == 1 else 1, 0)))


def mid(cin, cout):
    return cin * cout * 27 // (cin * 9 + 3 * cout)


class Block(nn.Module):
    """Basic block of R(2+1)D-18 (post-activation), with drop path on the residual branch."""

    def __init__(self, cin, cout, s=1, t=1, dp=0.0):
        super().__init__()
        self.c1, self.b1 = Conv2Plus1D(cin, cout, mid(cin, cout), s, t), nn.BatchNorm3d(cout)
        self.c2, self.b2 = Conv2Plus1D(cout, cout, mid(cin, cout)), nn.BatchNorm3d(cout)     # torchvision: one middle width per block
        self.t, self.dp = t, dp
        self.down = None if s == 1 and t == 1 and cin == cout else nn.Sequential(nn.Conv3d(cin, cout, 1, stride=(1, s, s), bias=False), nn.BatchNorm3d(cout))

    def forward(self, x):
        r = x if self.down is None else self.down(x[:, :, self.t - 1::self.t])      # time halved: keep the later frame of each pair (2k+1)
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)), inplace=True)))
        return F.relu(r + drop_path(y, self.dp, self.training))


class R2Plus1D(ConvSwin):
    def __init__(self, frames=16, size=112, dims=(64, 128, 256, 512), depths=(2, 2, 2, 2), drop_path_rate=0.2, dropout=0.3, latent=256, **_):
        super().__init__(frames=frames, size=size, dims=dims, depths=(1, 1, 2, 2), heads=(8, 16), drop_path_rate=0.0, dropout=dropout, latent=latent)
        a, b, c, d = dims
        for n in ("stem", "s1", "d2", "s2", "d3", "s3", "d4", "s4", "norm"):
            delattr(self, n)
        dp = torch.linspace(0, drop_path_rate, sum(depths)).tolist()

        def stage(cin, cout, n, s, t):
            return nn.Sequential(*[Block(cin if i == 0 else cout, cout, s if i == 0 else 1, t if i == 0 else 1, dp.pop(0)) for i in range(n)])
        self.stem = nn.Sequential(nn.Conv3d(3, 45, (1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False), nn.BatchNorm3d(45), nn.ReLU(inplace=True),
                                  CausalConvT(45, a), nn.BatchNorm3d(a), nn.ReLU(inplace=True))
        self.l1, self.l2 = stage(a, a, depths[0], 1, 1), stage(a, b, depths[1], 2, 1)
        self.l3, self.l4 = stage(b, c, depths[2], 2, 2), stage(c, d, depths[3], 2, 1)
        self.norm = nn.LayerNorm(d)
        for m in list(self.stem.modules()) + list(self.l1.modules()) + list(self.l2.modules()) + list(self.l3.modules()) + list(self.l4.modules()):
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def backbone(self, x):
        """[B,3,T,S,S] -> stage 3 [B,T/2,S/8,S/8,c], stage 4 [B,T/2,S/16,S/16,d] (channels last, as ConvSwin.backbone)."""
        f3 = self.l3(self.l2(self.l1(self.stem(x))))
        f4 = self.l4(f3)
        return f3.permute(0, 2, 3, 4, 1), self.norm(f4.permute(0, 2, 3, 4, 1))


class CausalConvT(nn.Conv3d):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, (3, 1, 1), bias=False)

    def forward(self, x):
        return super().forward(F.pad(x, (0, 0, 0, 0, 2, 0)))
