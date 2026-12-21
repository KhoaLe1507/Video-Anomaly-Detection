"""Place-guided zoom: a close-up branch on top of a frozen Conv-Swin (run A).

The Conv-Swin sees the whole frame at 8-16 px per token and its place map (learned from DoTA boxes, no detector) says where the accident
would be. For every output step the branch crops the K most likely places (non-overlapping), over the last `clip` frames that step may see
(online: frames <= 2k+1 of the window), and reads them at 1 px per position with frame differences, so that a far vehicle of ~9 px and a
1-2 px motion are not averaged away. Its features, the place of each crop and the run A summary give a correction of run A's event logit;
the last layer starts at zero, so the model starts as run A. Run A is frozen (eval mode, no gradient): only the branch is trained.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .model import CausalTime, ConvBlock, ConvSwin


def run_a(model, x):
    """ConvSwin.forward, also returning the summary h [B,steps,latent] that its event head reads."""
    f3, f4 = model.backbone(x)
    B, T = f3.shape[:2]
    z = F.gelu(model.fine(f3) + model.up(f4).repeat_interleave(2, 2).repeat_interleave(2, 3))
    place = model.place(z).flatten(2).float()
    near = torch.einsum("btn,btnc->btc", place.softmax(-1).to(z.dtype), z.flatten(2, 3))
    g = model.pool(model.squeeze(f4).flatten(0, 1).permute(0, 3, 1, 2)).flatten(1).view(B, T, -1)
    h = model.feat(torch.cat([g, near], -1))
    return model.event(h)[..., 0].float(), model.ego(h)[..., 0].float(), place, h


def pick_places(place, k, gap):
    """place logits [B,T,n*n] -> cells [B,T,k] (greedy: best cell, then the best one at Chebyshev distance >= gap from those chosen) and
    their probabilities [B,T,k]."""
    B, T, N = place.shape
    n = int(round(N ** 0.5))
    p = place.softmax(-1)
    r, c = torch.arange(N, device=place.device) // n, torch.arange(N, device=place.device) % n
    q, cells = p.clone(), []
    for _ in range(k):
        i = q.argmax(-1)
        cells.append(i)
        far = torch.maximum((r - r[i][..., None]).abs(), (c - c[i][..., None]).abs()) >= gap
        q = torch.where(far, q, torch.full_like(q, -1.0))
    cells = torch.stack(cells, -1)
    return cells, p.gather(-1, cells)


def crop_boxes(cells, n, size, crop):
    """Cell index -> box [x0,y0,x1,y1] in pixels of the model input (crop px wide, centred on the cell, kept inside the image)."""
    cy = (cells // n).float().add(0.5) * size / n
    cx = (cells % n).float().add(0.5) * size / n
    h = crop / 2
    cx, cy = cx.clamp(h, size - h), cy.clamp(h, size - h)
    return torch.stack([cx - h, cy - h, cx + h, cy + h], -1)


class ZoomNet(nn.Module):
    """[N,6,clip,Z,Z] (RGB of the frames and their difference to the frame before) -> [N,dim]. Stride 1 first, then halves three times;
    causal in time, the output is the last frame."""

    def __init__(self, widths=(24, 48, 96, 192), dim=256):
        super().__init__()
        a = widths[0]
        layers = [nn.Conv3d(6, a, (1, 3, 3), padding=(0, 1, 1), bias=False), nn.BatchNorm3d(a), nn.ReLU(), CausalTime(a, a), ConvBlock(a, 0.0)]
        for cin, cout in zip(widths[:-1], widths[1:]):
            layers += [nn.BatchNorm3d(cin), nn.ReLU(), nn.Conv3d(cin, cout, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False), ConvBlock(cout, 0.0)]
        self.net = nn.Sequential(*layers, nn.BatchNorm3d(widths[-1]), nn.ReLU())
        self.out = nn.Linear(2 * widths[-1], dim)

    def forward(self, x):
        y = self.net(x)[:, :, -1]                                    # last frame: it has seen all frames of the clip
        return self.out(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1))


class ZoomSwin(nn.Module):
    """Frozen Conv-Swin + place-guided zoom. Same interface as ConvSwin for oneshot.train: forward(x) -> event, ego, place."""

    def __init__(self, base_cfg, k=2, gap=3, clip=4, crop=40, out=40, widths=(24, 48, 96, 192), dim=256, dropout=0.3):
        super().__init__()
        self.base = ConvSwin(**base_cfg).requires_grad_(False)
        self.frames, self.size, self.steps = self.base.frames, self.base.size, self.base.steps
        self.k, self.gap, self.clip, self.crop, self.outz = k, gap, clip, crop, out
        self.zoom = ZoomNet(widths, dim)
        self.where = nn.Linear(3, dim)                               # place of the crop (x, y) and how sure the place map is
        latent = self.base.event.in_features
        self.fuse = nn.Sequential(nn.LayerNorm(latent + dim), nn.Linear(latent + dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        for m in [self.where, *self.fuse, self.zoom.out]:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.fuse[-1].weight)                         # starts as run A

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()                                             # run A stays as it is: no dropout, BatchNorm statistics unchanged
        return self

    def crops(self, x, cells):
        """x [B,3,F,S,S], cells [B,steps,k] -> [B*steps*k, 6, clip, Z, Z]. Step t sees frames <= 2t+1; frames before 0 repeat frame 0."""
        B, _, Fr, S, _ = x.shape
        T, k, c = cells.shape[1], cells.shape[2], self.clip
        box = crop_boxes(cells, self.size // 8, S, self.crop * S / self.size)                # [B,T,k,4]; place grid = size / 8
        fr = (torch.arange(T, device=x.device)[:, None] * 2 + 1 - torch.arange(c, -1, -1, device=x.device)[None]).clamp(min=0)   # [T,c+1]
        bi = torch.arange(B, device=x.device)[:, None, None, None] * Fr + fr[None, :, None, :]                               # [B,T,1,c+1]
        bi = bi.expand(B, T, k, c + 1)
        rois = torch.cat([bi.reshape(-1, 1).float(), box[:, :, :, None].expand(B, T, k, c + 1, 4).reshape(-1, 4)], 1)
        img = x.permute(0, 2, 1, 3, 4).reshape(B * Fr, 3, S, S)
        z = roi_align(img.float(), rois.float(), self.outz, 1.0, 2, True).view(B * T * k, c + 1, 3, self.outz, self.outz)
        z = torch.cat([z[:, 1:], z[:, 1:] - z[:, :-1]], 2)                                     # RGB and the change since the frame before
        return z.permute(0, 2, 1, 3, 4).contiguous()

    def forward(self, x):
        with torch.no_grad():
            s, e, place, h = run_a(self.base, x)
            cells, prob = pick_places(place, self.k, self.gap)
        B, T, k = cells.shape
        n = self.size // 8
        z = self.zoom(self.crops(x, cells)).view(B, T, k, -1)
        pos = torch.stack([(cells % n).float() / (n - 1), (cells // n).float() / (n - 1), prob * (n * n) / 10], -1)
        z = (z + self.where(pos.to(z.dtype))).amax(2)                                         # the crops in any order
        d = self.fuse(torch.cat([h.detach().to(z.dtype), z], -1))[..., 0].float()
        return s + d, e, place

    def reconstruct(self, x, ratio):
        raise RuntimeError("the zoom run trains no reconstruction: set loss.recon to 0")

    def param_groups(self, lr, wd):
        a, b = [], []
        for nme, p in self.named_parameters():
            if p.requires_grad:
                (b if p.ndim <= 1 or nme.endswith(".bias") else a).append(p)
        return [{"params": a, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr, "weight_decay": 0.0}]


def build(cfg):
    """cfg['zoom']: base (run A checkpoint, origin oneshot) and the branch settings."""
    Z = dict(cfg["zoom"])
    ck = torch.load(Z.pop("base"), map_location="cpu", weights_only=False)
    assert ck.get("origin") == "oneshot", "the base must be a Conv-Swin trained by this folder (from-scratch constraint)"
    m = ZoomSwin(ck["config"]["model"], **Z)
    m.base.load_state_dict(ck["model"])
    return m, ck
