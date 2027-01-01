"""CONTROL EXPERIMENT ONLY (config key control_init: dapt-s), allowed by the user on 2027-01-01: does this project's training recipe also help a
pre-trained network? ViT-S of Simple-TAD (VideoMAE on Kinetics-400, then masked pre-training on BDD100K + CAP-DATA videos), before any accident label.
The project's own models are trained from random weights and never load these; checkpoints of such runs carry another origin (train.py).

Same 12 blocks, patches (2 frames x 16 x 16) and positions as the released weights, every encoder tensor is loaded. Changed for the recipe:
  - a token attends to its own and earlier steps only, so the 16 frames give 8 online predictions, as all our models do;
  - our heads (place, event, ego, pixels) on the 14x14 tokens: block 8 in the role of stage 3, the last block in the role of stage 4.
Not to be forgotten when the result is read: CAP-DATA holds copies of some DoTA videos, and whether their unlabelled pre-training removed them is not known.
"""
import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.data import MEAN, STD
from .model import ConvSwin, drop_path

URL = "https://huggingface.co/tue-mps/simple-tad/resolve/main/models/DAPT/simpletad_dapt_videomae-s_ep12.pth"
FILE = "third_party/ext_simple-tad/weights/simpletad_dapt_videomae-s_ep12.pth"


def positions(n, d):
    """Fixed sine-cosine table of VideoMAE [1,n,d]."""
    a = torch.arange(n, dtype=torch.float64)[:, None] / 10000 ** (2 * (torch.arange(d) // 2).double() / d)
    return torch.where(torch.arange(d) % 2 == 0, a.sin(), a.cos()).float()[None]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.proj = heads, nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d)
        self.q_bias, self.v_bias = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))

    def forward(self, x, see):
        B, N, C = x.shape
        q, k, v = F.linear(x, self.qkv.weight, torch.cat([self.q_bias, torch.zeros_like(self.v_bias), self.v_bias])).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=see).transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, d, heads, dp):
        super().__init__()
        self.norm1, self.norm2, self.attn, self.dp = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6), Attention(d, heads), dp
        self.mlp = nn.Sequential()
        self.mlp.fc1, self.mlp.act, self.mlp.fc2 = nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)

    def forward(self, x, see):
        x = x + drop_path(self.attn(self.norm1(x), see), self.dp, self.training)
        return x + drop_path(self.mlp(self.norm2(x)), self.dp, self.training)


class DaptS(ConvSwin):
    causal = True                                                    # False only in the test that compares with the authors' network

    def __init__(self, frames=16, size=224, drop_path_rate=0.2, dropout=0.3, latent=256, layer_decay=0.6, grad_checkpoint=False, **_):
        d, depth, self_mid = 384, 12, 8
        super().__init__(frames=frames, size=size, dims=(16, 16, d, d), depths=(0, 0, 0, 0), heads=(6, 6), drop_path_rate=0.0, dropout=dropout, latent=latent, grad_checkpoint=grad_checkpoint)
        for n in ("stem", "s1", "d2", "s2", "d3", "s3", "d4", "s4"):
            delattr(self, n)
        self.mid, self.decay, self.grid = self_mid, layer_decay, size // 16
        self.patch_embed = nn.Module(); self.patch_embed.proj = nn.Conv3d(3, d, (2, 16, 16), stride=(2, 16, 16))
        self.blocks = nn.ModuleList([Block(d, 6, p) for p in torch.linspace(0, drop_path_rate, depth).tolist()])
        self.norm = nn.LayerNorm(d, eps=1e-6)
        n = self.grid ** 2; t = torch.arange(self.steps).repeat_interleave(n)
        self.register_buffer("pos", positions(self.steps * n, d), persistent=False)
        self.register_buffer("see", t[:, None] >= t[None], persistent=False)
        m, s = (torch.tensor(v).view(3, 1, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        self.register_buffer("gain", STD / s, persistent=False); self.register_buffer("shift", (MEAN - m) / s, persistent=False)      # our normalization -> theirs

    def backbone(self, x):
        """[B,3,T,S,S] -> tokens after block 8 and after the last block, both [B,T/2,S/16,S/16,384]."""
        x = self.patch_embed.proj(x * self.gain + self.shift).flatten(2).transpose(1, 2)
        x, see, back = x + self.pos.to(x.dtype), self.see if self.causal else None, self.training and self.ck
        for i, b in enumerate(self.blocks):
            x = checkpoint(b, x, see, use_reentrant=False) if back else b(x, see)
            if i + 1 == self.mid:
                f3 = x
        return tuple(v.reshape(len(x), self.steps, self.grid, self.grid, -1) for v in (f3, self.norm(x)))

    def fuse(self, f3, f4):
        return F.gelu(self.fine(f3) + self.up(f4))                   # the same grid already

    def param_groups(self, lr, wd):
        """Layer-wise learning rates as in the authors' fine-tuning: rate x decay^(layers above). The heads get the full rate."""
        g = {}
        for n, p in self.named_parameters():
            k = 0 if n.startswith("patch_embed") else int(n.split(".")[1]) + 1 if n.startswith("blocks.") else len(self.blocks) + 1
            g.setdefault((-k, p.ndim <= 1 or n.endswith("bias")), []).append(p)
        return [{"params": v, "scale": (s := self.decay ** (len(self.blocks) + 1 + k)), "lr": lr * s, "weight_decay": 0.0 if b else wd} for (k, b), v in sorted(g.items(), key=lambda q: q[0])]


def load_dapt(model, path=FILE):
    """Every encoder tensor into the model, in place. -> number of tensors copied."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True); urllib.request.urlretrieve(URL, path + ".tmp"); os.replace(path + ".tmp", path)
    new = {k[8:]: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if k.startswith("encoder.")}
    trunk = {k for k in model.state_dict() if k.startswith(("patch_embed.", "blocks.", "norm."))}
    assert set(new) == trunk, sorted(set(new) ^ trunk)[:6]
    model.load_state_dict(new, strict=False)
    return len(new)
