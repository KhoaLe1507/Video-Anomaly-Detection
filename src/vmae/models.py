"""VideoMAE ViT (encoder for fine-tuning, encoder+decoder for MAE pretraining). Random init only.

Architecture follows VideoMAE / Simple-TAD (`modeling_pretrain.py`, `modeling_finetune.py`):
tubelet Conv3d patch embedding, fixed sin-cos positional table, pre-norm transformer blocks (qkv bias,
LayerNorm eps 1e-6), mean pooling + fc_norm head; MAE decoder of `dec_depth` blocks predicting normalized pixels
of masked tubelets. No pretrained weights are ever loaded here.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {  # encoder dims; decoder dims follow VideoMAE (S: 192/3 heads, B: 384/6 heads)
    "vit_s": dict(dim=384, depth=12, heads=6, dec_dim=192, dec_heads=3),
    "vit_b": dict(dim=768, depth=12, heads=12, dec_dim=384, dec_heads=6),
}


def sincos_table(n_pos, dim):
    """VideoMAE get_sinusoid_encoding_table: [1, n_pos, dim], not learned."""
    pos = np.arange(n_pos)[:, None]
    j = np.arange(dim)[None, :]
    angle = pos / np.power(10000, 2 * (j // 2) / dim)
    tab = np.zeros((n_pos, dim), np.float32)
    tab[:, 0::2] = np.sin(angle[:, 0::2]); tab[:, 1::2] = np.cos(angle[:, 1::2])
    return torch.from_numpy(tab)[None]


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__(); self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)          # flash / mem-efficient kernel
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6); self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.norm1(x)))
        return x + self.dp(self.mlp(self.norm2(x)))


def _init_weights(m):  # VideoMAE: xavier_uniform for Linear, LN = (1, 0)
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight); nn.init.zeros_(m.bias)


class PatchEmbed(nn.Module):
    def __init__(self, img=112, patch=16, frames=16, tubelet=2, dim=384):
        super().__init__()
        self.grid = (frames // tubelet, img // patch, img // patch)
        self.n = self.grid[0] * self.grid[1] * self.grid[2]
        self.proj = nn.Conv3d(3, dim, kernel_size=(tubelet, patch, patch), stride=(tubelet, patch, patch))

    def forward(self, x):                     # x: [B,3,T,H,W]
        return self.proj(x).flatten(2).transpose(1, 2)   # [B,N,dim]


class Encoder(nn.Module):
    def __init__(self, arch="vit_s", img=112, patch=16, frames=16, tubelet=2, drop_path=0.0):
        super().__init__()
        c = CONFIGS[arch]; self.dim = c["dim"]
        self.patch_embed = PatchEmbed(img, patch, frames, tubelet, c["dim"])
        self.register_buffer("pos", sincos_table(self.patch_embed.n, c["dim"]), persistent=False)
        dpr = [x.item() for x in torch.linspace(0, drop_path, c["depth"])]
        self.blocks = nn.ModuleList([Block(c["dim"], c["heads"], drop_path=d) for d in dpr])
        self.apply(_init_weights)

    def forward_tokens(self, x, visible=None):
        """visible: bool [B,N] (True = kept) or None. Returns tokens before the final norm."""
        t = self.patch_embed(x) + self.pos.to(x.dtype)
        if visible is not None:
            B, N, C = t.shape
            t = t[visible].view(B, -1, C)
        for b in self.blocks:
            t = b(t)
        return t


class VideoMAE(nn.Module):
    """MAE pretraining model: encoder on visible tubelets, decoder reconstructs masked ones."""

    def __init__(self, arch="vit_s", img=112, patch=16, frames=16, tubelet=2, dec_depth=4, norm_pix=True):
        super().__init__()
        c = CONFIGS[arch]
        self.encoder = Encoder(arch, img, patch, frames, tubelet)
        self.enc_norm = nn.LayerNorm(c["dim"], eps=1e-6)
        self.enc_to_dec = nn.Linear(c["dim"], c["dec_dim"], bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, c["dec_dim"]))
        self.register_buffer("dec_pos", sincos_table(self.encoder.patch_embed.n, c["dec_dim"]), persistent=False)
        self.dec_blocks = nn.ModuleList([Block(c["dec_dim"], c["dec_heads"]) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(c["dec_dim"], eps=1e-6)
        self.patch, self.tubelet, self.norm_pix = patch, tubelet, norm_pix
        self.dec_head = nn.Linear(c["dec_dim"], 3 * tubelet * patch * patch)
        for m in [self.enc_norm, self.enc_to_dec, self.dec_blocks, self.dec_norm, self.dec_head]:
            m.apply(_init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, x):
        """[B,3,T,H,W] -> [B,N, tubelet*p*p*3] in (t, h, w) token order matching PatchEmbed."""
        B, C, T, H, W = x.shape; p, u = self.patch, self.tubelet
        x = x.view(B, C, T // u, u, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)          # B, T', H', W', u, p, p, C
        return x.reshape(B, (T // u) * (H // p) * (W // p), u * p * p * C)

    def target(self, x):
        tgt = self.patchify(x.float())
        if self.norm_pix:                               # VideoMAE normlize_target: per-tubelet, per-channel
            B, N, D = tgt.shape
            t = tgt.view(B, N, -1, 3)
            t = (t - t.mean(dim=-2, keepdim=True)) / (t.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
            tgt = t.view(B, N, D)
        return tgt

    def forward(self, x, mask):
        """x: normalized clip [B,3,T,H,W]; mask: bool [B,N] (True = masked). Returns (loss, pred_masked)."""
        B, N = mask.shape
        vis = self.enc_norm(self.encoder.forward_tokens(x, ~mask))
        vis = self.enc_to_dec(vis)
        D = vis.shape[-1]
        pos = self.dec_pos.to(vis.dtype).expand(B, -1, -1)
        # decoder input: visible tokens first, then mask tokens (VideoMAE ordering), each with its own pos-emb
        full = torch.cat([vis + pos[~mask].view(B, -1, D),
                          self.mask_token.to(vis.dtype) + pos[mask].view(B, -1, D)], dim=1)
        for b in self.dec_blocks:
            full = b(full)
        n_mask = int(mask[0].sum())
        pred = self.dec_head(self.dec_norm(full[:, -n_mask:]))          # [B, n_mask, D_pix]
        tgt = self.target(x)[mask].view(B, n_mask, -1)
        loss = F.mse_loss(pred.float(), tgt)
        return loss, pred


class VideoViTClassifier(nn.Module):
    """Fine-tuning model: full-token encoder, mean pooling + fc_norm + linear head (Simple-TAD 'fc_norm')."""

    def __init__(self, arch="vit_s", img=112, patch=16, frames=16, tubelet=2, num_classes=2, drop_path=0.2,
                 head_drop=0.0, init_scale=0.001):
        super().__init__()
        self.encoder = Encoder(arch, img, patch, frames, tubelet, drop_path)
        self.fc_norm = nn.LayerNorm(self.encoder.dim, eps=1e-6)
        self.head_drop = nn.Dropout(head_drop)
        self.head = nn.Linear(self.encoder.dim, num_classes)
        _init_weights(self.fc_norm)
        nn.init.trunc_normal_(self.head.weight, std=0.02); nn.init.zeros_(self.head.bias)
        self.head.weight.data.mul_(init_scale); self.head.bias.data.mul_(init_scale)

    def forward(self, x):
        t = self.encoder.forward_tokens(x)
        return self.head(self.head_drop(self.fc_norm(t.mean(1))))


def tube_mask(batch, grid, ratio, device, generator=None):
    """VideoMAE tube masking: the same spatial mask for every temporal slot. True = masked."""
    T, H, W = grid
    n_sp = H * W; n_mask = int(round(n_sp * ratio))
    noise = torch.rand(batch, n_sp, device=device, generator=generator)
    idx = noise.argsort(dim=1)[:, :n_mask]
    sp = torch.zeros(batch, n_sp, dtype=torch.bool, device=device)
    sp.scatter_(1, idx, True)
    return sp[:, None, :].expand(batch, T, n_sp).reshape(batch, T * n_sp)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
