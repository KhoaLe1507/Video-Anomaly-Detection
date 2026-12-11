"""Paper-oriented visualizations for MAE pretraining. Every figure also stores its raw arrays (.npz) so it can be
re-rendered later with publication styling without re-running the model."""
import os
import numpy as np
import torch

from .data_mae import MEAN, STD


def _to_uint8(v):  # normalized [3,H,W] -> uint8 [H,W,3]
    x = (v.float() * STD.to(v.device).view(3, 1, 1) + MEAN.to(v.device).view(3, 1, 1)).clamp(0, 1)
    return (x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def unpatchify(model, tok, T, H, W):
    B = tok.shape[0]; p, u = model.patch, model.tubelet
    x = tok.reshape(B, T // u, H // p, W // p, u, p, p, 3).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, 3, T, H, W)


@torch.no_grad()
def reconstruct(model, clip, mask):
    """Returns (original, masked-view, reconstruction) as normalized-image tensors [B,3,T,H,W].
    Masked tubelets are de-normalized with the per-tubelet statistics of the target (as in VideoMAE visualizations)."""
    was = model.training; model.eval()
    with torch.autocast("cuda", torch.bfloat16):
        _, pred = model(clip, mask)
    model.train(was)
    B, _, T, H, W = clip.shape
    tgt = model.patchify(clip.float())
    t = tgt.view(B, tgt.shape[1], -1, 3)
    mu, sd = t.mean(-2, keepdim=True), t.var(-2, unbiased=True, keepdim=True).sqrt() + 1e-6
    full = t.clone()
    pr = pred.float().view(B, -1, t.shape[2], 3)
    full[mask] = (pr * sd[mask].view(B, -1, 1, 3) + mu[mask].view(B, -1, 1, 3)).reshape(-1, t.shape[2], 3)
    rec = unpatchify(model, full.view_as(tgt), T, H, W)
    mtok = torch.zeros_like(tgt); mtok[mask] = 1
    mvis = unpatchify(model, mtok, T, H, W)[:, :1] > 0
    masked = torch.where(mvis, torch.full_like(clip, -3.0), clip.float())
    return clip.float(), masked, rec


def save_recon_grid(model, clip, mask, path, title="", frames=(0, 5, 10, 15)):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    orig, masked, rec = reconstruct(model, clip, mask)
    B = clip.shape[0]
    arr = {k: np.stack([[_to_uint8(v[b, :, f]) for f in frames] for b in range(B)]) for k, v in
           [("original", orig), ("masked", masked), ("reconstruction", rec)]}
    np.savez_compressed(path.replace(".png", ".npz"), frames=np.array(frames), **arr)
    fig, ax = plt.subplots(B * 3, len(frames), figsize=(1.6 * len(frames), 1.6 * 3 * B))
    for b in range(B):
        for r, k in enumerate(["original", "masked", "reconstruction"]):
            for j, f in enumerate(frames):
                a = ax[b * 3 + r, j]; a.imshow(arr[k][b, j]); a.set_xticks([]); a.set_yticks([])
                if b == 0 and r == 0:
                    a.set_title(f"frame {f}", fontsize=7)
                if j == 0:
                    a.set_ylabel(f"#{b} {k[:5]}", fontsize=6)
    fig.suptitle(title, fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


@torch.no_grad()
def save_pca_maps(model, clip, path, title="", slots=(0, 3, 7)):
    """PCA (3 components -> RGB) of encoder patch features on UNMASKED clips; fit jointly over all shown clips."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    was = model.training; model.eval()
    enc = model.encoder
    with torch.autocast("cuda", torch.bfloat16):
        tok = model.enc_norm(enc.forward_tokens(clip)).float()       # B,N,C
    model.train(was)
    B, N, C = tok.shape; Tg, Hg, Wg = enc.patch_embed.grid
    X = tok.reshape(-1, C); X = X - X.mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(X, q=3, center=False)
    P = X @ V[:, :3]
    lo, hi = P.quantile(0.01, dim=0), P.quantile(0.99, dim=0)
    P = ((P - lo) / (hi - lo + 1e-6)).clamp(0, 1).view(B, Tg, Hg, Wg, 3).cpu().numpy()
    expl = (S[:3] ** 2 / (X.pow(2).sum())).cpu().numpy()
    u = clip.shape[2] // Tg
    imgs = np.stack([[_to_uint8(clip[b, :, s * u]) for s in slots] for b in range(B)])
    np.savez_compressed(path.replace(".png", ".npz"), pca=P, frames=imgs, slots=np.array(slots), explained=expl)
    fig, ax = plt.subplots(B, 2 * len(slots), figsize=(1.5 * 2 * len(slots), 1.5 * B))
    ax = np.atleast_2d(ax)
    for b in range(B):
        for j, s in enumerate(slots):
            ax[b, 2 * j].imshow(imgs[b, j]); ax[b, 2 * j + 1].imshow(P[b, s], interpolation="nearest")
            for a in (ax[b, 2 * j], ax[b, 2 * j + 1]):
                a.set_xticks([]); a.set_yticks([])
            if b == 0:
                ax[b, 2 * j].set_title(f"t-slot {s}", fontsize=7); ax[b, 2 * j + 1].set_title("PCA", fontsize=7)
    fig.suptitle(f"{title}  (expl. var {expl.sum():.2f})", fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_mae_curves(plot_dir, steps_csv, eval_csv, gpu_csv=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, pandas as pd
    os.makedirs(plot_dir, exist_ok=True)

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, name), dpi=130); plt.close(fig)
    try:
        s = pd.read_csv(steps_csv)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(s["epoch"], s["train_loss"], lw=.6, alpha=.4, label="train (per log step)")
        ax.plot(s["epoch"], s["train_loss"].rolling(20, min_periods=1).mean(), lw=1.4, label="train (smoothed)")
        try:
            e = pd.read_csv(eval_csv)
            ax.plot(e["epoch"], e["train_fixed_loss"], "o-", ms=3, label="train clips (fixed, eval)")
            ax.plot(e["epoch"], e["val_loss"], "o-", ms=3, label="held-out val clips (eval)")
        except Exception:
            pass
        ax.set_xlabel("MAE epoch"); ax.set_ylabel("masked reconstruction MSE (norm. pixels)"); ax.set_title("MAE reconstruction loss")
        ax.grid(alpha=.3); ax.legend(fontsize=7); save(fig, "mae_loss.png")
        fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(s["epoch"], s["lr"]); ax.set_xlabel("MAE epoch"); ax.set_ylabel("lr")
        ax.set_title("Learning-rate schedule"); ax.grid(alpha=.3); save(fig, "mae_lr.png")
        fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(s["elapsed_h"], s["clips_per_s"]); ax.set_xlabel("elapsed (h)")
        ax.set_ylabel("clips/s (global)"); ax.set_title("MAE throughput"); ax.grid(alpha=.3); save(fig, "mae_throughput.png")
        fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(s["epoch"], s["grad_norm"], lw=.6); ax.set_yscale("log")
        ax.set_xlabel("MAE epoch"); ax.set_title("Gradient norm (pre-clip)"); ax.grid(alpha=.3); save(fig, "mae_grad_norm.png")
    except Exception:
        pass
    try:
        e = pd.read_csv(eval_csv)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(e["epoch"], e["val_loss_normal_clips"], "o-", ms=3, label="val clips before accident (normal)")
        ax.plot(e["epoch"], e["val_loss_accident_clips"], "o-", ms=3, label="val clips starting at accident onset")
        ax.set_xlabel("MAE epoch"); ax.set_ylabel("masked reconstruction MSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax.set_title("Reconstruction error: normal vs accident clips (analysis only)"); save(fig, "mae_loss_normal_vs_accident.png")
        cols = [c for c in e.columns if c.startswith("val_loss_mask")]
        if cols:
            fig, ax = plt.subplots(figsize=(6, 4))
            for c in cols:
                ax.plot(e["epoch"], e[c], "o-", ms=3, label=f"eval mask ratio {c.split('mask')[1]}")
            ax.set_xlabel("MAE epoch"); ax.set_ylabel("val masked MSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
            ax.set_title("Val reconstruction vs evaluation mask ratio"); save(fig, "mae_loss_vs_mask_ratio.png")
    except Exception:
        pass
    if gpu_csv:
        try:
            g = pd.read_csv(gpu_csv)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for gid, gg in g.groupby("gpu"):
                ax.plot(gg["elapsed_s"] / 3600, gg["mem_used_mib"] / 1024, label=f"GPU{gid}")
            ax.set_xlabel("elapsed (h)"); ax.set_ylabel("GiB (nvidia-smi)"); ax.set_title("GPU memory"); ax.legend(); ax.grid(alpha=.3)
            save(fig, "mae_gpu_memory.png")
        except Exception:
            pass
