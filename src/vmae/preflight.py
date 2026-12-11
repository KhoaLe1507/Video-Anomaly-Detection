"""TASK2 Phase 0 preflight.

  python -m src.vmae.preflight --mode checks            # params, shapes, masking, patchify, tiny-batch overfit, recon image
  python -m src.vmae.preflight --mode bench             # per-config GPU throughput (MAE + fine-tune), synthetic input, 1 GPU
  python -m src.vmae.preflight --mode loader            # real cache dataloader throughput (clips/s)
  python -m src.vmae.preflight --mode jpeg              # on-the-fly 224^2 JPEG decode throughput (Gate B feasibility)
Results are appended to outputs/videomae_s_mae/reports/preflight.json.
"""
import argparse, json, os, time
import numpy as np
import torch

from ..data import load_index, make_splits
from .data_mae import ClipDataset, gpu_clip_transform
from .models import VideoMAE, VideoViTClassifier, count_params, tube_mask

OUT = "outputs/videomae_s_mae"
CACHE = "data/DoTA/cache_128"
OFFICIAL = "data/DoTA/dataset"


def record(key, val):
    os.makedirs(f"{OUT}/reports", exist_ok=True)
    p = f"{OUT}/reports/preflight.json"
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[key] = val
    json.dump(d, open(p, "w"), indent=1)
    print(json.dumps({key: val}, indent=1))


def splits():
    return make_splits(load_index(CACHE), OFFICIAL, 0.10, 42)


def checks():
    torch.manual_seed(0)
    dev = "cuda"
    res = {}
    for arch, img, patch in [("vit_s", 112, 16), ("vit_s", 112, 8), ("vit_s", 224, 16), ("vit_b", 112, 16)]:
        m = VideoMAE(arch, img, patch); c = VideoViTClassifier(arch, img, patch)
        res[f"{arch}_{img}_p{patch}"] = {"tokens": m.encoder.patch_embed.n, "mae_total_M": round(count_params(m) / 1e6, 3),
                                          "encoder_M": round(count_params(m.encoder) / 1e6, 3),
                                          "classifier_M": round(count_params(c) / 1e6, 3)}
    record("param_counts", res)

    # split must equal the TASK.md run's split
    sp = splits()
    prev = {k: [l.strip() for l in open(f"outputs/r2plus1d_scratch/splits/{k}_videos.txt") if l.strip()] for k in ["train", "val", "test"]}
    same = {k: sp[k] == prev[k] for k in prev}
    assert all(same.values()), same
    record("split_check", {k: len(v) for k, v in sp.items()} | {"identical_to_r2plus1d_run": True})

    # masking: tube structure + ratio
    g = (8, 7, 7)
    mk = tube_mask(4, g, 0.9, dev)
    sp_m = mk.view(4, 8, 49)
    assert (sp_m == sp_m[:, :1]).all(), "tube mask must be identical across time"
    ratio = mk.float().mean().item()

    # patchify order matches PatchEmbed order: a clip whose value encodes token id must map to that token
    m = VideoMAE("vit_s", 112, 16).to(dev)
    x = torch.zeros(1, 3, 16, 112, 112, device=dev)
    for ti in range(8):
        for hi in range(7):
            for wi in range(7):
                x[0, :, ti * 2:(ti + 1) * 2, hi * 16:(hi + 1) * 16, wi * 16:(wi + 1) * 16] = ti * 49 + hi * 7 + wi
    pt = m.patchify(x)[0]
    assert torch.equal(pt.mean(1), torch.arange(392, device=dev, dtype=pt.dtype)), "patchify order mismatch"

    # real clips through the GPU transform
    ds = ClipDataset(sp["train"][:8], CACHE, fixed_seed=0)
    raw = torch.stack([ds[i][0] for i in range(8)]).to(dev)
    clip = gpu_clip_transform(raw, 112, train=True)
    assert clip.shape == (8, 3, 16, 112, 112) and torch.isfinite(clip).all()

    # tiny-batch overfit: loss on the same 8 clips + fixed mask must drop substantially
    clip = gpu_clip_transform(raw, 112, train=False)
    mask = tube_mask(8, g, 0.9, dev, torch.Generator(dev).manual_seed(0))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95))
    losses = []
    for it in range(300):
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = m(clip, mask)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
    record("checks", {"mask_ratio": round(ratio, 4), "mask_tube_ok": True, "patchify_order_ok": True,
                      "overfit_loss_first": round(losses[0], 4), "overfit_loss_last": round(losses[-1], 4),
                      "overfit_ok": losses[-1] < 0.5 * losses[0]})
    save_recon(m, clip[:4], mask[:4], f"{OUT}/plots/preflight_recon_overfit.png")


@torch.no_grad()
def unnormalize_recon(m, clip, mask, pred):
    """Rebuild pixel clip from normalized-pixel predictions using the visible patch statistics of the target."""
    B = clip.shape[0]
    tgt = m.patchify(clip.float())                              # B,N,D (normalized-image space)
    t = tgt.view(B, tgt.shape[1], -1, 3)
    mu, sd = t.mean(-2, keepdim=True), t.var(-2, unbiased=True, keepdim=True).sqrt() + 1e-6
    full = t.clone()                                            # B,N,P,3
    pr = pred.float().view(B, -1, full.shape[2], 3)             # B,n_mask,P,3 (normalized per tubelet/channel)
    den = pr * sd[mask].view(B, -1, 1, 3) + mu[mask].view(B, -1, 1, 3)
    full[mask] = den.reshape(-1, full.shape[2], 3)
    return full.view_as(tgt), tgt


def unpatchify(m, tok, T=16, H=112, W=112):
    B = tok.shape[0]; p, u = m.patch, m.tubelet
    x = tok.view(B, T // u, H // p, W // p, u, p, p, 3).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, 3, T, H, W)


@torch.no_grad()
def save_recon(m, clip, mask, path, frames=(0, 7, 15)):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from .data_mae import MEAN, STD
    m.eval()
    with torch.autocast("cuda", torch.bfloat16):
        _, pred = m(clip, mask)
    m.train()
    full, tgt = unnormalize_recon(m, clip, mask, pred)
    T, H = clip.shape[2], clip.shape[3]
    rec = unpatchify(m, full, T, H, H); orig = unpatchify(m, tgt, T, H, H)
    masked = orig.clone(); mtok = torch.zeros_like(tgt); mtok[mask] = 1
    mvis = unpatchify(m, mtok, T, H, H)[:, :1] > 0
    masked = torch.where(mvis, torch.full_like(masked, -2.0), masked)
    to_img = lambda v: (v * STD.to(v.device).view(3, 1, 1) + MEAN.to(v.device).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    B = clip.shape[0]
    fig, ax = plt.subplots(B * 3, len(frames), figsize=(2 * len(frames), 6 * B))
    for b in range(B):
        for j, f in enumerate(frames):
            for r, (src, name) in enumerate([(orig, "original"), (masked, "masked"), (rec, "reconstruction")]):
                a = ax[b * 3 + r, j]; a.imshow(to_img(src[b, :, f])); a.set_xticks([]); a.set_yticks([])
                if j == 0:
                    a.set_ylabel(f"clip{b} {name}", fontsize=7)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def bench(steps=30, warm=10):
    dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    res = {}
    for arch, img, patch, b_mae, b_ft in [("vit_s", 112, 16, 128, 64), ("vit_s", 112, 8, 64, 16),
                                         ("vit_s", 224, 16, 64, 16), ("vit_b", 112, 16, 64, 32)]:
        key = f"{arch}_{img}_p{patch}"; r = {}
        for kind, B in [("mae", b_mae), ("finetune", b_ft)]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            if kind == "mae":
                m = VideoMAE(arch, img, patch).to(dev); g = m.encoder.patch_embed.grid
            else:
                m = VideoViTClassifier(arch, img, patch).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            x = torch.randn(B, 3, 16, img, img, device=dev)
            y = torch.randint(0, 2, (B,), device=dev)
            try:
                for it in range(warm + steps):
                    if it == warm:
                        torch.cuda.synchronize(); t0 = time.time()
                    with torch.autocast("cuda", torch.bfloat16):
                        if kind == "mae":
                            loss, _ = m(x, tube_mask(B, g, 0.9, dev))
                        else:
                            loss = torch.nn.functional.cross_entropy(m(x).float(), y)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                torch.cuda.synchronize()
                r[kind] = {"batch": B, "clips_per_s_1gpu": round(B * steps / (time.time() - t0), 1),
                           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            except torch.OutOfMemoryError:
                r[kind] = {"batch": B, "oom": True}
            del m, opt, x
        res[key] = r
        print(key, r, flush=True)
    record("gpu_bench_synthetic_1gpu", res)


def loader(workers=10, batch=128, n_batches=60):
    sp = splits()
    ds = ClipDataset(sp["train"], CACHE)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4)
    dev = "cuda"; t0 = None; n = 0; it = 0
    while it < n_batches:
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            _ = gpu_clip_transform(x, 112, train=True)
            it += 1
            if it == 10:
                torch.cuda.synchronize(); t0 = time.time(); n = 0
            elif it > 10:
                n += x.shape[0]
            if it >= n_batches:
                break
    torch.cuda.synchronize()
    record(f"loader_cache128_w{workers}", {"clips_per_s": round(n / (time.time() - t0), 1), "batch": batch, "workers": workers})


def jpeg(n_clips=48, workers=16):
    """Decode 16 original 1280x720 JPEGs per clip, resize to 224 (CPU workers, PIL draft mode = fast DCT downscale)."""
    from PIL import Image
    sp = splits()
    fr = "data/DoTA/dota/frames"

    class J(torch.utils.data.Dataset):
        def __len__(self):
            return n_clips

        def __getitem__(self, k):
            v = sp["train"][k * 37 % len(sp["train"])]
            files = sorted(os.listdir(f"{fr}/{v}/images"))[:16]
            out = []
            for f in files:
                im = Image.open(f"{fr}/{v}/images/{f}"); im.draft("RGB", (448, 252))
                out.append(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR)))
            return torch.from_numpy(np.stack(out))

    dl = torch.utils.data.DataLoader(J(), batch_size=8, num_workers=workers)
    next(iter(dl))
    t0 = time.time(); n = 0
    for x in dl:
        n += x.shape[0]
    record(f"jpeg224_cpu_w{workers}", {"clips_per_s": round(n / (time.time() - t0), 1),
                                        "note": "cold-ish page cache; 16 frames/clip, PIL draft + resize"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    {"checks": checks, "bench": bench, "loader": lambda: loader(a.workers), "jpeg": lambda: jpeg(workers=a.workers)}[a.mode]()
