"""Train / evaluate MOVAD-Scratch. Run from the repository root.

  python -m movad_scratch.train --config movad_scratch/configs/1_hybrid.yaml [--set train.batch_size=16 ...] [--resume]
  python -m movad_scratch.train --config ... --bench            speed, GPU memory and hours per epoch; saves nothing
  python -m movad_scratch.train --config ... --eval val|test    best checkpoint of that run
The test split is scored only by --eval test.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data import gpu_normalize, load_index
from src.stream.metrics import auc
from src.utils import CSVLog, GPUMonitor, atomic_json, atomic_torch_save, environment_info, setup_logger
from .data import Sequences, WholeVideos, class_weights
from .metrics import evaluate, load_meta
from .model import MOVADScratch

ORIGIN = "movad_scratch"
KEYS = ["auc_movad", "pm_auc", "auc_all", "auc_t15", "auc_movad_ego", "auc_movad_nonego", "ap_movad", "loss"]


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def merge(a, b):
    for k, v in b.items():
        a[k] = merge(a.get(k) or {}, v) if isinstance(v, dict) else v
    return a


def load_config(path, overrides=()):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    if "base" in cfg:
        cfg = merge(load_config(os.path.join(os.path.dirname(path), cfg.pop("base"))), cfg)
    for kv in overrides:
        k, v = kv.split("=", 1)
        *ks, last = k.split(".")
        d = cfg
        for q in ks:
            d = d[q]
        assert last in d, f"unknown config key {k}"
        d[last] = yaml.safe_load(v)
    return cfg


def read_splits(d):
    s = {k: open(os.path.join(d, f"{k}_videos.txt")).read().split() for k in ("train", "val", "test")}
    assert not set(s["train"]) & (set(s["val"]) | set(s["test"])) and not set(s["val"]) & set(s["test"]), "splits overlap"
    return s


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("origin") == ORIGIN, "only checkpoints trained by this folder may be loaded (from-scratch constraint)"
    return ck


def init_from(model, path):
    """Continue from an earlier step. Only the LSTM may be new or dropped; everything else must match.
    A memory (model.mem) is always new; the frame classifier beside it must come from the checkpoint."""
    r = model.load_state_dict(load_checkpoint(path)["model"], strict=False)
    bad = [k for k in r.missing_keys + r.unexpected_keys if not k.startswith(("rnn.", "mem."))]
    assert not bad, f"checkpoint does not fit the model: {bad[:5]}"
    return r.missing_keys


def sequence_loss(logits, y, w):
    """Weighted cross-entropy on the logits. (MOVAD's code applies softmax first, so its CE receives probabilities.)"""
    B, L, _ = logits.shape
    c = y.clamp(min=0)
    ce = F.cross_entropy(logits.flatten(0, 1), c.flatten(), reduction="none").view(B, L)
    cw = w[torch.arange(L, device=y.device).expand(B, L), c] * (y >= 0)
    return (ce * cw).sum() / cw.sum()


@torch.no_grad()
def score_videos(model, ds, device, amp, workers=0, chunk=64):
    """One view, whole video, LSTM state carried from the first to the last frame.

    Without start padding the first nf-1 frames have no window: they get score 0 (MOVAD does not score them; auc_movad and pm_auc skip them)."""
    was, nf, rows = model.training, model.nf, []
    model.eval()
    for x, i in DataLoader(ds, batch_size=1, num_workers=workers, pin_memory=amp):
        n = x.shape[2] - nf + 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            f = [model.short_term(gpu_normalize(x[:, :, a:min(n, a + chunk) + nf - 1].to(device))) for a in range(0, n, chunk)]
            lg = {"anomaly_score": model.long_term(tuple(torch.cat(z, 1) for z in zip(*f)) if model.mem is not None else torch.cat(f, 1))[0]}
            if model.mem is not None:
                lg["frame_score"] = model.frame_logits                # the frame classifier alone: what does the memory add?
        ps = {k: np.concatenate([np.zeros(nf - 1 - ds.pad, np.float32), v.float().softmax(-1)[0, :, 1].cpu().numpy()]) for k, v in lg.items()}
        rows.append(pd.DataFrame({"video_id": ds.videos[int(i)], "frame_id": np.arange(len(ps["anomaly_score"])), **ps}))
    model.train(was)
    return pd.concat(rows, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--eval", choices=["val", "test"])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    D, M, T, out = cfg["data"], cfg["model"], cfg["train"], cfg["output_dir"]
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    random.seed(T["seed"]); np.random.seed(T["seed"]); torch.manual_seed(T["seed"])
    torch.backends.cudnn.benchmark = True
    last, best = (os.path.join(out, "checkpoints", f) for f in ("last.pth", "best.pth"))
    index, splits, meta = load_index(D["cache_dir"]), read_splits(D["split_dir"]), load_meta(D["official_dir"])
    model = MOVADScratch(**M).to(device)

    pad_start = D.get("pad_start", True)

    def frame_note(df):
        if "frame_score" not in df:
            return ""
        m = evaluate(df.drop(columns="anomaly_score").rename(columns={"frame_score": "anomaly_score"}), meta)
        return f" | frame classifier alone: auc_movad {m['auc_movad']:.4f} pm_auc {m['pm_auc']:.4f} auc_t15 {m['auc_t15']:.4f}"

    def score(split):
        return score_videos(model, WholeVideos(splits[split], D["cache_dir"], M["nf"], D["input_size"], pad_start), device, cuda, D["num_workers"])

    if a.eval:
        ck = load_checkpoint(best)
        model.load_state_dict(ck["model"])
        df = score(a.eval)
        df.to_csv(os.path.join(out, "predictions", f"{a.eval}_best.csv.gz"), index=False)
        m = evaluate(df, meta) | {"epoch": ck["epoch"] - 1}
        atomic_json(m, os.path.join(out, "reports", f"{a.eval}_metrics.json"))
        print(json.dumps(m, indent=1))
        return m

    resume = a.resume and os.path.exists(last)
    if os.path.exists(last) and not (resume or a.bench):
        sys.exit(f"{out} already contains a run: use --resume or another output_dir")
    new = init_from(model, T["init"]) if T["init"] and not (a.bench or resume) else []
    ds = Sequences(index, splits["train"], D["cache_dir"], M["nf"], D["seq_len"], D["input_size"], D["crop_scale"], D["crop_ratio"], D["hflip"], pad_start)
    cw = class_weights([y[ds.first:] for y in ds.labels], D["seq_len"], T["balance_age"]).to(device)
    opt = torch.optim.AdamW(model.param_groups(T["lr"], T["backbone_lr"] or T["lr"], T["weight_decay"]))
    acc = T["accumulate"]

    def loader():
        return DataLoader(ds, T["batch_size"], shuffle=True, drop_last=True, num_workers=D["num_workers"], pin_memory=cuda)

    def forward_backward(x, y):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = model(gpu_normalize(x, train=True, jitter=D["color_jitter"]))
        loss = sequence_loss(logits, y, cw)
        if model.mem is not None and T["frame_loss"]:
            loss = loss + T["frame_loss"] * sequence_loss(model.frame_logits, y, cw)
        (loss / acc).backward()
        return loss.detach(), logits.detach(), y

    if a.bench:
        it, warm, n = iter(loader()), 5 if cuda else 0, 40 if cuda else 2
        model.train()
        t0 = time.time()
        for k in range(warm + n):
            if cuda and k == warm:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
            forward_backward(*next(it))
            opt.step(); opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        v, frames = n * T["batch_size"] * D["seq_len"] / (time.time() - t0), sum(map(len, ds.labels))
        r = {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "frames_per_s_incl_loading": round(v, 1),
             "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
             "train_hours_per_epoch": round(frames / v / 3600, 3), "max_epochs": T["epochs"], "train_hours_max": round(T["epochs"] * frames / v / 3600, 2)}
        print(json.dumps(r, indent=1), "\n(validation time not included)")
        return r

    for s in ("checkpoints", "logs", "predictions", "reports"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    log = setup_logger(os.path.join(out, "logs", "training.log"))
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    env = environment_info() | {"git_commit": git_commit(), "params": sum(p.numel() for p in model.parameters())}
    atomic_json(env, os.path.join(out, "environment.json"))
    log.info(f"commit {env['git_commit']} | gpu {[g['name'] for g in env['gpus']]} | torch {env['torch']} | resume {resume}")
    assert len(ds) // T["batch_size"] >= acc, "fewer sequences than one update needs"

    def lr_factor(e):                                                # e = epochs done, fractional
        w = T["warmup_epochs"]
        return (e + 1e-3) / w if e < w else 0.5 * (1 + math.cos(math.pi * min(1.0, (e - w) / max(1e-9, T["epochs"] - w))))

    base_lr = model.param_groups(T["lr"], T["backbone_lr"] or T["lr"], T["weight_decay"])
    base_lr = [g["lr"] for g in base_lr]
    ep0, gs, best_m, best_ep, spent = 0, 0, -1.0, -1, 0.0
    if resume:
        ck = load_checkpoint(last)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        ep0, gs, best_m, best_ep, spent = ck["epoch"], ck["global_step"], ck["best"], ck["best_epoch"], ck["elapsed_s"]
    log.info(f"params {sum(p.numel() for p in model.parameters()):,} | stages {M['stages']} nf {M['nf']} lstm {M['lstm_cells']} memory {M.get('memory')} | init {T['init'] or 'random'}"
             f" ({len(new)} new tensors) | train {len(splits['train'])} val {len(splits['val'])} videos | about {len(ds) // T['batch_size'] // acc} updates/epoch | {device}")
    slog = CSVLog(os.path.join(out, "logs", "train_steps.csv"), ["global_step", "epoch", "loss", "grad_norm", "lr", "frames_per_s", "peak_mem_gib"])
    elog = CSVLog(os.path.join(out, "logs", "epoch_metrics.csv"), ["epoch", "train_loss", "train_auc", *[f"val_{k}" for k in KEYS], "is_best", "elapsed_h"])
    if cuda:
        GPUMonitor(os.path.join(out, "logs", "gpu_metrics.csv")).start()
    t0, gate, tr_best = time.time(), T.get("gate"), ck.get("best_train_auc", 0.0) if resume else 0.0
    for ep in range(ep0, T["epochs"]):
        if gate and ep == gate[0] and tr_best < gate[1]:
            log.info(f"GATE: train AUC {tr_best:.4f} < {gate[1]} after {ep} epochs, stopping")
            break
        if T["patience"] and best_ep >= 0 and ep - 1 - best_ep >= T["patience"]:
            log.info("early stopping")
            break
        seed = T["seed"] * 1000 + ep
        random.seed(seed); torch.manual_seed(seed); ds.set_epoch(seed)
        dl = loader()
        n_up, it = len(dl) // acc, iter(dl)
        tot, ys, ss, tw, nw = 0.0, [], [], time.time(), 0
        model.train()
        opt.zero_grad(set_to_none=True)
        for k in range(n_up):
            for g, b in zip(opt.param_groups, base_lr):
                g["lr"] = b * lr_factor(ep + k / n_up)
            step_loss = 0.0
            for _ in range(acc):
                l, lg, y = forward_backward(*next(it))
                m = y >= 0
                step_loss += float(l) / acc
                ys.append(y[m].cpu()); ss.append((lg[..., 1] - lg[..., 0])[m].cpu())
                nw += int(m.sum())
            if not math.isfinite(step_loss):
                raise FloatingPointError(f"non-finite loss at step {gs}")
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True)
            gs += 1
            tot += step_loss
            if gs % T["log_every"] == 0 or gs == 1:
                v, tw, nw = nw / (time.time() - tw), time.time(), 0
                mem = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
                slog.write({"global_step": gs, "epoch": ep, "loss": round(step_loss, 5), "grad_norm": round(float(gn), 3),
                            "lr": max(g["lr"] for g in opt.param_groups), "frames_per_s": round(v, 1), "peak_mem_gib": mem})
                log.info(f"ep {ep} step {k + 1}/{n_up} loss {step_loss:.4f} gn {gn:.2f} {v:.0f} frames/s mem {mem}")
        tr_auc = auc(torch.cat(ys).numpy(), torch.cat(ss).numpy())   # running, with augmentation: shows over- or underfitting
        tr_best = max(tr_best, tr_auc)
        df = score("val")
        m = evaluate(df, meta)
        df.to_csv(os.path.join(out, "predictions", f"val_epoch{ep:02d}.csv.gz"), index=False)
        is_best = m[T["checkpoint_metric"]] > best_m
        if is_best:
            best_m, best_ep = m[T["checkpoint_metric"]], ep
        ck = {"origin": ORIGIN, "model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": ep + 1, "global_step": gs, "best": best_m,
              "best_epoch": best_ep, "elapsed_s": spent + time.time() - t0, "best_train_auc": tr_best, "config": cfg, "git_commit": env["git_commit"]}
        if is_best:
            atomic_torch_save({k: ck[k] for k in ("origin", "model", "epoch", "config")}, best)
        atomic_torch_save(ck, last)
        elog.write({"epoch": ep, "train_loss": round(tot / n_up, 5), "train_auc": round(tr_auc, 5), **{f"val_{k}": m[k] for k in KEYS},
                    "is_best": is_best, "elapsed_h": round(ck["elapsed_s"] / 3600, 4)})
        log.info(f"=== epoch {ep}: loss {tot / n_up:.4f} train AUC {tr_auc:.4f} | val " + " ".join(f"{k} {m[k]:.4f}" for k in KEYS)
                 + frame_note(df) + f" | best {best_m:.4f}@{best_ep} | {ck['elapsed_s'] / 3600:.2f} h")


if __name__ == "__main__":
    main()
