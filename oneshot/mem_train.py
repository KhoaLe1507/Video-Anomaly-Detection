"""Memory (SG-SlotSSM from VAD-JEPA's own code, or an LSTM control) on run A's encoder. Run from the repository root.

  python -m oneshot.mem_train extract --config oneshot/configs/mem_base.yaml      features of the frozen encoder for stage 1
  python -m oneshot.mem_train stage1  --config oneshot/configs/mem_s1.yaml [--set k=v ...] [--bench]
  python -m oneshot.mem_train pick    --runs DIR DIR ...                           stage-1 run with the best val pm_auc -> s1_choice.json
  python -m oneshot.mem_train stage2  --config oneshot/configs/mem_lpft.yaml [--resume] [--bench]
  python -m oneshot.mem_train eval    --config ... --split val|test                best stage-2 checkpoint (test: once, for the final model)

Selection is on val pm_auc everywhere (a memory must not win by knowing where in the video a frame is).
"""
import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from movad_scratch.metrics import MOVAD_FIRST, evaluate, load_meta
from movad_scratch.train import KEYS, git_commit, load_config, read_splits
from src.data import load_index
from src.stream.metrics import auc
from src.utils import CSVLog, GPUMonitor, atomic_json, atomic_torch_save, environment_info, setup_logger
from .data import cap_records, color, dota_boxes, records
from .losses import ego_loss, event_loss, place_loss
from .mem_data import ClipSampler, FeatClips, FrameClips, Frames10, as_list, key
from .memory import Memory, flip_grid, frame_feats, frozen_eval, grid_dims, set_stage2_trainable, slide
from .model import ConvSwin
from .train import Ema, norm

ORIGINS = ("oneshot", "oneshot_mem")       # only checkpoints trained in this repository (from-scratch constraint)
EXTRA = ["late_long", "after_end", "frame_auc_movad", "frame_pm_auc"]


def load(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck.get("origin") in ORIGINS, f"{p}: only checkpoints trained in this repository may be loaded"
    return ck


def encoder(cfg, device):
    """Run A's best checkpoint, copied once to a snapshot that both arms read (run A may still be writing its own)."""
    snap = cfg["encoder_snapshot"]
    if not os.path.exists(snap):
        ck = load(cfg["encoder"])
        os.makedirs(os.path.dirname(snap), exist_ok=True)
        atomic_torch_save(ck | {"source": cfg["encoder"]}, snap)
    ck = load(snap)
    m = ConvSwin(**ck["config"]["model"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def all_records(D, split, splits, index):
    if split == "train":
        r = records(index, splits["train"], D["cache_dir"], dota_boxes(splits["train"], D["official_dir"], D.get("boxes_cache", "outputs/oneshot/cache/boxes_train.pkl")))
        return r + (cap_records(D["cap_dir"]) if D.get("cap_dir") else [])
    return records(index, splits[split], D["cache_dir"], {v: {} for v in splits[split]})


def video_feats(model, x):
    """uint8 [3,n,S,S] on the device -> features of frames 1..n-1 (online rule; very short videos repeat their last frame, as in
    train.score_videos, and no output sees a repeated frame it should not)."""
    n, Fr = x.shape[1], model.frames
    pad = max(0, Fr + 1 - n)
    z = norm(torch.cat([x, x[:, -1:].expand(-1, pad, -1, -1)], 1).float() / 255)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return frame_feats(model, [(z, 0, torch.arange(1, n))], chunk=96)[0]


def frame_table(vid, n, logit):
    s = torch.zeros(n)
    s[1:] = logit.sigmoid().cpu()
    return pd.DataFrame({"video_id": vid, "frame_id": np.arange(n), "anomaly_score": s.numpy()})


def extra_metrics(df, meta):
    """late_long: last third of accidents of >= 40 frames against all normal frames (where the 1.6 s window lost the impact).
    after_end: all accident frames against the normal frames in the 6 s after an accident (higher = fewer false alarms there). t >= 4."""
    P, N, late, after = [], [], [], []
    for v, g in df.groupby("video_id"):
        m = meta[v]
        t, s = g.frame_id.to_numpy(), g.anomaly_score.to_numpy()
        a0, a1 = m["anomaly_start"], m["anomaly_end"]                      # accident: a0 <= t < a1 (movad_labels)
        ok = t >= MOVAD_FIRST
        acc, nor = ok & (t >= a0) & (t < a1), ok & ((t < a0) | (t >= a1))
        P.append(s[acc]); N.append(s[nor])
        if a1 - a0 >= 40:
            late.append(s[ok & (t >= a0 + 2 * (a1 - a0) / 3) & (t < a1)])
        after.append(s[ok & (t >= a1) & (t < a1 + 60)])
    P, N, late, after = (np.concatenate(q) if q else np.zeros(0) for q in (P, N, late, after))
    f = lambda a, b: auc(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    return {"late_long": round(f(late, N), 5), "after_end": round(f(P, after), 5)}


def report(df, df0, meta):
    m = evaluate(df, meta) | extra_metrics(df, meta)
    m0 = evaluate(df0, meta)
    return m | {"frame_auc_movad": m0["auc_movad"], "frame_pm_auc": m0["pm_auc"]}


def weighted_bce(logit, y, src, W):
    """Event loss of the final score: weights by source, position in the clip and class (ClipSampler.age_weights)."""
    age = torch.arange(y.shape[1], device=y.device)[None].expand_as(y)
    w = W[src[:, None].expand_as(y), age, y.clamp(min=0)] * (y >= 0)
    return (F.binary_cross_entropy_with_logits(logit, y.clamp(min=0).float(), reduction="none") * w).sum() / w.sum().clamp(min=1e-6)


def schedule(opt, base, frac, warm):
    """Linear warmup, then cosine to 1%. base: the learning rate of every parameter group, in order."""
    f = frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm)))
    for g, b in zip(opt.param_groups, base):
        g["lr"] = b * max(f, 0.01)


# ---------------------------------------------------------------- extract
def extract(cfg, device):
    D, out = cfg["data"], cfg["feats_dir"]
    model, ck = encoder(cfg, device)
    index, splits = load_index(D["cache_dir"]), read_splits(D["split_dir"])
    os.makedirs(out, exist_ok=True)
    meta, t0 = load_meta(D["official_dir"]), time.time()
    for split in ("val", "train"):
        recs = all_records(D, split, splits, index)
        todo = [i for i, r in enumerate(recs) if not os.path.exists(os.path.join(out, key(r) + ".summ.npy"))]
        print(f"{split}: {len(recs)} videos, {len(todo)} to do", flush=True)
        for k, (x, i) in enumerate(DataLoader(torch.utils.data.Subset(Frames10(recs, ck["config"]["model"]["size"]), todo), batch_size=None, num_workers=4)):
            r = recs[i]
            with torch.no_grad():
                f = video_feats(model, x.to(device))
            n = x.shape[1]
            assert torch.isfinite(f["grid"]).all() and f["grid"].abs().max() < 6e4, f"{key(r)}: features out of float16 range"
            g = np.zeros((n, *f["grid"].shape[1:]), np.float16); g[1:] = f["grid"].float().cpu().numpy()
            s = np.zeros((n, f["summ"].shape[1]), np.float32); s[1:] = f["summ"].float().cpu().numpy()
            base = os.path.join(out, key(r))
            np.save(base + ".grid.npy", g)
            np.save(base + ".summ.npy.tmp.npy", s); os.replace(base + ".summ.npy.tmp.npy", base + ".summ.npy")   # summ last = done
            if k % 200 == 0:
                print(f"  {k}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
        if split == "val":                                             # the stored event logits must give run A's val scores again
            df = pd.concat([frame_table(os.path.basename(r["path"])[:-4], len(r["y"]), torch.from_numpy(np.load(os.path.join(out, key(r) + ".summ.npy"))[1:, -1]))
                            for r in recs])
            m = evaluate(df, meta)
            print("val from stored logits:", {k: m[k] for k in ("auc_movad", "pm_auc", "auc_t15")}, flush=True)
            atomic_json({"encoder_epoch": ck["epoch"], "val_frame": m}, os.path.join(out, "val_check.json"))
    atomic_json({"encoder": cfg["encoder_snapshot"], "encoder_epoch": ck["epoch"], "grid_dims": list(grid_dims(model)), "summ_dim": model.event.in_features + 1,
                 "seconds": round(time.time() - t0)}, os.path.join(out, "done.json"))


# ---------------------------------------------------------------- stage 1
def stage1(cfg, device, bench):
    D, T, out, L = cfg["data"], cfg["train"], cfg["output_dir"], cfg["clip"]["len"]
    cuda = device.type == "cuda"
    assert os.path.exists(os.path.join(cfg["feats_dir"], "done.json")), "run extract first"
    random.seed(T["seed"]); np.random.seed(T["seed"]); torch.manual_seed(T["seed"])
    index, splits, meta = load_index(D["cache_dir"]), read_splits(D["split_dir"]), load_meta(D["official_dir"])
    C = cfg["clip"]
    sp = ClipSampler(all_records(D, "train", splits, index), L, C["accident"], C["after"], C["after_frames"], C["late"])
    W = sp.age_weights().to(device)
    ds = FeatClips(sp, cfg["feats_dir"])
    val = all_records(D, "val", splits, index)
    fd = json.load(open(os.path.join(cfg["feats_dir"], "done.json")))
    gd = tuple(fd["grid_dims"])
    mem = Memory(**cfg["memory"], grid_dims=gd, summ_dim=fd["summ_dim"]).to(device)
    opt = torch.optim.AdamW(mem.param_groups(T["lr"], T["weight_decay"]), betas=(0.9, 0.95))
    base = [g["lr"] for g in opt.param_groups]
    ema = Ema(mem, T["ema"])
    A = cfg["augment"]

    def step(b):
        g, m, y, src = (q.to(device, non_blocking=True) for q in b)
        B = len(y)
        if A["flip"]:                                                  # mirror the cells (the summary does not depend on the side)
            f = torch.rand(B, device=device) < A["flip"]
            g = torch.where(f[:, None, None, None], flip_grid(g, gd), g)
        if A["token_drop"]:
            g = g * (torch.rand(*g.shape[:3], 1, device=device) >= A["token_drop"]).to(g.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            d, _ = mem(g, m)
        loss = weighted_bce(m[..., -1] + d, y, src, W)
        loss.backward()
        return float(loss.detach())

    @torch.no_grad()
    def score(model):
        rows, rows0 = [], []
        for r in val:
            b = os.path.join(cfg["feats_dir"], key(r))
            g = torch.from_numpy(np.load(b + ".grid.npy")).to(device)
            m = torch.from_numpy(np.load(b + ".summ.npy")).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                d = slide(model, g[1:], m[1:], L)
            v, n = os.path.basename(r["path"])[:-4], len(r["y"])
            rows.append(frame_table(v, n, m[1:, -1] + d)); rows0.append(frame_table(v, n, m[1:, -1]))
        return report(pd.concat(rows), pd.concat(rows0), meta)

    def loader(seed):
        ds.set_epoch(T["clips_per_epoch"], seed)
        return DataLoader(ds, T["batch"], shuffle=False, drop_last=True, num_workers=D["num_workers"], pin_memory=cuda)

    mem.train()
    if bench:
        it, n, t0 = iter(loader(0)), 20, time.time()
        for k in range(n + 3):
            if k == 3:
                torch.cuda.synchronize() if cuda else None; t0 = time.time()
            step(next(it)); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if cuda else None
        dt = (time.time() - t0) / n
        t1 = time.time(); val[:] = val[:20]; score(ema.m); dv = (time.time() - t1) / 20 * len(splits["val"])
        up = T["clips_per_epoch"] // T["batch"]
        r = {"memory_params_M": round(sum(p.numel() for p in mem.parameters()) / 1e6, 3), "s_per_update": round(dt, 3), "min_val": round(dv / 60, 1),
             "hours_total": round(T["epochs"] * (up * dt + dv / T["eval_every"]) / 3600, 2), "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None}
        print(json.dumps(r, indent=1)); return r
    for s in ("checkpoints", "logs", "reports"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    log = setup_logger(os.path.join(out, "logs", "training.log"))
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    log.info(f"commit {git_commit()} | memory {cfg['memory']} {sum(p.numel() for p in mem.parameters()):,} params | L {L} | train clips from {len(sp.recs)} videos "
             f"({sp.dropped} too short) | features {cfg['feats_dir']}")
    elog = CSVLog(os.path.join(out, "logs", "epoch_metrics.csv"), ["epoch", "train_loss", *[f"val_{k}" for k in KEYS + EXTRA], "is_best", "elapsed_h"])
    best, t0, n_up = -1.0, time.time(), T["clips_per_epoch"] // T["batch"]
    for ep in range(T["epochs"]):
        tot = 0.0
        for k, b in enumerate(loader(T["seed"] * 1000 + ep)):
            schedule(opt, base, (ep + k / n_up) / T["epochs"], T["warmup_epochs"] / T["epochs"])
            v = step(b)
            if not math.isfinite(v):
                raise FloatingPointError(f"loss {v} at epoch {ep} step {k}")
            torch.nn.utils.clip_grad_norm_(mem.parameters(), T["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True); ema.update(mem)
            tot += v / n_up
        if (ep + 1) % T["eval_every"] and ep + 1 < T["epochs"]:
            log.info(f"epoch {ep}: train loss {tot:.4f}"); continue
        m = score(ema.m)
        is_best = m["pm_auc"] > best
        if is_best:
            best = m["pm_auc"]
            atomic_torch_save({"origin": "oneshot_mem", "memory": ema.m.state_dict(), "mem_cfg": cfg["memory"], "L": L, "epoch": ep + 1, "val": m, "config": cfg},
                              os.path.join(out, "checkpoints", "best.pth"))
            atomic_json(m | {"epoch": ep + 1, "L": L, "dir": out}, os.path.join(out, "reports", "best.json"))
        elog.write({"epoch": ep, "train_loss": round(tot, 5), **{f"val_{k}": m[k] for k in KEYS + EXTRA}, "is_best": is_best, "elapsed_h": round((time.time() - t0) / 3600, 3)})
        log.info(f"=== epoch {ep}: train loss {tot:.4f} | val " + " ".join(f"{k} {m[k]:.4f}" for k in ["auc_movad", "pm_auc", "auc_t15", "auc_movad_ego", "auc_movad_nonego"] + EXTRA)
                 + f" | best pm {best:.4f}")
    atomic_json({"best_pm_auc": best, "hours": round((time.time() - t0) / 3600, 3)}, os.path.join(out, "reports", "done.json"))


def pick(runs, out):
    r = [json.load(open(os.path.join(d, "reports", "best.json"))) for d in runs]
    b = max(r, key=lambda x: x["pm_auc"])
    atomic_json({"dir": b["dir"], "L": b["L"], "pm_auc": b["pm_auc"], "candidates": {x["dir"]: x["pm_auc"] for x in r}}, out)
    print(json.dumps(b, indent=1))


# ---------------------------------------------------------------- stage 2
def stage2(cfg, device, resume, bench):
    D, T, Lw, out = cfg["data"], cfg["train"], cfg["loss"], cfg["output_dir"]
    cuda = device.type == "cuda"
    random.seed(T["seed"]); np.random.seed(T["seed"]); torch.manual_seed(T["seed"])
    index, splits, meta = load_index(D["cache_dir"]), read_splits(D["split_dir"]), load_meta(D["official_dir"])
    model, eck = encoder(cfg, device)
    names = set_stage2_trainable(model)
    L, mem_cfg, init = cfg["clip"]["len"], cfg["memory"], None
    if cfg.get("eval_split"):                                          # clip length and memory as the checkpoint was trained
        b_ = load(os.path.join(out, "checkpoints", "best.pth"))
        L, mem_cfg = b_["L"], b_["mem_cfg"]
    elif cfg.get("init_memory"):                                       # arm 1: the stage-1 memory chosen on val
        ch = json.load(open(cfg["init_memory"]))
        init = load(os.path.join(ch["dir"], "checkpoints", "best.pth"))
        L, mem_cfg = init["L"], init["mem_cfg"]
    mem = Memory(**mem_cfg, grid_dims=grid_dims(model), summ_dim=model.event.in_features + 1).to(device)
    if init:
        mem.load_state_dict(init["memory"])
    net = nn.ModuleDict({"enc": model, "mem": mem})
    C = cfg["clip"]
    sp = ClipSampler(all_records(D, "train", splits, index), L, C["accident"], C["after"], C["after_frames"], C["late"])
    W = sp.age_weights().to(device)
    ds = FrameClips(sp, model.size, D["crop_scale"], D["crop_ratio"], D["hflip"])
    val = all_records(D, "val", splits, index)
    enc_groups = [g | {"params": [p for p in g["params"] if p.requires_grad]} for g in model.param_groups(T["lr_enc"], T["weight_decay"])]
    opt = torch.optim.AdamW(enc_groups + mem.param_groups(T["lr_mem"], T["weight_decay"]), betas=(0.9, 0.95))
    base = [g["lr"] for g in opt.param_groups]
    ema = Ema(net, T["ema"])
    total = T["epochs"] * T["updates_per_epoch"]

    def step(batch):
        clips, ys, pls, egos, srcs = [], [], [], [], []
        for X, a0, ts, y, pl, ego, src in batch:
            x = norm(color(X.to(device, non_blocking=True)[None, None], D["color"], D["blur"])[0, 0])
            clips.append((x, a0, ts)); ys.append(y); pls.append(pl); egos.append(ego); srcs.append(src)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            f = frame_feats(model, clips)
            pad = lambda q, v=0.0: torch.stack([torch.cat([a, a.new_full((L - len(a), *a.shape[1:]), v)]) for a in q])
            grid, summ = pad([o["grid"] for o in f]), pad([o["summ"] for o in f])
            d, _ = mem(grid, summ)
        ev, eg, pl = pad([o["event"] for o in f]), pad([o["ego"] for o in f]), pad([o["place"] for o in f])
        y = pad([q.to(device) for q in ys], -1).long()
        src, ego, pt = torch.stack(srcs).to(device), torch.stack(egos).to(device), pad([q.to(device) for q in pls])
        r = {"event": weighted_bce(ev + d, y, src, W), "frame": event_loss(ev, y, src), "place": place_loss(pl, pt), "ego": ego_loss(eg, y, ego)}
        sum(Lw[k] * v for k, v in r.items()).backward()
        return {k: float(v.detach()) for k, v in r.items()}

    @torch.no_grad()
    def score(n_, recs):
        n_.eval()
        rows, rows0 = [], []
        for x, i in DataLoader(Frames10(recs, model.size), batch_size=None, num_workers=4):
            f = video_feats(n_["enc"], x.to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                d = slide(n_["mem"], f["grid"], f["summ"], L)
            v, n = os.path.basename(recs[i]["path"])[:-4], x.shape[1]
            rows.append(frame_table(v, n, f["event"] + d)); rows0.append(frame_table(v, n, f["event"]))
        return pd.concat(rows), pd.concat(rows0)

    def loader(seed):
        ds.set_epoch(T["updates_per_epoch"] * T["clips"], seed)
        return DataLoader(ds, T["clips"], shuffle=False, drop_last=True, num_workers=D["num_workers"], pin_memory=cuda, collate_fn=as_list,
                          worker_init_fn=lambda i: random.seed(torch.initial_seed() % 2**32))

    def train_mode():
        net.train(); frozen_eval(model)

    if cfg.get("eval_split"):
        ck = b_; net.load_state_dict(ck["net"])
        sp_ = cfg["eval_split"]
        df, df0 = score(net, all_records(D, sp_, splits, index))
        os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
        df.to_csv(os.path.join(out, "predictions", f"{sp_}_best.csv.gz"), index=False); df0.to_csv(os.path.join(out, "predictions", f"{sp_}_best_frame.csv.gz"), index=False)
        m = report(df, df0, meta) | {"epoch": ck["epoch"]}
        atomic_json(m, os.path.join(out, "reports", f"{sp_}_metrics.json")); print(json.dumps(m, indent=1)); return m
    if bench:
        train_mode()
        it, n, t0 = iter(loader(0)), 12 if cuda else 1, time.time()
        for k in range(n + (3 if cuda else 0)):
            if cuda and k == 3:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            terms = step(next(it)); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if cuda else None
        dt = (time.time() - t0) / n
        t1 = time.time(); score(net, val[:12]); dv = (time.time() - t1) / 12 * len(val)
        r = {"trained_encoder_params_M": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2), "memory_params_M": round(sum(p.numel() for p in mem.parameters()) / 1e6, 2),
             "L": L, "s_per_update": round(dt, 2), "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None, "min_val": round(dv / 60, 1),
             "hours_total": round((total * dt + T["epochs"] * dv) / 3600, 2), "terms": terms}
        print(json.dumps(r, indent=1)); return r

    last, best_p = (os.path.join(out, "checkpoints", f) for f in ("last.pth", "best.pth"))
    if os.path.exists(last) and not resume:
        sys.exit(f"{out} already contains a run: use --resume or another output_dir")
    for s in ("checkpoints", "logs", "predictions", "reports"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    log = setup_logger(os.path.join(out, "logs", "training.log"))
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    atomic_json(environment_info() | {"git_commit": git_commit()}, os.path.join(out, "environment.json"))
    ep0, gs, best, spent = 0, 0, -1.0, 0.0
    if resume and os.path.exists(last):
        ck = load(last)
        net.load_state_dict(ck["raw"]); ema.m.load_state_dict(ck["net"]); ema.n = ck["ema_n"]; opt.load_state_dict(ck["optimizer"])
        ep0, gs, best, spent = ck["epoch"], ck["global_step"], ck["best"], ck["elapsed_s"]
    log.info(f"commit {git_commit()} | encoder {cfg['encoder_snapshot']} (run A epoch {eck['epoch']}) | trained encoder params {sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
             f"| memory {mem_cfg} {sum(p.numel() for p in mem.parameters()):,} params, init {cfg.get('init_memory') or 'zero output'} | L {L} | {len(sp.recs)} videos | resume {ep0}")
    TERMS = ["event", "frame", "place", "ego"]
    slog = CSVLog(os.path.join(out, "logs", "train_steps.csv"), ["global_step", "epoch", *TERMS, "grad_norm", "lr_enc", "lr_mem", "s_per_update"])
    elog = CSVLog(os.path.join(out, "logs", "epoch_metrics.csv"), ["epoch", *[f"train_{k}" for k in TERMS], *[f"val_{k}" for k in KEYS + EXTRA], "is_best", "elapsed_h"])
    if cuda:
        GPUMonitor(os.path.join(out, "logs", "gpu_metrics.csv")).start()
    t0 = time.time()
    params = [p for g in opt.param_groups for p in g["params"]]
    for ep in range(ep0, T["epochs"]):
        train_mode()
        tot, tw = dict.fromkeys(TERMS, 0.0), time.time()
        for k, b in enumerate(loader(T["seed"] * 1000 + ep)):
            schedule(opt, base, gs / total, T["warmup"])
            terms = step(b)
            if not all(map(math.isfinite, terms.values())):
                raise FloatingPointError(f"non-finite loss at step {gs}: {terms}")
            gn = torch.nn.utils.clip_grad_norm_(params, T["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True); ema.update(net)
            gs += 1
            for q, v in terms.items():
                tot[q] += v / T["updates_per_epoch"]
            if gs % T["log_every"] == 0 or gs == 1:
                dt = (time.time() - tw) / (1 if gs == 1 else T["log_every"]); tw = time.time()
                slog.write({"global_step": gs, "epoch": ep, **{q: round(v, 5) for q, v in terms.items()}, "grad_norm": round(float(gn), 3),
                            "lr_enc": opt.param_groups[0]["lr"], "lr_mem": opt.param_groups[-1]["lr"], "s_per_update": round(dt, 2)})
                log.info(f"ep {ep} {k + 1}/{T['updates_per_epoch']} " + " ".join(f"{q} {v:.3f}" for q, v in terms.items()) + f" gn {float(gn):.2f} {dt:.2f} s/update")
        df, df0 = score(ema.m, val)
        df.to_csv(os.path.join(out, "predictions", f"val_epoch{ep:02d}.csv.gz"), index=False)
        m = report(df, df0, meta)
        is_best = m["pm_auc"] > best
        if is_best:
            best = m["pm_auc"]
        ck = {"origin": "oneshot_mem", "net": ema.m.state_dict(), "raw": net.state_dict(), "ema_n": ema.n, "optimizer": opt.state_dict(), "epoch": ep + 1, "global_step": gs,
              "best": best, "elapsed_s": spent + time.time() - t0, "config": cfg, "L": L, "mem_cfg": mem_cfg}
        if is_best:
            atomic_torch_save({k: ck[k] for k in ("origin", "net", "epoch", "config", "L", "mem_cfg")}, best_p)
            atomic_json(m | {"epoch": ep + 1}, os.path.join(out, "reports", "best.json"))
        atomic_torch_save(ck, last)
        elog.write({"epoch": ep, **{f"train_{q}": round(v, 5) for q, v in tot.items()}, **{f"val_{k}": m[k] for k in KEYS + EXTRA}, "is_best": is_best,
                    "elapsed_h": round(ck["elapsed_s"] / 3600, 3)})
        log.info(f"=== epoch {ep}: val " + " ".join(f"{k} {m[k]:.4f}" for k in ["auc_movad", "pm_auc", "auc_t15", "auc_movad_ego", "auc_movad_nonego"] + EXTRA)
                 + f" | best pm {best:.4f} | {ck['elapsed_s'] / 3600:.2f} h")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "stage1", "pick", "stage2", "eval"])
    ap.add_argument("--config"); ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--split", choices=["val", "test"]); ap.add_argument("--runs", nargs="*")
    ap.add_argument("--out", default="outputs/oneshot/mem/s1_choice.json")
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        return pick(a.runs, a.out)
    cfg = load_config(a.config, a.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if a.cmd == "extract":
        return extract(cfg, device)
    if a.cmd == "stage1":
        return stage1(cfg, device, a.bench)
    if a.cmd == "eval":
        assert a.split, "--split val|test"
        cfg["eval_split"] = a.split
    return stage2(cfg, device, a.resume, a.bench)


if __name__ == "__main__":
    main()
