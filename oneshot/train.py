"""One-stage training of the causal Conv-Swin (see model.py). Run from the repository root.

  python -m oneshot.train --config oneshot/configs/dota.yaml [--set train.epochs=20 ...] [--resume]
  python -m oneshot.train --config ... --bench          speed, GPU memory, loss terms; saves nothing
  python -m oneshot.train --config ... --eval val|test  best checkpoint of that run (the test split is scored only here)
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from movad_scratch.metrics import evaluate, load_meta
from movad_scratch.train import KEYS, git_commit, load_config, read_splits
from src.data import MEAN, STD, load_index
from src.stream.metrics import auc
from src.utils import CSVLog, GPUMonitor, atomic_json, atomic_torch_save, environment_info, setup_logger
from .data import Pairs, Whole, cap_records, color, dota_boxes, records
from .losses import ego_loss, event_loss, place_loss, rank_loss
from .model import ConvSwin, make_model

ORIGIN, TERMS = "oneshot", ["event", "rank", "place", "ego", "recon"]


def norm(x):
    """float 0..1 [B,3,T,H,W]."""
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def score_videos(model, ds, device, amp, workers=0, batch=None):
    """Online score of every frame: the last step of the window that ends there. Frames 1..14 use the shorter past they have
    (earlier steps of the first two windows), never copies of frame 0; frame 0 gets 0 (it is in no metric that skips t < 4)."""
    was, F, rows = model.training, model.frames, []
    batch = batch or getattr(model, "eval_windows", None) or max(1, 48 * 112 ** 2 // model.size ** 2)         # windows at once: 48 at 112 px, 12 at 224 px
    model.eval()
    dtype = torch.bfloat16 if not amp or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16     # T4: no bfloat16
    for x, i in DataLoader(ds, batch_size=1, num_workers=workers, pin_memory=amp):
        x, n = x[0].to(device), x.shape[2]
        s = torch.zeros(n)
        pad = max(0, F + 1 - n)                                      # very short video: repeat the last frame, outputs before it do not see it
        z = norm(torch.cat([x, x[:, -1:].expand(-1, pad, -1, -1)], 1).float()[None] / 255)[0]
        w = z.unfold(1, F, 1).permute(1, 0, 4, 2, 3)                 # [windows,3,F,S,S]
        if dtype == torch.float16 and not rows:                      # first video: float16 must give the float32 scores
            with torch.autocast("cuda", dtype=dtype):
                h = model(w[:8])[0].sigmoid()
            d = (h - model(w[:8])[0].sigmoid()).abs().max().item(); print(f"float16 against float32: largest score difference {d:.5f}", flush=True)
            dtype = dtype if d < 0.005 else torch.float32
        with torch.autocast("cuda", dtype=dtype, enabled=amp and dtype != torch.float32):
            o = torch.cat([model(w[a:a + batch])[0] for a in range(0, len(w), batch)]).sigmoid().cpu()
        for a in (1, 0):
            t = torch.arange(1, F, 2) + a
            s[t[t < n]] = o[a][t < n]
        e = torch.arange(len(o)) + F - 1
        s[e[e < n]] = o[:, -1][e < n]
        rows.append(pd.DataFrame({"video_id": ds.videos[int(i)], "frame_id": np.arange(n), "anomaly_score": s.numpy()}))
    model.train(was)
    return pd.concat(rows, ignore_index=True)


class Ema:
    def __init__(self, model, decay):
        self.m, self.d, self.n = copy.deepcopy(model).eval().requires_grad_(False), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.d, (1 + self.n) / (10 + self.n))
        for a, b in zip(self.m.state_dict().values(), model.state_dict().values()):
            a.lerp_(b, 1 - d) if a.dtype.is_floating_point else a.copy_(b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--bench", action="store_true"); ap.add_argument("--eval", choices=["val", "test"])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    D, M, T, L, out = cfg["data"], cfg["model"], cfg["train"], cfg["loss"], cfg["output_dir"]
    cuda = torch.cuda.is_available(); device = torch.device("cuda" if cuda else "cpu")
    random.seed(T["seed"]); np.random.seed(T["seed"]); torch.manual_seed(T["seed"])
    torch.backends.cudnn.benchmark = True
    last, best = (os.path.join(out, "checkpoints", f) for f in ("last.pth", "best.pth"))
    index, splits, meta = load_index(D["cache_dir"]), read_splits(D["split_dir"]), load_meta(D["official_dir"])
    if cfg.get("zoom"):                                              # frozen run A + place-guided zoom branch (zoom.py)
        from .zoom import build
        model = build(cfg)[0].to(device)
    else:
        model = make_model(M).to(device)
    control = cfg.get("control_init")                                # pre-trained control (kinetics.py): never a from-scratch model
    if control:                                                      # always loaded: --resume and --eval then load their checkpoint over it
        assert (control, M.get("arch")) in (("kinetics400", "r2plus1d"), ("dapt-s", "dapt-s")) and "control" in os.path.basename(out)
        if control == "dapt-s":
            from .dapt import load_dapt as load_control
        else:
            from .kinetics import load_kinetics as load_control
        load_control(model)
    assert control or M.get("arch") != "dapt-s"
    origin = f"{ORIGIN}-control-{control}" if control else ORIGIN

    def load(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ck.get("origin") == origin, "only checkpoints trained by this folder may be loaded (from-scratch constraint)"
        return ck

    def score(m, split):
        return score_videos(m, Whole(splits[split], D["cache_dir"], M["size"]), device, cuda, min(4, D["num_workers"]))

    if a.eval:
        ck = load(best); model.load_state_dict(ck["model"])
        df = score(model, a.eval)
        df.to_csv(os.path.join(out, "predictions", f"{a.eval}_best.csv.gz"), index=False)
        m = evaluate(df, meta) | {"epoch": ck["epoch"] - 1}
        atomic_json(m, os.path.join(out, "reports", f"{a.eval}_metrics.json")); print(json.dumps(m, indent=1))
        return m
    resume = a.resume and os.path.exists(last)
    if os.path.exists(last) and not (resume or a.bench):
        sys.exit(f"{out} already contains a run: use --resume or another output_dir")

    recs = records(index, splits["train"], D["cache_dir"], dota_boxes(splits["train"], D["official_dir"], D.get("boxes_cache", "outputs/oneshot/cache/boxes_train.pkl")))
    if D["cap_dir"]:
        recs += cap_records(D["cap_dir"], D.get("cap_frames", "frames_128"))
    ds = Pairs(recs, T["videos_per_epoch"], M["frames"], M["size"], D["crop_scale"], D["crop_ratio"], D["hflip"], D["speed"], D["erase"], D["shake"])
    opt = torch.optim.AdamW(model.param_groups(T["lr"], T["weight_decay"]), betas=(0.9, 0.95))
    ema = Ema(model, T["ema"])

    def loader():
        return DataLoader(ds, T["batch_videos"], shuffle=False, drop_last=True, num_workers=D["num_workers"], pin_memory=cuda,
                          worker_init_fn=lambda i: random.seed(torch.initial_seed() % 2**32))

    def step(batch):
        """train.accumulate > 1: the batch in that many parts of whole videos, gradients summed (a model too large for the GPU at the full batch;
        BatchNorm then sees one part at a time). -> as part()."""
        n = T.get("accumulate", 1)
        if n == 1:
            return part(batch)
        outs = [part(b, 1 / n) for b in zip(*(t.chunk(n) for t in batch))]
        return ({k: sum(o[0][k] for o in outs) / n for k in outs[0][0]}, *(torch.cat([o[i] for o in outs]) for i in (1, 2, 3)))

    def part(batch, w=1.0):
        """Backward of both passes, losses times w. -> loss terms, scores [V,2*steps], labels, source."""
        x, y, place, ego, src = (b.to(device, non_blocking=True) for b in batch)
        V, K, r = len(x), x.shape[1], {}
        x = norm(color(x, D["color"], D["blur"]).flatten(0, 1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            s, e, p = model(x)
        if place.shape[-1] == 4 * p.shape[-1]:                       # a place map on cells of 16 px (dapt.py) instead of 8 px
            g = round(place.shape[-1] ** 0.5)
            place = place.unflatten(-1, (g // 2, 2, g // 2, 2)).mean((-1, -3)).flatten(-2)
        yf = y.flatten(0, 1)
        r["event"] = event_loss(s, yf, src.repeat_interleave(K))
        r["rank"] = rank_loss(s.view(V, -1), y.flatten(1))
        r["place"] = place_loss(p, place.flatten(0, 1))
        r["ego"] = ego_loss(e, yf, ego.repeat_interleave(K))
        (w * sum(L[k] * v for k, v in r.items())).backward()
        if L["recon"]:                                               # own graph: the first one is freed already
            z = x[torch.randperm(len(x), device=device)[:max(2, round(len(x) * L["recon_share"]))]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                r["recon"] = model.reconstruct(z, L["mask"])
            (w * L["recon"] * r["recon"]).backward()
        return {k: float(v.detach()) for k, v in r.items()}, s.detach().view(V, -1), y.flatten(1), src

    if a.bench:
        it, warm, n = iter(loader()), 5, 30 if cuda else 1
        model.train(); t0 = time.time()
        for k in range((warm if cuda else 0) + n):
            if cuda and k == warm:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            terms = step(next(it))[0]
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True); ema.update(model)
        if cuda:
            torch.cuda.synchronize()
        dt = (time.time() - t0) / n
        t1 = time.time(); sub = Whole(splits["val"][:12], D["cache_dir"], M["size"]); df = score_videos(model, sub, device, cuda); dv = (time.time() - t1) / len(df) * sum(index[v]["num_frames"] for v in splits["val"])
        up = T["videos_per_epoch"] // T["batch_videos"]
        r = {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "videos": len(ds.recs), "too_short": ds.dropped, "s_per_update": round(dt, 3), "windows_per_s": round(2 * T["batch_videos"] / dt, 1),
             "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None, "updates_per_epoch": up, "min_per_epoch_train": round(up * dt / 60, 1), "min_val": round(dv / 60, 1),
             "hours_total_max": round(T["epochs"] * (up * dt + dv) / 3600, 2), "terms": terms, "grad_norm": round(float(gn), 2)}
        print(json.dumps(r, indent=1))
        return r

    for s in ("checkpoints", "logs", "predictions", "reports"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    log = setup_logger(os.path.join(out, "logs", "training.log"))
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    env = environment_info() | {"git_commit": git_commit(), "params": sum(p.numel() for p in model.parameters())}
    atomic_json(env, os.path.join(out, "environment.json"))
    ep0, gs, best_m, best_ep, spent = 0, 0, -1.0, -1, 0.0
    if resume:
        ck = load(last)
        model.load_state_dict(ck["raw"]); ema.m.load_state_dict(ck["model"]); ema.n = ck["ema_n"]; opt.load_state_dict(ck["optimizer"])
        ep0, gs, best_m, best_ep, spent = ck["epoch"], ck["global_step"], ck["best"], ck["best_epoch"], ck["elapsed_s"]
    init = (f"frozen {cfg['zoom']['base']} + zoom branch (random), {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trained"
            if cfg.get("zoom") else f"CONTROL: trunk {control}, heads random" if control else "random")
    log.info(f"commit {env['git_commit']} | params {env['params']:,} | init {init} | train {len(splits['train'])} DoTA + {len(recs) - len(splits['train'])} CAP videos, "
             f"{ds.dropped} too short | {T['videos_per_epoch'] // T['batch_videos']} updates/epoch | resume {resume} | loss {L}")
    slog = CSVLog(os.path.join(out, "logs", "train_steps.csv"), ["global_step", "epoch", *TERMS, "grad_norm", "lr", "windows_per_s", "peak_mem_gib"])
    elog = CSVLog(os.path.join(out, "logs", "epoch_metrics.csv"), ["epoch", "train_auc_dota", "train_auc_cap", *[f"train_{k}" for k in TERMS], *[f"val_{k}" for k in KEYS], "is_best", "elapsed_h"])
    if cuda:
        GPUMonitor(os.path.join(out, "logs", "gpu_metrics.csv")).start()
    t0 = time.time()
    for ep in range(ep0, T.get("stop_epoch") or T["epochs"]):       # stop_epoch: end early on the same learning-rate schedule
        if T["patience"] and best_ep >= 0 and ep - 1 - best_ep >= T["patience"]:
            log.info("early stopping"); break
        seed = T["seed"] * 1000 + ep
        random.seed(seed); torch.manual_seed(seed); ds.set_epoch(seed)
        dl = loader(); n_up = len(dl); acc, tot, tw = {0: [[], []], 1: [[], []]}, dict.fromkeys(TERMS, 0.0), time.time()
        model.train()
        for k, batch in enumerate(dl):
            e = ep + k / n_up
            f = (e + 1e-3) / T["warmup_epochs"] if e < T["warmup_epochs"] else 0.5 * (1 + math.cos(math.pi * (e - T["warmup_epochs"]) / (T["epochs"] - T["warmup_epochs"])))
            for g in opt.param_groups:
                g["lr"] = T["lr"] * max(f, 0.01) * g.get("scale", 1.0)
            terms, s, y, src = step(batch)
            if not all(map(math.isfinite, terms.values())):
                raise FloatingPointError(f"non-finite loss at step {gs}: {terms}")
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True); ema.update(model)
            gs += 1
            for q, v in terms.items():
                tot[q] += v / n_up
            for d in (0, 1):
                m = (src[:, None] == d) & (y >= 0)
                acc[d][0].append(y[m].cpu()); acc[d][1].append(s[m].cpu())
            if gs % T["log_every"] == 0 or gs == 1:
                v = 2 * T["batch_videos"] * (1 if gs == 1 else T["log_every"]) / (time.time() - tw); tw = time.time()
                mem = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
                slog.write({"global_step": gs, "epoch": ep, **{q: round(terms.get(q, 0), 5) for q in TERMS}, "grad_norm": round(float(gn), 3), "lr": opt.param_groups[0]["lr"], "windows_per_s": round(v, 1), "peak_mem_gib": mem})
                log.info(f"ep {ep} {k + 1}/{n_up} " + " ".join(f"{q} {v_:.3f}" for q, v_ in terms.items()) + f" gn {float(gn):.2f} {v:.0f} win/s mem {mem}")
        tr = [auc(torch.cat(Y).numpy(), torch.cat(S).numpy()) if sum(map(len, Y)) else float("nan") for Y, S in acc.values()]
        df = score(ema.m, "val"); m = evaluate(df, meta)
        df.to_csv(os.path.join(out, "predictions", f"val_epoch{ep:02d}.csv.gz"), index=False)
        is_best = m[T["checkpoint_metric"]] > best_m
        if is_best:
            best_m, best_ep = m[T["checkpoint_metric"]], ep
        ck = {"origin": origin, "model": ema.m.state_dict(), "raw": model.state_dict(), "ema_n": ema.n, "optimizer": opt.state_dict(), "epoch": ep + 1, "global_step": gs, "best": best_m,
              "best_epoch": best_ep, "elapsed_s": spent + time.time() - t0, "config": cfg, "git_commit": env["git_commit"]}
        if is_best:
            atomic_torch_save({k: ck[k] for k in ("origin", "model", "epoch", "config")}, best)
        atomic_torch_save(ck, last)
        atomic_torch_save(ck, os.path.join(out, "checkpoints", f"backup_{ep % 2}.pth"))   # if a lost VM leaves last.pth cut on Drive (tools/pick_checkpoint.py)
        elog.write({"epoch": ep, "train_auc_dota": round(tr[0], 5), "train_auc_cap": round(tr[1], 5), **{f"train_{k}": round(v, 5) for k, v in tot.items()}, **{f"val_{k}": m[k] for k in KEYS},
                    "is_best": is_best, "elapsed_h": round(ck["elapsed_s"] / 3600, 4)})
        log.info(f"=== epoch {ep}: train AUC DoTA {tr[0]:.4f} CAP {tr[1]:.4f} | val " + " ".join(f"{k} {m[k]:.4f}" for k in KEYS) + f" | best {best_m:.4f}@{best_ep} | {ck['elapsed_s'] / 3600:.2f} h")


if __name__ == "__main__":
    main()
