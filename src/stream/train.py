"""Train / evaluate the streaming detector.
  python -m src.stream.train --config configs/stream_v2.yaml --set output_dir=... model.memory=true ...
  python -m src.stream.train --config <out>/config.yaml --eval val|test      (best checkpoint)
Same command + --resume continues from the last finished epoch. The test split is never touched during training.
Runs on CPU too (float32), for tests only.
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from ..data import gpu_normalize, load_index, make_splits
from ..utils import CSVLog, GPUMonitor, atomic_json, atomic_torch_save, setup_logger
from .data import DoTASequences, age_phase_weights
from .losses import distill, phase_ce, ranking, region_bce
from .metrics import summarize
from .model import build_stream_model, during_logit

LOSSES = ["ce", "rank_boundary", "rank_position", "region", "distill"]
METRICS = ["pm_auc", "auc", "auc_t15", "pm_auc_ego", "pm_auc_nonego"]


@torch.no_grad()
def score_videos(model, ds, device, amp, workers=0):
    """Whole clips, one view. Returns a frame-level DataFrame."""
    was = model.training; model.eval(); rows = []
    for b in DataLoader(ds, batch_size=1, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = model(gpu_normalize(b["x"].to(device)))["logits"]
        i = int(b["video"][0]); p = torch.sigmoid(during_logit(lg))[0].cpu().numpy()
        rows.append(pd.DataFrame({"video_id": ds.videos[i], "frame_id": np.arange(len(p)), "ground_truth": (ds.labels[i] > 0).astype(int), "anomaly_score": p}))
    model.train(was)
    return pd.concat(rows, ignore_index=True)


def frame_metrics(df, index):
    ego = df.video_id.map(lambda v: bool(index[v]["ego"])).to_numpy()
    return summarize(pd.factorize(df.video_id)[0], df.frame_id.to_numpy(), df.ground_truth.to_numpy(), df.anomaly_score.to_numpy(), ego)


def load_weights(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("origin") == "scratch_run", "only checkpoints produced by this repository may be loaded"
    model.load_state_dict(ck["model"]); return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--eval", choices=["val", "test"])
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1); *ks, last = k.split("."); d = cfg
        for q in ks:
            d = d[q]
        assert last in d, f"unknown config key {k}"
        d[last] = yaml.safe_load(v)
    D, M, TR, W = cfg["data"], cfg["model"], cfg["train"], cfg["loss"]; out = cfg["output_dir"]
    cuda = torch.cuda.is_available(); device = torch.device("cuda" if cuda else "cpu")
    for s in ("checkpoints", "logs", "predictions", "reports"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    last, best = (os.path.join(out, "checkpoints", f) for f in ("last.pth", "best.pth"))
    random.seed(TR["seed"]); np.random.seed(TR["seed"]); torch.manual_seed(TR["seed"])
    index = load_index(D["cache_dir"])
    if D["split_dir"]:
        splits = {s: open(os.path.join(D["split_dir"], f"{s}_videos.txt")).read().split() for s in ("train", "val", "test")}
        assert not (set(splits["train"]) & (set(splits["val"]) | set(splits["test"]))) and not set(splits["val"]) & set(splits["test"])
    else:
        splits = make_splits(index, D["official_dir"], D["val_fraction"], TR["seed"])
    model = build_stream_model(M).to(device)
    ev = lambda s: DoTASequences(index, splits[s], D["cache_dir"], size=D["input_size"])

    if a.eval:
        ck = load_weights(model, best); df = score_videos(model, ev(a.eval), device, cuda, D["num_workers"])
        df.to_csv(os.path.join(out, "predictions", f"{a.eval}_best.csv.gz"), index=False)
        m = frame_metrics(df, index); m["epoch"] = ck["epoch"] - 1
        atomic_json(m, os.path.join(out, "reports", f"{a.eval}_metrics.json")); print(json.dumps(m, indent=1)); return

    if os.path.exists(last) and not a.resume:
        sys.exit(f"{out} already contains a run: use --resume or another output_dir")
    log = setup_logger(os.path.join(out, "logs", "training.log")); yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    assert not (W["region"] and not M["region"]), "loss.region needs model.region"
    ds = DoTASequences(index, splits["train"], D["cache_dir"], D["official_dir"], D["seq_len"], D["input_size"], True, D["repeats"],
                       tuple(D["crop_scale"]), tuple(D["crop_ratio"]), D["hflip"], boxes=W["region"] > 0)
    val = ev("val"); cw = torch.from_numpy(age_phase_weights(ds.phases, D["seq_len"], M["phases"], balance=TR["age_balance"])).to(device)
    teacher = None
    if W["distill"]:
        tcfg = yaml.safe_load(open(os.path.join(TR["teacher"], "config.yaml")))["model"]; assert tcfg["phases"] == M["phases"]
        teacher = build_stream_model(tcfg).to(device).eval().requires_grad_(False); load_weights(teacher, os.path.join(TR["teacher"], "checkpoints", "best.pth"))
    groups = [[], []]
    for p in model.parameters():
        groups[p.ndim <= 1].append(p)
    opt = torch.optim.AdamW([{"params": groups[0], "weight_decay": TR["weight_decay"]}, {"params": groups[1], "weight_decay": 0.0}], lr=TR["learning_rate"])
    steps = len(ds) // TR["batch_size"]; assert steps, "fewer sequences than one batch"
    warm, total = steps * TR["warmup_epochs"], steps * TR["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
    ep0, gs, best_m, best_ep, spent = 0, 0, -1.0, -1, 0.0
    if a.resume and os.path.exists(last):
        ck = load_weights(model, last); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        ep0, gs, best_m, best_ep, spent = ck["epoch"], ck["global_step"], ck["best"], ck["best_epoch"], ck["elapsed_s"]
    log.info(f"params {sum(p.numel() for p in model.parameters()):,} | encoder receptive field {model.encoder.receptive_field} frames | online {model.online} | "
             f"train {len(splits['train'])} videos, {steps} steps/epoch | val {len(splits['val'])} | device {device}")
    slog = CSVLog(os.path.join(out, "logs", "train_steps.csv"), ["global_step", "epoch", "loss", *LOSSES, "grad_norm", "lr", "frames_per_s", "peak_mem_gib"])
    elog = CSVLog(os.path.join(out, "logs", "epoch_metrics.csv"), ["epoch", "train_loss", *[f"train_{l}" for l in LOSSES], "val_loss", *[f"val_{m}" for m in METRICS], "is_best", "elapsed_h"])
    if cuda:
        torch.backends.cudnn.benchmark = True; GPUMonitor(os.path.join(out, "logs", "gpu_metrics.csv")).start()
    t0 = time.time()
    for ep in range(ep0, TR["epochs"]):
        random.seed(TR["seed"] * 1000 + ep); torch.manual_seed(TR["seed"] * 1000 + ep)       # workers are seeded from torch
        dl = DataLoader(ds, TR["batch_size"], shuffle=True, drop_last=True, num_workers=D["num_workers"], pin_memory=cuda)
        model.train(); acc, n_acc, tw, nw = np.zeros(1 + len(LOSSES)), 0, time.time(), 0
        for b in dl:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            x = gpu_normalize(b["x"], train=True, jitter=D["color_jitter"]); B, T = b["phase"].shape
            mask = torch.arange(T, device=device)[None] < b["length"][:, None]
            reset = random.randint(1, T - 1) if model.online and random.random() < TR["reset_prob"] else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                o = model(x, b["length"], reset)
                if teacher is not None:
                    with torch.no_grad():
                        tl = teacher(x, b["length"])["logits"]
            L = {"ce": phase_ce(o["logits"], b["phase"], mask, cw)}
            if W["rank_boundary"] or W["rank_position"]:
                L["rank_boundary"], L["rank_position"] = ranking(o["logits"], b["phase"], mask, b["t"], b["video"], W["rank_window"])
            if W["region"]:
                L["region"] = region_bce(o["cells"], b["cells"], mask)
            if teacher is not None:
                L["distill"] = distill(o["logits"], tl, mask, W["distill_tau"])
            loss = sum(W[k] * v for k, v in L.items())
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), TR["gradient_clip_norm"]); opt.step(); sched.step()
            gs += 1; vals = torch.stack([loss.detach(), *[L[k].detach() if k in L else loss.new_zeros(()) for k in LOSSES]]).cpu().numpy()
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"non-finite loss at step {gs}: {vals}")
            acc += vals; n_acc += 1; nw += B * T
            if gs % TR["log_every"] == 0 or gs == 1:
                r = dict(zip(["loss", *LOSSES], vals.round(5)), global_step=gs, epoch=ep, grad_norm=round(float(gn), 3), lr=sched.get_last_lr()[0],
                         frames_per_s=round(nw / (time.time() - tw), 1), peak_mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None)
                slog.write(r); tw, nw = time.time(), 0
                log.info(f"ep {ep} step {gs - ep * steps}/{steps} loss {vals[0]:.4f} gn {gn:.2f} {r['frames_per_s']} frames/s mem {r['peak_mem_gib']}")
        df = score_videos(model, val, device, cuda, D["num_workers"]); m = frame_metrics(df, index)
        q = df.anomaly_score.clip(1e-6, 1 - 1e-6); vl = float(-(np.log(q) * df.ground_truth + np.log(1 - q) * (1 - df.ground_truth)).mean())
        df.to_csv(os.path.join(out, "predictions", f"val_epoch{ep:02d}.csv.gz"), index=False)
        score = m[TR["checkpoint_metric"]]; is_best = score > best_m
        if is_best:
            best_m, best_ep = score, ep
        ck = {"origin": "scratch_run", "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "epoch": ep + 1,
              "global_step": gs, "best": best_m, "best_epoch": best_ep, "elapsed_s": spent + time.time() - t0, "config": cfg}
        atomic_torch_save(ck, last)
        if is_best:
            atomic_torch_save({k: ck[k] for k in ("origin", "model", "epoch", "config")}, best)
        acc /= n_acc
        elog.write({"epoch": ep, "train_loss": round(acc[0], 5), **{f"train_{k}": round(v, 5) for k, v in zip(LOSSES, acc[1:])}, "val_loss": round(vl, 5),
                    **{f"val_{k}": round(m[k], 5) for k in METRICS}, "is_best": is_best, "elapsed_h": round(ck["elapsed_s"] / 3600, 4)})
        log.info(f"=== epoch {ep}: train loss {acc[0]:.4f} | val " + " ".join(f"{k} {m[k]:.4f}" for k in METRICS) + f" | best {best_m:.4f}@{best_ep} | {ck['elapsed_s']/3600:.2f} h")
        if TR["early_stopping_patience"] and ep - best_ep >= TR["early_stopping_patience"]:
            log.info("early stopping"); break


if __name__ == "__main__":
    main()
