"""TASK2 Phase 1: VideoMAE MAE pretraining from random init on DoTA-train videos (labels never used for training).

  torchrun --standalone --nproc_per_node=2 -m src.vmae.pretrain --config configs/videomae_s_mae.yaml
  ... --resume                       continue from <out>/checkpoints/last.pth
  ... --max-steps 300 --out-suffix _bench    short end-to-end throughput run (separate output dir)

Outputs (<out> = output_dir): logs/{steps,eval,gpu}.csv, train.log; checkpoints/last.pth (+optimizer);
milestones/epXXXX.pth (weights only, full MAE incl. decoder); plots/ (curves, recon grids, PCA maps, + .npz);
summary.json. Val videos are used only to monitor reconstruction loss (no gradient); val labels are used only for
the normal-vs-accident reconstruction ANALYSIS curve. Test videos are never touched.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from ..data import load_index, make_splits
from ..utils import CSVLog, GPUMonitor, atomic_json, atomic_torch_save, environment_info, setup_logger
from .data_mae import ClipDataset, StreamSampler, gpu_clip_transform
from .models import VideoMAE, count_params, tube_mask
from .viz import plot_mae_curves, save_pca_maps, save_recon_grid

STEP_FIELDS = ["global_step", "epoch", "train_loss", "lr", "grad_norm", "clips_per_s", "s_per_step",
               "gpu_mem_alloc_gib", "gpu_mem_peak_gib", "elapsed_h", "eta_h"]
EVAL_RATIOS = [0.5, 0.75, 0.9, 0.95]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/videomae_s_mae.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--set", nargs="*", default=[])
    return ap.parse_args()


def apply_overrides(cfg, sets):
    for s in sets:
        k, v = s.split("=", 1); d = cfg
        for kk in k.split(".")[:-1]:
            d = d[kk]
        d[k.split(".")[-1]] = yaml.safe_load(v)
    return cfg


class FixedClips(torch.utils.data.Dataset):
    """Deterministic (video, start) clips for evaluation; returns uint8 [T,H,W,3]."""

    def __init__(self, items, cache_dir, T):
        self.items, self.cache_dir, self.T = items, cache_dir, T

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        v, s = self.items[k]
        a = np.load(os.path.join(self.cache_dir, v + ".npy"), mmap_mode="r")
        idx = np.clip(np.arange(s, s + self.T), 0, a.shape[0] - 1)
        return torch.from_numpy(np.ascontiguousarray(a[idx]))


def build_eval_sets(index, splits, T, seed):
    rng = np.random.default_rng(seed)

    def rand_items(videos, per):
        out = []
        for v in videos:
            n = index[v]["num_frames"]
            for _ in range(per):
                out.append((v, int(rng.integers(0, max(1, n - T + 1)))))
        return out
    tr_sub = sorted(rng.choice(splits["train"], size=len(splits["val"]), replace=False).tolist())
    sets = {"val": rand_items(splits["val"], 2), "train_fixed": rand_items(tr_sub, 2)}
    normal, accident = [], []
    for v in splits["val"]:                       # analysis only: uses val annotations, never train labels/test
        a = index[v].get("anomaly_start"); n = index[v]["num_frames"]
        if a is None or a < 0:
            continue
        if a >= T:
            normal.append((v, a - T))             # 16 frames that end right before the accident onset
        if a + T <= n:
            accident.append((v, a))               # 16 frames starting at the onset
    sets["val_normal"], sets["val_accident"] = normal, accident
    return sets


@torch.no_grad()
def eval_loss(model, items, cache_dir, cfg, ratio, dev, seed=0, bs=128):
    T, S = cfg["data"]["num_frames"], cfg["data"]["input_size"]
    dl = torch.utils.data.DataLoader(FixedClips(items, cache_dir, T), batch_size=bs, num_workers=6)
    g = torch.Generator(dev).manual_seed(seed)
    tot, n = 0.0, 0
    model.eval()
    for x in dl:
        x = gpu_clip_transform(x.to(dev, non_blocking=True), S, train=False)
        m = tube_mask(x.shape[0], model.encoder.patch_embed.grid, ratio, dev, g)
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = model(x, m)
        tot += loss.item() * x.shape[0]; n += x.shape[0]
    model.train()
    return tot / max(n, 1)


def main():
    args = parse()
    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    D, M, TR, LG = cfg["data"], cfg["model"], cfg["train"], cfg["logging"]
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    seed = TR["seed"]
    random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)

    out = cfg["output_dir"] + args.out_suffix
    if rank == 0:
        if os.path.exists(os.path.join(out, "logs", "steps.csv")) and not args.resume and not args.max_steps:
            raise SystemExit(f"{out} already has a run; use --resume")
        for d in ["checkpoints", "milestones", "logs", "plots/recon", "plots/pca"]:
            os.makedirs(os.path.join(out, d), exist_ok=True)
        yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    if ddp:
        dist.barrier()
    log = setup_logger(os.path.join(out, "logs", "train.log"), rank)

    index = load_index(D["cache_dir"])
    splits = make_splits(index, D["official_dir"], D["val_fraction"], seed)
    n_vid = len(splits["train"])
    B = TR["batch_size_per_gpu"]; GB = B * world
    steps_per_epoch = n_vid / GB
    total_steps = math.ceil(TR["epochs"] * steps_per_epoch)
    warm_steps = math.ceil(TR["warmup_epochs"] * steps_per_epoch)
    lr_peak = TR["base_lr"] * GB / 256
    ep_to_step = lambda e: math.ceil(e * steps_per_epoch)
    milestone_steps = {ep_to_step(e): e for e in TR["milestones"]}
    eval_steps = {ep_to_step(e): e for e in range(LG["eval_every_epochs"], TR["epochs"] + 1, LG["eval_every_epochs"])}
    viz_steps = {ep_to_step(e): e for e in range(LG["viz_every_epochs"], TR["epochs"] + 1, LG["viz_every_epochs"])}
    eval_steps.update(milestone_steps); viz_steps.update(milestone_steps)

    model = VideoMAE(M["arch"], D["input_size"], M["patch"], D["num_frames"], M["tubelet"], M["decoder_depth"],
                     M["norm_pix_target"]).to(dev)
    grid = model.encoder.patch_embed.grid
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n_.endswith(".bias") or "mask_token" in n_ else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": TR["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr_peak, betas=tuple(TR["betas"]))
    start_step, elapsed_prev = 0, 0.0
    last_path = os.path.join(out, "checkpoints", "last.pth")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_step, elapsed_prev = ck["global_step"], ck["elapsed_s"]
        log.info(f"resumed from step {start_step} (epoch {start_step / steps_per_epoch:.1f})")
    dmodel = DDP(model, device_ids=[local]) if ddp else model

    ds = ClipDataset(splits["train"], D["cache_dir"], D["num_frames"], D["frame_stride"])
    sampler = StreamSampler(n_vid, rank, world, B, seed, start_step)

    def wif(wid):
        s = (torch.initial_seed() + wid) % 2**32
        np.random.seed(s); random.seed(s)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, sampler=sampler, num_workers=D["num_workers"], pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4, worker_init_fn=wif)

    eval_sets = build_eval_sets(index, splits, D["num_frames"], seed) if rank == 0 else None
    if rank == 0:
        atomic_json({"environment": environment_info(), "params_total": count_params(model),
                     "params_encoder": count_params(model.encoder), "train_videos": n_vid,
                     "global_batch": GB, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                     "warmup_steps": warm_steps, "lr_peak": lr_peak, "grid": grid,
                     "eval_set_sizes": {k: len(v) for k, v in eval_sets.items()}},
                    os.path.join(out, "run_info.json"))
        steps_log = CSVLog(os.path.join(out, "logs", "steps.csv"), STEP_FIELDS)
        eval_fields = ["global_step", "epoch", "train_fixed_loss", "val_loss", "val_loss_normal_clips",
                       "val_loss_accident_clips"] + [f"val_loss_mask{r}" for r in EVAL_RATIOS] + ["elapsed_h"]
        eval_log = CSVLog(os.path.join(out, "logs", "eval.csv"), eval_fields)
        gpumon = GPUMonitor(os.path.join(out, "logs", "gpu.csv"), LG["gpu_log_interval_s"]); gpumon.start()
        # fixed visualization clips: 4 val + 4 train (same clips at every viz point -> progression figures)
        viz_items = {"val": eval_sets["val"][0:16:4], "train": eval_sets["train_fixed"][0:16:4]}
        viz_clips = {k: gpu_clip_transform(torch.stack([FixedClips(v, D["cache_dir"], D["num_frames"])[i] for i in range(len(v))]).to(dev),
                                           D["input_size"], train=False) for k, v in viz_items.items()}
        viz_mask = tube_mask(4, grid, M["mask_ratio"], dev, torch.Generator(dev).manual_seed(123))
        log.info(f"params total {count_params(model)/1e6:.2f}M encoder {count_params(model.encoder)/1e6:.2f}M | "
                 f"global batch {GB} | {steps_per_epoch:.2f} steps/epoch | total {total_steps} steps | lr {lr_peak:.2e}")

    def lr_at(step):
        if step < warm_steps:
            return lr_peak * (step + 1) / warm_steps
        prog = min(1.0, (step - warm_steps) / max(1, total_steps - warm_steps))
        return TR["min_lr"] + (lr_peak - TR["min_lr"]) * 0.5 * (1 + math.cos(math.pi * prog))

    def save_last(step, elapsed):
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "global_step": step,
                           "epoch": step / steps_per_epoch, "elapsed_s": elapsed, "config": cfg}, last_path)

    def do_eval(step, ep, elapsed):
        row = {"global_step": step, "epoch": ep, "elapsed_h": round(elapsed / 3600, 4)}
        row["train_fixed_loss"] = eval_loss(model, eval_sets["train_fixed"], D["cache_dir"], cfg, M["mask_ratio"], dev)
        row["val_loss"] = eval_loss(model, eval_sets["val"], D["cache_dir"], cfg, M["mask_ratio"], dev)
        row["val_loss_normal_clips"] = eval_loss(model, eval_sets["val_normal"], D["cache_dir"], cfg, M["mask_ratio"], dev)
        row["val_loss_accident_clips"] = eval_loss(model, eval_sets["val_accident"], D["cache_dir"], cfg, M["mask_ratio"], dev)
        for r in EVAL_RATIOS:
            row[f"val_loss_mask{r}"] = eval_loss(model, eval_sets["val"], D["cache_dir"], cfg, r, dev)
        eval_log.write({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        log.info(f"[eval ep {ep}] train_fixed {row['train_fixed_loss']:.4f} val {row['val_loss']:.4f} "
                 f"normal {row['val_loss_normal_clips']:.4f} accident {row['val_loss_accident_clips']:.4f}")

    def do_viz(ep):
        for k, c in viz_clips.items():
            save_recon_grid(model, c, viz_mask, os.path.join(out, "plots", "recon", f"recon_{k}_ep{ep:04d}.png"),
                            f"MAE reconstruction ({k} clips, mask {M['mask_ratio']}) - epoch {ep}")
        save_pca_maps(model, viz_clips["val"], os.path.join(out, "plots", "pca", f"pca_val_ep{ep:04d}.png"),
                      f"Encoder feature PCA (val clips) - epoch {ep}")

    if rank == 0 and start_step == 0 and not args.max_steps:
        do_viz(0); do_eval(0, 0, 0.0)          # epoch-0 reference (random init)

    t_start = time.time(); t_last_ck = t_start; t_log = t_start
    loss_acc, n_acc, gn = 0.0, 0, 0.0
    stop_step = min(total_steps, start_step + args.max_steps) if args.max_steps else total_steps
    torch.cuda.reset_peak_memory_stats(dev)
    it = iter(dl)
    step = start_step
    while step < stop_step:
        x = next(it)[0].to(dev, non_blocking=True)
        x = gpu_clip_transform(x, D["input_size"], train=True, scale=tuple(D["crop_scale"]),
                               ratio=tuple(D["crop_ratio"]), hflip=D["hflip"])
        mask = tube_mask(B, grid, M["mask_ratio"], dev)
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step)
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = dmodel(x, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), TR["grad_clip"]).item()
        opt.step()
        step += 1
        loss_acc += loss.item(); n_acc += 1
        elapsed = elapsed_prev + time.time() - t_start
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")
        if rank == 0 and (step % LG["step_log_interval"] == 0 or step == stop_step):
            now = time.time(); dt = now - t_log; t_log = now
            sps = (n_acc * GB) / dt
            steps_left = total_steps - step
            steps_log.write({"global_step": step, "epoch": round(step / steps_per_epoch, 3),
                             "train_loss": round(loss_acc / n_acc, 6), "lr": lr_at(step - 1), "grad_norm": round(gn, 4),
                             "clips_per_s": round(sps, 1), "s_per_step": round(dt / n_acc, 4),
                             "gpu_mem_alloc_gib": round(torch.cuda.memory_allocated(dev) / 2**30, 3),
                             "gpu_mem_peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                             "elapsed_h": round(elapsed / 3600, 4), "eta_h": round(steps_left * dt / n_acc / 3600, 3)})
            loss_acc, n_acc = 0.0, 0
        # time budget
        over = elapsed / 3600 > TR["max_training_hours"]
        if rank == 0:
            if step in eval_steps:
                do_eval(step, eval_steps[step], elapsed)
            if step in viz_steps:
                do_viz(viz_steps[step]); plot_mae_curves(os.path.join(out, "plots"), os.path.join(out, "logs", "steps.csv"),
                                                         os.path.join(out, "logs", "eval.csv"), os.path.join(out, "logs", "gpu.csv"))
            if step in milestone_steps:
                atomic_torch_save({"model": model.state_dict(), "epoch": milestone_steps[step], "global_step": step,
                                   "config": cfg}, os.path.join(out, "milestones", f"ep{milestone_steps[step]:04d}.pth"))
                log.info(f"milestone saved: epoch {milestone_steps[step]}")
            if time.time() - t_last_ck > LG["last_ckpt_minutes"] * 60 or step in milestone_steps or step == stop_step or over:
                save_last(step, elapsed); t_last_ck = time.time()
        if ddp:
            flag = torch.tensor([int(over)], device=dev); dist.broadcast(flag, 0); over = bool(flag.item())
        if over:
            log.warning(f"time budget reached at step {step}; stopping"); break

    if rank == 0:
        elapsed = elapsed_prev + time.time() - t_start
        plot_mae_curves(os.path.join(out, "plots"), os.path.join(out, "logs", "steps.csv"),
                        os.path.join(out, "logs", "eval.csv"), os.path.join(out, "logs", "gpu.csv"))
        atomic_json({"status": "completed" if step >= total_steps else ("bench" if args.max_steps else "stopped"),
                     "global_step": step, "epoch": step / steps_per_epoch, "training_hours": elapsed / 3600,
                     "peak_gpu_mem_gib": torch.cuda.max_memory_allocated(dev) / 2**30},
                    os.path.join(out, "summary.json"))
        log.info(f"done: step {step}, epoch {step / steps_per_epoch:.1f}, {elapsed/3600:.2f} h")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
