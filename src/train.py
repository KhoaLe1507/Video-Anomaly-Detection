"""R(2+1)D-18 from scratch on DoTA. Single GPU:  python -m src.train --config configs/r2plus1d_scratch.yaml
DDP (2 GPUs):  torchrun --standalone --nproc_per_node=2 -m src.train --config configs/r2plus1d_scratch.yaml
Resume:        same command + --resume   (loads <out>/checkpoints/last.pth, continues mid-epoch)
"""
import argparse, copy, glob, json, math, os, random, shutil, sys, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import DoTAWindows, EpochShardSampler, gpu_normalize, load_index, make_splits
from .engine import SIMPLETAD_MIN_T, final_evaluation, frame_set_metrics, predict, predictions_frame
from .model import build_model, count_params
from .utils import (CSVLog, GPUMonitor, atomic_json, atomic_torch_save, binary_metrics, environment_info,
                    plot_training_curves, setup_logger)

STEP_FIELDS = ["global_step", "epoch", "step_in_epoch", "train_loss", "lr", "batch_size_global", "grad_norm",
               "gpu_mem_alloc_gib", "gpu_mem_peak_gib", "samples_per_s", "s_per_step", "elapsed_h", "eta_epoch_h", "eta_total_h"]
EPOCH_FIELDS = ["epoch", "train_loss", "train_acc", "train_auc", "val_loss", "val_auc", "val_ap", "val_f1", "val_threshold",
                "val_auc_all_frames", "lr", "epoch_time_h", "elapsed_h", "peak_gpu_mem_gib", "best_val_auc", "is_best", "train_samples"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/r2plus1d_scratch.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="allow reusing a non-empty output dir without resume")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=10 data.num_frames=16")
    return ap.parse_args()


def apply_overrides(cfg, sets):
    for s in sets:
        k, v = s.split("=", 1); d = cfg; ks = k.split(".")
        for kk in ks[:-1]:
            d = d[kk]
        d[ks[-1]] = yaml.safe_load(v)
    return cfg


def lr_lambda_factory(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1 + math.cos(math.pi * prog))
    return f


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def main():
    args = parse()
    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local); device = torch.device("cuda", local)
    D, M, TR, LG = cfg["data"], cfg["model"], cfg["train"], cfg["logging"]
    assert M["pretrained"] is False, "this experiment forbids pretrained weights"
    out = cfg["output_dir"]
    ck_dir, log_dir = os.path.join(out, "checkpoints"), os.path.join(out, "logs")
    last_path, best_path = os.path.join(ck_dir, "last.pth"), os.path.join(ck_dir, "best.pth")
    if rank == 0:
        if os.path.exists(os.path.join(log_dir, "epoch_metrics.csv")) and not args.resume and not args.overwrite:
            sys.exit(f"{out} already contains a run. Use --resume to continue or a new output_dir (or --overwrite).")
        for d in ["checkpoints/periodic", "logs", "predictions/validation", "predictions/test", "plots", "reports", "splits"]:
            os.makedirs(os.path.join(out, d), exist_ok=True)
    if ddp:
        dist.barrier()
    log = setup_logger(os.path.join(log_dir, "training.log"), rank)

    seed = TR["seed"]
    random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    # ---------------- data
    index = load_index(D["cache_dir"])
    splits = make_splits(index, D["official_dir"], D["val_fraction"], seed, os.path.join(out, "splits") if rank == 0 else None)
    if D.get("train_subset"):   # optional: train on a subset of the train videos (TIME-VAD-scratch cross-fitting folds)
        keep = {l.strip() for l in open(D["train_subset"]) if l.strip()}
        assert keep <= set(splits["train"]), "train_subset must only contain train-split videos"
        splits["train"] = [v for v in splits["train"] if v in keep]
        if rank == 0:
            open(os.path.join(out, "splits", "train_videos.txt"), "w").write("\n".join(splits["train"]) + "\n")
    common = dict(index=index, cache_dir=D["cache_dir"], num_frames=D["num_frames"], stride=D["frame_stride"], input_size=D["input_size"])
    train_ds = DoTAWindows(videos=splits["train"], train=True, crop_scale=tuple(D["crop_scale"]), crop_ratio=tuple(D["crop_ratio"]), hflip=D["hflip"], **common)
    val_ds = DoTAWindows(videos=splits["val"], **common)
    test_ds = DoTAWindows(videos=splits["test"], **common)
    bs = TR["batch_size_per_gpu"]; accum = TR["gradient_accumulation"]
    sampler = EpochShardSampler(len(train_ds), rank, world, seed, D["samples_per_epoch"], batch_size=bs * accum)
    train_dl = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=D["num_workers"], pin_memory=True,
                          drop_last=True, persistent_workers=False, prefetch_factor=4,
                          worker_init_fn=lambda w: (random.seed(seed * 1000 + rank * 100 + w), np.random.seed(seed * 1000 + rank * 100 + w)))
    steps_per_epoch = len(sampler) // (bs * accum)
    global_bs = bs * accum * world

    # ---------------- model / optim
    model = build_model(M["num_classes"], M.get("embed_dim"), M.get("embed_dropout", 0.0)).to(device)
    n_total, n_train = count_params(model)
    if TR["channels_last"]:
        model = model.to(memory_format=torch.channels_last_3d)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim <= 1 else decay).append(p_)
    lr = TR["learning_rate"] * global_bs / TR["lr_ref_batch"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": TR["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.999), fused=True)
    total_steps = steps_per_epoch * TR["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(steps_per_epoch * TR["warmup_epochs"], total_steps))
    pos = train_ds.targets.mean()
    cw = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float32, device=device) if TR["class_weighting"] == "inverse_frequency" else None
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=TR["label_smoothing"])
    amp_dtype = torch.bfloat16 if TR["mixed_precision"] == "bf16" else (torch.float16 if TR["mixed_precision"] == "fp16" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    net = DDP(model, device_ids=[local], gradient_as_bucket_view=True) if ddp else model
    if TR.get("compile"):
        net = torch.compile(net)

    # ---------------- resume
    start_epoch, start_step_in_epoch, global_step, best_auc, best_epoch, bad_epochs, elapsed_before = 0, 0, 0, -1.0, -1, 0, 0.0
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        assert ck.get("origin") == "scratch_run", "refusing to load a checkpoint not produced by this pipeline"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_epoch, start_step_in_epoch, global_step = ck["epoch"], ck["step_in_epoch"], ck["global_step"]
        best_auc, best_epoch, bad_epochs, elapsed_before = ck["best_val_auc"], ck["best_epoch"], ck["bad_epochs"], ck["elapsed_s"]
        try:
            r = ck["rng"][rank] if isinstance(ck["rng"], list) else ck["rng"]
            random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"]); torch.cuda.set_rng_state_all(r["cuda"])
        except Exception as e:
            log.warning(f"RNG state not restored: {e}")
        log.info(f"RESUMED from {last_path}: epoch {start_epoch} step_in_epoch {start_step_in_epoch} global_step {global_step} best_auc {best_auc:.4f}")
    elif args.resume:
        log.warning("--resume given but no last.pth found: starting fresh")

    if rank == 0:
        yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
        env = environment_info(); env.update(world_size=world, ddp=ddp, params_total=n_total, params_trainable=n_train,
                                             global_batch=global_bs, lr_scaled=lr, steps_per_epoch=steps_per_epoch,
                                             train_windows=len(train_ds), val_windows=len(val_ds), test_windows=len(test_ds),
                                             train_videos=len(splits["train"]), val_videos=len(splits["val"]), test_videos=len(splits["test"]),
                                             train_pos_rate=float(pos), class_weights=cw.tolist() if cw is not None else None)
        atomic_json(env, os.path.join(out, "environment.json"))
        log.info(f"params total={n_total:,} trainable={n_train:,} | world={world} global_batch={global_bs} lr={lr:.2e} "
                 f"| steps/epoch={steps_per_epoch} | windows train={len(train_ds):,} val={len(val_ds):,} test={len(test_ds):,} | pos_rate={pos:.3f}")
        step_log = CSVLog(os.path.join(log_dir, "train_steps.csv"), STEP_FIELDS)
        epoch_log = CSVLog(os.path.join(log_dir, "epoch_metrics.csv"), EPOCH_FIELDS)
        gpu_mon = GPUMonitor(os.path.join(log_dir, "gpu_metrics.csv"), LG["gpu_log_interval_s"]); gpu_mon.start()

    t_start = time.time()
    budget_s = (TR["max_training_hours"] - TR["reserve_hours"]) * 3600
    elapsed = lambda: elapsed_before + time.time() - t_start
    epoch_times = []
    status = "running"

    def save_ckpt(path, epoch, step_in_epoch, extra=None):
        rngs = [None] * world
        if ddp:
            dist.all_gather_object(rngs, rng_state())
        else:
            rngs = [rng_state()]
        if rank == 0:
            ck = {"origin": "scratch_run", "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                  "scaler": scaler.state_dict() if scaler.is_enabled() else None, "epoch": epoch, "step_in_epoch": step_in_epoch,
                  "global_step": global_step, "best_val_auc": best_auc, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                  "elapsed_s": elapsed(), "config": cfg, "rng": rngs}
            if extra: ck.update(extra)
            atomic_torch_save(ck, path)

    def write_summary(epochs_done, extra=None):
        if rank != 0:
            return
        s = {"model": "torchvision r2plus1d_18 (R(2+1)D-18), fc->2", "initialization": "random (weights=None)", "pretrained_weights": "none",
             "seed": seed, "dataset": "DoTA (Kaggle mirror of official 10FPS frames; validated vs official annotations)",
             "split": {k: len(v) for k, v in splits.items()}, "split_files": os.path.join(out, "splits"),
             "params_total": n_total, "params_trainable": n_train, "frames_per_window": D["num_frames"], "resolution": D["input_size"],
             "epochs_planned": TR["epochs"], "epochs_completed": epochs_done, "global_step": global_step,
             "training_hours": round(elapsed() / 3600, 4), "best_val_auc": best_auc if best_auc >= 0 else None, "best_epoch": best_epoch,
             "best_checkpoint": best_path if os.path.exists(best_path) else None, "last_checkpoint": last_path,
             "hardware": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "world_size": world,
             "throughput_clips_per_s": thr_hist[-1] if thr_hist else None, "status": status, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        if extra: s.update(extra)
        atomic_json(s, os.path.join(out, "reports", "experiment_summary.json"))

    thr_hist = []
    epoch = start_epoch
    try:
        for epoch in range(start_epoch, TR["epochs"]):
            skip = start_step_in_epoch if epoch == start_epoch else 0
            sampler.set_epoch(epoch, skip * bs * accum)
            torch.cuda.reset_peak_memory_stats(device)
            net.train(); t_ep = time.time(); t_win = time.time(); win_samples = 0
            run_loss = torch.zeros((), device=device); run_n = 0
            ep_scores, ep_targets, ep_loss_sum, ep_n = [], [], torch.zeros((), device=device), 0
            step_in_epoch = skip
            opt.zero_grad(set_to_none=True)
            for it, (x, y, _) in enumerate(train_dl):
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                x = gpu_normalize(x, train=True, jitter=D["color_jitter"])
                if TR["channels_last"]:
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                sync = (it + 1) % accum == 0
                ctx = net.no_sync() if (ddp and not sync and not TR.get("compile")) else torch.autocast("cuda", enabled=False)
                with ctx:
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        logits = net(x)
                        loss = crit(logits.float(), y)
                    scaler.scale(loss / accum).backward()
                with torch.no_grad():
                    ep_scores.append(torch.softmax(logits.detach().float(), 1)[:, 1]); ep_targets.append(y)
                    ep_loss_sum += loss.detach() * len(y); ep_n += len(y); run_loss += loss.detach(); run_n += 1
                if not sync:
                    continue
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), TR["gradient_clip_norm"])
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                global_step += 1; step_in_epoch += 1; win_samples += bs * accum * world
                if global_step == 1 or global_step % LG["step_log_interval"] == 0:
                    if ddp:
                        dist.all_reduce(run_loss); run_loss /= world
                    torch.cuda.synchronize(); dt = time.time() - t_win
                    sps = win_samples / dt; thr_hist.append(sps)
                    rem_ep = (steps_per_epoch - step_in_epoch) * dt / max(1, win_samples / global_bs)
                    if rank == 0:
                        row = {"global_step": global_step, "epoch": epoch, "step_in_epoch": step_in_epoch, "train_loss": round(run_loss.item() / max(1, run_n), 5),
                               "lr": sched.get_last_lr()[0], "batch_size_global": global_bs, "grad_norm": round(float(gnorm), 4),
                               "gpu_mem_alloc_gib": round(torch.cuda.memory_allocated(device) / 2**30, 3), "gpu_mem_peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                               "samples_per_s": round(sps, 1), "s_per_step": round(dt / max(1, win_samples / global_bs), 4), "elapsed_h": round(elapsed() / 3600, 4),
                               "eta_epoch_h": round(rem_ep / 3600, 3), "eta_total_h": round((rem_ep + (TR["epochs"] - epoch - 1) * steps_per_epoch * dt / max(1, win_samples / global_bs)) / 3600, 3)}
                        step_log.write(row)
                        if global_step % (LG["step_log_interval"] * 4) == 0 or global_step == 1:
                            log.info(f"ep {epoch} step {step_in_epoch}/{steps_per_epoch} gs {global_step} loss {row['train_loss']:.4f} lr {row['lr']:.2e} "
                                     f"gn {row['grad_norm']:.3f} {sps:.0f} clips/s mem {row['gpu_mem_peak_gib']:.2f}GiB eta_ep {row['eta_epoch_h']:.2f}h")
                    run_loss.zero_(); run_n = 0; t_win = time.time(); win_samples = 0
                    if not math.isfinite(row["train_loss"] if rank == 0 else 0.0):
                        raise FloatingPointError("non-finite training loss")
                if global_step % LG["last_ckpt_interval_steps"] == 0 and step_in_epoch < steps_per_epoch:
                    save_ckpt(last_path, epoch, step_in_epoch)
                if elapsed() > budget_s + TR["reserve_hours"] * 3600 * 0.5:
                    log.warning("hard time limit reached mid-epoch; saving and stopping"); status = "stopped_time_budget"
                    save_ckpt(last_path, epoch, step_in_epoch); break
            if status == "stopped_time_budget":
                break
            # ------------- epoch end: train metrics
            sc = torch.cat(ep_scores) if ep_scores else torch.zeros(0, device=device); tg = torch.cat(ep_targets) if ep_targets else torch.zeros(0, dtype=torch.long, device=device)
            if ddp:
                g_sc = [torch.zeros_like(sc) for _ in range(world)]; g_tg = [torch.zeros_like(tg) for _ in range(world)]
                dist.all_gather(g_sc, sc); dist.all_gather(g_tg, tg); sc, tg = torch.cat(g_sc), torch.cat(g_tg)
                dist.all_reduce(ep_loss_sum); ep_n_t = torch.tensor(ep_n, device=device); dist.all_reduce(ep_n_t); ep_n = int(ep_n_t)
            tr_loss = ep_loss_sum.item() / max(1, ep_n)
            sc_np, tg_np = sc.cpu().numpy(), tg.cpu().numpy()
            tr_acc = float(((sc_np >= 0.5) == tg_np).mean()) if len(tg_np) else None
            tr_auc = binary_metrics(tg_np, sc_np).get("auc") if len(tg_np) else None
            # ------------- validation
            k, p, yv, vloss = predict(model, val_ds, cfg["eval"]["batch_size_per_gpu"], device, D["num_workers"], TR["channels_last"], amp_dtype)
            ep_time = time.time() - t_ep; epoch_times.append(ep_time)
            improved = False
            if rank == 0:
                df = predictions_frame(val_ds, index, k, p, yv)
                m = frame_set_metrics(df); ms = m["simpletad_t>=15"]
                val_auc = ms["auc"]
                df.to_csv(os.path.join(out, "predictions", "validation", f"val_epoch{epoch:03d}.csv.gz"), index=False, compression="gzip")
                improved = val_auc > best_auc
            flag = torch.tensor([1 if improved else 0], device=device)
            if ddp:
                dist.broadcast(flag, 0)
            improved = bool(flag.item())
            if improved:
                best_epoch, bad_epochs = epoch, 0
                if rank == 0:
                    best_auc = val_auc
            else:
                bad_epochs += 1
            if ddp:
                b = torch.tensor([best_auc], device=device); dist.broadcast(b, 0); best_auc = float(b.item())
            save_ckpt(last_path, epoch + 1, 0)
            if improved and rank == 0:
                shutil.copyfile(last_path, best_path + ".tmp"); os.replace(best_path + ".tmp", best_path)
            if rank == 0:
                if (epoch + 1) % LG["periodic_every_epochs"] == 0:
                    pp = os.path.join(ck_dir, "periodic", f"epoch{epoch+1:03d}.pth"); shutil.copyfile(last_path, pp)
                    for old in sorted(glob.glob(os.path.join(ck_dir, "periodic", "epoch*.pth")))[:-LG["periodic_keep"]]:
                        os.remove(old)
                peak = torch.cuda.max_memory_allocated(device) / 2**30
                epoch_log.write({"epoch": epoch, "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 5) if tr_acc is not None else None,
                                 "train_auc": round(tr_auc, 5) if tr_auc else None, "val_loss": round(vloss / len(yv), 5), "val_auc": round(val_auc, 5),
                                 "val_ap": round(ms["ap"], 5), "val_f1": round(ms["f1"], 5), "val_threshold": round(ms["threshold"], 5),
                                 "val_auc_all_frames": round(m["all_frames"]["auc"], 5), "lr": sched.get_last_lr()[0], "epoch_time_h": round(ep_time / 3600, 4),
                                 "elapsed_h": round(elapsed() / 3600, 4), "peak_gpu_mem_gib": round(peak, 3), "best_val_auc": round(best_auc, 5),
                                 "is_best": improved, "train_samples": ep_n})
                log.info(f"=== epoch {epoch} done in {ep_time/60:.1f} min | train loss {tr_loss:.4f} acc {tr_acc:.4f} auc {tr_auc:.4f} | "
                         f"val loss {vloss/len(yv):.4f} AUC {val_auc:.4f} (all-frames {m['all_frames']['auc']:.4f}) AP {ms['ap']:.4f} F1 {ms['f1']:.4f} | "
                         f"best {best_auc:.4f}@{best_epoch} | elapsed {elapsed()/3600:.2f}h")
                plot_training_curves(os.path.join(out, "plots"), os.path.join(log_dir, "epoch_metrics.csv"),
                                     os.path.join(log_dir, "train_steps.csv"), os.path.join(log_dir, "gpu_metrics.csv"))
                write_summary(epoch + 1)
            if TR["early_stopping_patience"] and bad_epochs >= TR["early_stopping_patience"]:
                log.info(f"early stopping: no val-AUC improvement for {bad_epochs} epochs"); status = "early_stopped"; break
            if elapsed() + np.mean(epoch_times[-3:]) > budget_s:
                log.info(f"time budget: next epoch would exceed {budget_s/3600:.1f}h; stopping"); status = "stopped_time_budget"; break
        else:
            status = "completed"
    except torch.cuda.OutOfMemoryError:
        log.error("CUDA OOM: reduce train.batch_size_per_gpu (or increase gradient_accumulation) and re-run with --resume")
        status = "failed_oom"; write_summary(epoch); raise
    except Exception as e:
        log.exception(f"training failed: {e}"); status = f"failed: {type(e).__name__}"; write_summary(epoch); raise

    epochs_done = epoch + 1 if status in ("completed", "early_stopped") or (status == "stopped_time_budget" and step_in_epoch >= steps_per_epoch) else epoch
    write_summary(epochs_done)
    # ---------------- final evaluation with best checkpoint (val threshold -> test once; eval.test: false = validation only)
    if os.path.exists(best_path):
        ck = torch.load(best_path, map_location="cpu", weights_only=False); model.load_state_dict(ck["model"])
        res = final_evaluation(model, val_ds, test_ds, index, cfg, out, device, log, tag="best", run_test=cfg["eval"].get("test", True))
        if rank == 0:
            write_summary(epochs_done, {"status": status, "final_test": res.get("test"), "final_validation": res["validation"],
                                        "best_checkpoint_epoch": ck["epoch"] - 1})
    if rank == 0:
        gpu_mon.stop_ev.set()
        plot_training_curves(os.path.join(out, "plots"), os.path.join(log_dir, "epoch_metrics.csv"),
                             os.path.join(log_dir, "train_steps.csv"), os.path.join(log_dir, "gpu_metrics.csv"))
        log.info(f"finished: status={status}, epochs={epochs_done}, best val AUC={best_auc:.4f} @ epoch {best_epoch}")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
