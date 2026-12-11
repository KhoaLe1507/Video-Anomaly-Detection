"""TASK2 supervised fine-tuning of the video ViT on DoTA frame labels (used by Phase 1b probes; Phase 2/3 reuse it).

  torchrun --standalone --nproc_per_node=2 -m src.vmae.finetune --config configs/videomae_s_probe.yaml \
      --init outputs/videomae_s_mae/mae/milestones/ep4800.pth --tag v2_ep4800
  ... --init none --tag v1                               (random init = V1)

Sample (video v, frame t) -> 16-frame window [t-15..t] at 10 FPS (frame 0 repeated for t<15), target = label of frame t.
Only the encoder of an MAE checkpoint produced by src.vmae.pretrain is loaded (decoder discarded). No test data is read.
Probes save metrics + val predictions only (no model weights).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset

from ..data import EpochShardSampler, load_index, make_splits
from ..utils import CSVLog, GPUMonitor, atomic_json, binary_metrics, environment_info, setup_logger
from .data_mae import gpu_clip_transform
from .models import VideoViTClassifier, count_params

SIMPLETAD_MIN_T = 15


class Windows(Dataset):
    def __init__(self, index, videos, cache_dir, T=16, stride=1):
        self.videos, self.cache_dir, self.T, self.s = list(videos), cache_dir, T, stride
        labs = [np.asarray(index[v]["labels"], np.int64) for v in self.videos]
        self.vidx = np.concatenate([np.full(len(l), i, np.int32) for i, l in enumerate(labs)])
        self.t = np.concatenate([np.arange(len(l), dtype=np.int32) for l in labs])
        self.y = np.concatenate(labs)
        self.ego = np.array([bool(index[v].get("ego")) for v in self.videos])
        self._mm = {}

    def __len__(self):
        return len(self.t)

    def __getitem__(self, k):
        v, t = int(self.vidx[k]), int(self.t[k])
        m = self._mm.get(v)
        if m is None:
            m = self._mm[v] = np.load(os.path.join(self.cache_dir, self.videos[v] + ".npy"), mmap_mode="r")
        idx = np.clip(np.arange(t - (self.T - 1) * self.s, t + 1, self.s), 0, None)
        return torch.from_numpy(np.ascontiguousarray(m[idx])), int(self.y[k]), k


def load_encoder(model, path, log):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert "epoch" in ck and ck.get("config", {}).get("experiment", "").startswith("videomae_s_mae"), \
        "only MAE checkpoints produced by src.vmae.pretrain (from scratch) are accepted"
    sd = {k.removeprefix("module."): v for k, v in ck["model"].items()}
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
    missing = [m for m in missing if not m.endswith("pos")]   # fixed sin-cos buffers may be non-persistent
    assert not missing and not unexpected, (missing, unexpected)
    log.info(f"loaded encoder from {path} (MAE epoch {ck['epoch']}), {len(enc)} tensors")
    return int(ck["epoch"])


def param_groups(model, lr, wd, layer_decay):
    n_layers = len(model.encoder.blocks) + 1
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder.patch_embed"):
            lid = 0
        elif n.startswith("encoder.blocks."):
            lid = int(n.split(".")[2]) + 1
        else:
            lid = n_layers
        no_wd = p.ndim == 1 or n.endswith(".bias")
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else wd, "lr_scale": layer_decay ** (n_layers - lid)}
        groups[key]["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def predict(model, ds, bs, dev, nw, size):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    n = len(ds); per = (n + world - 1) // world
    dl = DataLoader(Subset(ds, range(rank * per, min(n, (rank + 1) * per))), batch_size=bs, num_workers=nw, pin_memory=True)
    was = model.training; model.eval(); ks, ps = [], []
    for x, _, k in dl:
        x = gpu_clip_transform(x.to(dev, non_blocking=True), size, train=False)
        with torch.autocast("cuda", torch.bfloat16):
            ps.append(torch.softmax(model(x).float(), 1)[:, 1].cpu()); ks.append(k)
    model.train(was)
    loc = (torch.cat(ks).numpy(), torch.cat(ps).numpy())
    allp = [None] * world
    if world > 1:
        dist.all_gather_object(allp, loc)
    else:
        allp = [loc]
    k = np.concatenate([a[0] for a in allp]); p = np.concatenate([a[1] for a in allp])
    o = np.argsort(k); assert np.array_equal(k[o], np.arange(n))
    return p[o]


def metrics(ds, p):
    st = ds.t >= SIMPLETAD_MIN_T
    egov = ds.ego[ds.vidx]
    m = {"simpletad_t>=15": binary_metrics(ds.y[st], p[st]), "all_frames": binary_metrics(ds.y, p),
         "complete_windows_t>=7": binary_metrics(ds.y[ds.t >= 7], p[ds.t >= 7]),
         "ego_t>=15": binary_metrics(ds.y[st & egov], p[st & egov]),
         "non_ego_t>=15": binary_metrics(ds.y[st & ~egov], p[st & ~egov])}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--init", required=True, help="MAE checkpoint or 'none'")
    ap.add_argument("--tag", required=True); ap.add_argument("--set", nargs="*", default=[], help="train.key=value overrides")
    ap.add_argument("--max-steps", type=int, default=None, help="benchmark only")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for s in a.set:
        k, v = s.split("="); sec, key = k.split("."); cfg[sec][key] = yaml.safe_load(v)
    D, M, TR = cfg["data"], cfg["model"], cfg["train"]
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    local = int(os.environ.get("LOCAL_RANK", 0)); torch.cuda.set_device(local); dev = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = os.path.join(cfg["output_dir"], a.tag)
    if rank == 0:
        if os.path.exists(os.path.join(out, "metrics.json")) and a.max_steps is None:
            raise SystemExit(f"{out} already finished; refusing to overwrite")
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    if ddp:
        dist.barrier()
    log = setup_logger(os.path.join(out, "logs", "train.log"), rank)
    torch.manual_seed(TR["seed"] + rank); np.random.seed(TR["seed"] + rank)

    index = load_index(D["cache_dir"]); sp = make_splits(index, D["official_dir"], D["val_fraction"], 42)
    tr_ds = Windows(index, sp["train"], D["cache_dir"], D["num_frames"], D["frame_stride"])
    va_ds = Windows(index, sp["val"], D["cache_dir"], D["num_frames"], D["frame_stride"])
    pos = tr_ds.y.mean()

    model = VideoViTClassifier(M["arch"], D["input_size"], M["patch"], D["num_frames"], M["tubelet"], 2, TR["drop_path"]).to(dev)
    mae_epoch = None if a.init == "none" else load_encoder(model, a.init, log)
    ld = TR["layer_decay"] if a.init != "none" else TR.get("layer_decay_random_init", 1.0)
    groups = param_groups(model, TR["lr"], TR["weight_decay"], ld)
    opt = torch.optim.AdamW(groups, lr=TR["lr"], betas=tuple(TR["betas"]))
    dmodel = DDP(model, device_ids=[local]) if ddp else model
    cw = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float32, device=dev)

    B = TR["batch_size_per_gpu"]; gb = B * world
    total = TR["samples"] // gb; warm = int(TR["warmup_frac"] * total)
    if a.max_steps:
        total = a.max_steps
    sampler = EpochShardSampler(len(tr_ds), rank, world, TR["seed"], samples_per_epoch=total * gb, batch_size=B)
    dl = DataLoader(tr_ds, batch_size=B, sampler=sampler, num_workers=D["num_workers"], pin_memory=True, drop_last=True,
                    persistent_workers=False, prefetch_factor=4)
    eval_at = {int(total * f) for f in TR.get("eval_fracs", [1.0])}

    if rank == 0:
        info = {"tag": a.tag, "init": a.init, "mae_epoch": mae_epoch, "layer_decay_used": ld, "config": cfg,
                "train_windows": len(tr_ds), "val_windows": len(va_ds), "train_pos_rate": float(pos), "class_weights": cw.tolist(),
                "global_batch": gb, "total_steps": total, "warmup_steps": warm, "params": count_params(model),
                "env": environment_info()}
        atomic_json(info, os.path.join(out, "run_info.json"))
        log.info(f"{a.tag}: init={a.init} ld={ld} steps={total} gb={gb} pos={pos:.3f}")
        steps_log = CSVLog(os.path.join(out, "logs", "steps.csv"), ["step", "frac", "loss", "lr", "clips_per_s", "elapsed_h"])
        eval_log = CSVLog(os.path.join(out, "logs", "eval.csv"), ["step", "frac", "val_auc", "val_ap", "val_auc_all", "ego_auc", "non_ego_auc"])
        mon = GPUMonitor(os.path.join(out, "logs", "gpu.csv"), 30); mon.start()

    t0 = time.time(); tl = time.time(); step = 0; run_loss = 0.0; res = None
    dmodel.train()
    for x, y, _ in dl:
        lr = TR["lr"] * (step + 1) / max(1, warm) if step < warm else \
            TR["min_lr"] + (TR["lr"] - TR["min_lr"]) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_scale"]
        x = gpu_clip_transform(x.to(dev, non_blocking=True), D["input_size"], train=True, scale=tuple(D["crop_scale"]),
                               hflip=D["hflip"])
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = dmodel(x)
        loss = F.cross_entropy(logits.float(), y, weight=cw)
        opt.zero_grad(set_to_none=True); loss.backward()
        if TR.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), TR["grad_clip"])
        opt.step(); step += 1; run_loss += loss.item() if step % 10 == 0 else 0.0
        if rank == 0 and step % 100 == 0:
            torch.cuda.synchronize(); dt = time.time() - tl; tl = time.time()
            steps_log.write({"step": step, "frac": round(step / total, 4), "loss": round(run_loss / 10, 5), "lr": lr,
                             "clips_per_s": round(100 * gb / dt, 1), "elapsed_h": round((time.time() - t0) / 3600, 4)})
            log.info(f"step {step}/{total} loss {run_loss / 10:.4f} lr {lr:.2e} {100 * gb / dt:.0f} clips/s")
            run_loss = 0.0
        if step in eval_at:
            p = predict(model, va_ds, TR["eval_batch_per_gpu"], dev, D["num_workers"], D["input_size"])
            if rank == 0:
                res = metrics(va_ds, p)
                eval_log.write({"step": step, "frac": round(step / total, 3), "val_auc": res["simpletad_t>=15"]["auc"],
                                "val_ap": res["simpletad_t>=15"]["ap"], "val_auc_all": res["all_frames"]["auc"],
                                "ego_auc": res["ego_t>=15"]["auc"], "non_ego_auc": res["non_ego_t>=15"]["auc"]})
                log.info(f"[val @ {step}] AUC {res['simpletad_t>=15']['auc']:.4f} AP {res['simpletad_t>=15']['ap']:.4f} "
                         f"ego {res['ego_t>=15']['auc']:.4f} non-ego {res['non_ego_t>=15']['auc']:.4f}")
        if step >= total:
            break
    if rank == 0 and a.max_steps is None:
        np.savez_compressed(os.path.join(out, "val_predictions.npz"), score=p.astype(np.float32), y=va_ds.y,
                            video=np.array(va_ds.videos)[va_ds.vidx], t=va_ds.t, ego=va_ds.ego[va_ds.vidx])
        res["train_hours"] = (time.time() - t0) / 3600
        atomic_json(res, os.path.join(out, "metrics.json"))
        log.info(f"done {a.tag} in {res['train_hours']:.2f} h")
    if rank == 0:
        mon.stop_ev.set()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
