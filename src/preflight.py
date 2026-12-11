"""Stage A preflight.
  python -m src.preflight --mode checks                    # GPU/CUDA, init, grads, dataloader, overfit (1 GPU)
  torchrun --standalone --nproc_per_node=2 -m src.preflight --mode bench --bs 64 --steps 250 --warmup 50
Results are appended to outputs/r2plus1d_scratch/reports/preflight.json
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import DoTAWindows, EpochShardSampler, gpu_normalize, load_index, make_splits
from .model import build_model, count_params
from .utils import environment_info


def save(out, key, val):
    p = os.path.join(out, "reports", "preflight.json"); os.makedirs(os.path.dirname(p), exist_ok=True)
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[key] = val; d[key]["recorded"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(d, open(p + ".tmp", "w"), indent=1, default=str); os.replace(p + ".tmp", p)


def checks(cfg, out):
    D = cfg["data"]; dev = torch.device("cuda", 0); res = {}
    res["env"] = environment_info()
    x = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16); res["cuda_matmul_bf16_ok"] = bool(torch.isfinite(x @ x).all())
    # --- random init / no checkpoint loading
    hub = torch.hub.get_dir(); before = sorted(os.listdir(os.path.join(hub, "checkpoints"))) if os.path.isdir(os.path.join(hub, "checkpoints")) else []
    torch.manual_seed(0); m1 = build_model(); torch.manual_seed(1); m2 = build_model()
    after = sorted(os.listdir(os.path.join(hub, "checkpoints"))) if os.path.isdir(os.path.join(hub, "checkpoints")) else []
    diff = [n for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()) if a.dtype.is_floating_point and a.numel() > 1 and not torch.equal(a, b)]
    w = m1.stem[0].weight
    tot, tr = count_params(m1)
    res["model"] = {"params_total": tot, "params_trainable": tr, "conv_layers_differing_between_seeds": len(diff),
                    "hub_checkpoint_dir_unchanged": before == after, "stem_conv_weight_std": float(w.std()),
                    "bn_weights_all_one": bool(all(torch.all(mm.weight == 1) for mm in m1.modules() if isinstance(mm, nn.BatchNorm3d))),
                    "note": "weights=None; different seeds give different weights; BN at default init -> random initialization"}
    # --- forward/backward + gradient propagation
    model = m1.to(dev).to(memory_format=torch.channels_last_3d); model.train()
    xb = torch.randn(4, 3, D["num_frames"], D["input_size"], D["input_size"], device=dev).contiguous(memory_format=torch.channels_last_3d)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo = model(xb)
    loss = nn.functional.cross_entropy(lo.float(), torch.tensor([0, 1, 0, 1], device=dev)); loss.backward()
    nograd = [n for n, p in model.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    res["forward_backward"] = {"output_shape": list(lo.shape), "loss": float(loss), "params_without_grad": nograd,
                               "first_layer_grad_norm": float(model.stem[0].weight.grad.norm()), "fc_grad_norm": float(model.fc.weight.grad.norm())}
    # 16-frame support
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        res["forward_16_frames_shape"] = list(model(torch.randn(2, 3, 16, 112, 112, device=dev)).shape)
    # --- dataloader on the real cache
    index = load_index(D["cache_dir"]); splits = make_splits(index, D["official_dir"], D["val_fraction"], cfg["train"]["seed"])
    ds = DoTAWindows(index, splits["train"], D["cache_dir"], D["num_frames"], D["frame_stride"], D["input_size"], train=True)
    vds = DoTAWindows(index, splits["val"], D["cache_dir"], D["num_frames"], D["frame_stride"], D["input_size"])
    x0, y0, k0 = vds[0]
    v, t = vds.videos[vds.vidx[0]], int(vds.t[0])
    raw = np.load(os.path.join(D["cache_dir"], v + ".npy"), mmap_mode="r")
    res["dataloader"] = {"train_windows": len(ds), "val_windows": len(vds), "videos": {k: len(s) for k, s in splits.items()},
                         "sample_shape": list(x0.shape), "dtype": str(x0.dtype), "target_matches_official_label": int(y0) == index[v]["labels"][t],
                         "first_window_indices(t=0)": vds.frame_indices(0).tolist(), "window_indices(t=20)": vds.frame_indices(20).tolist(),
                         "train_pos_rate": float(ds.targets.mean()), "val_pos_rate": float(vds.targets.mean()),
                         "train_val_video_overlap": len(set(splits['train']) & set(splits['val'])),
                         "test_in_trainval": len(set(splits['test']) & (set(splits['train']) | set(splits['val'])))}
    # label spot-check across 2000 random windows
    rng = np.random.default_rng(0); bad = 0
    for kk in rng.integers(0, len(ds), 2000):
        vv, tt = ds.videos[ds.vidx[kk]], int(ds.t[kk]); bad += int(ds.targets[kk] != index[vv]["labels"][tt])
    res["dataloader"]["label_mismatches_in_2000"] = bad
    dl = DataLoader(ds, batch_size=64, sampler=EpochShardSampler(len(ds), 0, 1, 42, batch_size=64), num_workers=D["num_workers"], pin_memory=True, drop_last=True)
    t0 = time.time(); n = 0
    for i, (xb, yb, _) in enumerate(dl):
        n += len(yb)
        if i == 60: break
    res["dataloader"]["cpu_loader_clips_per_s_1proc_%dworkers" % D["num_workers"]] = round(n / (time.time() - t0), 1)
    # --- overfit test: 64 fixed windows, should reach ~0 loss
    torch.manual_seed(0); model = build_model().to(dev).to(memory_format=torch.channels_last_3d)
    sub_idx = np.random.default_rng(0).choice(np.where(ds.targets == 1)[0], 32, replace=False).tolist() + \
              np.random.default_rng(1).choice(np.where(ds.targets == 0)[0], 32, replace=False).tolist()
    ds_noaug = DoTAWindows(index, splits["train"], D["cache_dir"], D["num_frames"], D["frame_stride"], D["input_size"], train=False)
    xb = torch.stack([ds_noaug[i][0] for i in sub_idx]).to(dev); yb = torch.tensor([ds_noaug[i][1] for i in sub_idx], device=dev)
    xb = gpu_normalize(xb).contiguous(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4); losses = []
    for s in range(150):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = nn.functional.cross_entropy(model(xb).float(), yb)
        opt.zero_grad(); l.backward(); opt.step(); losses.append(float(l))
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        acc = float((model(xb).argmax(1) == yb).float().mean())
    res["overfit_64"] = {"loss_first": losses[0], "loss_step50": losses[49], "loss_last": losses[-1], "train_acc_eval_mode": acc,
                         "passed": losses[-1] < 0.05 and acc > 0.95}
    save(out, "checks", res)
    print(json.dumps(res, indent=1, default=str)[:6000])


def bench(cfg, out, bs, steps, warmup, workers, compile_):
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if ddp else 0; world = dist.get_world_size() if ddp else 1; local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local); dev = torch.device("cuda", local); torch.backends.cudnn.benchmark = True
    D = cfg["data"]; index = load_index(D["cache_dir"]); splits = make_splits(index, D["official_dir"], D["val_fraction"], 42)
    ds = DoTAWindows(index, splits["train"], D["cache_dir"], D["num_frames"], D["frame_stride"], D["input_size"], train=True,
                     crop_scale=tuple(D["crop_scale"]), crop_ratio=tuple(D["crop_ratio"]))
    sampler = EpochShardSampler(len(ds), rank, world, 42, batch_size=bs)
    dl = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=True, drop_last=True, prefetch_factor=4)
    model = build_model().to(dev).to(memory_format=torch.channels_last_3d)
    net = DDP(model, device_ids=[local]) if ddp else model
    if compile_:
        net = torch.compile(net)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    torch.cuda.reset_peak_memory_stats(dev); it = iter(dl); t0 = None; data_wait = 0.0
    for s in range(warmup + steps):
        if s == warmup:
            torch.cuda.synchronize(); t0 = time.time(); data_wait = 0.0
        tw = time.time(); x, y, _ = next(it); data_wait += time.time() - tw
        x = gpu_normalize(x.to(dev, non_blocking=True), train=True, jitter=0.2).contiguous(memory_format=torch.channels_last_3d); y = y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(net(x).float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize(); dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated(dev) / 2**30; reserved = torch.cuda.max_memory_reserved(dev) / 2**30
    r = {"world": world, "bs_per_gpu": bs, "global_batch": bs * world, "num_frames": D["num_frames"], "input_size": D["input_size"],
         "workers_per_gpu": workers, "compile": compile_, "timed_steps": steps, "warmup_steps": warmup,
         "s_per_step": dt / steps, "clips_per_s_global": bs * world * steps / dt, "data_wait_frac_rank0": data_wait / dt,
         "peak_alloc_gib": peak, "peak_reserved_gib": reserved, "loss_last": float(loss)}
    if ddp:
        allr = [None] * world; dist.all_gather_object(allr, r)
    else:
        allr = [r]
    if rank == 0:
        r["peak_alloc_gib_all_ranks"] = [a["peak_alloc_gib"] for a in allr]
        save(out, f"bench_w{world}_bs{bs}_T{D['num_frames']}_S{D['input_size']}{'_compile' if compile_ else ''}", r)
        print(json.dumps(r, indent=1))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/r2plus1d_scratch.yaml")
    ap.add_argument("--mode", choices=["checks", "bench"], required=True)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--steps", type=int, default=250); ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--compile", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for s in a.set:
        k, v = s.split("=", 1); d = cfg
        for kk in k.split(".")[:-1]: d = d[kk]
        d[k.split(".")[-1]] = yaml.safe_load(v)
    if a.mode == "checks":
        checks(cfg, cfg["output_dir"])
    else:
        bench(cfg, cfg["output_dir"], a.bs, a.steps, a.warmup, a.workers, a.compile)
