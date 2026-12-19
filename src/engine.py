"""Distributed prediction + final evaluation shared by train.py and evaluate.py."""
import gzip, json, os
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from .data import gpu_normalize
from .utils import binary_metrics, plot_eval_curves, atomic_json

FPS = 10.0
SIMPLETAD_MIN_T = 15   # Simple-TAD frame_level_anno_val.csv evaluates frames t >= 15 of every test clip


def is_dist():
    return dist.is_available() and dist.is_initialized()


@torch.no_grad()
def predict(model, ds, batch_size, device, num_workers=8, channels_last=True, amp_dtype=torch.bfloat16):
    """Each rank scores a contiguous, non-overlapping shard (no sampler padding -> no duplicates).
    Returns (sample_idx, p_anomaly, target, loss_sum) gathered and sorted on every rank."""
    rank, world = (dist.get_rank(), dist.get_world_size()) if is_dist() else (0, 1)
    n = len(ds); per = (n + world - 1) // world
    sub = Subset(ds, range(rank * per, min(n, (rank + 1) * per)))
    dl = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                    persistent_workers=False, prefetch_factor=4 if num_workers else None)
    was_training = model.training; model.eval()
    ks, ps, ys, loss_sum = [], [], [], 0.0
    for x, y, k in dl:
        x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
        x = gpu_normalize(x)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        logits = logits.float()
        loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        ps.append(torch.softmax(logits, 1)[:, 1].cpu()); ys.append(y.cpu()); ks.append(k)
    model.train(was_training)
    local = (torch.cat(ks).numpy() if ks else np.zeros(0, np.int64), torch.cat(ps).numpy() if ps else np.zeros(0, np.float32),
             torch.cat(ys).numpy() if ys else np.zeros(0, np.int64), loss_sum)
    if is_dist():
        allp = [None] * world; dist.all_gather_object(allp, local)
    else:
        allp = [local]
    k = np.concatenate([a[0] for a in allp]); p = np.concatenate([a[1] for a in allp]); y = np.concatenate([a[2] for a in allp])
    order = np.argsort(k); k, p, y = k[order], p[order], y[order]
    assert len(k) == n and np.array_equal(k, np.arange(n)), "prediction gather produced duplicates/missing samples"
    return k, p, y, sum(a[3] for a in allp)


def predictions_frame(ds, index, k, p, y):
    vids = np.array(ds.videos)[ds.vidx[k]]; t = ds.t[k]
    starts = np.array([index[v]["anomaly_start"] for v in vids])
    df = pd.DataFrame({"video_id": vids, "frame_id": t, "timestamp": t / FPS, "ground_truth": y, "anomaly_score": p})
    return df.sort_values(["video_id", "frame_id"], kind="stable").reset_index(drop=True)


def frame_set_metrics(df, threshold=None):
    """Metrics on the primary (Simple-TAD, t>=15) and secondary (all frames) frame sets."""
    st = df[df.frame_id >= SIMPLETAD_MIN_T]
    m_st = binary_metrics(st.ground_truth.values, st.anomaly_score.values, threshold)
    m_all = binary_metrics(df.ground_truth.values, df.anomaly_score.values, m_st.get("threshold") if threshold is None else threshold)
    full = df[df.frame_id >= 7]
    m_full = binary_metrics(full.ground_truth.values, full.anomaly_score.values, m_st.get("threshold") if threshold is None else threshold)
    return {"simpletad_t>=15": m_st, "all_frames": m_all, "complete_windows_t>=7": m_full}


def final_evaluation(model, val_ds, test_ds, index, cfg, out_dir, device, log, tag="best", run_test=True):
    """Validation -> choose threshold (F1-optimal, primary frame set). Test -> evaluated ONCE with that threshold
    (run_test=False: validation only, the test split is not scored)."""
    rank = dist.get_rank() if is_dist() else 0
    bs = cfg["eval"]["batch_size_per_gpu"]; nw = cfg["data"]["num_workers"]; cl = cfg["train"]["channels_last"]
    res = {}
    for split, ds in [("validation", val_ds), ("test", test_ds)][:2 if run_test else 1]:
        k, p, y, loss_sum = predict(model, ds, bs, device, nw, cl)
        if rank == 0:
            df = predictions_frame(ds, index, k, p, y)
            os.makedirs(os.path.join(out_dir, "predictions", split), exist_ok=True)
            path = os.path.join(out_dir, "predictions", split, f"{split}_predictions_{tag}.csv.gz")
            df.to_csv(path, index=False, compression="gzip")
            thr = None if split == "validation" else res["validation"]["simpletad_t>=15"]["threshold"]
            m = frame_set_metrics(df, thr); m["loss"] = loss_sum / len(df); m["predictions_file"] = path
            res[split] = m
            s = m["simpletad_t>=15"]
            plot_eval_curves(os.path.join(out_dir, "plots"), df[df.frame_id >= SIMPLETAD_MIN_T].ground_truth.values,
                             df[df.frame_id >= SIMPLETAD_MIN_T].anomaly_score.values, res["validation"]["simpletad_t>=15"]["threshold"], f"final_{split}")
            log.info(f"[final/{tag}] {split}: AUC={s['auc']:.4f} AP={s['ap']:.4f} F1={s['f1']:.4f} (thr={s['threshold']:.4f}, n={s['n']}) "
                     f"| all-frames AUC={m['all_frames']['auc']:.4f}")
    if rank == 0:
        atomic_json(res, os.path.join(out_dir, "reports", f"final_metrics_{tag}.json"))
    return res
