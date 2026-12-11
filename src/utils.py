"""Logging, metrics, checkpointing, plotting helpers."""
import csv, json, logging, os, subprocess, threading, time
import numpy as np
import torch


# ---------------------------------------------------------------- files
def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class CSVLog:
    """Append-only CSV with header; flushed + fsynced on every write."""

    def __init__(self, path, fields):
        self.path, self.fields = path, fields
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if new:
            self.w.writeheader(); self.f.flush()

    def write(self, row):
        self.w.writerow({k: ("N/A" if row.get(k) is None else row.get(k)) for k in self.fields})
        self.f.flush(); os.fsync(self.f.fileno())


def setup_logger(path, rank=0):
    log = logging.getLogger("train")
    log.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    if rank == 0:
        fh = logging.FileHandler(path); fh.setFormatter(fmt); log.addHandler(fh)
    sh = logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
    return log


# ---------------------------------------------------------------- GPU monitor
class GPUMonitor(threading.Thread):
    FIELDS = ["time", "elapsed_s", "gpu", "util_pct", "mem_used_mib", "mem_total_mib", "power_w", "temp_c"]

    def __init__(self, path, interval=30, t0=None):
        super().__init__(daemon=True)
        self.log = CSVLog(path, self.FIELDS); self.interval = interval; self.t0 = t0 or time.time()
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
                for line in out.strip().splitlines():
                    i, u, mu, mt, p, tc = [x.strip() for x in line.split(",")]
                    self.log.write({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - self.t0, 1),
                                    "gpu": i, "util_pct": u, "mem_used_mib": mu, "mem_total_mib": mt, "power_w": p, "temp_c": tc})
            except Exception:
                pass
            self.stop_ev.wait(self.interval)


def environment_info():
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpus": [{"name": torch.cuda.get_device_name(i), "capability": torch.cuda.get_device_capability(i),
                      "total_mem_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)}
                     for i in range(torch.cuda.device_count())]}
    try:
        import torchvision, sklearn, numpy, platform
        info.update(torchvision=torchvision.__version__, sklearn=sklearn.__version__, numpy=numpy.__version__,
                    python=platform.python_version(), platform=platform.platform())
        info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout.split()[0]
        info["cpu_count"] = os.cpu_count()
    except Exception as e:
        info["env_error"] = str(e)
    return info


# ---------------------------------------------------------------- metrics
def binary_metrics(y, score, threshold=None):
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix
    y = np.asarray(y); score = np.asarray(score)
    out = {"n": int(len(y)), "pos_rate": float(y.mean()) if len(y) else None}
    if len(np.unique(y)) < 2:
        out.update(auc=None, ap=None, note="single class -> AUC undefined"); return out
    out["auc"] = float(roc_auc_score(y, score)); out["ap"] = float(average_precision_score(y, score))
    if threshold is None:  # choose F1-optimal threshold on THIS set (only used on validation)
        p, r, th = precision_recall_curve(y, score)
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        i = int(np.nanargmax(f1[:-1])) if len(th) else 0
        threshold = float(th[i]) if len(th) else 0.5
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    out.update(threshold=float(threshold), precision=float(prec), recall=float(rec),
               f1=float(2 * prec * rec / max(prec + rec, 1e-12)), accuracy=float((tp + tn) / len(y)),
               confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])
    return out


# ---------------------------------------------------------------- plots
def plot_training_curves(out_dir, epoch_csv, steps_csv, gpu_csv):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    try:
        e = pd.read_csv(epoch_csv, na_values=["N/A"])
    except Exception:
        return
    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, name), dpi=120); plt.close(fig)
    for col, name, title in [("train_loss", "train_loss.png", "Training loss"), ("val_loss", "val_loss.png", "Validation loss"),
                             ("val_auc", "val_auc.png", "Validation frame-level AUC-ROC")]:
        if col in e and len(e):
            fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(e["epoch"], e[col], marker="o")
            ax.set_xlabel("epoch"); ax.set_title(title); ax.grid(alpha=.3); save(fig, name)
    try:
        s = pd.read_csv(steps_csv, na_values=["N/A"])
        fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(s["global_step"], s["lr"]); ax.set_xlabel("step"); ax.set_title("Learning rate"); ax.grid(alpha=.3); save(fig, "lr_schedule.png")
        fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(s["elapsed_h"], s["samples_per_s"]); ax.set_xlabel("elapsed (h)"); ax.set_ylabel("clips/s (global)"); ax.set_title("Training throughput"); ax.grid(alpha=.3); save(fig, "throughput.png")
    except Exception:
        pass
    try:
        g = pd.read_csv(gpu_csv, na_values=["N/A"])
        fig, ax = plt.subplots(figsize=(6, 4))
        for gid, gg in g.groupby("gpu"):
            ax.plot(gg["elapsed_s"] / 3600, gg["mem_used_mib"] / 1024, label=f"GPU{gid}")
        ax.set_xlabel("elapsed (h)"); ax.set_ylabel("memory used (GiB, nvidia-smi)"); ax.set_title("GPU memory"); ax.legend(); ax.grid(alpha=.3); save(fig, "gpu_memory.png")
    except Exception:
        pass


def plot_eval_curves(out_dir, y, score, threshold, prefix):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
    os.makedirs(out_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(y, score); auc = roc_auc_score(y, score)
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot(fpr, tpr, label=f"AUC={auc:.4f}"); ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"ROC ({prefix})"); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{prefix}_roc.png"), dpi=120); plt.close(fig)
    p, r, _ = precision_recall_curve(y, score); ap = average_precision_score(y, score)
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot(r, p, label=f"AP={ap:.4f}"); ax.axhline(np.mean(y), color="k", ls="--", lw=.8, label="chance")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title(f"Precision-Recall ({prefix})"); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{prefix}_pr.png"), dpi=120); plt.close(fig)
    cm = confusion_matrix(y, (np.asarray(score) >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4)); im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["normal", "anomaly"]); ax.set_yticks([0, 1], ["normal", "anomaly"]); ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    ax.set_title(f"Confusion @ thr={threshold:.3f} (val-selected)"); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{prefix}_confusion.png"), dpi=120); plt.close(fig)
