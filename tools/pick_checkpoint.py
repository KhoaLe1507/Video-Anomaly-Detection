"""Before a run continues on another VM: is checkpoints/last.pth whole? If not, the newest whole backup_*.pth takes its place.
  python tools/pick_checkpoint.py <output_dir>
Exit 0: last.pth is usable, or the run never finished an epoch. Exit 1: the run has finished epochs but no usable checkpoint; nothing may start over it."""
import glob, os, shutil, sys, zipfile
import torch


def epoch(p):
    """Finished epochs in a checkpoint, -1 if the file is cut or damaged."""
    try:
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:                              # reads everything and compares the CRCs
                return -1
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return ck["epoch"] if {"raw", "model", "optimizer"} <= set(ck) else -1
    except Exception as e:
        print(f"{os.path.basename(p)}: unreadable ({type(e).__name__})")
        return -1


def main(out):
    d = os.path.join(out, "checkpoints"); last = os.path.join(d, "last.pth"); log = os.path.join(out, "logs", "epoch_metrics.csv")
    found = {p: epoch(p) for p in [last, *sorted(glob.glob(os.path.join(d, "backup_*.pth")))] if os.path.exists(p)}
    for p, e in found.items():
        print(f"checkpoint {os.path.basename(p)}: " + (f"{e} epochs finished" if e >= 0 else "DAMAGED"))
    p = max(found, key=found.get, default=None)                      # last.pth is first: it wins a tie
    if p is None or found[p] < 0:
        started = bool(found) or os.path.exists(os.path.join(d, "best.pth")) or (os.path.exists(log) and sum(1 for _ in open(log)) > 1)
        print("NO USABLE CHECKPOINT although this run has finished epochs: not starting over it" if started else "new run: no checkpoint yet")
        return int(started)
    if p != last:
        shutil.copyfile(p, last + ".tmp"); os.replace(last + ".tmp", last)
        print(f"last.pth replaced by {os.path.basename(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
