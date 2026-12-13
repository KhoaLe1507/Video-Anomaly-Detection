"""2-fold cross-fitting split of the train videos, grouped by YouTube source (clip name = <source>_<start>).
Fold k's encoder is trained on fold k and extracts features for the OTHER fold, so every head trains on features of
videos its encoder never saw (no stacking leakage). Deterministic (seed 42), balanced by frame count.
  python -m src.timevad.folds --train-videos <train_videos.txt> --official-dir data/DoTA/dataset --out <dir>"""
import argparse, json, os, random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--train-videos", required=True); ap.add_argument("--official-dir", default="data/DoTA/dataset")
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
vids = [l.strip() for l in open(a.train_videos) if l.strip()]
groups = defaultdict(list)
for v in vids:
    groups[v.rsplit("_", 1)[0]].append(v)
nframes = {v: len(json.load(open(os.path.join(a.official_dir, "annotations", v + ".json")))["labels"]) for v in vids}
keys = sorted(groups); random.Random(a.seed).shuffle(keys)
keys.sort(key=lambda k: -sum(nframes[v] for v in groups[k]))          # greedy balance, largest sources first
fold, load = [[], []], [0, 0]
for k in keys:
    i = 0 if load[0] <= load[1] else 1
    fold[i] += groups[k]; load[i] += sum(nframes[v] for v in groups[k])
os.makedirs(a.out, exist_ok=True)
for i in (0, 1):
    open(os.path.join(a.out, f"fold{i}_videos.txt"), "w").write("\n".join(sorted(fold[i])) + "\n")
info = {"sources": len(keys), "videos": [len(f) for f in fold], "frames": load, "overlap_sources": 0}
json.dump(info, open(os.path.join(a.out, "folds.json"), "w"), indent=1); print(info)
