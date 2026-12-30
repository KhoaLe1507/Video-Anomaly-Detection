"""Frame scores of the released Simple-TAD models on DoTA test, then the same metrics for them and for our runs. Evaluation only: nothing here is trained
and no weight of theirs enters our models.

  git clone https://github.com/tue-mps/simple-tad third_party/ext_simple-tad/simple-tad
  python tools/score_simpletad.py score --model dapt-s                 needs the original DoTA frames (--frames folder or dota-dataset.zip); run again to continue. -> outputs/simple_tad/dapt-s/test.csv.gz
  python tools/score_simpletad.py compare outputs/oneshot/dota_cap/predictions/test_best.csv.gz outputs/simple_tad/dapt-s/test.csv.gz

As in their code (dota.py mode "test", run_inference_simple.py): 16 frames at 10 FPS, window ending at the scored frame, so frames 0..14 get no score;
each frame is squeezed from 1280x720 to 224x224 by cv2 INTER_CUBIC (no antialiasing: do not use our 256 px cache); softmax; no smoothing.
Their training code keeps the checkpoint with the best AUROC on val_split.txt (datasets_frame.py, run_frame_finetuning.py), the 1,402 videos scored here.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
import urllib.request
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from movad_scratch.data import movad_labels
from movad_scratch.metrics import load_meta
from src.stream.metrics import auc, paired_bootstrap, pm_auc

EXT, URL = "third_party/ext_simple-tad", "https://huggingface.co/tue-mps/simple-tad/resolve/main/models/Finetune_DoTA/"
#         weights, size, published AUROC on DoTA (their MODEL_ZOO.md)
MODELS = {"dapt-s": ("simpletad_ft-dota_dapt-vm1-s_auroc.pth", "s", 86.4), "dapt-b": ("simpletad_ft-dota_dapt-vm1-b_auroc.pth", "b", 87.9),
          "dapt-l": ("simpletad_ft-dota_dapt-vm1-l_auroc.pth", "l", 88.4), "vm1-s": ("simpletad_ft-dota_vm1-s_auroc.pth", "s", 83.7)}
FIRST, MEAN, STD = 15, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def theirs():
    if "natsort" not in sys.modules and importlib.util.find_spec("natsort") is None:               # used by the demo part of their file only
        sys.modules["natsort"] = types.SimpleNamespace(natsorted=sorted)
    spec = importlib.util.spec_from_file_location("simpletad_infer", f"{EXT}/simple-tad/run_inference_simple.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def fast_attention(self, x):
    """Attention._naive_attn with PyTorch's fused kernel: same result."""
    B, N, _ = x.shape
    q, k, v = F.linear(x, self.qkv.weight, torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, -1))


def build(name, fast=True):
    f, size, _ = MODELS[name]; p = f"{EXT}/weights/{f}"
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(URL + f, p + ".tmp"); os.replace(p + ".tmp", p)
    t = theirs()
    if size == "l":                                                  # not in run_inference_simple.py; as vit_large_patch16_224 in modeling_finetune.py
        m = t.VisionTransformerInfer(patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True, norm_layer=t.partial(t.nn.LayerNorm, eps=1e-6),
                                     num_classes=2, all_frames=16, tubelet_size=2, final_reduction="fc_norm", init_scale=0.001, use_flash_attn=False)
    else:
        m = {"s": t.get_video_vit_small, "b": t.get_video_vit_base}[size](with_flash=False)
    if fast:
        t.Attention._naive_attn = fast_attention
    ck = torch.load(p, map_location="cpu", weights_only=True)
    m.load_state_dict(ck.get("model", ck.get("module", ck)))         # strict: every weight must match
    return m.eval()


class Frames(Dataset):
    def __init__(self, videos, root):
        self.videos, self.root, self.z, self.names = videos, root, None, {}
        if root.endswith(".zip"):                                    # the Kaggle archive as it is; every worker opens it for itself
            with zipfile.ZipFile(root) as z:
                want = set(videos)
                for n in z.namelist():
                    q = n.split("/")
                    if len(q) >= 3 and q[-2] == "images" and q[-3] in want:
                        self.names[q[-3], q[-1]] = n
            assert {v for v, _ in self.names} == want, "videos missing in the zip"

    def read(self, v, k):
        if not self.names:
            return np.fromfile(f"{self.root}/{v}/images/{k:06d}.jpg", np.uint8)
        self.z = self.z or zipfile.ZipFile(self.root)
        return np.frombuffer(self.z.read(self.names[v, f"{k:06d}.jpg"]), np.uint8)

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        v = self.videos[i]
        ann = json.load(open(f"data/DoTA/dataset/annotations/{v}.json"))["labels"]
        t = sorted(int(os.path.splitext(os.path.basename(l["image_path"]))[0]) for l in ann)
        x = []
        for k in t:
            im = cv2.imdecode(self.read(v, k), cv2.IMREAD_COLOR)
            assert im is not None, f"unreadable: {v} frame {k}"
            x.append(cv2.cvtColor(cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        return i, torch.from_numpy(np.stack(x))                      # uint8 [T,224,224,3]


@torch.no_grad()
def score_video(m, x, dev, batch):
    """-> P(accident) of frames 15..T-1."""
    x = (x.to(dev).permute(3, 0, 1, 2).float() / 255 - torch.tensor(MEAN, device=dev).view(3, 1, 1, 1)) / torch.tensor(STD, device=dev).view(3, 1, 1, 1)
    w, out = x.unfold(1, 16, 1).permute(1, 0, 4, 2, 3), []
    for a in range(0, len(w), batch):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):       # as final_test
            out.append(m(w[a:a + batch])[:, 1].float().cpu())
    return torch.cat(out).numpy()


def score(a):
    out = f"{a.out}/{a.model}"; os.makedirs(f"{out}/parts", exist_ok=True)
    videos = open(a.split).read().split()[:a.limit]
    todo = [v for v in videos if not os.path.exists(f"{out}/parts/{v}.npy")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = build(a.model).to(dev); t0 = t1 = time.time()
    print(f"{a.model}: {sum(p.numel() for p in m.parameters()):,} parameters, {len(todo)} of {len(videos)} videos to score on {dev}", flush=True)
    for n, (i, x) in enumerate(DataLoader(Frames(todo, a.frames), batch_size=None, num_workers=a.workers), 1):
        s = score_video(m, x, dev, a.batch) if len(x) > FIRST else np.zeros(0, np.float32)
        p = f"{out}/parts/{todo[i]}.npy"; np.save(p + ".tmp.npy", np.r_[np.full(min(FIRST, len(x)), np.nan, np.float32), s].astype(np.float32)); os.replace(p + ".tmp.npy", p)
        if time.time() - t1 > 60 or n == len(todo):
            t1 = time.time(); print(f"{n}/{len(todo)} videos, {t1 - t0:.0f} s, about {(t1 - t0) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    rows = [pd.DataFrame({"video_id": v, "frame_id": np.arange(len(s)), "anomaly_score": s}) for v in videos for s in [np.load(f"{out}/parts/{v}.npy")]]
    p = f"{out}/{'test' if a.limit is None else f'first{a.limit}'}.csv.gz"
    pd.concat(rows).to_csv(p, index=False)
    r = compare([p], a.bootstrap); print(json.dumps(r, indent=1))
    if a.limit is None:
        got = 100 * r["models"][p]["auc_accident_id"]; d = got - MODELS[a.model][2]
        print(f"published {MODELS[a.model][2]}, here {got:.2f}: " + ("REPRODUCED" if abs(d) < 0.15 else f"DIFFERS by {d:+.2f}, do not use pm_auc of this model before the cause is known"))


def compare(paths, n_boot=1000):
    """Frames t >= 15 of the videos that all files hold. auc: MOVAD's labels (our main ones); auc_accident_id: Simple-TAD's. Differences are against the first file."""
    meta, D = load_meta(), None
    for k, p in enumerate(paths):
        d = pd.read_csv(p)[["video_id", "frame_id", "anomaly_score"]].rename(columns={"anomaly_score": f"s{k}"})
        D = d if D is None else D.merge(d, on=["video_id", "frame_id"], validate="1:1")
    D = D[D.frame_id >= FIRST].reset_index(drop=True)
    assert not D.isna().any().any(), "a frame without score"
    v, vid = pd.factorize(D.video_id); t = D.frame_id.to_numpy()
    lab, acc = {x: movad_labels(meta[x]) for x in vid}, {}
    for x in vid:
        L = sorted(json.load(open(f"data/DoTA/dataset/annotations/{x}.json"))["labels"], key=lambda l: int(os.path.splitext(os.path.basename(l["image_path"]))[0]))
        acc[x] = np.array([int(l["accident_id"]) > 0 for l in L], np.int64)
        assert len(acc[x]) == len(lab[x]) == t[D.video_id == x].max() + 1, f"{x}: frames missing"
    y, ya = (np.concatenate([l[x][g.to_numpy()] for x, g in D.groupby("video_id", sort=False).frame_id]) for l in (lab, acc))
    order = np.concatenate([g.index.to_numpy() for _, g in D.groupby("video_id", sort=False)])      # back to the row order of D
    y, ya = (z[np.argsort(order)] for z in (y, ya))
    ego = D.video_id.map(lambda x: meta[x]["anomaly_class"].startswith("ego")).to_numpy()
    S = [D[f"s{k}"].to_numpy() for k in range(len(paths))]
    out = {"videos": len(vid), "frames": len(D), "models": {}, "against_first": {}}
    for p, s in zip(paths, S):
        r = {"auc": auc(y, s), "auc_accident_id": auc(ya, s), "pm_auc": pm_auc(v, t, y, s), "auc_ego": auc(y[ego], s[ego]), "auc_nonego": auc(y[~ego], s[~ego])}
        out["models"][p] = {k: round(float(x), 4) for k, x in r.items()}
    for p, s in zip(paths[1:], S[1:]):
        b = paired_bootstrap(v, t, y, S[0], s, n=n_boot, level=0.95); rng = np.random.default_rng(0)
        w = [np.bincount(rng.integers(0, len(vid), len(vid)), minlength=len(vid)).astype(float) for _ in range(n_boot)]
        g = np.array(boot_auc(v, y, s, w)) - np.array(boot_auc(v, y, S[0], w))
        out["against_first"][p] = {"auc_gain": round(auc(y, s) - auc(y, S[0]), 4), "auc_ci95": np.quantile(g, [0.025, 0.975]).round(4).tolist(),
                                   "pm_gain": round(float(b["gain"]), 4), "pm_ci95": [round(c, 4) for c in b["ci"]]}
    return out


def boot_auc(v, y, s, weights):
    """AUC with every video counted weights[k][video] times; ties count one half."""
    o = np.argsort(s, kind="stable"); v, y = v[o], y[o]
    first, out = np.r_[0, np.flatnonzero(np.diff(s[o])) + 1], []
    for c in weights:
        w = c[v]; p, n = np.add.reduceat(w * y, first), np.add.reduceat(w * (1 - y), first)
        out.append((p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--model", choices=MODELS, required=True); s.add_argument("--frames", default="data/DoTA/dota/frames")
    s.add_argument("--split", default="outputs/time_vad_scratch/splits/test_videos.txt"); s.add_argument("--out", default="outputs/simple_tad")
    s.add_argument("--batch", type=int, default=32); s.add_argument("--workers", type=int, default=min(8, os.cpu_count())); s.add_argument("--limit", type=int, help="first N videos (pipeline test)")
    c = sub.add_parser("compare"); c.add_argument("files", nargs="+")
    for q in (s, c):
        q.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    score(a) if a.cmd == "score" else print(json.dumps(compare(a.files, a.bootstrap), indent=1))


if __name__ == "__main__":
    main()
