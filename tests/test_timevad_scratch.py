"""CPU smoke test of the TIME-VAD-scratch pipeline (no GPU, no frame cache needed).
  python tests/test_timevad_scratch.py <scratch_dir>
Checks: encoder embedding head, 10-crop extraction on a fake cache, head inference == official Model.forward scores,
GT definition == official test_labels.npy, head training (official train step) + resume, final_eval selection/test.
The official model calls .cuda(); on a CPU-only machine Tensor.cuda is made a no-op for this test only."""
import json, os, runpy, shutil, sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *a, **k: self
from src.model import build_model, forward_embed
from src.timevad.common import load_annotations, gt_timevad, read_list, TIMEVAD_DIR
from src.timevad.head import build_head, window_scores, video_scores

W = sys.argv[1]; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
torch.manual_seed(0); np.random.seed(0)
SPL = "outputs/time_vad_scratch/splits"

# 1. encoder head
enc = build_model(2, 768, 0.2).eval()
x = torch.randn(2, 3, 8, 112, 112)
e, lg = forward_embed(enc, x)
assert e.shape == (2, 768) and torch.allclose(lg, enc(x), atol=1e-5) and (e >= 0).all()
print("ok 1 encoder: embed", tuple(e.shape), "params", sum(p.numel() for p in enc.parameters()))

# 2. GT definition vs official file
order = [l.strip().split("/")[-1][:-4] for l in open(os.path.join(TIMEVAD_DIR, "data/DOTA/DOTA_val.list"))]
meta = load_annotations("data/DoTA/dataset", order)
assert np.array_equal(np.concatenate([gt_timevad(meta[v]) for v in order]), np.load(os.path.join(TIMEVAD_DIR, "data/DOTA/test_labels.npy")))
print("ok 2 GT == test_labels.npy (142,747 frames)")

# 3. extraction on a fake cache (shortest test video), fake from-scratch checkpoint
cache = os.path.join(W, "cache"); os.makedirs(cache)
short = min(order, key=lambda v: meta[v]["n"])
n = meta[short]["n"]
np.save(os.path.join(cache, short + ".npy"), np.random.randint(0, 255, (n, 128, 128, 3), np.uint8))
json.dump({"videos": {short: {"labels": [0] * n}}}, open(os.path.join(cache, "index.json"), "w"))
ckp = os.path.join(W, "enc.pth")
torch.save({"origin": "scratch_run", "model": enc.state_dict(), "config": {"model": {"num_classes": 2, "pretrained": False, "embed_dim": 768, "embed_dropout": 0.2}, "data": {"num_frames": 8}}}, ckp)
open(os.path.join(W, "one.txt"), "w").write(short + "\n")
sys.argv = ["x", "--ckpt", ckp, "--videos", os.path.join(W, "one.txt"), "--out", os.path.join(W, "feat_real"), "--cache-dir", cache, "--workers", "0", "--batch", "8"]
runpy.run_module("src.timevad.extract", run_name="__main__")
f = np.load(os.path.join(W, "feat_real", short + ".npy"))
assert f.shape == (n, 10, 768) and f.dtype == np.float16 and np.isfinite(f).all()
print(f"ok 3 extraction: {short} T={n} -> {f.shape}")

# 4. head inference == official Model.forward `scores`
head = build_head(1).eval()
xx = torch.randn(1, 10, 50, 768)
ref = head(xx)[4]                               # official forward, bs=1 inference path -> scores [1,50,1]
assert torch.allclose(window_scores(head, xx), ref[..., 0], atol=1e-5)
long_v = torch.randn(57, 10, 768).numpy()
per, raw = video_scores(head, long_v, "cpu")
w0 = window_scores(head, torch.from_numpy(long_v[:50]).permute(1, 0, 2)[None])[0]
w7 = window_scores(head, torch.from_numpy(long_v[7:57]).permute(1, 0, 2)[None])[0]
assert per.shape == (57,) and raw is None and np.allclose(per[:50], w0.numpy(), atol=1e-5) and np.isclose(per[56], w7[-1].item(), atol=1e-5)
per, raw = video_scores(head, long_v[:23], "cpu"); assert per.shape == (23,) and raw.shape == (50,)
print("ok 4 sliding-window inference matches official Model.forward")

# 5. fake features with signal, head training + resume
feat = os.path.join(W, "feat"); os.makedirs(feat)
tr, va = read_list(f"{SPL}/fold0_videos.txt")[:40], read_list(f"{SPL}/val_videos.txt")[:4]
te = order[:3]
allm = load_annotations("data/DoTA/dataset", tr + va + te)
for v in tr + va + te:
    g = gt_timevad(allm[v]).astype(np.float32)
    ff = np.abs(np.random.randn(allm[v]["n"], 10, 768)).astype(np.float32) + g[:, None, None] * 0.8
    np.save(os.path.join(feat, v + ".npy"), ff.astype(np.float16)); np.save(os.path.join(feat, v + ".enc_score.npy"), (g * 0.5 + np.random.rand(len(g)) * 0.5).astype(np.float32))
for nm, L in [("tr", tr), ("va", va)]:
    open(os.path.join(W, nm + ".txt"), "w").write("\n".join(L) + "\n")
hd = os.path.join(W, "head")
base = ["x", "--feat-dir", feat, "--train-videos", os.path.join(W, "tr.txt"), "--val-videos", os.path.join(W, "va.txt"), "--out", hd, "--batch-size", "4", "--eval-every", "10"]
sys.argv = base + ["--iters", "10"]; runpy.run_module("src.timevad.train_head", run_name="__main__")
sys.argv = base + ["--iters", "20"]; runpy.run_module("src.timevad.train_head", run_name="__main__")   # resumes from 11
ev = open(os.path.join(hd, "logs/eval_metrics.csv")).read().strip().splitlines()
assert len(ev) == 3 and os.path.exists(os.path.join(hd, "best.pth")) and np.load(os.path.join(hd, "anchors_positive.npy")).shape == (27, 768)
print("ok 5 head training + resume:", ev[-1])

# 5b. Table-III ablation: largest-K magnitude selection (RTFM direction)
import shutil
hl = os.path.join(W, "head_largestK"); shutil.rmtree(hl, ignore_errors=True)
sys.argv = ["x", "--feat-dir", feat, "--train-videos", os.path.join(W, "tr.txt"), "--val-videos", os.path.join(W, "va.txt"), "--out", hl,
            "--batch-size", "4", "--eval-every", "10", "--iters", "10", "--magnitude", "largest"]
runpy.run_module("src.timevad.train_head", run_name="__main__")
from src.timevad.head import tv_model
x = torch.tensor([[3.0, 1.0, 2.0, 5.0]])
assert tv_model.torch.topk(x, 2, dim=1, largest=False)[1].tolist() == [[3, 0]], "largest-K patch not active"
assert json.load(open(os.path.join(hl, "run_info.json")))["magnitude_selection"] == "largest"
tv_model.torch = torch   # restore for the rest of this process
print("ok 5b largest-K ablation head:", open(os.path.join(hl, "logs/eval_metrics.csv")).read().strip().splitlines()[-1])

# 6. final_eval
json.dump({"A_code": [[hd, feat]], "B_code": [[hd, feat], [hd, feat]]}, open(os.path.join(W, "spec.json"), "w"))
json.dump({"full": [feat]}, open(os.path.join(W, "enc.json"), "w"))
json.dump({"A_code_largestK": [[hl, feat]]}, open(os.path.join(W, "final_ablation_spec.json"), "w"))   # default location
sys.argv = ["x", "--spec", os.path.join(W, "spec.json"), "--encoder-spec", os.path.join(W, "enc.json"), "--val-videos", os.path.join(W, "va.txt"), "--out", os.path.join(W, "final"), "--limit", "3"]
runpy.run_module("src.timevad.final_eval", run_name="__main__")
r = json.load(open(os.path.join(W, "final/reports/final_metrics.json")))
assert set(r["variants"]) == {"A_code", "B_code", "ablation:A_code_largestK", "encoder_only:full"}
assert r["selection"]["chosen"] in ("A_code", "B_code"), "an ablation must never be selectable"
print("ok 6 final_eval:", r["selection"]["chosen"], {k: round(v["test"]["timevad_gt_all_frames"]["auc"], 3) for k, v in r["variants"].items()})
print("ALL OK")
