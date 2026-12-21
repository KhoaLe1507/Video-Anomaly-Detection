"""python -m oneshot.zoom_tests [scratch dir]      (CPU). Checks of the place-guided zoom (zoom.py), then oneshot.train with it on a small
synthetic data set: bench, two epochs, resume, eval."""
import json
import os
import shutil
import sys

import numpy as np
import torch

from .model import ConvSwin
from .train import main, norm, score_videos
from .zoom import ZoomSwin, crop_boxes, pick_places, run_a

torch.manual_seed(0); np.random.seed(0)
TMP = sys.argv[1] if len(sys.argv) > 1 else "/tmp/zoom_tests"
SMALL = dict(frames=16, size=112, dims=[16, 32, 64, 128], depths=[1, 1, 2, 2], heads=[2, 4], drop_path_rate=0.1, dropout=0.3, latent=64)
Z = dict(k=2, gap=3, clip=4, crop=40, out=40, widths=(8, 16, 16, 32), dim=32, dropout=0.3)
base = ConvSwin(**SMALL).eval()
x = norm(torch.rand(2, 3, 16, 112, 112))

# 1. run A recomputed with its summary = run A
with torch.no_grad():
    a, b = base(x), run_a(base, x)
for p, q in zip(a, b[:3]):
    assert torch.allclose(p, q, atol=1e-5)
print("run_a == forward ok")

# 2. the zoom model starts as run A, also in train mode (run A frozen: no dropout, no BatchNorm update)
m = ZoomSwin(SMALL, **Z); m.base.load_state_dict(base.state_dict())
bn = [q for q in m.base.modules() if isinstance(q, torch.nn.BatchNorm3d)][0]
before = bn.running_mean.clone()
m.train()
assert not m.base.training and m.zoom.training
with torch.no_grad():
    o = m(x)
for p, q in zip(a, o):
    assert torch.allclose(p, q, atol=1e-5)
assert torch.equal(before, bn.running_mean)
print("starts as run A ok")

# 3. places: the best cell first, the second one >= gap cells away
pl = torch.full((1, 1, 196), -5.0); pl[0, 0, 3 * 14 + 4] = 5; pl[0, 0, 3 * 14 + 5] = 4; pl[0, 0, 9 * 14 + 10] = 3
cells, prob = pick_places(pl, 2, 3)
assert cells.tolist() == [[[3 * 14 + 4, 9 * 14 + 10]]] and prob[0, 0, 0] > prob[0, 0, 1]
bx = crop_boxes(torch.tensor([0, 7 * 14 + 7, 195]), 14, 112, 40)
assert bx.tolist() == [[0, 0, 40, 40], [40, 40, 80, 80], [72, 72, 112, 112]], bx.tolist()     # kept inside the image
print("places and boxes ok")

# 4. crops: the right pixels (a ramp image) of the right frames (frame f has the value 1000 f); differences to the frame before
F_ = 16
ramp = torch.arange(112.0)[None, :].expand(112, 112)                                        # value = column
v = (torch.arange(F_, dtype=torch.float)[:, None, None] * 1000 + ramp)[None, None].expand(1, 3, F_, 112, 112).contiguous()
v[:, 1] = (torch.arange(F_, dtype=torch.float)[:, None, None] * 1000 + ramp.T)[None]          # channel 1: value = row
cells = torch.full((1, 8, 2), 5 * 14 + 9); cells[0, :, 1] = 0
c = m.crops(v, cells).view(1, 8, 2, 6, 4, 40, 40)
x0, y0 = 9 * 8 + 4 - 20, 5 * 8 + 4 - 20
for t in range(8):
    for j in range(4):
        f = max(0, 2 * t + 1 - (3 - j))
        assert torch.allclose(c[0, t, 0, 0, j], f * 1000 + x0 + torch.arange(40.0)[None, :].expand(40, 40), atol=1e-3), (t, j)
        assert torch.allclose(c[0, t, 0, 1, j], f * 1000 + y0 + torch.arange(40.0)[:, None].expand(40, 40), atol=1e-3), (t, j)
        fp = max(0, 2 * t + 1 - (4 - j))
        assert torch.allclose(c[0, t, 0, 3, j], torch.full((40, 40), 1000.0 * (f - fp)), atol=1e-3), (t, j)
        assert torch.allclose(c[0, t, 1, 0, j], f * 1000 + torch.arange(40.0)[None, :].expand(40, 40), atol=0.13)     # bilinear edge at the image border: 0.125
print("crops: pixels, frames, differences ok")

# 5. online: step t does not change when a frame after 2t+1 changes (the last layer made non-zero first)
torch.nn.init.normal_(m.fuse[-1].weight, std=0.5); m.eval()
with torch.no_grad():
    s0 = m(x)[0]
    for j in (3, 8, 15):
        x2 = x.clone(); x2[:, :, j] += torch.randn_like(x2[:, :, j])
        s1 = m(x2)[0]
        t = torch.arange(8)
        assert torch.allclose(s0[:, 2 * t + 1 < j], s1[:, 2 * t + 1 < j], atol=1e-5) and not torch.allclose(s0[:, 2 * t + 1 >= j], s1[:, 2 * t + 1 >= j]), j
print("online ok")

# 6. gradients: the branch only
m.train(); m.zero_grad()
s, e, p = m(x)
(s.sum() + e.sum() * 0).backward()
assert all(q.grad is None for q in m.base.parameters())
dead = [n for n, q in m.named_parameters() if q.requires_grad and (q.grad is None or not q.grad.abs().sum() > 0)]
assert not dead, dead
print(f"gradients: branch only ({sum(q.numel() for q in m.parameters() if q.requires_grad):,} trained) ok")

# 7. oneshot.train with the zoom on synthetic data (DoTA-like with boxes, CAP-like at 30 FPS)
shutil.rmtree(TMP, ignore_errors=True)
D = {k: os.path.join(TMP, k) for k in ("cache", "official", "splits", "cap", "out")}
for d in D.values():
    os.makedirs(d)
os.makedirs(os.path.join(D["official"], "annotations")); os.makedirs(os.path.join(D["cap"], "frames_128"))
index, meta, vids = {}, {}, []
for i in range(14):
    v, n = f"vid{i:02d}", 30 + 3 * i
    a0, a1 = 10 + i % 7, min(10 + i % 7 + 8 + i, n - 2)
    np.save(os.path.join(D["cache"], v + ".npy"), np.random.randint(0, 256, (n, 128, 128, 3), dtype=np.uint8))
    index[v] = meta[v] = {"num_frames": n, "anomaly_start": a0, "anomaly_end": a1, "ego": i % 2, "anomaly_class": "ego: x" if i % 2 else "other: x"}
    json.dump({"labels": [{"frame_id": t, "accident_id": int(a0 <= t < a1), "objects": [{"bbox": [300, 200, 600, 500]}] if a0 <= t < a1 else []} for t in range(n)]},
              open(os.path.join(D["official"], "annotations", v + ".json"), "w"))
    vids.append(v)
json.dump({"videos": index}, open(os.path.join(D["cache"], "index.json"), "w"))
for s_ in ("train", "val"):
    json.dump(meta, open(os.path.join(D["official"], f"metadata_{s_}.json"), "w"))
for s_, vs in (("train", vids[:8]), ("val", vids[8:12]), ("test", vids[12:])):
    open(os.path.join(D["splits"], f"{s_}_videos.txt"), "w").write("\n".join(vs))
cap = {}
for i in range(3):
    n = 90 + 9 * i
    lab = np.zeros(n, int); lab[40:70] = 1; lab[70:75] = -1
    np.save(os.path.join(D["cap"], "frames_128", f"c{i}.npy"), np.random.randint(0, 256, (n, 128, 128, 3), dtype=np.uint8))
    cap[f"c{i}"] = {"labels": lab.tolist(), "stride": 3, "ego": [1, -1, 0][i]}
json.dump({"videos": cap}, open(os.path.join(D["cap"], "index.json"), "w"))
torch.save({"origin": "oneshot", "model": base.state_dict(), "epoch": 7, "config": {"model": SMALL}}, os.path.join(TMP, "runA.pth"))
O = os.path.join(D["out"], "zoom")
common = [f"output_dir={O}", f"zoom.base={TMP}/runA.pth", f"zoom.widths={list(Z['widths'])}", f"zoom.dim={Z['dim']}", f"data.cache_dir={D['cache']}",
          f"data.official_dir={D['official']}", f"data.split_dir={D['splits']}", f"data.cap_dir={D['cap']}", "data.num_workers=0",
          f"data.boxes_cache={TMP}/boxes.pkl", f"model={json.dumps(SMALL)}", "train.videos_per_epoch=8", "train.batch_videos=4", "train.log_every=1"]
main(["--config", "oneshot/configs/zoom_A.yaml", "--set", *common, "--bench"])
main(["--config", "oneshot/configs/zoom_A.yaml", "--set", *common, "train.epochs=1"])
main(["--config", "oneshot/configs/zoom_A.yaml", "--set", *common, "train.epochs=2", "--resume"])
log = open(os.path.join(O, "logs", "training.log")).read()
assert "=== epoch 0" in log and "=== epoch 1" in log and "zoom branch" in log, log[-2000:]
ck = torch.load(os.path.join(O, "checkpoints", "last.pth"), weights_only=False)
assert all(torch.equal(ck["model"]["base." + k], q) for k, q in base.state_dict().items()), "run A changed during training"
r = main(["--config", "oneshot/configs/zoom_A.yaml", "--set", *common, "--eval", "val"])
assert 0 <= r["pm_auc"] <= 1
assert os.path.exists(os.path.join(TMP, "boxes.pkl")) and not os.path.getmtime("outputs/oneshot/cache/boxes_train.pkl") > os.path.getmtime(os.path.join(TMP, "runA.pth"))
print("ALL PASSED")
