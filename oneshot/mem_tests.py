"""python -m oneshot.mem_tests [scratch dir]      (CPU). Unit checks, then the whole pipeline on a small synthetic data set:
extract -> stage 1 (slots, and the LSTM control) -> pick -> stage 2 (both arms, one resume) -> eval."""
import json
import os
import random
import shutil
import sys

import numpy as np
import pandas as pd
import torch

from .mem_data import ClipSampler, FrameClips, as_list
from .mem_train import main, video_feats
from .memory import Memory, cell_tokens, flip_grid, frame_feats, frozen_eval, plan, set_stage2_trainable, slide, top, trunk
from .model import ConvSwin
from .train import norm, score_videos

torch.manual_seed(0); random.seed(0); np.random.seed(0)
TMP = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mem_tests"
SMALL = dict(frames=16, size=112, dims=[16, 32, 64, 128], depths=[1, 1, 2, 2], heads=[2, 4], drop_path_rate=0.1, dropout=0.3, latent=64)
MEM = dict(kind="slots_orig", dim=32, num_slots=8, slot_dim=256, blocks=2, top_k=2, heads=2, d_state=16, eps_random=0.05, latent=32, dropout=0.0)
net = ConvSwin(**SMALL).eval()

# 1. stage 4 + heads recomputed outside the model = the model
w = torch.randn(2, 3, 16, 112, 112)
with torch.no_grad():
    a, b = net(w), top(net, trunk(net, w))
for p, q in zip(a, b[:3]):
    assert torch.allclose(p, q, atol=1e-5)
print("top == forward ok")

# 2. the online rule: features of every frame give exactly the scores of train.score_videos, also for a very short video
t = torch.arange(1, 40)
s, k = plan(t, 16)
assert (s[t >= 15] == t[t >= 15] - 15).all() and (k[t >= 15] == 7).all() and (2 * k[t < 15] + 1 + s[t < 15] == t[t < 15]).all()


class One(torch.utils.data.Dataset):
    def __init__(self, x):
        self.x, self.videos = x, ["v"]

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return self.x, 0


for n in (40, 12):
    x = torch.randint(0, 256, (3, n, 112, 112), dtype=torch.uint8)
    ref = score_videos(net, One(x), torch.device("cpu"), False).anomaly_score.to_numpy()
    with torch.no_grad():
        f = video_feats(net, x)
    assert np.allclose(ref[1:], f["event"].sigmoid().numpy(), atol=1e-5) and f["grid"].shape == (n - 1, 49, 128 + 64 + 4) and f["summ"].shape == (n - 1, 65)
print("online rule == score_videos ok")

# 3. memory: starts at 0, is causal; slide = running the memory on the last L inputs
for kind in ("slots_orig", "lstm"):
    m = Memory(**(MEM if kind == "slots_orig" else dict(kind="lstm", dim=32, hidden=32)), grid_dims=(128, 64, 4), summ_dim=65).eval()
    g, u = torch.randn(2, 20, 49, 196), torch.randn(2, 20, 65)
    with torch.no_grad():
        assert m(g, u)[0].abs().max() == 0
        torch.nn.init.normal_(m.core.head[-1].weight); torch.nn.init.normal_(m.core.head[-1].bias)
        d = m(g, u)[0]
        g2 = g.clone(); g2[:, 12] += torch.randn_like(g2[:, 12])        # (a constant would vanish in the LayerNorm)
        d2 = m(g2, u)[0]
        assert torch.allclose(d[:, :12], d2[:, :12], atol=1e-5) and not torch.allclose(d[:, 12:], d2[:, 12:]), kind
        L = 6
        assert torch.allclose(slide(m, g[0, :4], u[0, :4], L), m(g[:1, :4], u[:1, :4])[0][0], atol=1e-5)      # shorter than L
        sl = slide(m, g[0], u[0], L, batch=4)
        for j in (0, 3, 5, 6, 11, 19):
            lo = max(0, j - L + 1)
            assert torch.allclose(sl[j], m(g[:1, lo:j + 1], u[:1, lo:j + 1])[0][0, -1], atol=1e-5), (kind, j)
print("memory: zero start, causal, slide ok")

# cell tokens: 2x2 stage-3 mean and sub-cell place scores in the right cell; mirroring the tokens = tokens of the mirrored maps
f4, f3, pl = torch.randn(3, 7, 7, 128), torch.randn(3, 14, 14, 64), torch.randn(3, 196)
c = cell_tokens(f4, f3, pl)
assert torch.allclose(c[1, 7 * 2 + 5, 128:192], f3[1, 4:6, 10:12].mean((0, 1)), atol=1e-6)
q = pl[1].log_softmax(-1).view(14, 14) + torch.log(torch.tensor(196.0))
assert torch.allclose(c[1, 7 * 2 + 5, -4:], q[4:6, 10:12].flatten(), atol=1e-5)
assert torch.allclose(flip_grid(c, (128, 64, 4)), cell_tokens(f4.flip(2), f3.flip(2), pl.view(3, 14, 14).flip(2).flatten(1)), atol=1e-5)
print("cell tokens and mirroring ok")

# 4. synthetic data: DoTA-like videos (10 FPS) with boxes, CAP-like clips at 30 FPS (stride 3)
shutil.rmtree(TMP, ignore_errors=True)
D = {k: os.path.join(TMP, k) for k in ("cache", "official", "splits", "cap", "out")}
for d in D.values():
    os.makedirs(d)
os.makedirs(os.path.join(D["official"], "annotations")); os.makedirs(os.path.join(D["cap"], "frames_128"))
index, meta, vids = {}, {}, []
for i in range(14):
    v, n = f"vid{i:02d}", 30 + 3 * i
    a0, a1 = 10 + i % 7, min(10 + i % 7 + 8 + i, n - 2)
    np.save(os.path.join(D["cache"], v + ".npy"), np.random.randint(0, 256, (n, 72, 128, 3), dtype=np.uint8))
    index[v] = meta[v] = {"num_frames": n, "anomaly_start": a0, "anomaly_end": a1, "ego": i % 2, "anomaly_class": "ego: x" if i % 2 else "other: x"}
    json.dump({"labels": [{"frame_id": t, "accident_id": int(a0 <= t < a1), "objects": [{"bbox": [300, 200, 600, 500]}] if a0 <= t < a1 else []} for t in range(n)]},
              open(os.path.join(D["official"], "annotations", v + ".json"), "w"))
    vids.append(v)
json.dump({"videos": index}, open(os.path.join(D["cache"], "index.json"), "w"))
for s in ("train", "val"):
    json.dump(meta, open(os.path.join(D["official"], f"metadata_{s}.json"), "w"))
for s, vs in (("train", vids[:8]), ("val", vids[8:12]), ("test", vids[12:])):
    open(os.path.join(D["splits"], f"{s}_videos.txt"), "w").write("\n".join(vs))
cap = {}
for i in range(3):
    n = 90 + 9 * i
    lab = np.zeros(n, int); lab[40:70] = 1; lab[70:75] = -1
    np.save(os.path.join(D["cap"], "frames_128", f"c{i}.npy"), np.random.randint(0, 256, (n, 72, 128, 3), dtype=np.uint8))
    cap[f"c{i}"] = {"labels": lab.tolist(), "stride": 3, "ego": [1, -1, 0][i]}
json.dump({"videos": cap}, open(os.path.join(D["cap"], "index.json"), "w"))

# 5. age weights; stage-2 clips give the features of the whole video at the same frames (both 10 and 30 FPS, clips before and after frame 15)
from .data import cap_records, dota_boxes, records
recs = records(index, vids[:8], D["cache"], dota_boxes(vids[:8], D["official"], os.path.join(TMP, "boxes.pkl"))) + cap_records(D["cap"])
sp = ClipSampler(recs, 16)
W = sp.age_weights(3000)
ys = [sp.ys[i][s:e + 1] for i, s, e in sp.epoch(3000, 0)]
for src in (0, 1):
    tot = np.zeros((16, 2))
    for (i, s, e), y in zip(sp.epoch(3000, 0), ys):
        if sp.recs[i]["src"] == src:
            for j, q in enumerate(y):
                if q >= 0:
                    tot[j, q] += W[src, j, q]
    ok = tot.min(1) > 0
    assert np.allclose(tot[ok, 0], tot[ok, 1], rtol=1e-4) and np.allclose(tot[ok].sum(1), tot[ok].sum(1).mean(), rtol=1e-4), src
fc = FrameClips(sp, 112, augment=False)
seen = set()
for it in range(60):
    fc.items = [sp.draw(np.random.default_rng(it))]
    i, s, e = fc.items[0]
    kind = (sp.recs[i]["src"], s < 15)
    if kind in seen:
        continue
    seen.add(kind)
    X, a0, ts, y, place, ego, src = fc[0]
    r = sp.recs[i]
    whole = torch.from_numpy(np.load(r["path"])[::r["stride"]]).permute(3, 0, 1, 2)
    whole = torch.nn.functional.interpolate(whole.float(), size=(112, 112), mode="bilinear", antialias=True, align_corners=False).clamp(0, 255).round().to(torch.uint8)
    with torch.no_grad():
        full = video_feats(net, whole)
        part = frame_feats(net, [(norm(X.float() / 255), a0, ts)])[0]
    assert torch.allclose(full["summ"][s - 1:e], part["summ"], atol=1e-4) and (y.numpy() == sp.ys[i][s:e + 1]).all(), kind
    if r["src"] == 0 and (y == 1).any():
        assert (place[y == 1].sum(1) > 0).all() and (place[y == 0].sum(1) == 0).all()
assert len(seen) == 4, seen
print("age weights balanced; stage-2 clips == whole-video features ok")

# 6. stage 2 gradients: stages 1-3 untouched (no gradient, BatchNorm statistics unchanged), stage 4 + heads + memory trained
net2 = ConvSwin(**SMALL)
names = set_stage2_trainable(net2)
net2.train(); frozen_eval(net2)
m = Memory(**MEM, grid_dims=(128, 64, 4), summ_dim=65).train()
torch.nn.init.normal_(m.core.head[-1].weight)
bn = [q for q in net2.s1.modules() if isinstance(q, torch.nn.BatchNorm3d)][0]
before = bn.running_mean.clone()
fc.items = [sp.draw(np.random.default_rng(1))]
X, a0, ts, y, place, ego, src = fc[0]
f = frame_feats(net2, [(norm(X.float() / 255), a0, ts)])[0]
d, _ = m(f["grid"][None], f["summ"][None])
(d.sum() + f["event"].sum() + f["place"].square().mean() + f["ego"].sum()).backward()
assert torch.equal(before, bn.running_mean)
assert all(p.grad is None for n, p in net2.named_parameters() if n.startswith(("stem", "s1", "d2", "s2", "d3", "s3")))
dead = [n for n, p in net2.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.abs().sum() > 0)]
assert not dead, dead
assert all(n.startswith(("d4", "s4", "norm", "fine", "up", "place", "squeeze", "feat", "event", "ego")) for n in names)
print(f"stage 2: {len(names)} trained tensors, stages 1-3 frozen ok")

# 7. the whole pipeline (CPU, tiny sizes)
ck = {"origin": "oneshot", "model": net.state_dict(), "epoch": 7, "config": {"model": SMALL}}
torch.save(ck, os.path.join(TMP, "runA_best.pth"))
O = D["out"]
common = [f"encoder={TMP}/runA_best.pth", f"encoder_snapshot={O}/encoder.pth", f"feats_dir={O}/feats", f"data.cache_dir={D['cache']}", f"data.official_dir={D['official']}",
          f"data.split_dir={D['splits']}", f"data.cap_dir={D['cap']}", "data.num_workers=0", f"memory={json.dumps(MEM)}", "clip.len=16"]
main(["extract", "--config", "oneshot/configs/mem_base.yaml", "--set", *common])
main(["extract", "--config", "oneshot/configs/mem_base.yaml", "--set", *common])            # second time: nothing to do
chk = json.load(open(f"{O}/feats/val_check.json"))["val_frame"]


class Val(torch.utils.data.Dataset):                                    # run A's own scoring of the same val videos
    videos = vids[8:12]

    def __len__(self):
        return 4

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(os.path.join(D["cache"], self.videos[i] + ".npy"))).permute(3, 0, 1, 2).float()
        x = torch.nn.functional.interpolate(x, size=(112, 112), mode="bilinear", antialias=True, align_corners=False).clamp(0, 255).round().to(torch.uint8)
        return x, i


from movad_scratch.metrics import evaluate
assert abs(evaluate(score_videos(net, Val(), torch.device("cpu"), False), meta)["pm_auc"] - chk["pm_auc"]) < 1e-6
s1 = common + ["train.epochs=2", "train.clips_per_epoch=16", "train.batch=4", "train.warmup_epochs=1"]
main(["stage1", "--config", "oneshot/configs/mem_s1.yaml", "--set", *s1, f"output_dir={O}/s1_a"])
main(["stage1", "--config", "oneshot/configs/mem_s1.yaml", "--set", *s1, f"output_dir={O}/s1_b", "clip.len=24"])
main(["stage1", "--config", "oneshot/configs/mem_s1.yaml", "--set", *[c for c in s1 if not c.startswith("memory=")], f"output_dir={O}/s1_lstm",
      'memory={"kind": "lstm", "dim": 32, "hidden": 32, "dropout": 0.0}'])
main(["pick", "--runs", f"{O}/s1_a", f"{O}/s1_b", "--out", f"{O}/choice.json"])
s2 = common + ["train.epochs=1", "train.updates_per_epoch=2", "train.clips=2", "train.log_every=1"]
main(["stage2", "--config", "oneshot/configs/mem_lpft.yaml", "--set", *s2, f"output_dir={O}/lpft", f"init_memory={O}/choice.json"])
main(["stage2", "--config", "oneshot/configs/mem_direct.yaml", "--set", *s2, f"output_dir={O}/direct"])
main(["stage2", "--config", "oneshot/configs/mem_direct.yaml", "--resume", "--set", *[c for c in s2 if c != "train.epochs=1"], "train.epochs=2", f"output_dir={O}/direct"])
assert len(pd.read_csv(f"{O}/direct/logs/epoch_metrics.csv")) == 2
for arm in ("lpft", "direct"):
    m = main(["eval", "--config", "oneshot/configs/mem_direct.yaml", "--split", "val", "--set", *s2, f"output_dir={O}/{arm}"])
    assert 0 <= m["pm_auc"] <= 1 and "late_long" in m
ch = json.load(open(f"{O}/choice.json"))
assert torch.load(f"{O}/lpft/checkpoints/best.pth", weights_only=False)["L"] == ch["L"]
print("pipeline ok:", json.dumps(ch))
print("ALL PASSED")
