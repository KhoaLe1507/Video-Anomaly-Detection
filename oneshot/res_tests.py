"""python -m oneshot.res_tests      (CPU, about a minute) The 224 px runs: same networks as at 112 px, still causal, gradients summed over parts, .jpgs caches."""
import os
import tempfile

import numpy as np
import torch

from movad_scratch.train import load_config
from src.jpeg_cache import encode, write_video
from .data import Pairs, Whole
from .model import make_model
from .train import score_videos

torch.manual_seed(0); torch.set_num_threads(4)
SKIP = {"output_dir", "size", "cache_dir", "cap_frames", "accumulate"}


g = []
for ck in (True, 4, 0):
    torch.manual_seed(0)
    m = make_model(dict(frames=16, size=112, dims=[16, 32, 64, 128], depths=[1, 1, 4, 2], heads=[2, 4], drop_path_rate=0.2, dropout=0.3, grad_checkpoint=ck)).train()
    x = torch.randn(2, 3, 16, 112, 112); s, e, p = m(x)
    (s.square().sum() + e.sum() + p.square().mean() + m.reconstruct(x, 0.75)).backward()
    g.append([q.grad for q in m.parameters() if q.grad is not None])
assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for h in g[1:] for a, b in zip(g[0], h, strict=True))
print("grad_checkpoint true / 4 / 0: same gradients")


def flat(d, p=""):
    return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v}).items()}


for small, large, parts in (("dota_cap", "dota_cap_224", 4), ("r2p1d_cap", "r2p1d_cap_224", 8)):
    a, b = (load_config(f"oneshot/configs/{n}.yaml") for n in (small, large))
    fa, fb = flat(a), flat(b)
    assert {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)} == {k for k in fb if k.rsplit(".")[-1] in SKIP}, "another setting differs"
    assert b["train"]["accumulate"] == parts and b["train"]["batch_videos"] % parts == 0
    m, n = make_model(a["model"]), make_model(b["model"]).eval()
    sa, sb = ({k: tuple(v.shape) for k, v in z.named_parameters()} for z in (m, n))
    assert sa == sb
    x = torch.randn(1, 3, 16, 224, 224)
    with torch.no_grad():
        o = n(x)
        assert o[0].shape == (1, 8) and o[2].shape == (1, 8, 28 * 28)
        z = x.clone(); z[:, :, 7:] = torch.randn_like(z[:, :, 7:]); q = n(z)
        assert max((u[:, :3] - v[:, :3]).abs().max().item() for u, v in zip(o, q)) < 1e-4 < (o[2][:, 3] - q[2][:, 3]).abs().max()
    print(f"{large}: {sum(p.numel() for p in n.parameters()):,} parameters as at 112 px, causal, only size, cache and accumulate differ")

with tempfile.TemporaryDirectory() as d:                             # a smooth video, stored as .npy and as .jpgs
    g = np.linspace(0, 200, 256)
    v = np.stack([
                  np.dstack([np.tile(g, (256, 1)) * 0.5 + t, np.tile(g[:, None], (1, 256)), np.full((256, 256), 3.0 * t)]) for t in range(50)]).astype(np.uint8)
    out = {}
    for kind in ("npy", "jpgs"):
        os.makedirs(os.path.join(d, kind)); p = os.path.join(d, kind, "v")
        np.save(p + ".npy", v) if kind == "npy" else write_video(p + ".jpgs", [encode(f) for f in v])
        y = np.zeros(50, np.int64); y[30:] = 1
        rec = {"path": p + ".npy", "y": y, "ego": 1, "stride": 1, "boxes": {t: np.array([[.4, .4, .6, .7]], np.float32) for t in range(30, 50)}, "src": 0}
        import random
        random.seed(3); np.random.seed(3)
        out[kind] = Pairs([rec, dict(rec, stride=3)], 6, size=224, speed=1.25, erase=1.0)
        out[kind] = [out[kind][i] for i in range(6)], Whole(["v"], os.path.join(d, kind), 224)[0][0]
    for i, (p, q) in enumerate(zip(out["npy"][0], out["jpgs"][0])):
        assert p[0].shape == (2, 3, 16, 224, 224) and p[2].shape == (2, 8, 784) and all(torch.equal(s, t) for s, t in zip(p[1:], q[1:]))
        assert (p[0].float() - q[0].float()).abs().mean() < 2, i
        assert p[2].sum() > 0
    w, j = out["npy"][1], out["jpgs"][1]
    assert w.shape == j.shape == (3, 50, 224, 224) and (w.float() - j.float()).abs().mean() < 2
print("data: .jpgs and .npy give the same clips and targets")

n = make_model(dict(load_config("oneshot/configs/dota_cap_224.yaml")["model"], dims=[16, 32, 64, 128], depths=[1, 1, 2, 2], heads=[2, 4])).eval()


class One(torch.utils.data.Dataset):
    videos = ["v"]
    def __len__(s): return 1
    def __getitem__(s, i): return w[:, :20], 0


a, b = (score_videos(n, One(), "cpu", False, batch=k).anomaly_score.to_numpy() for k in (None, 48))
assert np.allclose(a, b, atol=1e-5) and (a[1:] > 0).all()
print("scoring in smaller groups of windows: same scores\nALL PASSED")
