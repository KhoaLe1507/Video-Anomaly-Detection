"""python -m oneshot.tests      (CPU)"""
import random

import numpy as np
import torch

from movad_scratch.train import load_config, read_splits
from src.data import load_index
from .data import Pairs, color, dota_boxes, records
from .losses import ego_loss, event_loss, place_loss, rank_loss
from .model import ConvSwin
from .train import score_videos

torch.manual_seed(0); random.seed(0)
cfg = load_config("oneshot/configs/dota.yaml")
net = ConvSwin(**cfg["model"]).eval()
print("parameters %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))

x = torch.randn(1, 3, 16, 112, 112)
with torch.no_grad():
    a = net(x)
    for t in (2, 7, 14):                                             # changing frame t must leave every step that ends before t unchanged
        z = x.clone(); z[:, :, t:] = torch.randn_like(z[:, :, t:]); b = net(z)
        same = max((p[:, :t // 2] - q[:, :t // 2]).abs().max().item() for p, q in zip(a, b))
        assert same < 1e-4 and (a[0][:, t // 2] - b[0][:, t // 2]).abs().max() > 1e-6, (t, same)
    assert torch.allclose(net(x[:, :, :6])[0], a[0][:, :3], atol=1e-4)
print("causal: ok")

s = torch.tensor([[2., -1., 0.5, 0.]]); y = torch.tensor([[1, 0, -1, 0]])
assert abs(rank_loss(s, y) - (np.log1p(np.exp(-3)) + np.log1p(np.exp(-2))) / 2) < 1e-6 and rank_loss(s, y * 0) == 0
src = torch.tensor([0, 0, 1]); S = torch.zeros(3, 4); Y = torch.tensor([[1, 0, 0, 0], [0, 0, 0, -1], [1, 1, 1, 0]])
assert abs(event_loss(S, Y, src) - np.log(2)) < 1e-6
assert place_loss(torch.zeros(1, 1, 4), torch.tensor([[[0., 1, 1, 0]]])) - np.log(4) < 1e-6 and place_loss(torch.zeros(1, 1, 4), torch.zeros(1, 1, 4)) == 0
assert ego_loss(torch.zeros(1, 2), torch.ones(1, 2).long(), torch.tensor([-1])) == 0
print("losses: ok")

D = cfg["data"]; index, sp = load_index(D["cache_dir"]), read_splits(D["split_dir"])
vids = sp["train"][:40]; recs = records(index, vids, D["cache_dir"], dota_boxes(sp["train"], D["official_dir"], "outputs/oneshot/cache/boxes_train.pkl"))
ds = Pairs(recs, 64, erase=1.0, shake=0.5); got = [ds[i] for i in range(24)]
b = [torch.stack(z) for z in zip(*got)]
assert b[0].shape == (24, 2, 3, 16, 112, 112) and (b[1][:, 0, -1] == 1).float().mean() > 0.9 and (b[1][:, 1, -1] == 0).float().mean() > 0.9
on = b[2].sum(-1) > 0
assert not (on & (b[1] != 1)).any() and on.any()
print("data: ok; steps with a place target among accident steps: %.2f" % (on.sum() / (b[1] == 1).sum()))
r30 = [dict(r, stride=3) for r in recs if len(r["y"]) > 60]; d30 = Pairs(r30, 8, speed=1.25)
for r in r30:
    k = d30._back(r); assert len(k) == 16 and k[-1] == 0 and (np.diff(k) < 0).all() and 35 <= k[0] <= 57, k
assert (Pairs(recs, 8, speed=1.25)._back(recs[0]) == np.arange(15, -1, -1)).all()
from PIL import Image                                     # the place target drawn on the crop, to be looked at
tiles = []
for i in range(24):
    k = on[i, 0].nonzero()
    if len(k):
        k = int(k[-1]); im = color(b[0][i:i + 1], 0.4, 1.0)[0, 0, :, 2 * k + 1].permute(1, 2, 0).numpy(); m = b[2][i, 0, k].view(14, 14).repeat_interleave(8, 0).repeat_interleave(8, 1).numpy()
        im[..., 0] = np.maximum(im[..., 0], m * 0.8); tiles.append((im * 255).astype(np.uint8))
tiles = tiles[:16]; Image.fromarray(np.concatenate([np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles) // 8 * 8, 8)])).resize((1792, 448)).save("/tmp/claude-1000/s/569627067107/scratchpad/place.png")

class One(torch.utils.data.Dataset):
    videos = ["v"]
    def __init__(s, x): s.x = x
    def __len__(s): return 1
    def __getitem__(s, i): return s.x, 0
v = torch.randint(0, 255, (3, 21, 112, 112), dtype=torch.uint8)
full = score_videos(net, One(v), "cpu", False).anomaly_score.to_numpy()
for n in (5, 12, 17, 20):                                            # the score of frame n-1 must not depend on later frames
    assert abs(score_videos(net, One(v[:, :n]), "cpu", False).anomaly_score.iloc[-1] - full[n - 1]) < 1e-4, n
assert (full[1:] > 0).all()
print("online scoring: ok")

net.train(); bn = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm3d)][0]; before = bn.running_mean.clone()
l = net.reconstruct(torch.randn(2, 3, 16, 112, 112), 0.75); l.backward()
assert torch.equal(before, bn.running_mean) and 0.8 < l.item() < 1.3
net(torch.randn(2, 3, 16, 112, 112))[0].sum().backward(); assert not torch.equal(before, bn.running_mean)
sum(q.square().mean() for q in net(torch.randn(2, 3, 16, 112, 112))[1:]).backward()
dead = [n for n, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
assert not dead, dead
print("ALL PASSED")
