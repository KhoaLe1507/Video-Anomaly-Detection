"""python -m oneshot.a3_tests   (CPU, about a minute) Run A3: online, whole view, gradients, reconstruction, recipe equal to run A."""
import torch

from movad_scratch.train import load_config
from .losses import ego_loss, event_loss, place_loss, rank_loss
from .model import make_model
from .res_tests_util import flat

torch.manual_seed(0); torch.set_num_threads(4)
a, b = (flat(load_config(f"oneshot/configs/{n}.yaml")) for n in ("dota_cap", "dota_cap_a3"))
diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
assert all(k.startswith("model.") or k in ("output_dir", "data.cache_dir", "data.cap_frames", "train.stop_epoch", "train.accumulate") for k in diff) and b["train.accumulate"] == 1, diff
assert all(a[f"model.{k}"] == b[f"model.{k}"] for k in ("frames", "drop_path_rate", "dropout")); print("recipe: only the network, the input size and the end differ from run A")

M = load_config("oneshot/configs/dota_cap_a3.yaml")["model"]
m = make_model(M).eval(); x = torch.randn(1, 3, 16, 224, 224)
with torch.no_grad():
    o = m(x); assert o[0].shape == o[1].shape == (1, 8) and o[2].shape == (1, 8, 784)
    for k in (1, 3, 6):                                              # frames after 2k+1 changed: steps 0..k must not move, step k+1 must
        z = x.clone(); z[:, :, 2 * k + 2:] = torch.randn_like(z[:, :, 2 * k + 2:]); q = m(z)
        assert max((u[:, :k + 1] - v[:, :k + 1]).abs().max().item() for u, v in zip(o, q)) < 1e-4 < (o[2][:, k + 1] - q[2][:, k + 1]).abs().max(), k
    z = x.clone(); z[:, :, 0] = 0; assert (m(z)[0][0, -1] - o[0][0, -1]).abs() > 0
    def far(n):                                                      # does one corner reach the opposite corner of the 7x7 map?
        u = x.clone(); u[..., :32, :32] += 3; return (n.backbone(u)[1] - n.backbone(x)[1])[0, -1, -1, -1].abs().max().item()
    old = make_model(load_config("oneshot/configs/dota_cap_224.yaml")["model"]).eval()
    print(f"{sum(p.numel() for p in m.parameters()):,} parameters, online | corner to corner: A3 {far(m):.1e}, run A 224 {far(old):.1e}")
    assert far(m) > 0

S = dict(M, dims=[8, 16, 24, 24, 32, 64], depths=[1, 1, 1, 2, 2, 1], heads=[2, 2, 4]); g = []; x = torch.randn(2, 3, 16, 224, 224)
y = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0] * 8]); t = torch.zeros(2, 8, 784); t[0, 4:, 300:310] = 1
for ck in (True, 2, 0):
    torch.manual_seed(1); n = make_model(dict(S, grad_checkpoint=ck)).train(); s, e, p = n(x)
    l = event_loss(s, y, torch.zeros(2, dtype=torch.long)) + rank_loss(s.view(1, -1), y.view(1, -1)) + place_loss(p, t) + ego_loss(e, y, torch.tensor([1, 1])); l.backward()
    r = n.reconstruct(x, 0.75); r.backward(); g.append({k: v.grad for k, v in n.named_parameters()})
none = [k for k, v in g[0].items() if v is None]; assert not none, none
assert all(torch.allclose(g[0][k], h[k], rtol=1e-3, atol=1e-5) for h in g[1:] for k in h); assert 0.5 < r.item() < 3
print(f"every parameter is trained; same gradients with grad_checkpoint true / 2 / 0; recon at start {r.item():.2f}\nA3 ALL PASSED")
