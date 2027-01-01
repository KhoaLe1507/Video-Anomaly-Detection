"""python -m oneshot.dapt_tests      (CPU) The DAPT-S control (dapt.py): same network as the authors', online after our change, recipe's losses reach it."""
import sys

import torch
import torch.nn.functional as F

from movad_scratch.train import load_config
from src.data import MEAN, STD
from .dapt import FILE, load_dapt
from .model import make_model

torch.set_num_threads(3); torch.manual_seed(0)
c, f, a = (load_config(f"oneshot/configs/{n}.yaml") for n in ("control_dapts_recipe", "control_dapts_frame", "dota_cap_224"))
flat = lambda d, p="": {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v}).items()}
diff = lambda x, y: {k for k in flat(x).keys() | flat(y).keys() if flat(x).get(k) != flat(y).get(k)}
assert diff(c, f) == {"output_dir", "loss.rank", "loss.place", "loss.ego", "loss.recon"}, diff(c, f)
print("recipe against run A 224:", sorted(diff(c, a)))
m = make_model(c["model"]); load_dapt(m); m.eval(); x = torch.randn(1, 3, 16, 224, 224)

if "authors" in sys.argv:
    sys.path.insert(0, "."); from tools.score_simpletad import theirs
    t = theirs(); n = t.get_video_vit_small(with_flash=False).eval()
    w = {k[8:]: v for k, v in torch.load(FILE, map_location="cpu", weights_only=True).items() if k.startswith("encoder.")}
    w = {k.replace("norm.", "fc_norm.") if k.startswith("norm.") else k: v for k, v in w.items()}; r = n.load_state_dict(w, strict=False)
    assert not r.unexpected_keys and all(k.startswith("head") for k in r.missing_keys), r
    got = []; n.fc_norm.register_forward_pre_hook(lambda _, i: got.append(i[0])); raw = x * STD + MEAN
    im, sd = (torch.tensor(v).view(3, 1, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    with torch.no_grad():
        n((raw - im) / sd); m.causal = False; y = []; h = m.norm.register_forward_pre_hook(lambda _, i: y.append(i[0])); m.backbone(x); h.remove()
    d = (y[0].mean(1) - (got[0] if got[0].ndim == 2 else got[0].mean(1))).abs().max().item(); assert d < 1e-3, d
    print(f"without the causal mask: the authors' features (largest difference {d:.1e}, feature size {y[0].abs().mean():.2f})"); sys.exit()

with torch.no_grad():
    o = m(x); assert o[0].shape == o[1].shape == (1, 8) and o[2].shape == (1, 8, 196)
    for t in (3, 10):
        z = x.clone(); z[:, :, t:] = torch.randn_like(z[:, :, t:]); q = m(z)
        assert max((u[:, :t // 2] - v[:, :t // 2]).abs().max() for u, v in zip(o, q)) < 1e-4 and (o[0][:, t // 2] - q[0][:, t // 2]).abs().max() > 1e-6
print("online: ok")
m.train(); (sum(v.square().mean() for v in m(x)) + m.reconstruct(x, 0.75)).backward()
dead = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]; assert not dead, dead
g = m.param_groups(1.0, 0.05); s = {id(p): q["scale"] for q in g for p in q["params"]}; n = dict(m.named_parameters())
assert len(s) == len(n) and abs(s[id(n["patch_embed.proj.weight"])] - 0.6 ** 13) < 1e-9 and abs(s[id(n["blocks.11.attn.qkv.weight"])] - 0.6) < 1e-9 and s[id(n["event.weight"])] == s[id(n["norm.weight"])] == 1
p = torch.rand(2, 8, 784); q = p.unflatten(-1, (14, 2, 14, 2)).mean((-1, -3)).flatten(-2)
assert torch.allclose(q, F.avg_pool2d(p.view(16, 1, 28, 28), 2).view(2, 8, 196))
print("no dead parameter, layer-wise rates, 16 px place target: ok\nALL PASSED")
