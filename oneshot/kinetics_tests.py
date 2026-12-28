"""CPU checks of the Kinetics control: python -m oneshot.kinetics_tests"""
import torch
import torch.nn.functional as F
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from movad_scratch.train import load_config
from .kinetics import load_kinetics
from .model import make_model
from .train import norm

torch.manual_seed(0); torch.set_num_threads(8)
c, r = load_config("oneshot/configs/control_r2p1d_k400.yaml", []), load_config("oneshot/configs/r2p1d_cap.yaml", [])
assert {k for k in c if c[k] != r.get(k)} == {"output_dir", "control_init"}, "the control may differ from r2p1d_cap in the trunk's start only"
tv = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1).eval()
net = make_model(c["model"]); head = net.event.weight.clone(); n = load_kinetics(net); net.eval()
assert torch.equal(head, net.event.weight); print("tensors copied", n)
t = R2Plus1D_18_Weights.KINETICS400_V1.transforms(); x = torch.rand(2, 3, 16, 112, 112)
kx = (x - torch.tensor(t.mean).view(1, 3, 1, 1, 1)) / torch.tensor(t.std).view(1, 3, 1, 1, 1)
with torch.no_grad():
    a, b = net.stem[1](net.stem[0](norm(x))), tv.stem[1](tv.stem[0](kx)); d = (a - b).abs().max(); print("first layer, largest difference", float(d)); assert d < 1e-3
    # with the original (centered) padding and without the halving of time, a block must be the original block
    y = torch.rand(1, 64, 8, 28, 28); q = net.l1[0]; o = tv.layer1[0]; cen = lambda s, z: F.conv3d(s[2](s[1](s[0](z))), s[3].weight, padding=(1, 0, 0))
    assert torch.allclose(F.relu(y + q.b2(cen(q.c2, F.relu(q.b1(cen(q.c1, y)))))), o(y.clone()), atol=1e-4); print("block 1: ok")
    s = net(norm(x))[0]; z = x.clone(); z[:, :, 8:] = 0; assert torch.allclose(net(norm(z))[0][:, :4], s[:, :4], atol=1e-4); print("causal: ok")
net.train(); l = net(norm(x)); (l[0].sum() + l[1].sum() + l[2].square().mean()).backward(); net.reconstruct(norm(x), .75).backward()
assert all(p.grad is not None for p in net.parameters()); print("ALL PASSED")
