"""python tests/test_incident.py"""
import os, sys, torch
sys.path.insert(0, os.getcwd())
from src.stream.incident import IncidentHead, MODES, two_state
torch.manual_seed(0); z = torch.randn(2, 12, 196, 32)
for m in MODES:
    n = IncidentHead(32, m).eval()
    with torch.no_grad():
        full = n(z)[0]["prob"]; st, P = None, []
        for t in range(12): o, st = n(z[:, t:t + 1], st); P.append(o["prob"])
        assert torch.allclose(full, torch.cat(P, 1), atol=1e-5), m                                  # frame by frame = whole clip
        z2 = z.clone(); z2[:, 7:] = 9; assert torch.allclose(full[:, :7], n(z2)[0]["prob"][:, :7], atol=1e-5), m      # the future cannot change the past
        assert ((full >= 0) & (full <= 1)).all()
    n.train(); o = n(z)[0]; (o["prob"].sum() + o["cells"].sum() + o["direct"].sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in n.parameters()), m
    print(m, "ok", sum(p.numel() for p in n.parameters()))
b = torch.full((1, 20), -20.); on = b.clone(); off = b.clone(); on[0, 5] = 20; off[0, 12] = 20; p = two_state(on, off, torch.tensor([-20.]))[0]
assert (p[:5] < .01).all() and (p[5:12] > .99).all() and (p[12:] < .01).all(); print("two_state box ok")
