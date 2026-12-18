"""Train only the temporal head on frozen features (CPU) and compare memories.  See src/stream/incident.py
  python tools/whr_probe.py <feature root> <mode> <seed> <out.npz> [--dev] [--epochs 12] [--no-track] [--no-trans]
--dev: hold out 15% of the training sources and score them instead of the validation videos (for choosing settings)."""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
from src.stream.incident import IncidentHead; from src.stream.data import age_phase_weights; from src.stream.metrics import pm_auc, auc
p = argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("mode"); p.add_argument("seed", type=int); p.add_argument("out")
p.add_argument("--dev", action="store_true"); p.add_argument("--epochs", type=int, default=12); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=.05)
p.add_argument("--no-track", action="store_true"); p.add_argument("--no-trans", action="store_true"); p.add_argument("--L", type=int, default=32); p.add_argument("--bs", type=int, default=16); p.add_argument("--threads", type=int, default=6); p.add_argument("--dim", type=int, default=128)
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

class Split:
    def __init__(s, k):
        s.m = dict(np.load(f"{a.root}/prep/{k}.npz")); s.l3, s.l4 = (np.load(f"{a.root}/prep/{k}_{l}.npy", mmap_mode="r") for l in ("l3", "l4")); s.off = s.m["off"]
    def z(s, i, j):
        u = F.interpolate(torch.from_numpy(s.l4[i:j].astype(np.float32)).permute(0, 3, 1, 2), size=(14, 14), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return torch.cat([torch.from_numpy(s.l3[i:j].astype(np.float32)), u], -1).flatten(1, 2)
tr = Split("train"); te = tr if a.dev else Split("val"); nt = len(tr.off) - 1
src = np.array([v.rsplit("_", 1)[0] for v in tr.m["vid"]]); u = np.unique(src); dev = np.isin(src, np.random.default_rng(123).permutation(u)[:round(.15 * len(u))])
TR = np.flatnonzero(~dev) if a.dev else np.arange(nt); TE = np.flatnonzero(dev) if a.dev else np.arange(len(te.off) - 1)
yv = [tr.m["y"][tr.off[i]:tr.off[i + 1]].astype(int) for i in TR]
W = torch.from_numpy(age_phase_weights(yv, a.L, 2))                      # same class mix at every age of the sequence
net = IncidentHead(tr.l3.shape[-1] + tr.l4.shape[-1], a.mode, dim=a.dim)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); steps = a.epochs * (len(TR) // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
print(a.mode, f"{sum(q.numel() for q in net.parameters())} parameters | train {len(TR)} test {len(TE)} videos", flush=True); t0 = time.time()
bce = lambda q, y, w: (F.binary_cross_entropy_with_logits(q, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
for ep in range(a.epochs):
    net.train(); log = []; order = rng.permutation(TR)
    for b in range(len(TR) // a.bs):
        Z = torch.zeros(a.bs, a.L, 196, net.proj[0].in_features); Y, K = torch.zeros(a.bs, a.L), torch.zeros(a.bs, a.L); C = torch.full((a.bs, a.L, 196), -1, dtype=torch.int8); O = C.clone()
        for r, i in enumerate(order[b * a.bs:(b + 1) * a.bs]):
            n = tr.off[i + 1] - tr.off[i]; st = tr.off[i] + rng.integers(0, max(0, n - a.L) + 1); m = min(n, a.L); q = slice(st, st + m)
            Z[r, :m] = tr.z(st, st + m); Y[r, :m] = torch.from_numpy(tr.m["y"][q].astype(np.float32)); K[r, :m] = 1
            C[r, :m] = torch.from_numpy(tr.m["cells"][q]).flatten(1); O[r, :m] = torch.from_numpy(tr.m["obj"][q]).flatten(1)
        o, _ = net(Z); w = W[torch.arange(a.L)[None].expand_as(Y), Y.long()] * K; P = o["prob"].clamp(1e-5, 1 - 1e-5)
        l = {"frame": -((Y * P.log() + (1 - Y) * (1 - P).log()) * w).sum() / w.sum(), "direct": .5 * bce(o["direct"], Y, w)}
        l["cells"] = .25 * (bce(o["cells"], torch.ones_like(o["cells"]), (C == 1).float()) + bce(o["cells"], torch.zeros_like(o["cells"]), (C == 0).float()))
        if "on" in o and not a.no_trans:
            pv, k = Y[:, :-1], K[:, 1:]; l["on"] = bce(o["on"][:, 1:], Y[:, 1:], k * (1 - pv)); l["off"] = bce(o["off"][:, 1:], 1 - Y[:, 1:], k * pv)
        if "attn" in o and not a.no_track:
            g = (O == 1).float(); h = g.sum(-1) > 0; l["track"] = .1 * (-(o["attn"][..., :-1] * g).sum(-1).clamp(min=1e-6).log() * h).sum() / h.sum().clamp(min=1)
        opt.zero_grad(); sum(l.values()).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); log.append({k: float(v) for k, v in l.items()})
    if ep % 3 == 2 or ep == a.epochs - 1:
        net.eval(); R = {k: [] for k in ("v", "t", "y", "p", "on", "off", "hit")}
        with torch.inference_mode():
            for c, i in enumerate(TE):
                q = slice(te.off[i], te.off[i + 1]); o, _ = net(te.z(q.start, q.stop)[None]); n = q.stop - q.start; R["v"].append(np.full(n, c)); R["t"].append(te.m["t"][q]); R["y"].append(te.m["y"][q]); R["p"].append(o["prob"][0].numpy())
                for k in ("on", "off"): R[k].append(o[k][0].sigmoid().numpy() if k in o else np.zeros(n))
                g = te.m["obj"][q].reshape(n, -1) == 1; R["hit"].append(np.where(g.any(1), (o["attn"][0, :, :-1].numpy() * g).sum(1), np.nan) if "attn" in o else np.full(n, np.nan))
        R = {k: np.concatenate(x) for k, x in R.items()}; k = R["t"] >= 4
        print(f"epoch {ep + 1:2d} {time.time() - t0:5.0f}s", {x: round(np.mean([q[x] for q in log]), 3) for x in log[0]}, f"| AUC {100 * auc(R['y'][k], R['p'][k]):.1f} pm {100 * pm_auc(R['v'][k], R['t'][k], R['y'][k], R['p'][k]):.1f}", flush=True)
np.savez(a.out, ego=te.m["ego"][TE], vid=te.m["vid"][TE], enc=np.concatenate([te.m["s"][te.off[i]:te.off[i + 1]] for i in TE]), **R); torch.save(net.state_dict(), a.out[:-4] + ".pt")
