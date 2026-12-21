"""Pooled comparison features for several lags, old encoder (layer3, 14x14), validation videos, CPU. Nothing is trained here.
  python tools/lag_probe_extract.py <n_videos> <out_dir> <stats.pt from the first probe>       (resumable: one file per video)"""
import json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.getcwd())
from src.model import build_model; from src.data import gpu_normalize
N, out, st = int(sys.argv[1]), sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True); LAGS = (3, 5, 10, 40)
if not os.path.exists(f"{out}/stats.npz"):
    al = torch.cat([r["l3"].float() for r in torch.load(st, weights_only=False).values()]); np.savez(f"{out}/stats.npz", mu=al.mean((0, 2, 3)), sd=al.std((0, 2, 3)) + 1e-6); del al
S = np.load(f"{out}/stats.npz"); mu, sd = (torch.from_numpy(S[k]).view(1, -1, 1, 1) for k in ("mu", "sd"))
vids = open("outputs/time_vad_scratch/splits/val_videos.txt").read().split(); random.seed(0); random.shuffle(vids)
m = build_model(2, 768, .2); m.load_state_dict(torch.load("outputs/time_vad_scratch/encoder_full/checkpoints/best.pth", map_location="cpu", weights_only=False)["model"]); m.eval(); t0 = time.time()
for j, v in enumerate(vids[:N]):
    if os.path.exists(f"{out}/{v}.npz"): continue
    a = json.load(open(f"data/DoTA/dataset/annotations/{v}.json")); d = f"data/DoTA/dota/frames/{v}/images"; fs = sorted(os.listdir(d)); n = min(len(fs), len(a["labels"])); s, e = a["anomaly_start"], a["anomaly_end"]
    ev = sorted({t for t in list(range(4, n, 5)) + [s - 4, s - 2, s, s + 2, s + 4] + [e - 4, e - 2, e, e + 1, e + 2, e + 3, e + 4, e + 6, e + 8, e + 10, e + 12] if 4 <= t < n})
    need = sorted({max(0, t - l) for t in ev for l in (0,) + LAGS}); ims = []
    for f in fs[:n]:
        im = Image.open(f"{d}/{f}"); im.draft("RGB", (224, 224)); ims.append(np.asarray(im.convert("RGB").resize((112, 112), Image.BICUBIC)))
    x = torch.from_numpy(np.stack(ims)).permute(3, 0, 1, 2); Z = []
    with torch.inference_mode():
        for i in range(0, len(need), 8):
            b = torch.stack([x[:, [max(0, t - k) for k in range(7, -1, -1)]] for t in need[i:i + 8]])
            Z.append(m.layer3(m.layer2(m.layer1(m.stem(gpu_normalize(b)))))[:, :, -1])
    z = ((torch.cat(Z) - mu) / sd).flatten(2).transpose(1, 2); ix = {t: i for i, t in enumerate(need)}; c = z[[ix[t] for t in ev]]; R = dict(z=c.mean(1).numpy())
    for l in LAGS:
        p = z[[ix[max(0, t - l)] for t in ev]]; u = 1 - F.cosine_similarity(c, p, dim=-1)
        R[f"d{l}"] = torch.cat([(c - p).abs().mean(1), u.mean(1, keepdim=True), u.topk(20, 1)[0].mean(1, keepdim=True)], 1).numpy(); R[f"p{l}"] = p.mean(1).numpy()
    np.savez(f"{out}/{v}.npz", t=ev, start=s, end=e, n=n, ego=a["ego_involve"], y=[int(s <= t < e) for t in ev], **R)
    print(j + 1, v, len(need), round(time.time() - t0), flush=True)
