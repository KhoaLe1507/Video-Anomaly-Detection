"""Frozen per-cell features for the write-hold-release probe (CPU, old encoder, nothing trained).  Resumable, one file per video.
  python tools/whr_extract.py <ckpt> <video list> <out_dir> [max videos] [shard/of]
Every 2nd frame t, 8-frame causal window: layer3 [T,256,14,14], layer4 [T,512,7,7] (float16), encoder score."""
import json, os, random, sys, time
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0, os.getcwd())
from src.model import build_model; from src.data import gpu_normalize
ck, lst, out = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; os.makedirs(out, exist_ok=True)
vids = open(lst).read().split(); random.seed(0); random.shuffle(vids)
m = build_model(2, 768, .2); m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"]); m.eval(); t0 = time.time(); w = 0
def read(p):
    im = Image.open(p); im.draft("RGB", (224, 224)); return np.asarray(im.convert("RGB").resize((112, 112), Image.BICUBIC))
with ThreadPoolExecutor(8) as ex:
    for j, v in enumerate(vids[:N]):
        if os.path.exists(f"{out}/{v}.npz"): continue
        a = json.load(open(f"data/DoTA/dataset/annotations/{v}.json")); d = f"data/DoTA/dota/frames/{v}/images"; fs = sorted(os.listdir(d)); n = min(len(fs), len(a["labels"]))
        x = torch.from_numpy(np.stack(list(ex.map(lambda f: read(f"{d}/{f}"), fs[:n])))).permute(3, 0, 1, 2); ts = list(range(0, n, 2)); A, B, S = [], [], []
        with torch.inference_mode():
            for i in range(0, len(ts), 8):
                b = torch.stack([x[:, [max(0, t - k) for k in range(7, -1, -1)]] for t in ts[i:i + 8]])
                y = m.layer3(m.layer2(m.layer1(m.stem(gpu_normalize(b))))); z = m.layer4(y)
                A.append(y[:, :, -1].half()); B.append(z[:, :, -1].half()); S.append(m.fc(z.mean((2, 3, 4))).diff(dim=1)[:, 0])
        tmp = f"{out}/{v}.tmp.npz"; np.savez(tmp, t=ts, l3=torch.cat(A).numpy(), l4=torch.cat(B).numpy(), s=torch.cat(S).numpy()); os.replace(tmp, f"{out}/{v}.npz"); w += len(ts)
        if j < 3 or j % 10 == 9: print(j + 1, f"{w} windows, {w / (time.time() - t0):.1f}/s", flush=True)
