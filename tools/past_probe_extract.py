"""Does mismatch with the aligned past separate accident frames? Old encoder, val videos, nothing trained here."""
import json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.getcwd())
from src.model import build_model; from src.data import gpu_normalize
N = int(sys.argv[1]); out = sys.argv[2]
vids = open("outputs/time_vad_scratch/splits/val_videos.txt").read().split(); random.seed(0); random.shuffle(vids); vids = vids[:N]
m = build_model(2, 768, .2); m.load_state_dict(torch.load("outputs/time_vad_scratch/encoder_full/checkpoints/best.pth", map_location="cpu", weights_only=False)["model"]); m.eval()
res, t0 = {}, time.time()
for v in vids:
    a = json.load(open(f"data/DoTA/dataset/annotations/{v}.json")); d = f"data/DoTA/dota/frames/{v}/images"; fs = sorted(os.listdir(d)); n = min(len(fs), len(a["labels"]))
    ims = []
    for f in fs[:n]:
        im = Image.open(f"{d}/{f}"); im.draft("RGB", (224, 224)); ims.append(np.asarray(im.convert("RGB").resize((112, 112), Image.BICUBIC)))
    x = torch.from_numpy(np.stack(ims)).permute(3, 0, 1, 2); ts = list(range(0, n, 5)); l3, l4, sc = [], [], []
    with torch.no_grad():
        for i in range(0, len(ts), 8):
            b = torch.stack([x[:, [max(0, t - k) for k in range(7, -1, -1)]] for t in ts[i:i + 8]])
            y = m.layer3(m.layer2(m.layer1(m.stem(gpu_normalize(b))))); z = m.layer4(y)
            l3.append(y[:, :, -1].half()); l4.append(z[:, :, -1].half()); sc.append(m.fc(z.mean((2, 3, 4))).softmax(1)[:, 1])
    res[v] = dict(t=ts, y=[int(a["labels"][t]["accident_id"] > 0) for t in ts], ego=a["ego_involve"], l3=torch.cat(l3), l4=torch.cat(l4), s=torch.cat(sc))
    if len(res) % 10 == 0: print(len(res), round(time.time() - t0), flush=True); torch.save(res, out)
torch.save(res, out)
