"""Scene and object measurements on accident frames (every 3rd).  PYTHONPATH=. python tools/low_accident_features.py <out.csv>"""
import json, os, sys
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from tools.false_peak_features import im
meta = json.load(open("data/DoTA/dataset/metadata_val.json"))
def one(v):
    S, E, n = meta[v]["anomaly_start"], meta[v]["anomaly_end"], meta[v]["num_frames"]; fs = sorted(os.listdir(f"data/DoTA/dota/frames/{v}/images")); a = json.load(open(f"data/DoTA/dataset/annotations/{v}.json")); R = []
    for t in range(max(S, 5), min(E, n), 3):
        p, b, c = im(v, fs, t - 5), im(v, fs, t - 1), im(v, fs, t); f = cv2.calcOpticalFlowFarneback(b, c, None, .5, 3, 15, 3, 5, 1.1, 0); g = f[:75].reshape(-1, 2); med = np.median(g, 0); res = np.hypot(*(f - med).transpose(2, 0, 1)); o = a["labels"][t]["objects"]; B = np.array([q["bbox"] for q in o], float).reshape(-1, 4) / [1280, 720, 1280, 720]
        r = dict(video_id=v, frame_id=t, since=(t - S) / 10, left=(E - t) / 10, ego=int(a["ego_involve"]), night=int(a["night"]), cls=meta[v]["anomaly_class"], change=np.abs(c.astype(float) - p).mean(), motion=np.median(np.hypot(g[:, 0], g[:, 1])), n_obj=len(B), brightness=c.mean())
        if len(B):
            ar = ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])).clip(0); k = ar.argmax(); x1, y1, x2, y2 = (B[k] * [160, 90, 160, 90]).astype(int); w = res[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
            r.update(size=ar.max() * 100, obj_motion=float(w.mean()) if w.size else np.nan, off_centre=abs((B[k, 0] + B[k, 2]) / 2 - .5))
        R.append(r)
    return R
if __name__ == "__main__":
    ids = sorted(pd.read_csv("outputs/external/movad/v4_2.csv.gz").video_id.unique())
    with Pool(8) as p: pd.DataFrame([r for R in p.imap_unordered(one, ids, 8) for r in R]).to_csv(sys.argv[1], index=False)
