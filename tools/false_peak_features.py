"""Scene measurements on normal frames far from the accident (> 1 s before, > 1.5 s after), every 5th frame.  PYTHONPATH=. python tools/false_peak_features.py <out.csv>"""
import json, os, sys
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
cv2.setNumThreads(1); meta = json.load(open("data/DoTA/dataset/metadata_val.json"))
def im(v, fs, t):
    a = cv2.imdecode(np.fromfile(f"data/DoTA/dota/frames/{v}/images/{fs[t]}", np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4); return cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA)
def one(v):
    S, E, n = meta[v]["anomaly_start"], meta[v]["anomaly_end"], meta[v]["num_frames"]; fs = sorted(os.listdir(f"data/DoTA/dota/frames/{v}/images")); R = []
    for t in range(9, n, 5):
        if S - 10 <= t < E + 15: continue
        a, b, c = im(v, fs, t - 5), im(v, fs, t - 1), im(v, fs, t); f = cv2.calcOpticalFlowFarneback(b, c, None, .5, 3, 15, 3, 5, 1.1, 0); u, w = f[..., 0][:75], f[..., 1][:75]; mu, mw = np.median(u), np.median(w); mag = np.hypot(u, w); res = np.hypot(u - mu, w - mw)      # bottom rows = dashboard
        R.append(dict(video_id=v, frame_id=t, sideways=abs(mu), vertical=abs(mw), motion=np.median(mag), local=np.quantile(res, .95), brightness=c.mean(), contrast=c.std(), sharp=cv2.Laplacian(c, cv2.CV_32F).var(), change=np.abs(c.astype(float) - a).mean(), cut=float(cv2.compareHist(*[cv2.calcHist([k], [0], None, [32], [0, 256]) for k in (b, c)], cv2.HISTCMP_CORREL))))
    return R
if __name__ == "__main__":
    ids = sorted(pd.read_csv("outputs/external/movad/v4_2.csv.gz").video_id.unique())
    with Pool(8) as p: pd.DataFrame([r for R in p.imap_unordered(one, ids, 8) for r in R]).to_csv(sys.argv[1], index=False)
