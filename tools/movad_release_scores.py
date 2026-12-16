"""Frame scores from MOVAD's released results-*.pkl -> csv (video_id, frame_id, anomaly_score).
  python tools/movad_release_scores.py <results.pkl> <out.csv.gz>
The pickle is a download: only numpy arrays and builtin containers can be unpickled. The file has no video names:
they are recovered from the order of metadata_val.json and checked against start, end and frame count."""
import difflib, json, pickle, sys
import numpy as np, pandas as pd
import numpy._core.multiarray as ma

OK = {("numpy.core.multiarray", "_reconstruct"): ma._reconstruct, ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
class Safe(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) not in OK: raise pickle.UnpicklingError(f"blocked {m}.{n}")
        return OK[m, n]

r = Safe(open(sys.argv[1], "rb")).load()
meta = json.load(open("data/DoTA/dataset/metadata_val.json")); keys = list(meta); n = len(r["outputs"]); info = r["info"]
# Their copy lacks 26 of the 1402 videos and the file stores only positions, so align both ORDERED lists on
# (frames, start, end, ego, night): longest common subsequence, then every matched video is checked frame by frame below.
A = {v: json.load(open(f"data/DoTA/dataset/annotations/{v}.json")) for v in keys}
ours = [(meta[v]["num_frames"], meta[v]["anomaly_start"], meta[v]["anomaly_end"], int(A[v]["ego_involve"]), int(A[v]["night"])) for v in keys]
theirs = [(int(r["frames_counter"][k]), int(r["toas"][k]), int(r["teas"][k]), int(info[k, 1]), int(info[k, 2])) for k in range(n)]
m = difflib.SequenceMatcher(None, theirs, ours, autojunk=False); pos = {a + j: b + j for a, b, c in m.get_matching_blocks() for j in range(c)}
from collections import Counter
c = Counter(ours); print("videos in file", n, "| ours", len(keys), "| matched in order", len(pos), "| matched with a signature unique in DoTA test", sum(c[ours[b]] == 1 for b in pos.values()))
bad = 0; rows = []
for k in sorted(pos):
    m = meta[keys[pos[k]]]; T = int(r["frames_counter"][k]); s = np.array(r["outputs"][k]); y = np.array(r["targets"][k])
    assert len(s) == T - 4
    t = np.arange(4, T); ok = (T, r["toas"][k], r["teas"][k]) == (m["num_frames"], m["anomaly_start"], m["anomaly_end"]) and (y == ((t >= m["anomaly_start"]) & (t < m["anomaly_end"]))).all()
    bad += not ok; rows.append(pd.DataFrame({"video_id": keys[pos[k]], "frame_id": t, "anomaly_score": s}))
assert bad == 0 or print("bad", bad); print("videos whose length, start, end or labels disagree with ours:", bad)
print("with objects", int(info[:, 3].sum()), "| accident_id counts", np.unique(info[:, 0], return_counts=True)[1], "| ego", int(info[:, 1].sum()))
pd.concat(rows).to_csv(sys.argv[2], index=False)
