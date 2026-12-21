"""Why does memory add +4-5 AUC in MOVAD / VAD-JEPA but ~+1.5 in movad_scratch?

Reads per-frame test scores of:
  - VAD-JEPA runs (Hugging Face results-*.pkl, MOVAD pickle format), loaded with a restricted unpickler
  - MOVAD released scores (outputs/external/movad/*.csv.gz)
  - our R(2+1)D-18 (encoder only) and 2_lstm_16 test predictions
and reports, on the same frame rule (t >= 4, MOVAD label rule):
  AUC, position-matched AUC, AUC t>=15, and drift = Spearman corr(score, t) on normal frames before the accident.
"""
import gzip, io, json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1])            # Video-Anomaly-Detection
HF = Path(sys.argv[2])              # folder with the downloaded pickles
sys.path.insert(0, str(ROOT))
from src.stream.metrics import auc, pm_auc  # noqa: E402


class SafeUnpickler(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
          ("numpy._core.multiarray", "scalar"), ("builtins", "list"), ("builtins", "dict")}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def from_pkl(path, nf=4):
    d = SafeUnpickler(open(path, "rb")).load()
    rows = []
    for v, (ys, ss) in enumerate(zip(d["targets"], d["outputs"])):
        ys, ss = np.asarray(ys, float), np.asarray(ss, float)
        keep = ys != -100
        t = np.arange(len(ys)) + nf
        rows.append(pd.DataFrame({"video": v, "t": t[keep], "y": ys[keep].astype(int), "s": ss[keep]}))
    info = np.asarray(d["info"]).reshape(-1, 4)
    df = pd.concat(rows, ignore_index=True)
    df["ego"] = info[df.video.to_numpy(), 1] > 0
    return df, np.asarray(d["frames_counter"])


ann_cache = {}


def ann(vid):
    if vid not in ann_cache:
        a = json.load(open(ROOT / "data/DoTA/dataset/annotations" / f"{vid}.json"))
        ann_cache[vid] = (a["anomaly_start"], a["anomaly_end"], bool(a["ego_involve"]))
    return ann_cache[vid]


def from_csv(path):
    d = pd.read_csv(path)
    vids = d.video_id.unique()
    m = {v: i for i, v in enumerate(vids)}
    st = d.video_id.map(lambda v: ann(v)[0]).to_numpy()
    en = d.video_id.map(lambda v: ann(v)[1]).to_numpy()
    t = d.frame_id.to_numpy()
    df = pd.DataFrame({"video": d.video_id.map(m).to_numpy(), "t": t,
                       "y": ((t >= st) & (t < en)).astype(int),          # MOVAD label rule
                       "s": d.anomaly_score.to_numpy(float),
                       "ego": d.video_id.map(lambda v: ann(v)[2]).to_numpy()})
    return df[df.t >= 4].reset_index(drop=True)


def report(name, df):
    v, t, y, s = (df[c].to_numpy() for c in ("video", "t", "y", "s"))
    k = t >= 15
    first = df.groupby("video").apply(lambda g: g.t[g.y == 1].min() if (g.y == 1).any() else np.inf, include_groups=False)
    pre = (df.y == 0) & (df.t < df.video.map(first))
    rho = spearmanr(df.s[pre], df.t[pre]).statistic
    ego = df.ego.to_numpy()
    return {"model": name, "videos": df.video.nunique(), "frames": len(df),
            "AUC(t>=4)": auc(y, s), "pm_AUC": pm_auc(v, t, y, s), "AUC(t>=15)": auc(y[k], s[k]),
            "AUC ego": auc(y[ego], s[ego]), "AUC non-ego": auc(y[~ego], s[~ego]),
            "drift rho": rho, "AUC of t alone": auc(y, t)}


if __name__ == "__main__":
    out = []
    runs = [("VJEPA encoder-only (VCL 8, ep150)", "vjepa_linear_probe_VCL_8_NF_4_finetuned"),
            ("VJEPA + LSTM VCL 8 (ep80)", "vjepa_v1_VCL_8_NF_4_finetuned"),
            ("VJEPA + LSTM VCL 64 (ep20)", "vjepa_v1_VCL_64_NF_4_finetuned"),
            ("VJEPA + SlotSSM VCL 64 (ep30)", "vjepa_slotssm_VCL_64_NF_4_finetuned"),
            ("VJEPA + SG-SlotSSM VCL 64 (ep20)", "vjepa_sparse_slotssm_VCL_64_NF_4_finetuned")]
    lens = None
    for name, f in runs:
        df, lens = from_pkl(HF / f"{f}.pkl")
        out.append(report(name, df))
    out.append(report("MOVAD released 640x480 (v4_2)", from_csv(ROOT / "outputs/external/movad/v4_2.csv.gz")))
    out.append(report("MOVAD released 320x240 (v4_1)", from_csv(ROOT / "outputs/external/movad/v4_1.csv.gz")))
    out.append(report("ours R(2+1)D-18 encoder only", from_csv(ROOT / "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz")))
    out.append(report("ours 2_lstm_16", from_csv(ROOT / "outputs/movad_scratch/2_lstm_16_test/dota/test_best.csv.gz")))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).round(4).to_string(index=False))
    tr = json.load(open(ROOT / "data/DoTA/dataset/metadata_train.json"))
    n = np.array([m["num_frames"] for m in tr.values()])
    print(f"\ntest videos (VJEPA pkl): {len(lens)}, frames median {np.median(lens):.0f}")
    print(f"train videos: {len(n)}, frames median {np.median(n):.0f}, share <= 8: {np.mean(n <= 8):.3f}, <= 28: {np.mean(n <= 28):.3f}, <= 64: {np.mean(n <= 64):.3f}")
