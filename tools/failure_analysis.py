"""Failure analysis of saved frame predictions (CPU only, no model).

Where does the missing AUC come from? Frame-level AUC = P(score of a random accident frame > score of a random
normal frame). Every mis-ordered (accident, normal) pair costs AUC. This script attributes the mis-ordered pairs to
  (a) the temporal region of each frame (pre-accident far/near, accident onset/body, post-accident aftermath),
  (b) between-video calibration vs within-video ranking,
  (c) video attributes from the official annotations (accident type, ego, night, anomalous-object size, length).
GT = TIME-VAD's (anomaly_start <= t <= anomaly_end). Frames t < --min-frame are dropped (default 0: all frames).

  python tools/failure_analysis.py --pred outputs/time_vad_scratch/final/predictions/test_encoder_only_full.csv.gz \
      --out outputs/time_vad_scratch/reports/failure_analysis
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FPS = 10


def region(t, s, e):
    if t < s - 2 * FPS: return "1_pre_far (>2s before)"
    if t < s: return "2_pre_near (0-2s before)"
    if t < s + FPS: return "3_onset (first 1s)"
    if t <= e: return "4_accident_body"
    if t <= e + 2 * FPS: return "5_post_near (0-2s after end)"
    return "6_post_far (>2s after end)"


def misordered(pos, neg):
    """number of (pos, neg) pairs with neg >= pos (ties count 1/2)."""
    neg = np.sort(neg)
    hi = len(neg) - np.searchsorted(neg, pos, side="right")
    eq = np.searchsorted(neg, pos, side="right") - np.searchsorted(neg, pos, side="left")
    return float(hi.sum() + 0.5 * eq.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--anno", default="data/DoTA/dataset/annotations"); ap.add_argument("--min-frame", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.pred)
    meta, objs = {}, []
    for v in df.video_id.unique():
        d = json.load(open(os.path.join(a.anno, f"{v}.json")))
        areas = []
        for lab in d["labels"]:
            for o in lab.get("objects", []):
                b = o.get("bbox") or o.get("box")
                if b and len(b) == 4:
                    areas.append(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / (1280 * 720))
        meta[v] = dict(s=d["anomaly_start"], e=d["anomaly_end"], n=d["num_frames"], acc=d["accident_name"],
                       ego="ego" if d["ego_involve"] else "non-ego", night="night" if d["night"] else "day",
                       obj_area=float(np.median(areas)) if areas else np.nan)
    df["y"] = [int(meta[v]["s"] <= t <= meta[v]["e"]) for v, t in zip(df.video_id, df.frame_id)]
    df["region"] = [region(t, meta[v]["s"], meta[v]["e"]) for v, t in zip(df.video_id, df.frame_id)]
    df = df[df.frame_id >= a.min_frame].reset_index(drop=True)
    y, s = df.y.to_numpy(), df.anomaly_score.to_numpy()
    auc = roc_auc_score(y, s); P, N = y.sum(), (1 - y).sum()
    rep = {"pred_file": a.pred, "frames": int(len(df)), "videos": int(df.video_id.nunique()), "auc": auc,
           "auc_loss": 1 - auc}

    # (a) mis-ordered pairs by (positive region, negative region): share of the total AUC loss
    regs = sorted(df.region.unique()); tot = misordered(s[y == 1], s[y == 0])
    mat = {}
    for rp in [r for r in regs if r[0] in "34"]:
        for rn in [r for r in regs if r[0] not in "34"]:
            m = misordered(s[(y == 1) & (df.region == rp).to_numpy()], s[(y == 0) & (df.region == rn).to_numpy()])
            mat[(rp, rn)] = m / tot
    loss_tab = pd.Series(mat).unstack(); loss_tab.to_csv(os.path.join(a.out, "auc_loss_by_region_pair.csv"))
    rep["auc_loss_share_by_positive_region"] = loss_tab.sum(1).round(4).to_dict()
    rep["auc_loss_share_by_negative_region"] = loss_tab.sum(0).round(4).to_dict()
    reg = df.groupby("region").agg(frames=("y", "size"), mean_score=("anomaly_score", "mean"),
                                   median_score=("anomaly_score", "median"))
    reg.to_csv(os.path.join(a.out, "score_by_region.csv")); rep["score_by_region"] = reg.round(4).to_dict("index")

    # (b) calibration vs ranking
    per_vid = []
    for v, g in df.groupby("video_id"):
        yy, ss = g.y.to_numpy(), g.anomaly_score.to_numpy()
        per_vid.append(dict(video_id=v, within_auc=roc_auc_score(yy, ss) if 0 < yy.sum() < len(yy) else np.nan,
                            mean_normal=ss[yy == 0].mean() if (yy == 0).any() else np.nan,
                            mean_acc=ss[yy == 1].mean() if (yy == 1).any() else np.nan, **meta[v]))
    pv = pd.DataFrame(per_vid); pv.to_csv(os.path.join(a.out, "per_video.csv"), index=False)
    # within-video pairs only vs cross-video pairs only
    within_mis = within_pairs = 0.0
    for v, g in df.groupby("video_id"):
        yy, ss = g.y.to_numpy(), g.anomaly_score.to_numpy()
        within_mis += misordered(ss[yy == 1], ss[yy == 0]); within_pairs += (yy == 1).sum() * (yy == 0).sum()
    cross_pairs = P * N - within_pairs; cross_mis = tot - within_mis
    rep["pairs"] = {"within_video_share_of_pairs": within_pairs / (P * N),
                    "within_video_auc": 1 - within_mis / within_pairs,
                    "cross_video_auc": 1 - cross_mis / cross_pairs,
                    "share_of_auc_loss_from_cross_video_pairs": cross_mis / tot}
    rep["per_video_within_auc"] = {"mean": float(pv.within_auc.mean()), "median": float(pv.within_auc.median()),
                                   "frac_below_0.5": float((pv.within_auc < 0.5).mean()),
                                   "frac_above_0.9": float((pv.within_auc > 0.9).mean())}
    # diagnostic only (non-causal, uses whole-video statistics): per-video min-max normalisation
    g = df.groupby("video_id").anomaly_score
    mn, mx = g.transform("min"), g.transform("max")
    rep["diagnostic_auc_per_video_minmax_normalised"] = roc_auc_score(y, ((df.anomaly_score - mn) / (mx - mn + 1e-9)))
    rep["diagnostic_auc_subtract_video_first_2s_mean"] = roc_auc_score(
        y, df.anomaly_score - df.video_id.map(df[df.frame_id < 2 * FPS].groupby("video_id").anomaly_score.mean()).fillna(0))

    # onset latency: first frame from 2 s before the start whose score >= 0.5 (fixed threshold, nothing tuned on test)
    lat = []
    for v, gg in df.groupby("video_id"):
        m = meta[v]; hit = gg[(gg.frame_id >= m["s"] - 2 * FPS) & (gg.anomaly_score >= 0.5)].frame_id
        lat.append((hit.min() - m["s"]) / FPS if len(hit) else np.nan)
    lat = np.array(lat, float)
    rep["onset_latency_s_at_0.5"] = {"median": float(np.nanmedian(lat)), "p75": float(np.nanpercentile(lat, 75)),
                                     "never_detected_frac": float(np.isnan(lat).mean()),
                                     "fires_before_start_frac": float((lat < 0).mean())}

    # (c) attribute groups: AUC within group (that group's frames only) and share of frames
    groups = {}
    pv["obj_size"] = pd.qcut(pv.obj_area, 3, labels=["small", "medium", "large"])
    pv["length"] = pd.qcut(pv.n, 3, labels=["short", "medium", "long"])
    pv["acc_len"] = pd.qcut(pv.e - pv.s + 1, 3, labels=["short", "medium", "long"])
    df = df.merge(pv[["video_id", "obj_size", "length", "acc_len"]], on="video_id")
    for col, key in [("acc", "accident type"), ("ego", "ego"), ("night", "time"), ("obj_size", "anomalous-object size"),
                     ("length", "video length"), ("acc_len", "accident duration")]:
        src = df.merge(pv[["video_id", col]], on="video_id") if col not in df else df
        for gname, gg in src.groupby(col, observed=True):
            yy = gg.y.to_numpy()
            if 0 < yy.sum() < len(yy):
                groups.setdefault(key, {})[str(gname)] = {"videos": int(gg.video_id.nunique()),
                                                          "auc": round(roc_auc_score(yy, gg.anomaly_score), 4),
                                                          "within_auc_mean": round(float(pv[pv[col] == gname].within_auc.mean()), 4)}
    rep["groups"] = groups
    json.dump(rep, open(os.path.join(a.out, "failure_analysis.json"), "w"), indent=1, default=float)

    # aligned mean score curve around onset and end (for plotting)
    rows = []
    for v, gg in df.groupby("video_id"):
        m = meta[v]
        for t, sc in zip(gg.frame_id, gg.anomaly_score):
            rows.append((t - m["s"], t - m["e"], sc))
    al = pd.DataFrame(rows, columns=["rel_start", "rel_end", "score"])
    al.groupby("rel_start").score.agg(["mean", "count"]).to_csv(os.path.join(a.out, "curve_aligned_start.csv"))
    al.groupby("rel_end").score.agg(["mean", "count"]).to_csv(os.path.join(a.out, "curve_aligned_end.csv"))
    print(json.dumps({k: v for k, v in rep.items() if k != "groups"}, indent=1, default=float))
    print(json.dumps(groups, indent=1))


if __name__ == "__main__":
    main()


def plots(out):
    """Figures from the CSV/JSON written by main(); python -c 'import tools.failure_analysis as f; f.plots(dir)'."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    TXT, TXT2, GRID, C1 = "#191919", "#666666", "#e6e6e6", "#257de0"
    cs = pd.read_csv(os.path.join(out, "curve_aligned_start.csv"), index_col=0)
    ce = pd.read_csv(os.path.join(out, "curve_aligned_end.csv"), index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), dpi=150, sharey=True)
    for ax, c, lab, shade in [(axs[0], cs, "frames relative to anomaly_start", (0, 40)),
                              (axs[1], ce, "frames relative to anomaly_end", (-40, 0))]:
        c = c[(c.index >= -40) & (c.index <= 40) & (c["count"] >= 200)]
        ax.axvspan(*shade, color="#f2a600", alpha=0.12, lw=0)
        ax.plot(c.index, c["mean"], color=C1, lw=2)
        ax.axvline(0, color=TXT2, lw=1, ls="--")
        ax.set_xlabel(lab, color=TXT2); ax.grid(True, color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.tick_params(colors=TXT2)
    axs[0].set_ylabel("mean anomaly score", color=TXT2)
    axs[0].set_title("Ramps up from ~1 s before the start,\npeaks ~1 s after it (median accident = 3 s)", color=TXT, fontsize=10, loc="left")
    axs[1].set_title("Falls from ~1 s before the labelled end", color=TXT, fontsize=10, loc="left")
    axs[0].text(20, 0.2, "labelled accident", color=TXT2, fontsize=8, ha="center")
    fig.tight_layout(); fig.savefig(os.path.join(out, "score_aligned_boundaries.png")); plt.close(fig)

    g = json.load(open(os.path.join(out, "failure_analysis.json")))
    rows = []
    for key in ["ego", "anomalous-object size", "time", "accident duration", "video length"]:
        for name, v in g["groups"][key].items():
            rows.append((f"{key}: {name}", v["auc"], v["videos"]))
    acc = sorted(g["groups"]["accident type"].items(), key=lambda kv: kv[1]["auc"])
    rows += [(f"type: {k}", v["auc"], v["videos"]) for k, v in acc]
    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    ys = range(len(rows))
    ax.barh(list(ys), [r[1] for r in rows], color=C1, height=0.7, edgecolor="white")
    for y, r in zip(ys, rows):
        ax.text(r[1] + 0.003, y, f"{r[1]:.3f} (n={r[2]})", va="center", fontsize=7, color=TXT2)
    ax.axvline(g["auc"], color=TXT2, lw=1, ls="--"); ax.text(g["auc"], -1.0, f"overall {g['auc']:.3f}", fontsize=7,
                                                               color=TXT2, ha="center")
    ax.set_yticks(list(ys)); ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=TXT); ax.invert_yaxis()
    ax.set_xlim(0.7, 0.95); ax.set_xlabel("test AUC within group (all frames, correct GT)", color=TXT2)
    ax.set_title("Encoder alone: AUC by video attribute", color=TXT, fontsize=10, loc="left")
    ax.grid(True, axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=TXT2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "auc_by_attribute.png")); plt.close(fig)
