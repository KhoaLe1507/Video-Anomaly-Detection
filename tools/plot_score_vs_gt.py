"""Model scores against the ground truth: average around start/end, and four real test videos.  PYTHONPATH=. python tools/plot_score_vs_gt.py
Scores are shown as ranks (0 = lowest, 1 = highest of all test frames of that model): AUC depends only on ranks, and MOVAD's raw scores saturate near 1."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8b8b8", "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c", "axes.labelcolor": "#5c5c5c", "axes.titlecolor": "#1a1a1a"})
OUT = "outputs/time_vad_scratch/reports/plots/"; meta = json.load(open("data/DoTA/dataset/metadata_val.json")); C = {"R(2+1)D của mình": "#257de0", "MOVAD": "#f47230"}; INK = "#1a1a1a"
F = {"R(2+1)D của mình": "outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz", "MOVAD": "outputs/external/movad/v4_2.csv.gz"}; d = None
for n, f in F.items():
    x = pd.read_csv(f)[["video_id", "frame_id", "anomaly_score"]].rename(columns={"anomaly_score": n}); d = x if d is None else d.merge(x)
d = d[d.frame_id >= 4].sort_values(["video_id", "frame_id"]); s, e = (d.video_id.map(lambda v: meta[v][k]).to_numpy() for k in ("anomaly_start", "anomaly_end")); t = d.frame_id.to_numpy(); d["y"] = (t >= s) & (t < e); TH = {}
for n in F:
    d[n] = d[n].rank().to_numpy() / len(d); fp, tp, th = roc_curve(d.y, d[n]); TH[n] = th[np.argmax(tp - fp)]
V = dict(list(d.groupby("video_id")))
def gt(ax, x, y, label="GT (nhãn đúng)"):
    ax.fill_between(x, 0, y, step="post", color="#ececec", lw=0, zorder=0); ax.step(x, y, where="post", color=INK, lw=2, ls=(0, (4, 2)), zorder=4, label=label)
def finish(fig, axs, name, note):
    for a in axs: a.set_ylim(-.03, 1.06); a.set_yticks([0, .5, 1]); a.grid(axis="y", color="#e9e9e9", lw=.8); a.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .925)); fig.text(.01, .012, note, fontsize=8.5, color="#5c5c5c"); fig.savefig(OUT + name, dpi=150, facecolor="white"); plt.close(fig)
# 1. average curves; the same videos at every offset
fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True); W = 20; cnt = []
for ax, key, ttl in ((axs[0], "anomaly_start", "Lúc BẮT ĐẦU: cả hai lên trễ"), (axs[1], "anomaly_end", "Lúc KẾT THÚC: cả hai tắt chậm")):
    ok = [v for v, g in V.items() if meta[v]["anomaly_end"] - meta[v]["anomaly_start"] >= W and meta[v][key] - W >= 4 and g.frame_id.max() >= meta[v][key] + W]; cnt.append(len(ok)); x = np.arange(-W, W + 1)
    q = d.y.mean(); hi, lo = 1 - q / 2, (1 - q) / 2                    # mean rank of accident / normal frames for a perfect model
    gt(ax, x / 10, np.where((x >= 0) if key == "anomaly_start" else (x < 0), hi, lo), "GT: model hoàn hảo")
    for n in F: ax.plot(x / 10, np.mean([V[v].set_index("frame_id")[n].reindex(meta[v][key] + x).to_numpy() for v in ok], 0), color=C[n], lw=2, label=n, zorder=3)
    ax.set_title(ttl, loc="left", fontweight="semibold"); ax.set_xlabel("giây so với mốc trong nhãn")
axs[0].set_ylabel("điểm bất thường (hạng 0–1)"); fig.suptitle("Điểm trung bình của model so với nhãn đúng", x=.5, y=.985, fontsize=13, fontweight="semibold"); fig.subplots_adjust(left=.07, right=.985, top=.79, bottom=.21, wspace=.06)
finish(fig, axs, "score_vs_gt_mean.png", f"DoTA test. Trung bình {cnt[0]} video (trái) và {cnt[1]} video (phải) có đủ 2 giây ở mỗi phía của mốc. Không làm mượt.\nTrục là thứ hạng, nên model hoàn hảo có trung bình {hi:.2f} trong tai nạn và {lo:.2f} ngoài tai nạn."); print(cnt, hi, lo)
# 2. real videos, one per shape: rule-based pick = the video closest to the median AUC inside its category
from sklearn.metrics import roc_auc_score
K = {k: [] for k in ("box", "late", "slow", "miss")}
for v, g in V.items():
    S, E = meta[v]["anomaly_start"], meta[v]["anomaly_end"]
    if not (S >= 24 and E - S >= 20 and g.frame_id.max() >= E + 20): continue
    r = []
    for n in F:
        a = g.set_index("frame_id")[n] >= TH[n]; q = a.loc[S:E - 1]; first = q.idxmax() - S if q.any() else 99; off = a.loc[E:].to_numpy(); on = len(off) if off.all() else int(np.argmin(off)); r.append((q.mean(), first, on, a.loc[:S - 11].mean(), a.loc[E + 10:].mean()))
    r = np.array(r); u = np.mean([roc_auc_score(g.y, g[n]) for n in F]); clean = (r[:, 3:] < .2).all()
    if (r[:, 0] < .1).all() and not meta[v]["anomaly_class"].startswith("ego"): K["miss"].append((u, v))
    elif clean and (r[:, 1] >= 7).all() and (r[:, 0] > .3).all() and (r[:, 2] <= 3).all(): K["late"].append((u, v))
    elif clean and (r[:, 2] >= 7).all() and (r[:, 1] <= 3).all() and (r[:, 0] > .6).all(): K["slow"].append((u, v))
    elif clean and (r[:, 1] <= 2).all() and (r[:, 2] <= 2).all() and (r[:, 0] > .85).all(): K["box"].append((u, v))
print({k: len(v) for k, v in K.items()}); T = {"box": "Gần hình hộp (tốt)", "late": "Lên trễ", "slow": "Tắt chậm", "miss": "Bỏ sót (tai nạn xe khác)"}
fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), sharey=True); axs = axs.ravel()
for ax, k in zip(axs, K):
    m = np.median([u for u, _ in K[k]]); u, v = min(K[k], key=lambda q: abs(q[0] - m)); g = V[v]; x = g.frame_id.to_numpy() / 10; gt(ax, x, g.y.to_numpy().astype(float))
    for n in F: ax.plot(x, g[n], color=C[n], lw=2, label=n, zorder=3)
    ax.set_title(T[k], loc="left", fontweight="semibold"); ax.set_title(v, loc="right", fontsize=8.5, color="#5c5c5c"); ax.set_xlim(x[0], x[-1]); print(k, v, meta[v]["anomaly_class"], round(u, 3))
for a in axs[2:]: a.set_xlabel("giây trong video")
for a in axs[::2]: a.set_ylabel("điểm (hạng 0–1)")
fig.suptitle("Bốn video thật trong tập test", x=.5, y=.985, fontsize=13, fontweight="semibold"); fig.subplots_adjust(left=.07, right=.985, top=.85, bottom=.115, wspace=.06, hspace=.32)
finish(fig, axs, "score_vs_gt_examples.png", "Mỗi nhóm chọn tự động video có AUC gần trung vị của nhóm. Đây là ví dụ minh họa, không phải tỷ lệ. Không làm mượt.")
