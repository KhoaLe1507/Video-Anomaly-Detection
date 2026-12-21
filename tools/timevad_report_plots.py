"""Report figures for the TIME-VAD-scratch run (static PNGs, light surface).

Reads only measured files under outputs/time_vad_scratch and writes to outputs/time_vad_scratch/reports/plots/.
Usage: python tools/timevad_report_plots.py [--root outputs/time_vad_scratch]
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # validated categorical slots 1-4 (light)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TXT2); ax.set_ylabel(ylabel, color=TXT2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2)


def read(path):
    return list(csv.DictReader(open(path)))


def line_fig(root, out, fname, heads, labels, key, src, title, ylabel, ref=None):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, (h, lab) in enumerate(zip(heads, labels)):
        r = read(os.path.join(root, "heads", h, "logs", src))
        x = [int(float(a["iter"])) for a in r]; y = [float(a[key]) for a in r]
        ax.plot(x, y, color=S[i], lw=2, label=lab)
    if ref:
        ax.axhline(ref[0], color=TXT2, lw=1.2, ls="--")
        ax.text(ax.get_xlim()[1], ref[0], " " + ref[1], color=TXT2, va="center", ha="right", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1))
    style(ax, title, "iteration", ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=TXT)
    fig.tight_layout(); fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="outputs/time_vad_scratch")
    a = ap.parse_args(); root = a.root
    out = os.path.join(root, "reports", "plots"); os.makedirs(out, exist_ok=True)
    fm = json.load(open(os.path.join(root, "final", "reports", "final_metrics.json")))
    enc_val = fm["variants"]["encoder_only:full"]["validation"]["timevad_gt_all_frames"]["auc"]

    main_heads = ["A_code", "A_paper", "A_code_largestK"]
    main_labels = ["A_code (least-K, code preset)", "A_paper (least-K, paper preset)", "A_code_largestK (largest-K ablation)"]
    line_fig(root, out, "heads_val_auc.png", main_heads, main_labels, "val_auc", "eval_metrics.csv",
             "Validation AUC of the TIME-VAD heads (encoder_full features)", "val AUC (all frames)",
             ref=(enc_val, f"encoder alone {enc_val:.3f}"))
    line_fig(root, out, "heads_val_loss.png", main_heads, main_labels, "val_loss_timevad_objective", "eval_metrics.csv",
             "Validation loss: TIME-VAD objective on validation bags", "val loss")
    line_fig(root, out, "heads_train_loss.png", main_heads, main_labels, "total_loss", "train_steps.csv",
             "Training loss (TIME-VAD objective + sparsity + smoothness)", "train loss")
    cf = ["B0_code", "B0_paper", "B1_code", "B1_paper"]
    line_fig(root, out, "crossfit_heads_val_auc.png", cf, cf, "val_auc", "eval_metrics.csv",
             "Validation AUC of the cross-fitted heads (fold encoders)", "val AUC (all frames)")

    # grouped horizontal bars: test AUC per variant
    order = ["encoder_only:full", "encoder_only:crossfit_folds", "ablation:A_code_largestK",
             "A_code", "A_paper", "B_code", "B_paper"]
    names = ["Encoder alone (full)", "Encoder alone (2-fold ensemble)", "Head largest-K (ablation)",
             "Head least-K, A_code (selected)", "Head least-K, A_paper", "Head least-K, B_code", "Head least-K, B_paper"]
    series = [("Correct GT, all frames", lambda t: t["timevad_gt_all_frames"]["auc"]),
              ("Correct GT, frames t>=15", lambda t: t["simpletad_t>=15"]["auc"]),
              ("Official evaluate_dota.py logic", lambda t: t["official_timevad_eval_replay_auc"])]
    fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=150)
    h = 0.26
    for j, (lab, f) in enumerate(series):
        vals = [f(fm["variants"][v]["test"]) for v in order]
        ys = [i + (j - 1) * h for i in range(len(order))]
        ax.barh(ys, vals, height=h - 0.03, color=S[j], label=lab, edgecolor="white", linewidth=1)
        for y, v in zip(ys, vals):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7, color=TXT2)
    ax.axvline(0.5, color=TXT2, lw=1, ls=":"); ax.text(0.505, len(order) - 0.45, "chance 0.5", color=TXT2, fontsize=7, ha="left")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names, color=TXT); ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    style(ax, "DoTA test AUC per variant (all trained from scratch)", "test AUC", "")
    ax.grid(True, axis="x", color=GRID); ax.grid(False, axis="y")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=3, labelcolor=TXT)
    fig.tight_layout(); fig.savefig(os.path.join(out, "test_auc_by_variant.png")); plt.close(fig)
    print("wrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
