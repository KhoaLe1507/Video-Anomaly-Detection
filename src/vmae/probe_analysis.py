"""TASK2 decision point D: analyse Phase 1b probes on VAL only (paired video-level bootstrap) and evaluate gates A/B/C.

  python -m src.vmae.probe_analysis
Writes outputs/videomae_s_mae/reports/probe_summary.json, reports/gate_decisions.md (appends) and plots/probe_*.png.
"""
import glob, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "outputs/videomae_s_mae"
N_BOOT = 1000


def load():
    P = {}
    for d in sorted(glob.glob(f"{ROOT}/probes/*/val_predictions.npz")):
        tag = d.split("/")[-2]; z = np.load(d, allow_pickle=False)
        P[tag] = {k: z[k] for k in z.files}
    return P


def boot_aucs(P, tags, mask_fn):
    """Same video resample for every probe (paired). Returns [n_boot, n_tags] AUCs + point estimates."""
    ref = P[tags[0]]; m = mask_fn(ref)
    vids, inv = np.unique(ref["video"][m], return_inverse=True)
    y = ref["y"][m]
    S = np.stack([P[t]["score"][mask_fn(P[t])] for t in tags], 1)
    for t in tags:
        assert np.array_equal(P[t]["video"][mask_fn(P[t])], ref["video"][m])
    point = np.array([roc_auc_score(y, S[:, j]) for j in range(len(tags))])
    rng = np.random.default_rng(0); out = np.zeros((N_BOOT, len(tags)))
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids))[inv]
        keep = w > 0
        for j in range(len(tags)):
            out[b, j] = roc_auc_score(y[keep], S[keep, j], sample_weight=w[keep])
    return point, out


def delta(point, boot, i, j):
    d = boot[:, i] - boot[:, j]
    return {"delta": float(point[i] - point[j]), "ci90": [float(np.quantile(d, .05)), float(np.quantile(d, .95))],
            "p_gt0": float((d > 0).mean())}


def main():
    P = load()
    v2 = sorted([t for t in P if t.startswith("v2_ep")], key=lambda t: int(t[5:]))
    tags = v2 + [t for t in P if t.startswith("v1")]
    st = lambda d: d["t"] >= 15
    point, boot = boot_aucs(P, tags, st)
    pe, be = boot_aucs(P, tags, lambda d: (d["t"] >= 15) & d["ego"])
    pn, bn = boot_aucs(P, tags, lambda d: (d["t"] >= 15) & ~d["ego"])
    summ = {"probes": {}, "comparisons": {}}
    for j, t in enumerate(tags):
        mt = json.load(open(f"{ROOT}/probes/{t}/metrics.json"))
        summ["probes"][t] = {"auc": float(point[j]), "ci90": [float(np.quantile(boot[:, j], .05)), float(np.quantile(boot[:, j], .95))],
                             "ap": mt["simpletad_t>=15"]["ap"], "auc_all_frames": mt["all_frames"]["auc"],
                             "ego_auc": float(pe[j]), "non_ego_auc": float(pn[j]), "ego_gap": float(pe[j] - pn[j]),
                             "train_hours": mt.get("train_hours")}
    # gates
    ev = pd.read_csv(f"{ROOT}/mae/logs/eval.csv")
    ms = __import__("yaml").safe_load(open("configs/videomae_s_mae.yaml"))["train"]["milestones"]
    evm = ev[ev.epoch.isin(ms)].sort_values("epoch")
    rising = np.diff(evm.val_loss.values) > 0
    a2 = bool(any(rising[i] and rising[i + 1] for i in range(len(rising) - 1))) or bool((evm.val_loss / evm.train_fixed_loss).iloc[-1] >= 1.10)
    gates = {}
    if len(v2) >= 2:
        c = delta(point, boot, tags.index(v2[-1]), tags.index(v2[-2])); summ["comparisons"][f"{v2[-1]}_vs_{v2[-2]}"] = c
        gates["A1_probes_still_rising"] = c["delta"] >= 0.005 and c["p_gt0"] >= 0.8
    gates["A2_mae_overfit"] = a2
    summ["mae_val_over_train_last"] = float((evm.val_loss / evm.train_fixed_loss).iloc[-1])
    best = max(v2, key=lambda t: point[tags.index(t)])
    if "v1_random" in tags:
        c = delta(point, boot, tags.index(best), tags.index("v1_random")); summ["comparisons"][f"{best}_vs_v1_random"] = c
        gates["A3_mae_not_helping"] = not (c["ci90"][0] > 0)
    jb = tags.index(best)
    gates["B1_ego_gap_ge_5pt"] = bool(pe[jb] - pn[jb] >= 0.05)
    gates["B2_saturated"] = not gates.get("A1_probes_still_rising", False)
    gates["C_vitb_candidate"] = gates["B2_saturated"]
    summ["best_v2_probe"] = best; summ["gates"] = {k: bool(v) for k, v in gates.items()}
    summ["gate_A_triggered"] = any(gates.get(k, False) for k in ["A1_probes_still_rising", "A2_mae_overfit", "A3_mae_not_helping"])
    summ["gate_B_triggered"] = gates["B1_ego_gap_ge_5pt"] or gates["B2_saturated"]
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    json.dump(summ, open(f"{ROOT}/reports/probe_summary.json", "w"), indent=1)
    np.savez_compressed(f"{ROOT}/reports/probe_bootstrap.npz", tags=np.array(tags), point=point, boot=boot, ego=be, non_ego=bn)
    print(json.dumps(summ, indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(f"{ROOT}/plots", exist_ok=True)
    ep = [int(t[5:]) for t in v2]; idx = [tags.index(t) for t in v2]
    lo = [np.quantile(boot[:, j], .05) for j in idx]; hi = [np.quantile(boot[:, j], .95) for j in idx]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(ep, point[idx], yerr=[point[idx] - lo, np.array(hi) - point[idx]], fmt="o-", capsize=3, label="V2 probe (MAE init)")
    if "v1_random" in tags:
        j = tags.index("v1_random"); ax.axhline(point[j], color="gray", ls="--", label="V1 probe (random init)")
        ax.axhspan(np.quantile(boot[:, j], .05), np.quantile(boot[:, j], .95), color="gray", alpha=.15)
    ax.plot(ep, pe[idx], "s:", ms=4, label="V2 ego"); ax.plot(ep, pn[idx], "^:", ms=4, label="V2 non-ego")
    ax.set_xlabel("MAE pretraining epoch"); ax.set_ylabel("val frame AUC (t≥15)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("Probe AUC vs MAE epochs (90% video-bootstrap CI)"); fig.tight_layout(); fig.savefig(f"{ROOT}/plots/probe_auc_vs_mae_epoch.png", dpi=130); plt.close(fig)
    rec = ev.set_index("epoch").loc[ep, "val_loss"].values
    fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(rec, point[idx], "o-")
    for e, r, a in zip(ep, rec, point[idx]):
        ax.annotate(str(e), (r, a), fontsize=7)
    ax.set_xlabel("MAE val reconstruction loss"); ax.set_ylabel("probe val AUC"); ax.grid(alpha=.3)
    ax.set_title("Reconstruction loss vs downstream AUC"); fig.tight_layout(); fig.savefig(f"{ROOT}/plots/probe_auc_vs_recon.png", dpi=130); plt.close(fig)

    with open(f"{ROOT}/reports/gate_decisions.md", "a") as f:
        f.write(f"\n## Decision point D ({time.strftime('%Y-%m-%d %H:%M')}) — val only, paired video bootstrap ({N_BOOT})\n\n")
        f.write("| probe | val AUC | 90% CI | ego | non-ego |\n|---|---|---|---|---|\n")
        for t, s in summ["probes"].items():
            f.write(f"| {t} | {s['auc']:.4f} | [{s['ci90'][0]:.4f}, {s['ci90'][1]:.4f}] | {s['ego_auc']:.4f} | {s['non_ego_auc']:.4f} |\n")
        f.write("\n" + "\n".join(f"- {k}: {v}" for k, v in summ["comparisons"].items()) + "\n")
        f.write("\n" + "\n".join(f"- {k}: **{v}**" for k, v in summ["gates"].items()) + "\n")


if __name__ == "__main__":
    main()
