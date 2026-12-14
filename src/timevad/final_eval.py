"""Stage 4 of TIME-VAD-scratch: model selection on validation, then the test set evaluated once.

1. Every variant (a head or an ensemble of cross-fitted heads) predicts the validation videos. The variant with the
   best validation AUC is chosen, and selection.json is written BEFORE any test prediction is made.
2. Test, for every variant (selection already fixed) and for the encoder-alone ablation:
   - PRIMARY: correct DoTA protocol. Each frame is scored against its own video's GT, TIME-VAD's GT definition
     (anomaly_start <= t <= anomaly_end, = test_labels.npy), all 142,747 frames of the 1,402 test videos.
   - Simple-TAD frame set (accident_id > 0, t >= 15): directly comparable with our R(2+1)D-18 baseline (0.8179).
   - The OFFICIAL TIME-VAD evaluation replayed (evaluate_dota.py GT indexing, with its bug), for comparison with the
     paper's 94.44. For the selected single-model variant it is also run with the official code itself.
   Thresholded metrics use the F1-optimal threshold found on validation.
"""
import time, argparse, json, os, sys, tempfile
import numpy as np
import pandas as pd
import torch

from ..utils import atomic_json, binary_metrics, plot_eval_curves
from .common import TIMEVAD_DIR, load_annotations, gt_timevad, read_list
from .head import build_head, predict_videos, tv_utils


def load_head(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("origin") == "timevad_scratch_head"
    m = build_head(ck["run_info"]["hparams"]["batch_size"]); m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def variant_predict(members, videos, device):
    """members: [(head_dir, feat_dir)] -> averaged per-frame scores and averaged raw-50 scores (short videos)."""
    per_all, raw_all = [], []
    for head_dir, feat_dir in members:
        m, _ = load_head(os.path.join(head_dir, "best.pth"), device)
        per, raw = predict_videos(m, videos, lambda v: np.load(os.path.join(feat_dir, v + ".npy")), device)
        per_all.append(per); raw_all.append(raw)
    per = {v: np.mean([p[v] for p in per_all], 0) for v in videos}
    raw = {v: np.mean([r[v] for r in raw_all], 0) for v in raw_all[0]}
    return per, raw


def encoder_predict(feat_dirs, videos):
    return {v: np.mean([np.load(os.path.join(d, v + ".enc_score.npy")) for d in feat_dirs], 0) for v in videos}, {}


def official_replay(order, per, raw, gt_file):
    """evaluate_dota.py::test GT/score bookkeeping, reproduced line by line (k is reset by the window loop)."""
    k, new_gt, pred = 0, [], []
    for v in order:
        n = len(per[v]); label = gt_file[k:k + n]; k += n
        if len(label) < 50:
            label = tv_utils.frame_process_label(label, length=50)
        if n < 50:
            pred.extend(raw[v] if v in raw else tv_utils.process_feat(per[v][:, None], 50)[:, 0])
        else:
            k = 0; k = 1
            pred.extend(per[v])
        new_gt.extend(label)
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.array(new_gt), np.array(pred)))


def metrics(per, meta, thr=None, thr_st=None):
    vids = list(per)
    y = np.concatenate([gt_timevad(meta[v]) for v in vids]); s = np.concatenate([per[v] for v in vids])
    y2 = np.concatenate([meta[v]["acc"][15:] for v in vids]); s2 = np.concatenate([per[v][15:] for v in vids])
    return {"timevad_gt_all_frames": binary_metrics(y, s, thr), "simpletad_t>=15": binary_metrics(y2, s2, thr_st)}


def frame_table(per, meta):
    rows = [pd.DataFrame({"video_id": v, "frame_id": np.arange(len(p)), "timestamp": np.arange(len(p)) / 10.0,
                          "ground_truth": gt_timevad(meta[v]), "ground_truth_accident_id": meta[v]["acc"], "anomaly_score": p})
            for v, p in per.items()]
    return pd.concat(rows, ignore_index=True)


def run_official_code(member, order, device, out_dir, tag="chosen"):
    """Runs third_party/TIME-VAD/evaluate_dota.py::test itself on our features (single-model variants only)."""
    head_dir, feat_dir = member
    if TIMEVAD_DIR not in sys.path: sys.path.insert(0, TIMEVAD_DIR)
    import evaluate_dota, dataset as tv_dataset
    from torch.utils.data import DataLoader
    root = tempfile.mkdtemp(); os.makedirs(os.path.join(root, "DOTA"))
    open(os.path.join(root, "DOTA", "DOTA_val.list"), "w").write("\n".join(os.path.join(os.path.abspath(feat_dir), v + ".npy") for v in order) + "\n")
    args = argparse.Namespace(dataset="dota", data_root=root, modality="RGB", num_segments=50, feature_size=768, batch_size=1,
                              gt_path=os.path.join(TIMEVAD_DIR, "data", "DOTA", "test_labels.npy"))
    ck = torch.load(os.path.join(head_dir, "best.pth"), map_location="cpu", weights_only=False)
    model = build_head(1); model.load_state_dict(ck["model"]); model = model.to(device)
    dl = DataLoader(tv_dataset.Dataset(args, test_mode=True), batch_size=1, shuffle=False, num_workers=4)
    auc = evaluate_dota.test(dl, model, args, None, device, os.path.join(out_dir, "official_eval_curves", tag))[0]
    return float(auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="json: {variant: [[head_dir, feat_dir], ...]}")
    ap.add_argument("--encoder-spec", required=True, help="json: {name: [feat_dir, ...]} encoder-alone ablations")
    ap.add_argument("--val-videos", required=True); ap.add_argument("--official-dir", default="data/DoTA/dataset")
    ap.add_argument("--out", required=True); ap.add_argument("--skip-official-code", action="store_true")
    ap.add_argument("--ablation-spec", default=None, help="json like --spec; evaluated and reported but NEVER selectable")
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N test videos")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "reports"), exist_ok=True); os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)
    spec = json.load(open(a.spec)); enc_spec = json.load(open(a.encoder_spec))
    spec = {k: v for k, v in spec.items() if all(os.path.exists(os.path.join(h, "best.pth")) for h, _ in v)}
    # ablations: default file next to the spec (so a pipeline started before this option existed still picks them up)
    abl_path = a.ablation_spec or os.path.join(os.path.dirname(os.path.abspath(a.spec)), "final_ablation_spec.json")
    abl = json.load(open(abl_path)) if os.path.exists(abl_path) else {}
    for k, v in abl.items():   # an ablation head still training: wait for it (bounded), it is cheap compared to a rerun
        for h, _ in v:
            t_wait = time.time()
            while os.path.isdir(h) and not os.path.exists(os.path.join(h, "DONE")) and time.time() - t_wait < 3 * 3600:
                print(f"[ablation] waiting for {h} ...", flush=True); time.sleep(120)
    abl = {"ablation:" + k: v for k, v in abl.items() if all(os.path.exists(os.path.join(h, "best.pth")) for h, _ in v)}
    val_v = read_list(a.val_videos)
    order = [l.strip().split("/")[-1][:-4] for l in open(os.path.join(TIMEVAD_DIR, "data", "DOTA", "DOTA_val.list"))]
    gt_file = np.load(os.path.join(TIMEVAD_DIR, "data", "DOTA", "test_labels.npy"))
    if a.limit:
        order = order[:a.limit]; val_v = val_v[:a.limit]; a.skip_official_code = True
    meta = load_annotations(a.official_dir, val_v + order)
    cat = np.concatenate([gt_timevad(meta[v]) for v in order])
    assert np.array_equal(cat, gt_file[:len(cat)]) and (a.limit or len(cat) == len(gt_file)), "GT definition != test_labels.npy"

    # ---- 1. selection on validation only
    val = {}
    for name, members in spec.items():
        per, _ = variant_predict(members, val_v, device)
        val[name] = dict(per=per, m=metrics(per, meta))
        print(f"[select] {name}: val AUC {val[name]['m']['timevad_gt_all_frames']['auc']:.4f}", flush=True)
    for name, dirs in enc_spec.items():
        per, _ = encoder_predict(dirs, val_v); val["encoder_only:" + name] = dict(per=per, m=metrics(per, meta))
    for name, members in abl.items():   # reported only; not part of the selection below
        per, _ = variant_predict(members, val_v, device); val[name] = dict(per=per, m=metrics(per, meta))
        print(f"[ablation] {name}: val AUC {val[name]['m']['timevad_gt_all_frames']['auc']:.4f}", flush=True)
    chosen = max(spec, key=lambda k: val[k]["m"]["timevad_gt_all_frames"]["auc"])
    sel = {"chosen": chosen, "rule": "max validation AUC (TIME-VAD GT, all frames); TIME-VAD-head variants only",
           "validation_auc": {k: v["m"]["timevad_gt_all_frames"]["auc"] for k, v in val.items()},
           "test_predictions_made_before_selection": False}
    atomic_json(sel, os.path.join(a.out, "reports", "selection.json"))
    print(f"[select] chosen: {chosen}", flush=True)

    # ---- 2. test (selection is fixed)
    res = {"selection": sel, "variants": {}}
    todo = list(spec.items()) + list(abl.items()) + [("encoder_only:" + k, None) for k in enc_spec]
    for name, members in todo:
        per, raw = variant_predict(members, order, device) if members else encoder_predict(enc_spec[name.split(":", 1)[1]], order)
        vm = val[name]["m"]
        tm = metrics(per, meta, vm["timevad_gt_all_frames"]["threshold"], vm["simpletad_t>=15"]["threshold"])
        tm["official_timevad_eval_replay_auc"] = official_replay(order, per, raw, gt_file)
        res["variants"][name] = {"validation": vm, "test": tm}
        safe = name.replace(":", "_")
        frame_table(per, meta).to_csv(os.path.join(a.out, "predictions", f"test_{safe}.csv.gz"), index=False, compression="gzip")
        frame_table(val[name]["per"], meta).to_csv(os.path.join(a.out, "predictions", f"validation_{safe}.csv.gz"), index=False, compression="gzip")
        print(f"[test] {name}: AUC {tm['timevad_gt_all_frames']['auc']:.4f} | simpletad {tm['simpletad_t>=15']['auc']:.4f} | "
              f"official-eval replay {tm['official_timevad_eval_replay_auc']:.4f}", flush=True)
        if name == chosen:
            y = np.concatenate([gt_timevad(meta[v]) for v in order]); s = np.concatenate([per[v] for v in order])
            plot_eval_curves(os.path.join(a.out, "plots"), y, s, vm["timevad_gt_all_frames"]["threshold"], "final_test")
            yv = np.concatenate([gt_timevad(meta[v]) for v in val_v]); sv = np.concatenate([val[name]["per"][v] for v in val_v])
            plot_eval_curves(os.path.join(a.out, "plots"), yv, sv, vm["timevad_gt_all_frames"]["threshold"], "final_validation")
        atomic_json(res, os.path.join(a.out, "reports", "final_metrics.json"))
    # the vendored evaluate_dota.py itself, for every single-model variant (chosen first)
    singles = [k for k in [chosen] + [k for k in list(spec) + list(abl) if k != chosen] if len({**spec, **abl}[k]) == 1]
    for name in ([] if a.skip_official_code else singles):
        auc = run_official_code({**spec, **abl}[name][0], order, device, a.out, name.replace(":", "_"))
        res["variants"][name]["test"]["official_timevad_eval_code_auc"] = auc
        print(f"[test] {name}: official evaluate_dota.py code AUC {auc:.4f}", flush=True)
        atomic_json(res, os.path.join(a.out, "reports", "final_metrics.json"))
    atomic_json(res, os.path.join(a.out, "reports", "final_metrics.json"))
    open(os.path.join(a.out, "reports", "DONE"), "w").write(chosen + "\n")


if __name__ == "__main__":
    main()
