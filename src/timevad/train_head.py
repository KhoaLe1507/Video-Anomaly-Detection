"""Stage 3 of TIME-VAD-scratch: train the official TIME-VAD head (DTCA + MLP, official losses) on from-scratch features.

Each step calls the official `train.train_with_loss_function` unchanged: paired normal/abnormal bags, least-K magnitude
selection, BCE + magnitude + text-anchor contrastive losses, sparsity and smoothness.
Differences from the official main.py:
  * CLIP text anchors are replaced with fixed prototypes of the from-scratch feature space: k-means centroids of
    accident-frame features (27 positive anchors) and of normal-frame features (19 negative anchors), from the
    head's training videos only. The anchor counts are those of TIME-VAD's Table I.
  * The checkpoint is selected on the held-out VALIDATION videos with a correct per-video ground truth.
    The official code selects on the test set.
  * No `--pretrained-ckpt` loading (the official default would load ./checkpoints/b8.pkl if it existed).
Logged loss values are captured by wrapping the official loss objects (read-only).

  python -m src.timevad.train_head --feat-dir F --train-videos tr.txt --val-videos va.txt --out O [--preset code|paper]
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..utils import CSVLog, atomic_json, atomic_torch_save, binary_metrics
from .common import load_annotations, gt_timevad, read_list
from .head import build_head, make_bags, predict_videos, tv_train

# Official hyper-parameters. "code" = option.py defaults with the README DoTA command (--batch-size 32).
# "paper" = values stated in the paper for DoTA (lr 1e-4, weight decay 5e-4, margin 100); the loss weights are the code's.
PRESETS = {
    "code":  dict(lr=5e-4, weight_decay=5e-3, batch_size=32, margin=110.0, iters=15000),
    "paper": dict(lr=1e-4, weight_decay=5e-4, batch_size=32, margin=100.0, iters=15000),
}
LOSS_ARGS = dict(alpha=1e-4, temperature=0.1, sparsity_lambda=8e-3, smooth_lambda=8e-4)   # option.py defaults
N_POS_ANCHORS, N_NEG_ANCHORS = 27, 19


# ---- Ablation of the paper's Table III ("accident frame magnitude is considered maximum", 64.26 on DoTA) ----------
# The official code (= the paper's 94.44 configuration) selects the least-K magnitude snippets of both bags and pushes the
# selected abnormal features to magnitude 0 and the normal ones to the margin. The RTFM direction selects the
# largest-K snippets and pushes abnormal features to the margin and normal ones to 0. Everything else is unchanged.
class _LargestKTorch:
    """Stand-in for the `torch` name inside the official model module: topk always selects the LARGEST values.
    The official Model.forward uses topk only for the two magnitude selections."""
    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def topk(x, k, dim=-1, largest=True, sorted=True):
        return torch.topk(x, k, dim=dim, largest=True, sorted=sorted)


def _official_magnitude_term(normal_features, abnormal_features, margin):
    """The official TimeVADLoss magnitude term (abnormal -> 0, normal -> margin)."""
    la = torch.norm(torch.mean(abnormal_features, dim=1), p=2, dim=1)
    ln = torch.abs(margin - torch.norm(torch.mean(normal_features, dim=1), p=2, dim=1))
    return torch.mean((la + ln) ** 2)


def _rtfm_magnitude_term(normal_features, abnormal_features, margin):
    """The same term in the RTFM direction (abnormal -> margin, normal -> 0)."""
    la = torch.abs(margin - torch.norm(torch.mean(abnormal_features, dim=1), p=2, dim=1))
    ln = torch.norm(torch.mean(normal_features, dim=1), p=2, dim=1)
    return torch.mean((la + ln) ** 2)


class LargestKLoss(torch.nn.Module):
    """Official TimeVADLoss with only its magnitude term swapped for the RTFM direction."""
    def __init__(self, official, alpha, margin):
        super().__init__(); self.official, self.alpha, self.margin = official, alpha, margin

    def forward(self, score_normal, score_abnormal, normal_label, abnormal_label, normal_features, abnormal_features):
        total = self.official(score_normal, score_abnormal, normal_label, abnormal_label, normal_features, abnormal_features)
        return (total - self.alpha * _official_magnitude_term(normal_features, abnormal_features, self.margin)
                + self.alpha * _rtfm_magnitude_term(normal_features, abnormal_features, self.margin))


class Bags(Dataset):
    def __init__(self, x, label):
        self.x, self.label = x, label

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.tensor(self.label)   # official: (features [10,50,768], 0./1.)


def make_anchors(videos, load_feat, meta, out_dir, seed):
    """Fixed anchor vectors in the feature space: k-means of the crop-averaged frame features."""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    acc, nor = [], []
    for v in videos:
        f = load_feat(v).astype(np.float32).mean(1)          # [T,768]
        g = gt_timevad(meta[v]).astype(bool)
        acc.append(f[g]); nor.append(f[:meta[v]["start"]])
    out = {}
    for name, arrs, k in [("positive", acc, N_POS_ANCHORS), ("negative", nor, N_NEG_ANCHORS)]:
        a = np.concatenate(arrs)
        a = a[rng.choice(len(a), min(len(a), 60000), replace=False)]
        out[name] = KMeans(k, n_init=4, random_state=seed).fit(a).cluster_centers_.astype(np.float32)
    np.save(os.path.join(out_dir, "anchors_positive.npy"), out["positive"])
    np.save(os.path.join(out_dir, "anchors_negative.npy"), out["negative"])
    return os.path.join(out_dir, "anchors_positive.npy"), os.path.join(out_dir, "anchors_negative.npy")


def val_metrics(per, meta):
    y = np.concatenate([gt_timevad(meta[v]) for v in per]); s = np.concatenate([per[v] for v in per])
    y_acc = np.concatenate([meta[v]["acc"][15:] for v in per]); s_acc = np.concatenate([per[v][15:] for v in per])
    m = binary_metrics(y, s); m_st = binary_metrics(y_acc, s_acc)
    sc = np.clip(s, 1e-7, 1 - 1e-7)
    m["frame_bce"] = float(-np.mean(y * np.log(sc) + (1 - y) * np.log(1 - sc)))   # per-frame BCE vs the true frame labels
    return m, m_st


@torch.no_grad()
def val_objective(model, vpos, vneg, B, loss_criterion, args, device, sparsity_fn, smooth_fn):
    """The official TIME-VAD training objective on VALIDATION bags (same construction as the training bags), model in
    eval mode, in chunks of B normal + B abnormal bags (the layout the official Model.forward expects)."""
    was = model.training; model.eval(); vals = []
    n = min(len(vpos), len(vneg)) // B
    for i in range(n):
        x = torch.from_numpy(np.concatenate([vneg[i * B:(i + 1) * B], vpos[i * B:(i + 1) * B]])).to(device)
        sa, sn, fa, fn, scores, _ = model(x)
        main = loss_criterion(sn, sa, torch.zeros(B), torch.ones(B), fn, fa)   # CPU labels, as the official loaders give
        ab = scores.view(B * 50 * 2, -1).squeeze()[B * 50:]
        vals.append((main + sparsity_fn(ab, B, args.sparsity_lambda) + smooth_fn(ab, args.smooth_lambda)).item())
    model.train(was)
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", required=True); ap.add_argument("--train-videos", required=True)
    ap.add_argument("--val-videos", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--official-dir", default="data/DoTA/dataset"); ap.add_argument("--preset", default="code", choices=PRESETS)
    ap.add_argument("--iters", type=int, default=None); ap.add_argument("--batch-size", type=int, default=None, help="smoke tests only")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--magnitude", default="least", choices=["least", "largest"],
                    help="least = official TIME-VAD (paper 94.44); largest = RTFM direction, ablation of the paper's Table III")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    H = dict(PRESETS[a.preset]); H["iters"] = a.iters or H["iters"]; H["batch_size"] = a.batch_size or H["batch_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True); os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    train_v, val_v = read_list(a.train_videos), read_list(a.val_videos)
    if a.limit: train_v, val_v = train_v[:a.limit], val_v[:max(2, a.limit // 4)]
    meta = load_annotations(a.official_dir, train_v + val_v)
    load_feat = lambda v: np.load(os.path.join(a.feat_dir, v + ".npy"))

    pos_path, neg_path = make_anchors(train_v, load_feat, meta, a.out, a.seed)
    pos, neg = make_bags(train_v, load_feat, meta)
    val_feats = {v: load_feat(v) for v in val_v}
    vpos, vneg = make_bags(val_v, val_feats.__getitem__, meta)
    B = H["batch_size"]
    nl = DataLoader(Bags(neg, 0.0), batch_size=B, shuffle=True, num_workers=0, drop_last=True)
    al = DataLoader(Bags(pos, 1.0), batch_size=B, shuffle=True, num_workers=0, drop_last=True)
    args = argparse.Namespace(**LOSS_ARGS, margin=H["margin"], positive_anchor_path=pos_path, negative_anchor_path=neg_path)

    model = build_head(B).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=H["lr"], weight_decay=H["weight_decay"])   # official optimizer
    loss_criterion = tv_train.setup_loss_function(args, device)
    if a.magnitude == "largest":
        from .head import tv_model
        tv_model.torch = _LargestKTorch()
        loss_criterion = LargestKLoss(loss_criterion, args.alpha, args.margin)

    # read-only capture of the official loss values for logging
    seen = {}
    class Rec(torch.nn.Module):
        def __init__(self, inner): super().__init__(); self.inner = inner
        def forward(self, *x): v = self.inner(*x); seen["main"] = v.item(); return v
    rec_loss = Rec(loss_criterion)
    sparsity_fn, smooth_fn = tv_train.sparsity_loss, tv_train.smoothness_loss   # originals, for the validation objective
    for fn in ("sparsity_loss", "smoothness_loss"):
        orig = getattr(tv_train, fn)
        def wrap(*x, _o=orig, _n=fn):
            v = _o(*x); seen[_n] = v.item(); return v
        setattr(tv_train, fn, wrap)

    run = dict(preset=a.preset, magnitude_selection=a.magnitude, hparams=H, loss=LOSS_ARGS, feat_dir=a.feat_dir, train_videos=len(train_v),
               val_videos=len(val_v), positive_bags=len(pos), negative_bags=len(neg), anchors=[N_POS_ANCHORS, N_NEG_ANCHORS],
               head_params=sum(p.numel() for p in model.parameters()), init="official xavier weight_init (random)",
               pretrained_weights="none", selection="validation AUC, TIME-VAD GT (start<=t<=end), all frames")
    atomic_json(run, os.path.join(a.out, "run_info.json"))
    print(json.dumps(run), flush=True)

    last = os.path.join(a.out, "last.pth"); best = os.path.join(a.out, "best.pth")
    it0, best_auc, best_it, elapsed0 = 1, -1.0, -1, 0.0
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        it0, best_auc, best_it, elapsed0 = ck["iter"] + 1, ck["best_auc"], ck["best_iter"], ck["elapsed_s"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        if torch.cuda.is_available() and ck["rng"].get("cuda") is not None: torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        print(f"[head] resumed at iter {it0}, best val AUC {best_auc:.4f} @ {best_it}", flush=True)
    steps = CSVLog(os.path.join(a.out, "logs", "train_steps.csv"), ["iter", "elapsed_s", "total_loss", "main_loss", "sparsity_loss", "smoothness_loss", "lr", "iters_per_s"])
    evals = CSVLog(os.path.join(a.out, "logs", "eval_metrics.csv"), ["iter", "elapsed_s", "val_auc", "val_ap", "val_f1", "val_auc_simpletad", "val_loss_timevad_objective", "val_frame_bce", "best_val_auc", "best_iter", "eval_s"])

    t0 = time.time(); el = lambda: elapsed0 + time.time() - t0; tl = time.time()
    n_iter, a_iter = None, None
    for it in range(it0, H["iters"] + 1):
        # official main.py: an iterator is (re)created whenever (iter-1) is a multiple of the loader length
        if n_iter is None or (it - 1) % len(nl) == 0: n_iter = iter(nl)
        if a_iter is None or (it - 1) % len(al) == 0: a_iter = iter(al)
        tv_train.train_with_loss_function(n_iter, a_iter, model, B, opt, None, device, rec_loss, args)
        if it % 50 == 0:
            steps.write(dict(iter=it, elapsed_s=round(el(), 1), main_loss=seen.get("main"), sparsity_loss=seen.get("sparsity_loss"),
                             smoothness_loss=seen.get("smoothness_loss"), total_loss=sum(seen.get(k, 0) for k in ("main", "sparsity_loss", "smoothness_loss")),
                             lr=H["lr"], iters_per_s=round(50 / (time.time() - tl), 2)))
            tl = time.time()
        if it % a.eval_every == 0 or it == H["iters"]:
            te = time.time()
            per, _ = predict_videos(model, val_v, val_feats.__getitem__, device)
            m, m_st = val_metrics(per, meta)
            vloss = val_objective(model, vpos, vneg, B, loss_criterion, args, device, sparsity_fn, smooth_fn)
            if m["auc"] > best_auc:
                best_auc, best_it = m["auc"], it
                atomic_torch_save({"origin": "timevad_scratch_head", "model": model.state_dict(), "iter": it, "val_auc": best_auc,
                                   "run_info": run}, best)
            model.train()
            evals.write(dict(iter=it, elapsed_s=round(el(), 1), val_auc=round(m["auc"], 5), val_ap=round(m["ap"], 5), val_f1=round(m["f1"], 5),
                             val_auc_simpletad=round(m_st["auc"], 5), val_loss_timevad_objective=vloss,
                             val_frame_bce=round(m["frame_bce"], 5), best_val_auc=round(best_auc, 5), best_iter=best_it, eval_s=round(time.time() - te, 1)))
            print(f"[head {a.preset}] iter {it}/{H['iters']} loss {seen.get('main', float('nan')):.4f} | val loss {vloss} | val AUC {m['auc']:.4f} "
                  f"(simpletad {m_st['auc']:.4f}) | best {best_auc:.4f} @ {best_it} | {el() / 60:.1f} min", flush=True)
            atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "iter": it, "best_auc": best_auc, "best_iter": best_it,
                               "elapsed_s": el(), "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                                                          "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}, last)
    run.update(best_val_auc=best_auc, best_iter=best_it, train_minutes=round(el() / 60, 2), status="completed")
    atomic_json(run, os.path.join(a.out, "run_info.json"))
    open(os.path.join(a.out, "DONE"), "w").write(f"{best_auc}\n")
    print(f"[head {a.preset}] done: best val AUC {best_auc:.4f} @ iter {best_it}", flush=True)


if __name__ == "__main__":
    main()
