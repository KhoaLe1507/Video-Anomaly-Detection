"""Paired video bootstrap (90% CI) of AUC and position-matched AUC gains between VAD-JEPA runs (same test videos, same order)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from memory_gain import ROOT, HF, from_pkl, report  # noqa: E402  (argv: ROOT HF)
from src.stream.metrics import paired_bootstrap  # noqa: E402

runs = {"enc": "vjepa_linear_probe_VCL_8_NF_4_finetuned", "lstm8": "vjepa_v1_VCL_8_NF_4_finetuned",
        "lstm64": "vjepa_v1_VCL_64_NF_4_finetuned", "slot64": "vjepa_slotssm_VCL_64_NF_4_finetuned",
        "sg64": "vjepa_sparse_slotssm_VCL_64_NF_4_finetuned", "sg64_k4": "vjepa_sparse_slotssm_topk_4_VCL_64_NF_4_finetuned"}
D = {k: from_pkl(HF / f"{f}.pkl")[0] for k, f in runs.items()}
base = D["enc"]
for k, d in D.items():
    assert (d.t.to_numpy() == base.t.to_numpy()).all() and (d.y.to_numpy() == base.y.to_numpy()).all(), k
print(report("SG-SlotSSM top-k 4 VCL 64", D["sg64_k4"]))


def auc_boot(v, y, s0, s1, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); V = v.max() + 1; idx = [np.flatnonzero(v == i) for i in range(V)]; g = []
    for _ in range(n):
        f = np.concatenate([idx[i] for i in rng.integers(0, V, V)])
        g.append(roc_auc_score(y[f], s1[f]) - roc_auc_score(y[f], s0[f]))
    return np.quantile(g, [.05, .95])


v, t, y = (base[c].to_numpy() for c in ("video", "t", "y"))
for a, b in [("enc", "lstm8"), ("lstm8", "lstm64"), ("enc", "lstm64"), ("lstm64", "slot64"), ("lstm64", "sg64"), ("lstm64", "sg64_k4"), ("slot64", "sg64_k4")]:
    s0, s1 = D[a].s.to_numpy(), D[b].s.to_numpy()
    pm = paired_bootstrap(v, t, y, s0, s1, n=1000)
    lo, hi = auc_boot(v, y, s0, s1)
    from sklearn.metrics import roc_auc_score as A
    print(f"{a:>7} -> {b:<8} AUC {100*(A(y,s1)-A(y,s0)):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]   "
          f"pm_AUC {100*pm['gain']:+.2f} [{100*pm['ci'][0]:+.2f}, {100*pm['ci'][1]:+.2f}]")
