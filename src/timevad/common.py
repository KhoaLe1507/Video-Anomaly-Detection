"""Shared helpers for TIME-VAD-scratch.

The official TIME-VAD code is vendored unmodified in third_party/TIME-VAD and imported from here.
Its utils.py imports `visdom` (a plotting server) at module level; we never plot with it, so a stub is
installed when visdom is absent. Nothing else of the official code is patched.
"""
import json, os, sys, types
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TIMEVAD_DIR = os.path.join(REPO, "third_party", "TIME-VAD")
NUM_SEGMENTS = 50          # TIME-VAD: T = 50 (5 s at 10 FPS); DTCA's learned positional encoding has length 50
NCROPS = 10                # TIME-VAD: 10-crop features
FEAT_DIM = 768             # TIME-VAD: CLIP ViT-L/14-336 feature size; our encoder embedding has the same size


def import_timevad():
    """Put the vendored official code on sys.path and return its modules (model, train, utils)."""
    try:
        import visdom  # noqa: F401
    except ImportError:
        stub = types.ModuleType("visdom")
        class Visdom:  # minimal no-op stand-in; Visualizer is never used by our scripts
            def __init__(self, *a, **k): pass
            def __getattr__(self, name): return lambda *a, **k: None
        stub.Visdom = Visdom
        sys.modules["visdom"] = stub
    if TIMEVAD_DIR not in sys.path:
        sys.path.insert(0, TIMEVAD_DIR)
    import model as tv_model, train as tv_train, utils as tv_utils  # noqa: E402  (official files)
    return tv_model, tv_train, tv_utils


def load_annotations(official_dir, videos):
    """Per-video metadata from the official DoTA annotation JSONs."""
    out = {}
    for v in videos:
        j = json.load(open(os.path.join(official_dir, "annotations", v + ".json")))
        out[v] = dict(n=len(j["labels"]), start=int(j["anomaly_start"]), end=int(j["anomaly_end"]),
                      acc=np.array([int(int(l["accident_id"]) > 0) for l in j["labels"]], np.int64),
                      ego=bool(j.get("ego_involve")), night=bool(j.get("night")), category=j.get("accident_name"))
    return out


def gt_timevad(meta):
    """TIME-VAD's test GT (data/DOTA/test_labels.npy) = anomaly_start <= t <= anomaly_end (end INCLUSIVE).
    Verified frame-exact against the official file (tools/timevad_gt_check.py)."""
    t = np.arange(meta["n"])
    return ((t >= meta["start"]) & (t <= meta["end"])).astype(np.int64)


def read_list(path):
    return [l.strip() for l in open(path) if l.strip()]
