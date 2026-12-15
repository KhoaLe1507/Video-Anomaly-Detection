"""CPU tests of src/stream (no training on real data).   python tests/test_stream.py <scratch_dir>"""
import json, os, random, shutil, subprocess, sys
import numpy as np
import pandas as pd
import torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); os.chdir(REPO)
from sklearn.metrics import roc_auc_score
from src.stream.data import DoTASequences, age_phase_weights, cell_targets, phases_of
from src.stream.losses import ranking, region_bce, phase_ce
from src.stream.metrics import paired_bootstrap, pm_auc
from src.stream.model import Encoder, PastComparison, StreamDetector, during_logit, ema_reference, flip_valid

W = sys.argv[1]; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
torch.manual_seed(0); np.random.seed(0); random.seed(0); S = 32
FULL = dict(memory="aligned", gru=True, region=True, phases=3)

# 1. receptive field: gradient of the last output reaches exactly RF frames, none of them in the future
for name, rf in (("rf9", 9), ("rf35", 35), ("rf109", 109)):
    e = Encoder(name).eval(); assert e.receptive_field == rf
    T = rf + 6; x = torch.randn(1, 3, T, S, S, requires_grad=True); t = T - 3
    g = torch.autograd.grad(e(x)[:, :, t].square().sum(), x)[0].abs().amax((0, 1, 3, 4)).numpy()
    assert list(np.flatnonzero(g)) == list(range(t - rf + 1, t + 1)), (name, np.flatnonzero(g))
print("ok 1 encoder receptive field 9/35/109, zero gradient from future frames")

# 2. whole model: changing the future never changes the past; frame-by-frame == whole clip; memory longer and shorter than the clip
x = torch.randn(2, 3, 24, S, S)
for mode, lags in (("aligned", (3, 12)), ("aligned", (10, 40)), ("lagged", (3, 12)), ("ema", (10, 40))):
    m = StreamDetector("rf9", **{**FULL, "memory": mode}, taus=lags).eval()
    with torch.no_grad():
        ref = m(x)["logits"]; y = x.clone(); y[:, :, 15:] = torch.randn(2, 3, 9, S, S); o = m(y)["logits"]
        assert torch.equal(ref[:, :15], o[:, :15]) and not torch.allclose(ref[:, 15:], o[:, 15:])
        for chunks in ([1] * 24, [5, 1, 11, 7]):
            st, outs, a = None, [], 0
            for c in chunks:
                r, st = m.step(x[:, :, a:a + c], st); outs.append(r["logits"]); a += c
            err = (torch.cat(outs, 1) - ref).abs().max().item(); assert err < 1e-4, err
print(f"ok 2 causal; streaming equals whole-clip (max diff {err:.1e})")

# 3. reset really empties the memory; offline variant does look ahead and ignores trailing padding in memory and GRU
with torch.no_grad():
    m1 = StreamDetector("rf9", **FULL).eval(); z = m1.features(x)
    assert torch.allclose(m1(x, reset_at=10)["logits"][:, 10:], m1.head(m1._temporal(z[:, 10:], None, None)[0]), atol=1e-5)
    b = StreamDetector("rf9", bidirectional=True, causal_encoder=False, **FULL).eval(); assert not b.online
    assert not torch.allclose(b(x)["logits"][:, :15], b(y)["logits"][:, :15])
    z = torch.randn(2, 20, 4, 128); ln = torch.tensor([20, 12]); z2 = z.clone(); z2[1, 12:] = 9
    assert torch.allclose(b._temporal(z, ln, None)[0][1, :12], b._temporal(z2, ln, None)[0][1, :12], atol=1e-5)
    assert torch.equal(flip_valid(flip_valid(z, ln), ln), z)
    r, _ = ema_reference(torch.arange(5.)[None, :, None], [1e9]); assert np.allclose(r[0].flatten(), [0, 0, .5, 1, 1.5])
print("ok 3 reset, offline variant, padding, reference memory values")

# 3b. [B] on a moving scene: alignment explains pure camera motion, and only a new object stays unexplained
with torch.no_grad():
    big = torch.randn(1, 14, 40, 128); cam = torch.stack([big[:, :, 2 * k:2 * k + 14] for k in range(2)], 1).flatten(2, 3)      # shift of 2 cells
    cam[0, 1, 7 * 14 + 5] = torch.randn(128); seen = [r * 14 + c for r in range(14) for c in range(12) if (r, c) != (7, 5)]
    al, no = PastComparison(128, (1,)), PastComparison(128, (1,), align=False); ua, un = al(cam)[0][1][0, 1, :, 0], no(cam)[0][1][0, 1, :, 0]
    assert ua[seen].max() < .2 and un[seen].mean() > .9 and ua[7 * 14 + 5] > .5, (ua[seen].max(), un[seen].mean(), ua[7 * 14 + 5])
    assert torch.allclose(al.attention(cam, cam, 0).sum(-1), torch.ones(1, 2, 196)) and no(cam)[0][0][0, 0].abs().max() == 0
print(f"ok 3b mismatch under camera shift: aligned {ua[seen].mean():.3f}, same cell {un[seen].mean():.3f}, new object {ua[7 * 14 + 5]:.3f}")

# 4. age balancing on the real train annotations: a clock-only score is useless for the weighted loss
AN = "data/DoTA/dataset/annotations/"
lab = [[l["accident_id"] for l in json.load(open(AN + v + ".json"))["labels"]] for v in open("outputs/time_vad_scratch/splits/train_videos.txt").read().split()]
P = [phases_of(l) for l in lab]; L = 48; wt = age_phase_weights(P, L); assert np.ptp(age_phase_weights(P, L, balance=False), 0).max() == 0; ages, ph = [], []
for p in P * 10:
    s = random.randint(0, max(0, len(p) - L)); q = p[s:s + L]; ages.append(np.arange(len(q))); ph.append(q)
ages, ph = np.concatenate(ages), np.concatenate(ph)
def clock(w):   # best achievable AUC from age alone: score = weighted P(during | age)
    s = np.bincount(ages, w * (ph == 1), L) / np.bincount(ages, w, L); return roc_auc_score(ph == 1, s[ages], sample_weight=w)
def clock_ab(w):  # same for before vs after
    k = ph != 1; s = np.bincount(ages[k], w[k] * (ph[k] == 2), L) / np.bincount(ages[k], w[k], L); return roc_auc_score(ph[k] == 2, s[ages[k]], sample_weight=w[k])
one, bal = np.ones(len(ph)), wt[ages, ph]
assert clock(bal) < .515 and clock_ab(bal) < .53, (clock(bal), clock_ab(bal))
print(f"ok 4 clock-only AUC in the training loss: during {clock(one):.3f} -> {clock(bal):.3f}, before/after {clock_ab(one):.3f} -> {clock_ab(bal):.3f} (max weight {wt.max():.1f})")

# 5. box targets follow crop and flip: paint boxes into the frames and check that the cells light up
cache = os.path.join(W, "cache"); os.makedirs(cache); vids = [v for v in open("outputs/time_vad_scratch/splits/val_videos.txt").read().split()][:12]; idx = {}
for v in vids:
    a = json.load(open(AN + v + ".json")); n = len(a["labels"]); im = np.zeros((n, 128, 128, 3), np.uint8)
    for t, l in enumerate(a["labels"]):
        for o in l["objects"]:
            x1, y1, x2, y2 = np.array(o["bbox"]) / [1280, 720, 1280, 720] * 128; im[t, int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = 255
    np.save(f"{cache}/{v}.npy", im); idx[v] = {"labels": [int(l["accident_id"] > 0) for l in a["labels"]], "ego": a["ego_involve"], "num_frames": n}
json.dump({"videos": idx}, open(f"{cache}/index.json", "w"))
ds = DoTASequences(idx, vids, cache, "data/DoTA/dataset", L, 112, True, 4, boxes=True); on, off = [], []
for k in range(len(ds)):
    b = ds[k]; br = torch.nn.functional.avg_pool2d(b["x"][0].float() / 255, 16); c = b["cells"]; f = (c == 1).flatten(1).any(1)
    on.append(br[f][c[f] == 1]); off.append(br[f][c[f] == 0])
    assert (b["phase"][f] == 1).all() and (c[b["length"]:] == -1).all() and (c[:b["length"]][b["phase"][:b["length"]] != 1] == 0).all()
on, off = torch.cat(on), torch.cat(off); assert (on > 0).float().mean() > .999 and off.max() < .05 + 1 / 16, (on.min(), off.max())
assert cell_targets(np.array([[0, 0, .1, .1]]), (0, 0, 1, 1), True)[0, 6] == 1
print(f"ok 5 box cells: painted fraction inside {on.mean():.2f}, background max {off.max():.3f} ({len(on)} object cells)")

# 6. metrics: fast position-matched AUC == reference; position-only score = 0.5
import importlib.util
sp = importlib.util.spec_from_file_location("pp", "tools/position_prior.py"); pp = importlib.util.module_from_spec(sp); sp.loader.exec_module(pp)
R = "outputs/time_vad_scratch/final/predictions/"; d = pd.read_csv(R + "validation_encoder_only_full.csv.gz")
M = {v: json.load(open(AN + v + ".json")) for v in d.video_id.unique()}
v, t = pd.factorize(d.video_id)[0], d.frame_id.to_numpy(); s = d.anomaly_score.to_numpy(float)
y = ((t >= d.video_id.map(lambda u: M[u]["anomaly_start"])) & (t <= d.video_id.map(lambda u: M[u]["anomaly_end"]))).to_numpy().astype(int)
assert abs(pm_auc(v, t, y, s) - pp.pm_auc(y, s, t)) < 1e-9 and pm_auc(v, t, y, np.minimum(t, 9) * 1.) == .5
bt = paired_bootstrap(v, t, y, s, s + .3 * y); assert bt["keep"] and not paired_bootstrap(v, t, y, s, s)["keep"]
print(f"ok 6 position-matched AUC {pm_auc(v, t, y, s):.4f} matches the earlier script")

# 7. losses: pair definitions and gradient direction
ph = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 1, 2]]); mk = torch.ones(2, 6, dtype=torch.bool); lg = torch.zeros(2, 6, 3, requires_grad=True)
t = torch.arange(6)[None].expand(2, 6); good = torch.nn.functional.one_hot(ph, 3).float() * 20
a0, b0 = ranking(lg, ph, mk, t, torch.tensor([0, 1])); a1, b1 = ranking(good, ph, mk, t, torch.tensor([0, 1]))
assert abs(a0.item() - np.log(2)) < 1e-5 and abs(b0.item() - np.log(2)) < 1e-5 and a1 < 1e-3 and b1 < 1e-3
assert ranking(good, ph, mk, t + torch.tensor([[0], [50]]), torch.tensor([0, 1]))[1] == 0          # no common frame index -> no pair
assert phase_ce(good, ph, mk, torch.ones(6, 3)) < 1e-3 and torch.allclose(torch.sigmoid(during_logit(good)), good.softmax(-1)[..., 1])
print("ok 7 losses")

# 8. the trainer end to end (tiny real sizes), resume, offline teacher -> online student, eval
sd = os.path.join(W, "splits"); os.makedirs(sd)
for n, q in (("train", vids[:6]), ("val", vids[6:9]), ("test", vids[9:])): open(f"{sd}/{n}_videos.txt", "w").write("\n".join(q))
base = [f"data.cache_dir={cache}", f"data.split_dir={sd}", "data.seq_len=12", "data.input_size=112", "data.num_workers=0", "data.repeats=1",
        "train.batch_size=3", "train.log_every=1", "model.memory=aligned", "model.region=true", "model.gru=true", "model.phases=3",
        "loss.region=0.5", "loss.rank_boundary=0.5", "loss.rank_position=0.5", "model.grad_checkpoint=true"]
def run(*a, cfg="configs/stream_v2.yaml"):
    r = subprocess.run([sys.executable, "-m", "src.stream.train", "--config", cfg, *a], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-3000:]; return r.stdout + r.stderr
T_, S_ = f"{W}/teacher", f"{W}/student"
run("--set", *base, f"output_dir={T_}", "train.epochs=1", "model.bidirectional=true", "model.causal_encoder=false")
run("--set", *base, f"output_dir={S_}", "train.epochs=1", "loss.distill=1.0", f"train.teacher={T_}")
run("--resume", "--set", *base, f"output_dir={S_}", "train.epochs=2", "loss.distill=1.0", f"train.teacher={T_}")
e = pd.read_csv(f"{S_}/logs/epoch_metrics.csv"); assert list(e.epoch) == [0, 1] and (e.train_distill > 0).all() and (e.train_region > 0).all()
run("--eval", "val", cfg=f"{S_}/config.yaml"); assert os.path.exists(f"{S_}/reports/val_metrics.json")
print("ok 8 trainer: teacher, distilled student, resume, eval")
print("ALL PASSED")
