"""CPU tests. From the repository root:  python -m movad_scratch.tests.test_all
The last test trains on 10 real DoTA videos if the raw frames are present (data/DoTA/dota/frames); it checks plumbing, not quality.
"""
import json
import os
import shutil
import tempfile

import numpy as np
import torch
import yaml

from movad_scratch import train as TR
from movad_scratch.data import Sequences, WholeVideos, class_weights, movad_labels
from movad_scratch.metrics import load_meta
from movad_scratch.model import MOVADScratch, SwinBlock

H, C, S = ["conv", "conv", "swin", "swin"], ["conv"] * 4, ["swin"] * 4
TINY = dict(dims=(16, 24, 32, 48), depths=(1, 1, 2, 1), heads=(2, 2, 2, 4), reduce_dim=8, latent=16)
FRAMES = "data/DoTA/dota/frames"


def test_sizes():
    for name, st in (("hybrid", H), ("conv", C), ("swin", S)):
        m = MOVADScratch(stages=st)
        print(f"  {name}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters, backbone {sum(p.numel() for p in m.backbone.parameters()) / 1e6:.2f} M")
        for size in (112, 160):                                      # 160: grids that are not multiples of the window
            assert m.eval()(torch.randn(1, 3, 5, size, size)).shape == (1, 2, 2)


def test_causal_and_streaming():
    torch.manual_seed(0)
    for st in (H, C, S):
        m = MOVADScratch(stages=st, **TINY).eval()
        x = torch.randn(1, 3, 9, 48, 48)
        full = torch.cat([x[:, :, :1].expand(-1, -1, 3, -1, -1), x], 2).requires_grad_()
        out = m(full)
        g = torch.autograd.grad(out[0, 4].sum(), full)[0].abs().sum((0, 1, 3, 4))
        assert (g[3 + 5:] == 0).all() and g[3 + 4] > 0 and g[3] > 0  # frame 4: no future, sees itself and (LSTM) frame 0
        state, p = None, []
        for t in range(9):
            s, state = m.step(x[:, :, t], state)
            p.append(s)
        assert torch.allclose(torch.cat(p), out.softmax(-1)[0, :, 1], atol=1e-5)


def test_swin_mask():
    """With the shift, a token must not see tokens that are neighbours only through the cyclic roll, nor padding."""
    torch.manual_seed(0)
    b = SwinBlock(8, 2, window=7, shift=3, max_t=2).eval()
    for n in (14, 10):
        x = torch.randn(1, 8, 2, n, n, requires_grad=True)
        g = torch.autograd.grad(b(x)[0, :, 0, 0, 0].sum(), x)[0].abs().sum((0, 1, 2))
        seen = torch.nonzero(g > 0)
        assert seen.max() <= 3 and g[0, 0] > 0 and torch.isfinite(g).all(), (n, seen.max())
    plain = SwinBlock(8, 2, window=7, shift=0, max_t=2).eval()
    x = torch.randn(1, 8, 2, 10, 10, requires_grad=True)
    g = torch.autograd.grad(plain(x)[0, :, 0, 9, 9].sum(), x)[0].abs().sum((0, 1, 2))
    assert torch.nonzero(g > 0).min() == 7


def test_weights_and_chunks(tmp):
    rng = np.random.default_rng(0)
    index = {}
    for i in range(6):
        n = int(rng.integers(9, 60))
        a = int(rng.integers(1, n - 3))
        index[f"v{i}"] = {"num_frames": n, "anomaly_start": a, "anomaly_end": n - 2}
        arr = np.zeros((n, 32, 32, 3), np.uint8) + np.arange(n, dtype=np.uint8)[:, None, None, None]
        np.save(os.path.join(tmp, f"v{i}.npy"), arr)                 # pixel value = frame index
    ds = Sequences(index, list(index), tmp, nf=4, L=8, size=32)
    labels = [movad_labels(index[v]) for v in index]
    assert all(l.sum() == m["anomaly_end"] - m["anomaly_start"] for l, m in zip(labels, index.values()))
    for seed in range(5):
        ds.set_epoch(seed)
        for k, (i, a, b) in enumerate(ds.items):
            x, y = ds[k]
            assert x.shape == (3, 11, 32, 32) and (y[:b - a].numpy() == labels[i][a:b]).all() and (y[b - a:] == -1).all()
            assert x[0, 3:3 + b - a, 0, 0].tolist() == list(range(a, b))                         # window of label j ends at frame a+j
            assert x[0, :3, 0, 0].tolist() == [max(0, a - 3), max(0, a - 2), max(0, a - 1)]
        for i in range(6):
            assert sorted(t for j, a, b in ds.items if j == i for t in range(a, b)) == list(range(len(labels[i])))
    # empirical age counts match the analytic ones behind the weights
    w = class_weights(labels, 8, True, clip=1e9).numpy()
    cnt = np.zeros((8, 2))
    for seed in range(4000):
        ds.set_epoch(seed)
        for i, a, b in ds.items:
            np.add.at(cnt, (np.arange(b - a), labels[i][a:b]), 1)
    p = cnt / cnt.sum(1, keepdims=True)
    assert np.abs(w * p - 0.5).max() < 0.03
    # pad_start=False: every window is made of 4 real frames, every frame from 3 on is used once, frames 0-2 get score 0
    ds = Sequences(index, list(index), tmp, nf=4, L=8, size=32, pad_start=False)
    for k, (i, a, b) in enumerate(ds.items):
        x, y = ds[k]
        assert a >= 3 and x[0, :3 + b - a, 0, 0].tolist() == list(range(a - 3, b)) and (y[:b - a].numpy() == labels[i][a:b]).all()
    for i in range(6):
        assert sorted(t for j, a, b in ds.items if j == i for t in range(a, b)) == list(range(3, len(labels[i])))
    m = MOVADScratch(stages=H, **TINY).eval()
    df = TR.score_videos(m, WholeVideos(list(index), tmp, 4, 32, pad_start=False), torch.device("cpu"), False)
    for v, g in df.groupby("video_id"):
        assert g.frame_id.tolist() == list(range(index[v]["num_frames"])) and (g.anomaly_score[:3] == 0).all() and (g.anomaly_score[3:] > 0).all()


def test_loss():
    y = torch.tensor([[0, 1, -1]])
    lg = torch.tensor([[[2., 0.], [0., 1.], [9., -9.]]], requires_grad=True)
    TR.sequence_loss(lg, y, torch.ones(3, 2)).backward()
    assert lg.grad[0, 2].abs().sum() == 0 and lg.grad[0, 0, 0] < 0 and lg.grad[0, 1, 1] < 0


def test_checkpointing_is_equivalent():
    g = []
    for ck in (False, True):
        torch.manual_seed(0)
        m = MOVADScratch(stages=H, grad_checkpoint=ck, drop_path=0.0, dropout=0.0, **TINY).train()
        m(torch.ones(2, 3, 6, 48, 48) * torch.arange(6)[None, None, :, None, None]).square().sum().backward()
        g.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(g[0], g[1], rtol=1e-3, atol=1e-4)


def test_end_to_end_real_frames(tmp):
    if not os.path.isdir(FRAMES):
        print("  skipped: raw frames not found")
        return
    from tools.build_cache import load_video_anno, process
    base = TR.load_config("movad_scratch/configs/base.yaml")
    sp = TR.read_splits(base["data"]["split_dir"])
    meta, cache, splits = load_meta(), os.path.join(tmp, "cache"), os.path.join(tmp, "splits")
    os.makedirs(cache); os.makedirs(splits)
    index = {}
    for s, n in (("train", 6), ("val", 2), ("test", 2)):
        vids = sorted(sp[s], key=lambda v: meta[v]["num_frames"])[20:20 + n]
        open(os.path.join(splits, f"{s}_videos.txt"), "w").write("\n".join(vids))
        for v in vids:
            lab, _ = load_video_anno("data/DoTA/dataset", v)
            assert process((v, len(lab), FRAMES, cache, 64))[2] == 0
            index[v] = {"num_frames": len(lab), "labels": lab, "anomaly_start": meta[v]["anomaly_start"], "anomaly_end": meta[v]["anomaly_end"]}
    json.dump({"videos": index}, open(os.path.join(cache, "index.json"), "w"))
    common = [f"data.cache_dir={cache}", f"data.split_dir={splits}", "data.input_size=48", "data.num_workers=0", "train.epochs=1", "train.warmup_epochs=1",
              "train.log_every=1000", *[f"model.{k}={list(v) if isinstance(v, tuple) else v}" for k, v in TINY.items()]]

    def run(cfg, name, *extra, flags=()):
        return TR.main(["--config", f"movad_scratch/configs/{cfg}.yaml", *flags, "--set", *common, f"output_dir={os.path.join(tmp, name)}", *extra])

    best = lambda n: os.path.join(tmp, n, "checkpoints", "best.pth")
    run("1_hybrid", "s1", "train.batch_size=4")
    run("1_hybrid", "s1", "train.batch_size=4", "train.epochs=2", flags=["--resume"])
    run("2_lstm", "s2", "train.batch_size=2", f"train.init={best('s1')}")
    run("1_hybrid_more", "s1m", "train.batch_size=4", f"train.init={best('s1')}", "train.epochs=4", "train.gate=[2,1.1]")
    assert len(open(os.path.join(tmp, "s1m", "logs", "epoch_metrics.csv")).read().split()) == 3       # the gate stopped it after 2 epochs
    run("2_lstm_short", "s2s", "train.batch_size=2", f"train.init={best('s1')}")
    run("2_no_lstm", "s2n", "train.batch_size=2", f"train.init={best('s1')}")
    run("3_lstm_224", "s3", "train.batch_size=1", "train.accumulate=2", f"train.init={best('s2')}")
    m = run("2_lstm", "s2", flags=["--eval", "test"])
    assert m["videos"] == 2
    run("1_conv", "c1", "train.batch_size=4"); run("1_swin", "w1", "train.batch_size=4")
    rows = open(os.path.join(tmp, "s1", "logs", "epoch_metrics.csv")).read().split()
    assert len(rows) == 3, rows                                      # header + two epochs: resume worked
    try:
        torch.save({"model": {}}, os.path.join(tmp, "foreign.pth"))
        run("2_lstm", "bad", f"train.init={os.path.join(tmp, 'foreign.pth')}")
    except AssertionError as e:
        assert "from-scratch" in str(e)
    else:
        raise AssertionError("a foreign checkpoint was accepted")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            tmp = tempfile.mkdtemp()
            print(name, flush=True)
            try:
                f(tmp) if f.__code__.co_argcount else f()
            finally:
                import logging
                for h in logging.getLogger("train").handlers[:]:
                    h.close(); logging.getLogger("train").removeHandler(h)
                shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASSED")
