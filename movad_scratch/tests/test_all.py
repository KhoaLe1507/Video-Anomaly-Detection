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


SLOTS = dict(num_slots=6, dim=32, blocks=2, top_k=2, heads=2, d_state=4)
MEM = {"2_slots_v2": dict(kind="slots", stages=[3, 4], motion=True, size=48, **SLOTS), "2_slots_v2_s4": dict(kind="slots", stages=[4], motion=True, size=48, **SLOTS),
       "2_lstm_v2": dict(kind="lstm", stages=[3, 4], motion=True, size=48, dim=32, layers=2, squeeze=4),
       "2_slots_orig": dict(kind="slots_orig", stages=[3, 4], motion=True, size=48, dim=32, num_slots=6, slot_dim=256, blocks=2, top_k=2, d_state=4,
                            latent=32)}


def test_memory_models():
    """Starts as the encoder, causal, online = offline, every memory parameter trained, BatchNorm statistics fixed."""
    for name, mc in MEM.items():
        full = MOVADScratch(**TR.load_config(f"movad_scratch/configs/{name}.yaml")["model"])
        n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  {name}: {n(full):.2f} M parameters, memory {n(full.mem):.2f} M")
        assert full.eval()(torch.randn(1, 3, 5, 112, 112)).shape == (1, 2, 2)
        torch.manual_seed(0)
        enc = MOVADScratch(stages=H, lstm_cells=0, **TINY).eval()
        m = MOVADScratch(stages=H, lstm_cells=0, memory=mc, **TINY).eval()
        r = m.load_state_dict(enc.state_dict(), strict=False)
        assert not r.unexpected_keys and all(k.startswith("mem.") for k in r.missing_keys)
        x = torch.randn(1, 3, 12, 48, 48, requires_grad=True)
        assert torch.allclose(m(x), enc(x), atol=1e-6)               # the correction starts at 0
        torch.nn.init.normal_(m.mem["core"].head[-1].weight)
        out = m(x)
        assert not torch.allclose(out, m.frame_logits, atol=1e-3)
        g = torch.autograd.grad((out - m.frame_logits)[0, 4, 1], x)[0].abs().sum((0, 1, 3, 4))
        assert (g[8:] == 0).all() and g[7] > 0 and g[0] > 0
        state, p = None, []
        for t in range(12):
            q, state = m.step(x[:, :, t].detach(), state)
            p.append(q)
        whole = m(torch.cat([x[:, :, :1].expand(-1, -1, 3, -1, -1), x], 2)).softmax(-1)[0, :, 1]
        assert torch.allclose(torch.cat(p), whole, atol=1e-4)
        f, st, ps = m.short_term(x), None, []
        for t in range(f[0].shape[1]):
            o, st = m.long_term(tuple(z[:, t:t + 1] for z in f), st)
            ps.append(o)
        assert torch.allclose(torch.cat(ps, 1), out, atol=1e-4)
        m.train()
        before = {k: v.clone() for k, v in m.state_dict().items() if "running" in k}
        m(torch.randn(2, 3, 11, 48, 48)).square().sum().backward()
        assert before and all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())
        dead = [k for k, q in m.named_parameters() if not k.startswith("rnn.") and (q.grad is None or q.grad.abs().sum() == 0 or not torch.isfinite(q.grad).all())]
        dead = [k for k in dead if not k.endswith("slot_pool_w.bias")]  # a constant added before a softmax: its exact gradient is 0
        assert not dead, dead
        lrs = {id(q): g["lr"] for g in m.param_groups(1.0, 0.1, 0.0) for q in g["params"]}
        assert all(lrs[id(q)] == (1.0 if k.startswith("mem.") else 0.1) for k, q in m.named_parameters())


def test_slot_state():
    """Inactive slots are frozen bit for bit; the gradient reaches earlier frames only with bptt."""
    from movad_scratch.slots import SlotMemory
    torch.manual_seed(0)
    mem = SlotMemory(16, **SLOTS).eval()
    _, s0 = mem(torch.randn(2, 1, 9, 16))
    _, s1 = mem(torch.randn(2, 1, 9, 16), s0)
    for blk, a, b in zip(mem.blocks, s0, s1):
        on = torch.zeros(2, 6, dtype=torch.bool).scatter_(1, blk.last_idx[:, 0], True)
        assert torch.equal(a[1][~on], b[1][~on]) and torch.equal(a[0][~on], b[0][~on]) and not torch.equal(a[1][on], b[1][on])
    for bptt in (True, False):
        mem = SlotMemory(16, bptt=bptt, **SLOTS).eval()
        z = torch.randn(1, 8, 9, 16, requires_grad=True)
        g = torch.autograd.grad(mem(z)[0][0, -1, 1], z)[0].abs().sum((0, 2, 3))
        assert (g[:-1].sum() > 0) == bptt and g[-1] > 0


def test_slot_memory_learns():
    """A cue in one frame decides the labels of all later frames: only a memory can solve it."""
    from movad_scratch.slots import SlotMemory
    torch.manual_seed(0)
    mem = SlotMemory(8, num_slots=6, dim=32, blocks=2, top_k=2, heads=2, d_state=8, dropout=0.0)
    opt, cue = torch.optim.AdamW(mem.parameters(), 3e-3), torch.randn(8) * 3

    def batch(n):
        x, y, at = torch.randn(n, 24, 4, 8), torch.zeros(n, 24, dtype=torch.long), torch.randint(2, 12, (n,))
        for i in range(0, n, 2):
            x[i, at[i], 1] += cue
            y[i, at[i]:] = 1
        return x, y

    for _ in range(250):
        x, y = batch(32)
        loss = torch.nn.functional.cross_entropy(mem(x)[0].flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0); opt.step()
    x, y = batch(256)
    acc = (mem.eval()(x)[0].argmax(-1) == y)[:, 14:].float().mean().item()       # at least 3 frames after the cue
    print(f"  accuracy after the cue {acc:.3f} (chance 0.5)")
    assert acc > 0.9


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
    for name, mc in MEM.items():
        mem = "model.memory=" + json.dumps(mc)
        run(name, name, "train.batch_size=2", f"train.init={best('s1')}", mem)
        assert run(name, name, mem, flags=["--eval", "val"])["videos"] == 2
    run("2_lstm_60", "s2l", "train.batch_size=2", f"train.init={best('s1')}"); run("2_none_60", "s2z", "train.batch_size=2", f"train.init={best('s1')}")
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
