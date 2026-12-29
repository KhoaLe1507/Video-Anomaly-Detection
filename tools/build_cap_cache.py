#!/usr/bin/env python
"""CAP-DATA (part of MM-AU) frame cache for training. Steps: `stream` (network, CPU), `match` (GPU), `index` (CPU).

Source: Hugging Face JeffreyChou/MM-AU, CAP-DATA_chunks (267 GB, 5 tar.gz files cut into parts, CC-BY-NC-4.0). CAP-DATA contains DoTA, so
its videos may be used only after `match` and `index`. Parts are downloaded one by one, checked (sha256), read as a stream and deleted.
A sample of 826 videos showed that ids below 6000 and 9000-12000 are almost all DoTA copies: they are skipped while streaming.
  python tools/build_cap_cache.py stream --out data/CAP --group 43        (one process per group: 1-10 11 12-42 43 44-62)
Output of stream: <out>/frames_128/<type>_<id>.npy (uint8 [T,128,128,3], all original frames, stored and resized exactly as the DoTA cache) + .json (frame numbers).
Larger frames for training (--size 256): <out>/frames_256/<clip>.jpgs (src/jpeg_cache.py), only the clips that index.json uses.
  python tools/build_cap_cache.py stream --out data/CAP --group 43 --size 256
  python tools/build_cap_cache.py check  --out data/CAP --size 256        every clip of index.json is there with one frame per label
  python tools/build_cap_cache.py match  --out data/CAP      nearest DoTA (all splits) and DADA-2000 test clip of every video -> matches.json
  python tools/build_cap_cache.py sequences --out data/CAP   the same for 1 s sequences (finds cropped and partial copies) -> sequences.json
  python tools/build_cap_cache.py index  --out data/CAP      drops duplicates, sets FPS and labels -> index.json (read by oneshot/data.py)
<out>/metadata.json = the MM-AU annotation table (t_ai: anomaly appears, t_co: collision, t_ae: end; frame numbers of the original clip).
"""
import argparse, io, json, os, queue, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from build_dada_cache import REPO, REV, fetch
from src.jpeg_cache import encode, npy_sha256, open_video, write_video

SIZE = 128                                                           # match, sequences and index always use this size
WANTED = lambda i: 6000 <= i < 9000 or i >= 12000


def small(b, size=SIZE):
    """uint8 array at 128 px, JPEG bytes at any other size."""
    with Image.open(io.BytesIO(b)) as im:
        im.draft("RGB", (size * 2, size * 2))
        a = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
    return a if size == SIZE else encode(a)


def both(b, size):
    return small(b, size), small(b)


def check(out, size):
    V, bad = json.load(open(os.path.join(out, "index.json")))["videos"], []
    for v, m in V.items():
        try:
            ok = open_video(os.path.join(out, f"frames_{size}"), v).shape == (len(m["labels"]), size, size, 3)
        except Exception:
            ok = False
        if not ok:
            bad.append(v)
    print(f"CAP {size} px: {len(V)} clips used, {len(bad)} missing or damaged {bad[:5]}")
    if size != SIZE:                                                 # the 128 px version of the same downloaded frames against the clips of the 112 px runs
        import data_manifest
        want = {l.split("/")[-1][:-4]: l.split()[0] for l in data_manifest.unpack("cap.sha256.gz").splitlines() if l.endswith(".npy")}
        got = {v: json.load(open(os.path.join(out, f"frames_{size}", v + ".json"))).get("sha128") for v in V if v not in bad}
        diff = [v for v, h in got.items() if h != want.get(v)]
        print(f"CAP: source frames of {len(got) - len(diff)}/{len(V)} clips identical to the 128 px clips, different {diff[:5]}")
    return bool(bad)


def stream(out, group, size=SIZE):
    tag = group if size == SIZE else f"{group}_{size}"
    d, tmp = os.path.join(out, f"frames_{size}"), os.path.join(out, f"tmp_{tag}"); done_f = os.path.join(out, f"done_{tag}")
    used = None if size == SIZE else set(json.load(open(os.path.join(out, "index.json")))["videos"])
    if os.path.exists(done_f):
        return print(group, "already complete")
    os.makedirs(d, exist_ok=True); os.makedirs(tmp, exist_ok=True)
    parts = sorted((f for f in json.load(urllib.request.urlopen(REPO % "api/" + f"tree/{REV}/CAP-DATA_chunks/{group}", timeout=60)) if ".part_" in f["path"]),
                   key=lambda f: f["path"])
    q, err, t0 = queue.Queue(1), [], time.time()

    def download():
        try:
            for f in parts:
                p = os.path.join(tmp, os.path.basename(f["path"])); fetch(f, p); q.put(p)
        except Exception as e:
            err.append(e)
        q.put(None)

    gz = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def feed():
        n = 0
        while (p := q.get()) is not None:
            with open(p, "rb") as f:
                while b := f.read(1 << 22):
                    gz.stdin.write(b)
            os.remove(p); n += 1; print(f"{group}: part {n}/{len(parts)} {time.time() - t0:.0f}s", flush=True)
        gz.stdin.close()

    threading.Thread(target=download, daemon=True).start(); threading.Thread(target=feed, daemon=True).start()
    cur, fr, n = None, {}, 0

    def flush():
        if cur and fr:
            k = sorted(fr); ok = [i for i in k if fr[i].exception() is None]
            if ok:
                if shutil.disk_usage(d).free < 10e9:
                    raise RuntimeError("less than 10 GB of free disk space: stopped")
                if size == SIZE:
                    p = os.path.join(d, cur + ".npy"); np.save(p + ".tmp.npy", np.stack([fr[i].result() for i in ok])); os.replace(p + ".tmp.npy", p)
                else:
                    write_video(os.path.join(d, cur + ".jpgs"), [fr[i].result()[0] for i in ok]); sha = {"sha128": npy_sha256(np.stack([fr[i].result()[1] for i in ok]))}
                json.dump({"group": group, "frames": ok, "bad": len(k) - len(ok)} | ({} if size == SIZE else sha), open(os.path.join(d, cur + ".json"), "w"))

    with ThreadPoolExecutor(4) as ex, tarfile.open(fileobj=gz.stdout, mode="r|", bufsize=1 << 20) as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".png")):
                continue
            s = [x for x in m.name.split("/")[:-1] if x != "images"]; v = "_".join(s[-2:]); i = int(s[-1])
            if not WANTED(i) or used is not None and v not in used:
                continue
            if v != cur:
                flush(); cur, fr = v, {}; n += 1
            fr[int(re.findall(r"\d+", m.name.rsplit("/", 1)[-1])[-1])] = ex.submit(small if size == SIZE else both, tf.extractfile(m).read(), size)
        flush()
    if err or gz.wait():
        raise RuntimeError(f"{group}: {err or 'gzip failed'}")
    open(done_f, "w").write(str(n)); print(f"{group}: complete, {n} videos, {time.time() - t0:.0f}s", flush=True)


def sequences(out, dota, dada, workers):
    """Second, stricter comparison: 1 s of consecutive frames (5 frames, 0.2 s apart) of a clip against every 1 s of every reference clip.
    Finds copies that share only a part, are cropped or carry another watermark. -> sequences.json"""
    import torch
    from find_duplicates import load, mirror
    dev, res = "cuda", {}
    qn, Q = load(os.path.join(out, "frames_128"), 1, workers)
    for name, d, step in (("dota", dota, 1), ("dada_test", dada, 3)):
        k, D = load(d, step, workers); vid = torch.tensor(np.repeat(np.arange(len(k)), [x.shape[1] for x in D]), device=dev)
        t0 = torch.tensor(np.concatenate([np.arange(x.shape[1]) for x in D]), device=dev); R = torch.from_numpy(np.concatenate(D, 1)).to(dev); del D
        ok = vid[:-8] == vid[8:]                                     # the 1 s lies inside one reference clip
        for n, x in zip(qn, Q):
            s = stride(int(n.split("_")[1])) or 1; idx = np.arange(0, x.shape[1], 2 * s); best = (-1.,)
            for mi in (0, 1):
                q = torch.from_numpy((mirror(x[:, idx]) if mi else x[:, idx]).copy()).to(dev)
                for a, b in [(0, b) for b in range(5)] + [(a, 0) for a in range(1, 5)]:
                    S = q[a] @ R[b].T                                # [frames of the clip, all reference frames]
                    m = sum(S[j:len(S) - 4 + j, 2 * j:S.shape[1] - 8 + 2 * j] for j in range(5)).float().div_(5).masked_fill_(~ok, -1)
                    if len(m):
                        v, p = m.flatten().max(0)
                        if v.item() > best[0]:
                            i, r = divmod(p.item(), m.shape[1]); best = (round(v.item(), 4), k[vid[r]], mi, int(idx[i]), int(t0[r]) * step, 2 * s, 2 * step)
            res.setdefault(n, {})[name] = best                       # score, clip, mirrored, first frame here / there, frame steps here / there
        del R; torch.cuda.empty_cache(); print("sequences", name, len(k), "clips compared with", len(qn), flush=True)
    json.dump(res, open(os.path.join(out, "sequences.json"), "w"))


def match(out, dota, dada, workers):
    """16 frames of every clip against every frame of the references, cropped and mirrored copies included (descriptors of find_duplicates.py)."""
    import torch
    from find_duplicates import load, mirror
    dev, res = "cuda", {}
    qn, Q = load(os.path.join(out, "frames_128"), 1, workers)
    for name, d, step in (("dota", dota, 1), ("dada_test", dada, 3)):
        k, D = load(d, step, workers); vid = torch.tensor(np.repeat(np.arange(len(k)), [x.shape[1] for x in D]), device=dev)
        R = torch.from_numpy(np.concatenate(D, 1)).to(dev); del D
        for n, x in zip(qn, Q):
            idx = np.unique(np.linspace(0, x.shape[1] - 1, 16).astype(int)); best = None
            for mi in (0, 1):
                q = torch.from_numpy((mirror(x[:, idx]) if mi else x[:, idx]).copy()).to(dev)
                for a, b in [(0, b) for b in range(5)] + [(a, 0) for a in range(1, 5)]:
                    s = (q[a] @ R[b].T).float()
                    m = torch.full((len(idx), len(k)), -1., device=dev).scatter_reduce_(1, vid.expand(len(idx), -1), s, "amax")
                    # two ways to be a copy: alike on average, or the second best frames almost identical (only a part is shared)
                    for how, v in (("mean", m.mean(0)), ("part", m.topk(2, 0).values[1])):
                        sc, vi = v.max(0)
                        if best is None or how not in best or sc.item() > best[how]["score"]:
                            o = torch.where(vid == vi)[0]
                            best = (best or {}) | {how: {"score": round(sc.item(), 4), "match": k[vi], "mirror": mi, "crops": [a, b], "cap_index": idx.tolist(),
                                                         "pos": s[:, o].argmax(1).tolist(), "sim": [round(z, 3) for z in m[:, vi].tolist()]}}
            res.setdefault(n, {})[name] = best
        del R; torch.cuda.empty_cache(); print(name, len(k), "clips compared with", len(qn), flush=True)
    json.dump(res, open(os.path.join(out, "matches.json"), "w"))


EGO = set(range(1, 19)) | {61, 62}                                   # accident types that involve the camera car (Simple-TAD's list for DADA)


def is_copy(m, q):
    return any(q[r][0] > SEQ_SIM for r in q) or any(m[r]["mean"]["score"] > MEAN_SIM or m[r]["part"]["score"] > PART_SIM for r in m)


SEQ_SIM = 0.64                                                       # pairs looked at by eye: copies down to 0.67, none in the 75 pairs just below 0.64
MEAN_SIM, PART_SIM = 0.66, 0.76                                      # most copies score > 0.9, the lowest one seen had 0.71; other clips above the limits go too


def stride(i):
    """Frames per 0.1 s. Ids 6500-8999 are 30 FPS: 22 of 24 copies found in DoTA (10 FPS) run at 1/3 speed, and the image change over 3 frames against
    1 frame (2.1-2.3) equals DADA-2000's at 30 FPS (2.2; DoTA 1.8). Ids from 13000 (50 frames, as in CCD, 1.8) are 10 FPS. 6000-6499 is a mixture: unknown."""
    return 3 if 6500 <= i < 9000 else 1 if i >= 13000 else None


def labels(frames, ai, co, ae, s):
    """1 accident, 0 normal, -1 not used in any loss. CAP marks the start about 1 s earlier than DoTA and the end less exactly, so the frames from
    t_ai to 0.5 s before the collision and from 0.5 s before to 1 s after the end are left out (301 DoTA copies, test excluded: 83% instead of 64% of
    the 'accident' frames agree with DoTA)."""
    t = np.asarray(frames); y = np.full(len(t), -1)
    y[(t < ai) | (t > ae + 10 * s)] = 0
    y[(t >= max(ai, co - 5 * s)) & (t <= max(ae - 5 * s, co))] = 1
    return y


def index(out):
    meta = {}
    for x in json.load(open(os.path.join(out, "metadata.json"))).values():
        q = x["video_name"].split("_"); meta[(int(q[0]), int(q[-1]))] = x
    M, Q, V, why = *(json.load(open(os.path.join(out, f))) for f in ("matches.json", "sequences.json")), {}, {}
    names = sorted(f[:-4] for f in os.listdir(os.path.join(out, "frames_128")) if f.endswith(".npy"))
    assert set(names) == set(M) == set(Q), "run match and sequences again: the stored clips have changed"
    for n in names:
        c, i = map(int, n.split("_")); x, s, r = meta.get((c, i)), stride(i), None
        fr = json.load(open(os.path.join(out, "frames_128", n + ".json")))["frames"]
        if is_copy(M[n], Q[n]):
            r = "copy of (or too close to) " + max(Q[n], key=lambda k: Q[n][k][0])
        elif s is None:
            r = "unknown FPS"
        elif x is None or len(fr) != int(x["total_frames"]) or fr != list(range(fr[0], fr[0] + len(fr))):
            r = "frames do not fit the annotation"
        elif not 0 < int(x["t_ai"]) <= int(x["t_co"]) <= int(x["t_ae"]) or len(fr) < 15 * s + 1:
            r = "no usable annotation or too short"
        else:
            y = labels(fr, int(x["t_ai"]), int(x["t_co"]), int(x["t_ae"]), s)
            if not (y[15 * s:] == 1).any():
                r = "no accident frame after the first 1.5 s"
            else:
                V[n] = {"labels": y.tolist(), "stride": s, "ego": 1 if c in EGO else -1, "type": c}
        if r:
            why[r] = why.get(r, 0) + 1
    tmp = os.path.join(out, "index.json.tmp"); json.dump({"videos": V}, open(tmp, "w")); os.replace(tmp, os.path.join(out, "index.json"))
    f = lambda k: sum(sum(z == k for z in v["labels"]) / v["stride"] for v in V.values())
    rep = {"stored": len(names), "used": len(V), "dropped": why, "used_30fps": sum(v["stride"] == 3 for v in V.values()), "used_10fps": sum(v["stride"] == 1 for v in V.values()),
           "ego": sum(v["ego"] == 1 for v in V.values()), "frames_at_10fps": {"accident": round(f(1)), "normal": round(f(0)), "ignored": round(f(-1))}}
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["stream", "match", "sequences", "index", "check"]); ap.add_argument("--out", default="data/CAP"); ap.add_argument("--group")
    ap.add_argument("--dota", default="data/DoTA/cache_128"); ap.add_argument("--dada", default="data/DADA2000/cache_128"); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--size", type=int, default=SIZE, help="stream and check only")
    a = ap.parse_args()
    if a.step == "check":
        sys.exit(check(a.out, a.size))
    assert a.size == SIZE or a.step == "stream", "duplicates are searched at 128 px"
    stream(a.out, a.group, a.size) if a.step == "stream" else index(a.out) if a.step == "index" else {"match": match, "sequences": sequences}[a.step](a.out, a.dota, a.dada, a.workers)
