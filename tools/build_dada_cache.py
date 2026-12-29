#!/usr/bin/env python
"""DADA-2000 frame cache for cross-dataset tests, in the same format as tools/build_cache.py (DoTA).

Source: Hugging Face JeffreyChou/MM-AU, DADA-2000_chunks (one 124 GB tar.gz cut into 58 parts). A tar.gz has no random
access, so the parts are streamed once: only the RGB frames of the clips in Simple-TAD's splits are kept.
  <out>/cache_128/<type>_<video>.npy    uint8 [T,128,128,3], ALL original frames (30 FPS), full frame squashed to a square
  <out>/cache_128/index.json            labels (start <= frame <= end, as Simple-TAD), split, ego, night, accident_frame
  <out>/frames_256/<type>_<video>/*.jpg optional, short side 256, to build other cache sizes without a second download
Index t in the cache = frame file t+1 (DADA counts from 1). Windows at 10 FPS need a stride of 3 frames.

  python tools/build_dada_cache.py --root data/DADA2000 --workers 8
  python tools/build_dada_cache.py --root data/DADA2000 --workers 8 --no-jpeg --test-only      (the local cache: 1,023 test clips, 13 GB)
  python tools/build_dada_cache.py --root data/DADA2000 --workers 8 --no-jpeg --test-only --size 256      (cache_256/<clip>.jpgs, src/jpeg_cache.py)
  python tools/build_dada_cache.py --root <dir> --local-archive head.bin --allow-partial      (test on a small piece)
Resumable: finished videos are skipped, but the stream starts from the beginning again.
"""
import argparse, multiprocessing, hashlib, json, os, queue, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.jpeg_cache import encode, npy_sha256, open_video, write_video

REPO = "https://huggingface.co/%sdatasets/JeffreyChou/MM-AU/"
REV = "540cb1277cb70e91a7022abe852decb3ee9adb0a"    # the version of the dataset that all caches were built from
EGO = set(range(1, 19)) | {61, 62}            # Simple-TAD, dada.py: ego_categories
SIZE = 128


def read_anno(root):
    """{key: meta} for the 1,962 clips of Simple-TAD's splits."""
    d = os.path.join(root, "raw_anno")
    a = pd.read_csv(os.path.join(d, "annotation", "full_anno.csv"))
    a["key"] = a["type"].astype(int).astype(str) + "_" + a["video"].astype(int).astype(str).str.zfill(3)
    a = a.set_index("key")
    meta = {}
    for split, f in (("train", "training.txt"), ("test", "testing.txt")):
        for c in open(os.path.join(d, "DADA2K_my_split", f)).read().split():
            k = c.replace("/", "_"); r = a.loc[k]
            assert isinstance(r, pd.Series) and k not in meta, f"{k}: not unique"
            ty = int(r["type"])
            meta[k] = {"subset": split, "start_file": int(r["abnormal start frame"]), "end_file": int(r["abnormal end frame"]),
                       "accident_file": int(r["accident frame"]), "total_frames_csv": int(r["total frames"]), "type": ty,
                       "ego": ty in EGO, "night": int(r["light(day,night)1-2"]) == 2,
                       "anomaly_class": ("ego: " if ty in EGO else "other: ") + f"dada_{ty}"}
    return meta


def list_parts():
    u = REPO % "api/" + f"tree/{REV}/DADA-2000_chunks"
    files = sorted(json.load(urllib.request.urlopen(u, timeout=60)), key=lambda f: f["path"])
    files = [f for f in files if ".part_" in f["path"]]
    assert len(files) == 58, f"expected 58 parts, got {len(files)}"
    return files


def fetch(f, dst):
    url = REPO % "" + f"resolve/{REV}/" + f["path"]
    for k in range(8):
        subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "5", "--retry-all-errors", "-o", dst, url])
        if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
            h = hashlib.sha256()
            with open(dst, "rb") as fh:
                while b := fh.read(1 << 22):
                    h.update(b)
            if h.hexdigest() == f["lfs"]["oid"]:
                return
            print(f"sha256 mismatch, downloading again: {f['path']}", flush=True); os.remove(dst)
        elif os.path.exists(dst) and os.path.getsize(dst) > f["size"]:
            os.remove(dst)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed: {f['path']}")


def feed(sink, tmp, ahead, state):
    """Download `ahead` parts in parallel, write them in order into `sink` (gzip's stdin), delete each one afterwards."""
    try:
        files = list_parts(); t0 = time.time()
        ready = [queue.Queue(1) for _ in files]; slots = threading.Semaphore(ahead); todo = iter(enumerate(files)); lock = threading.Lock()

        def worker():
            while True:
                slots.acquire()
                with lock:
                    i, f = next(todo, (None, None))
                if f is None or state.get("stop"):
                    slots.release(); return
                p = os.path.join(tmp, os.path.basename(f["path"]))
                try:
                    fetch(f, p); ready[i].put(p)
                except Exception as e:
                    ready[i].put(e)
        for _ in range(ahead):
            threading.Thread(target=worker, daemon=True).start()
        for i, q in enumerate(ready):
            p = q.get()
            if isinstance(p, Exception):
                raise p
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, sink, 1 << 22)
            os.remove(p); slots.release()
            print(f"part {i + 1}/{len(files)} consumed, {time.time() - t0:.0f}s", flush=True)
    except BaseException as e:
        state["error"] = e; print("DOWNLOAD ERROR:", e, flush=True)
    finally:
        state["stop"] = True
        try:
            sink.close()
        except OSError:
            pass


def convert(key, src, cache, jpg, size=SIZE):
    """Frames <src>/NNNN.png -> npy (and small JPEGs). Returns (key, file numbers, bad frames)."""
    files = sorted(os.listdir(src), key=lambda f: int(os.path.splitext(f)[0]))
    ts = [int(os.path.splitext(f)[0]) for f in files]
    buf, bad, hw = np.empty((len(files), size, size, 3), np.uint8), [], None
    ref = np.empty((len(files), SIZE, SIZE, 3), np.uint8) if size != SIZE else buf      # the 128 px version, for the comparison with data_manifest/
    if jpg:
        os.makedirs(os.path.join(jpg, key), exist_ok=True)
    for i, f in enumerate(files):
        try:
            with Image.open(os.path.join(src, f)) as im:
                im = im.convert("RGB"); hw = im.size[::-1]
                buf[i] = np.asarray(im.resize((size, size), Image.BICUBIC))
                if size != SIZE:
                    ref[i] = np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC))
                if jpg:
                    k = 256 / min(im.size)
                    im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC).save(os.path.join(jpg, key, f"{ts[i]:04d}.jpg"), quality=92)
        except Exception:
            bad.append(ts[i]); buf[i] = buf[i - 1] if i else 0; ref[i] = ref[i - 1] if i else 0          # repeat the previous frame, as for DoTA
    if size == SIZE:
        out = os.path.join(cache, key + ".npy")
        np.save(out + ".tmp.npy", buf); os.replace(out + ".tmp.npy", out)
    else:
        write_video(os.path.join(cache, key + ".jpgs"), [encode(f) for f in buf])
    json.dump({"files": ts, "bad": bad, "hw": hw} | ({} if size == SIZE else {"sha128": npy_sha256(ref)}), open(os.path.join(cache, key + ".json"), "w"))
    shutil.rmtree(src)
    return key, len(ts), len(bad)


def restore(shards, root, meta, cache):
    """Unpack the shards of an earlier VM. A damaged shard is ignored; its clips are built again."""
    for f in sorted(os.listdir(shards)):
        if f.endswith(".tar"):
            try:
                with tarfile.open(os.path.join(shards, f)) as t:
                    t.extractall(root, filter="data")
            except (tarfile.TarError, OSError) as e:
                print(f"shard {f} unusable: {e}", flush=True)
    for k in meta:                                                  # keep only complete, readable clips
        j, n = os.path.join(cache, k + ".json"), os.path.join(cache, k + ".npy")
        try:
            ok = np.load(n, mmap_mode="r").shape[0] == len(json.load(open(j))["files"])
        except Exception:
            ok = False
        if not ok and os.path.exists(j):
            os.remove(j)


def save_shards(q, shards, root, jpg, size):
    """Every `size` finished clips go to Drive at once, so a lost VM costs minutes and not the whole run."""
    batch = []
    while True:
        k = q.get()
        if k:
            batch.append(k)
        if batch and (len(batch) >= size or k is None):
            out = os.path.join(shards, f"shard_{time.time_ns()}.tar")
            try:
                with tarfile.open(out + ".part", "w") as t:
                    for b in batch:
                        for f in [f"cache_128/{b}.npy", f"cache_128/{b}.json"] + ([f"frames_256/{b}"] if jpg else []):
                            t.add(os.path.join(root, f), f)
                os.replace(out + ".part", out); print(f"saved {len(batch)} clips to {os.path.basename(out)}", flush=True); batch = []
            except OSError as e:
                print("SHARD NOT SAVED (tried again with the next clip):", e, flush=True)
        if k is None:
            return


def stream(a, meta, cache, jpg, tmp):
    if a.shards:
        os.makedirs(a.shards, exist_ok=True); restore(a.shards, a.root, meta, cache)
    done = {k for k in meta if os.path.exists(os.path.join(cache, k + ".json"))}
    print(f"{len(meta)} clips wanted, {len(done)} already built", flush=True)
    if len(done) == len(meta):
        return
    gz = subprocess.Popen(["pigz" if shutil.which("pigz") else "gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1 << 20)
    state = {}
    if a.local_archive:
        def src():
            try:
                with open(a.local_archive, "rb") as fh:
                    shutil.copyfileobj(fh, gz.stdin)
                gz.stdin.close()
            except OSError:
                pass
        threading.Thread(target=src, daemon=True).start()
    else:
        parts = os.path.join(tmp, "parts"); os.makedirs(parts, exist_ok=True)
        threading.Thread(target=feed, args=(gz.stdin, parts, a.ahead, state), daemon=True).start()
    # spawn, not fork: a forked worker keeps the write end of gzip's stdin open and gzip then never sees the end of the data
    pool, jobs, slots, cur, seen = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")), [], threading.Semaphore(3 * a.workers), None, set()

    finished = queue.Queue()
    saver = threading.Thread(target=save_shards, args=(finished, a.shards, a.root, jpg, a.shard_size), daemon=True) if a.shards else None
    if saver:
        saver.start()

    def submit(k):
        slots.acquire()
        fu = pool.submit(convert, k, os.path.join(tmp, k), cache, jpg, a.size)
        fu.add_done_callback(lambda f: (slots.release(), None if f.exception() else finished.put(f.result()[0]))); jobs.append(fu)
        if len(jobs) % 100 == 0:
            print(f"{len(jobs)} clips found", flush=True)

    tar = tarfile.open(fileobj=gz.stdout, mode="r|", bufsize=1 << 20)
    try:
        for m in tar:
            tar.members = []                                           # otherwise millions of headers stay in memory
            p = m.name.split("/")
            if not (m.isfile() and len(p) >= 4 and p[-2] == "images" and p[-1].lower().endswith((".png", ".jpg"))):
                continue
            k = f"{p[-4]}_{p[-3]}"
            if k not in meta or k in done:
                continue
            if k != cur:
                if cur:
                    submit(cur)
                assert k not in seen, f"{k}: frames are not contiguous in the archive"
                seen.add(k); cur = k
                shutil.rmtree(os.path.join(tmp, k), ignore_errors=True); os.makedirs(os.path.join(tmp, k))
            with open(os.path.join(tmp, k, p[-1]), "wb") as f:
                shutil.copyfileobj(tar.extractfile(m), f)
    except tarfile.ReadError as e:
        if not a.allow_partial:
            raise
        print("archive ends early:", e); shutil.rmtree(os.path.join(tmp, cur), ignore_errors=True); cur = None
    if cur:
        submit(cur)
    for j in jobs:
        j.result()
    pool.shutdown()
    if saver:
        finished.put(None); saver.join()
    if not a.allow_partial:
        gz.stdout.read(); rc = gz.wait()
        assert "error" not in state, state.get("error")
        assert rc == 0, f"gzip exit code {rc}: archive damaged"         # gzip checks its own CRC at the end


def write_index(a, meta, cache):
    """Labels from the real frame numbers, then compare every test frame with Simple-TAD's frame_level_anno_val.csv."""
    videos, missing, gaps, bad = {}, [], [], 0
    for k, m in meta.items():
        p = os.path.join(cache, k + ".json")
        if not os.path.exists(p):
            missing.append(k); continue
        d = json.load(open(p)); ts = np.array(d["files"]); bad += len(d["bad"])
        if not np.array_equal(ts, np.arange(1, len(ts) + 1)):
            gaps.append(k)
        y = ((ts >= m["start_file"]) & (ts <= m["end_file"])).astype(int)
        on = np.flatnonzero(y); s, e = (int(on[0]), int(on[-1]) + 1) if len(on) else (-1, -1)
        assert open_video(cache, k).shape == (len(ts), a.size, a.size, 3), k
        videos[k] = {**m, "num_frames": len(ts), "labels": y.tolist(), "anomaly_start": s, "anomaly_end": e, "bad_frames": d["bad"],
                     "source_hw": d["hw"], **({"files": d["files"]} if k in gaps else {})}
    ref = pd.read_csv(os.path.join(a.root, "raw_anno", "DADA2K_my_split", "frame_level_anno_val.csv"))
    ref["key"] = ref["clip"].str.replace("/", "_"); differ = []
    for k, g in ref.groupby("key"):
        if k in videos:
            ts = np.array(videos[k].get("files", range(1, videos[k]["num_frames"] + 1)))[45:]
            same = np.array_equal(ts, g["filename"].str[:4].astype(int)) and np.array_equal(np.array(videos[k]["labels"])[45:], (g["cat"] > 0).astype(int))
            if not same:
                differ.append(k)
    json.dump({"size": a.size, "fps": 30, "source": "JeffreyChou/MM-AU DADA-2000_chunks", "splits": "Simple-TAD D2K.zip", "videos": videos},
              open(os.path.join(cache, "index.json"), "w"))
    n = {s: sum(v["subset"] == s for v in videos.values()) for s in ("train", "test")}
    rep = {"videos": n, "frames": sum(v["num_frames"] for v in videos.values()), "missing": missing, "numbering_gaps": gaps,
           "bad_frames": bad, "test_videos_compared_with_simpletad": int(ref.key.isin(list(videos)).groupby(ref.key).any().sum()),
           "test_videos_that_differ_from_simpletad": differ}
    json.dump(rep, open(os.path.join(cache, "build_report.json"), "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) <= 20 else f"{len(v)}: {v[:20]} ...") for k, v in rep.items()}, indent=1), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DADA2000"); ap.add_argument("--tmp", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--ahead", type=int, default=4)
    ap.add_argument("--shards", help="folder on Drive for finished clips; also restored from"); ap.add_argument("--shard-size", type=int, default=100)
    ap.add_argument("--size", type=int, default=SIZE); ap.add_argument("--no-jpeg", action="store_true"); ap.add_argument("--test-only", action="store_true", help="only the 1,023 test clips"); ap.add_argument("--local-archive"); ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    assert a.size == SIZE or not a.shards, "--shards works for the 128 px cache only"
    cache, jpg, tmp = os.path.join(a.root, f"cache_{a.size}"), None if a.no_jpeg else os.path.join(a.root, "frames_256"), a.tmp or os.path.join(a.root, "tmp")
    for d in filter(None, (cache, jpg, tmp)):
        os.makedirs(d, exist_ok=True)
    meta = read_anno(a.root); t0 = time.time()
    if a.test_only:
        meta = {k: m for k, m in meta.items() if m["subset"] == "test"}
    stream(a, meta, cache, jpg, tmp)
    rep = write_index(a, meta, cache)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"finished in {time.time() - t0:.0f}s")
    if rep["missing"] and not a.allow_partial:
        sys.exit(f"INCOMPLETE: {len(rep['missing'])} clips missing")
    print("BUILD OK")


if __name__ == "__main__":
    main()
