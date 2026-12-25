#!/usr/bin/env python
"""Compressed frame cache (src/jpeg_cache.py), read straight from the DoTA zip: nothing is extracted.

Same frames and same resize as tools/build_cache.py; only the storage differs. Resumable.
Usage: python tools/build_jpeg_cache.py --zip data/DoTA/raw/dota-dataset.zip --out data/DoTA/cache_256 --size 256
"""
import argparse, io, json, os, shutil, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from build_cache import load_video_anno
from src.jpeg_cache import JpegVideo, encode, write_video

Z = None


def init(path):
    global Z
    Z = zipfile.ZipFile(path)


def process(job):
    vid, n, out_dir, size, min_free = job
    out = os.path.join(out_dir, vid + ".jpgs")
    if os.path.exists(out):
        try:
            if JpegVideo(out).shape == (n, size, size, 3):
                return "skip", 0
        except Exception:
            pass
    if shutil.disk_usage(out_dir).free < min_free:
        raise RuntimeError("free disk space fell below --min-free-gb; stopped")
    frames, bad = [], 0
    for t in range(n):
        try:
            with Image.open(io.BytesIO(Z.read(f"dota/frames/{vid}/images/{t:06d}.jpg"))) as im:
                im.draft("RGB", (size * 2, size * 2))     # as in build_cache.py
                frames.append(encode(np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))))
        except Exception:
            bad += 1; frames.append(frames[-1] if frames else encode(np.zeros((size, size, 3), np.uint8)))
    write_video(out, frames)
    return "done", bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/DoTA/raw/dota-dataset.zip"); ap.add_argument("--anno", default="data/DoTA/dataset")
    ap.add_argument("--out", default="data/DoTA/cache_256"); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--min-free-gb", type=float, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos, no index (trial)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    meta = {}
    for s in ("train", "val"):
        meta.update(json.load(open(os.path.join(a.anno, f"metadata_{s}.json"))))
    index = {}
    for vid, m in meta.items():
        labels, an = load_video_anno(a.anno, vid)
        index[vid] = {"subset": m["subset"], "num_frames": len(labels), "labels": labels, "anomaly_start": m["anomaly_start"],
                      "anomaly_end": m["anomaly_end"], "anomaly_class": m["anomaly_class"], "ego": an.get("ego_involve"), "night": an.get("night")}
    vids = sorted(index)[:a.limit or None]; done = nbad = 0
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.zip,)) as ex:
        for i, (st, bad) in enumerate(ex.map(process, [(v, index[v]["num_frames"], a.out, a.size, a.min_free_gb * 1e9) for v in vids], chunksize=4)):
            done += st == "done"; nbad += bad
            if i % 500 == 0:
                print(f"{i}/{len(vids)} videos, {time.time()-t0:.0f}s", flush=True)
    if not a.limit:
        json.dump({"size": a.size, "storage": "jpeg q95 4:4:4", "source_frames": os.path.abspath(a.zip),
                   "label_source": "annotations/*.json labels[].accident_id>0", "videos": index}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"{len(vids)} videos ({done} built), bad frames {nbad}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
