#!/usr/bin/env python
"""Build a resized uint8 frame cache for the 4,677 official DoTA videos.

For each video: frames 0..len(labels)-1 (official per-frame labels; unannotated tail frames and the
203 unannotated extra folders are ignored) are decoded, resized (full frame, no crop) to SxS and
stored as  <cache>/<video_id>.npy  with shape [T, S, S, 3] uint8.
An index file <cache>/index.json holds per-video labels, subset and metadata.

Resumable: a video is skipped if its .npy exists with the expected shape.
Usage: python tools/build_cache.py --frames data/DoTA/dota/frames --anno data/DoTA/dataset \
          --out data/DoTA/cache_128 --size 128 --workers 30
       or, without extracting the dataset: --zip data/DoTA/raw/dota-dataset.zip instead of --frames
"""
import argparse, io, json, os, shutil, time, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image


ZIP = None


def open_zip(path):
    global ZIP
    ZIP = zipfile.ZipFile(path) if path else None


def load_video_anno(anno_dir, vid):
    a = json.load(open(os.path.join(anno_dir, "annotations", vid + ".json")))
    labels = [int(l["accident_id"] > 0) for l in a["labels"]]
    fids = [l["frame_id"] for l in a["labels"]]
    assert fids == list(range(len(labels))), f"{vid}: non-contiguous frame ids"
    return labels, a


def process(args):
    vid, n, frames_dir, out_dir, size = args
    out = os.path.join(out_dir, vid + ".npy")
    if os.path.exists(out):
        try:
            arr = np.load(out, mmap_mode="r")
            if arr.shape == (n, size, size, 3):
                return vid, "skip", 0
        except Exception:
            pass
    if shutil.disk_usage(out_dir).free < 5e9:
        raise RuntimeError("less than 5 GB of free disk space: stopped")
    buf = np.empty((n, size, size, 3), np.uint8)
    bad = 0
    for t in range(n):
        p = os.path.join(frames_dir, vid, "images", f"{t:06d}.jpg")
        try:
            with Image.open(p if ZIP is None else io.BytesIO(ZIP.read(f"dota/frames/{vid}/images/{t:06d}.jpg"))) as im:
                im.draft("RGB", (size * 2, size * 2))  # fast JPEG DCT downscale, then high-quality resize
                buf[t] = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
        except Exception:
            bad += 1  # corrupted frame -> repeat previous frame (validated set has 0 such frames)
            buf[t] = buf[t - 1] if t > 0 else 0
    tmp = out + ".tmp.npy"
    np.save(tmp, buf); os.replace(tmp, out)
    return vid, "done", bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/DoTA/dota/frames")
    ap.add_argument("--zip", help="read the frames from this archive")
    ap.add_argument("--anno", default="data/DoTA/dataset")
    ap.add_argument("--out", default="data/DoTA/cache_128")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    meta = {**json.load(open(os.path.join(a.anno, "metadata_train.json"))),
            **json.load(open(os.path.join(a.anno, "metadata_val.json")))}
    index = {}
    for vid, m in meta.items():
        labels, an = load_video_anno(a.anno, vid)
        index[vid] = {"subset": m["subset"], "num_frames": len(labels), "labels": labels,
                      "anomaly_start": m["anomaly_start"], "anomaly_end": m["anomaly_end"],
                      "anomaly_class": m["anomaly_class"], "ego": an.get("ego_involve"), "night": an.get("night")}
    jobs = [(v, index[v]["num_frames"], a.frames, a.out, a.size) for v in sorted(index)]
    nbad = 0; done = 0
    with ProcessPoolExecutor(a.workers, initializer=open_zip, initargs=(a.zip,)) as ex:
        for i, (vid, st, bad) in enumerate(ex.map(process, jobs, chunksize=4)):
            nbad += bad; done += st == "done"
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} videos, {time.time()-t0:.0f}s", flush=True)
    json.dump({"size": a.size, "source_frames": os.path.abspath(a.zip or a.frames), "label_source": "annotations/*.json labels[].accident_id>0",
               "videos": index}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"cache complete: {len(jobs)} videos ({done} built), {sum(v['num_frames'] for v in index.values())} frames, "
          f"bad frames {nbad}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
