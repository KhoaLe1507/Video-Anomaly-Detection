#!/usr/bin/env python
"""Checks of the 256 px data of the 224 px runs that need more than file sizes. Runs on the Colab CPU VM (colab/setup_data224.sh).

  python tools/verify_224.py dota <folder with cache_256.*of4.tar and cache_128.tar>
      every video there and whole; labels = official annotations; official split = train + val / test, no overlap;
      30 videos of all splits, shrunk to 128 px, against the 128 px cache of the 112 px runs (right frames in the right order)
  python tools/verify_224.py dada          source frames identical to the 128 px test clips, labels = Simple-TAD's (build_report.json)
"""
import glob, io, json, os, random, sys, tarfile

import numpy as np
from PIL import Image

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from build_cache import load_video_anno
import data_manifest

OFFICIAL, SPLITS, bad = "data/DoTA/dataset", "outputs/time_vad_scratch/splits", []


def say(ok, text):
    print("ok  " if ok else "FAIL", text, flush=True)
    if not ok:
        bad.append(text)


def dota(d):
    where, index = {}, None
    shards = sorted(glob.glob(f"{d}/cache_256.*of4.tar")); say(len(shards) == 4, f"{len(shards)} of 4 shards")
    tars = [tarfile.open(f) for f in shards]
    for t in tars:
        for m in t:                                                  # headers only
            where[m.name.split("/")[-1]] = (t, m)
    index = json.load(where["index.json"][0].extractfile(where["index.json"][1]))["videos"]
    cut = [v for v, m in index.items() if v + ".npy" not in where or where[v + ".npy"][1].size != m["num_frames"] * 256 * 256 * 3 + 128]
    say(len(index) == 4677 and not cut, f"{len(index)} videos of 4677, {sum(m['num_frames'] for m in index.values())} frames, {len(cut)} missing or cut {cut[:5]}")
    wrong = [v for v in index if list(index[v]["labels"]) != list(load_video_anno(OFFICIAL, v)[0])]
    say(not wrong, f"labels equal the official annotations, {len(wrong)} videos differ {wrong[:5]}")
    s = {k: open(f"{SPLITS}/{k}_videos.txt").read().split() for k in ("train", "val", "test")}
    o = {k: set(open(f"{OFFICIAL}/{k}_split.txt").read().split()) for k in ("train", "val")}
    say([len(set(s[k])) for k in s] == [2947, 328, 1402] and set(s["train"]) | set(s["val"]) == o["train"] and set(s["test"]) == o["val"]
        and not set(s["train"]) & set(s["val"]) and not o["train"] & o["val"] and set(index) == o["train"] | o["val"], "splits 2947 / 328 / 1402, official, without overlap")
    r = random.Random(0); want = {v + ".npy" for k in s for v in r.sample(sorted(s[k]), 10)}; old = {}
    with tarfile.open(f"{d}/cache_128.tar") as t:
        for m in t:
            n = m.name.split("/")[-1]
            if n in want:
                old[n] = np.load(io.BytesIO(t.extractfile(m).read()))
                if len(old) == len(want):
                    break
    worst, order = 0, 0
    for n, a in old.items():
        t, m = where[n]; b = np.load(io.BytesIO(t.extractfile(m).read())); assert len(a) == len(b), n
        for i in np.linspace(0, len(a) - 1, 8).astype(int):
            x = np.asarray(Image.fromarray(b[i]).resize((128, 128), Image.BOX)).astype(int); worst = max(worst, np.abs(x - a[i]).mean())
            q = max(0, i - 3), min(len(a), i + 4); e = [np.abs(x - a[j]).mean() for j in range(*q)]; order += e[i - q[0]] > min(e) + 1e-9
    say(len(old) == 30 and worst < 6 and order <= 5, f"{len(old)} videos against the 128 px cache: largest mean difference {worst:.2f} of 255, {order} of {8 * len(old)} frames closer to a neighbour")


def dada():
    d = "data/DADA2000/cache_256"; rep = json.load(open(d + "/build_report.json")); ix = json.load(open(d + "/index.json"))["videos"]
    want = {l.split("/")[-1][:-4]: l.split()[0] for l in data_manifest.unpack("dada.sha256.gz").splitlines() if l.endswith(".npy")}
    diff = [v for v in want if v not in ix or json.load(open(f"{d}/{v}.json")).get("sha128") != want[v]]
    say(len(ix) == len(want) == 1023 and not rep["missing"] and rep["frames"] == 276821, f"{len(ix)} test clips of 1023, {rep['frames']} frames, bad frames {rep['bad_frames']}")
    say(rep["test_videos_compared_with_simpletad"] == 1023 and not rep["test_videos_that_differ_from_simpletad"], "frame labels equal Simple-TAD's")
    say(not diff, f"source frames identical to the 128 px clips, {len(diff)} differ {diff[:5]}")


dota(sys.argv[2]) if sys.argv[1] == "dota" else dada()
print(f"VERIFY {sys.argv[1]}:", "OK" if not bad else f"{len(bad)} PROBLEMS"); sys.exit(bool(bad))
