#!/usr/bin/env python
"""Checksums of the frame caches, so that caches built again can be compared clip by clip with the ones the models were trained on.

  python tools/data_manifest.py write         data/ -> data_manifest/   (only when a cache is changed on purpose)
  python tools/data_manifest.py check [dota cap dada]     data/ against data_manifest/, exit code 1 if anything differs
  python tools/data_manifest.py restore-cap   puts the saved duplicate search and the clip list back into data/CAP (no GPU needed)
data_manifest/: <set>.sha256.gz = every .npy and small file; cap_*.json.gz = matches, sequences, index of build_cap_cache.py;
cap_clips.csv = for every stored CAP clip: used or the reason why not, the most similar DoTA and DADA clip and the scores.
"""
import argparse, csv, gzip, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = os.path.join(ROOT, "data_manifest")
SETS = {"dota": ("data/DoTA/cache_128", "data/DoTA/dataset"), "cap": ("data/CAP/frames_128", "data/CAP"), "dada": ("data/DADA2000/cache_128", "data/DADA2000/raw_anno")}
SMALL = {"dota": ["DoTA_annotations.zip", "metadata_train.json", "metadata_val.json", "train_split.txt", "val_split.txt"],
         "cap": ["metadata.json", "matches.json", "sequences.json", "index.json"], "dada": ["D2K.zip"]}
CAP = ("matches", "sequences", "index")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def digest(p):
    """index.json holds the absolute path of the archive it was built from: that field is left out."""
    if not p.endswith("cache_128/index.json"):
        return sha(p)
    d = json.load(open(p)); d.pop("source_frames", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def files(s):
    c, d = SETS[s]; e = (".npy", ".json") if s != "dota" else (".npy", "index.json")
    a = [f"{c}/{f}" for f in sorted(os.listdir(os.path.join(ROOT, c))) if f.endswith(e) and f != "build_report.json"] if os.path.isdir(os.path.join(ROOT, c)) else []
    return a + [f"{d}/{f}" for f in SMALL[s] if os.path.exists(os.path.join(ROOT, d, f))]


def hashes(fs):
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(fs, ex.map(lambda f: digest(os.path.join(ROOT, f)), fs)))


def gz(name, text):
    with open(os.path.join(M, name), "wb") as f, gzip.GzipFile("", "wb", 9, f, 0) as g:      # no name and time: same content, same file
        g.write(text.encode())


def unpack(name):
    return gzip.open(os.path.join(M, name), "rt").read()


def write():
    os.makedirs(M, exist_ok=True)
    for s in SETS:
        h = hashes(files(s)); assert h, f"{s}: nothing found"
        gz(f"{s}.sha256.gz", "".join(f"{v}  {k}\n" for k, v in h.items())); print(s, len(h), "files")
    for n in CAP:
        gz(f"cap_{n}.json.gz", open(os.path.join(ROOT, "data/CAP", n + ".json")).read())
    clips()


def clips():
    sys.path.insert(0, os.path.join(ROOT, "tools")); from build_cap_cache import is_copy, stride
    m, q, v = (json.loads(unpack(f"cap_{n}.json.gz")) for n in CAP); v = v["videos"]; n = {}
    with open(os.path.join(M, "cap_clips.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["clip", "decision", "fps"] + [f"{r}_{c}" for r in ("dota", "dada") for c in ("clip", "seq", "mean", "part")])
        for k in sorted(m):
            d = "used" if k in v else "copy" if is_copy(m[k], q[k]) else "unknown_fps" if stride(int(k.split("_")[1])) is None else "bad_annotation"; n[d] = n.get(d, 0) + 1
            row = [k, d, {3: 30, 1: 10, None: ""}[stride(int(k.split("_")[1]))]]
            for r in ("dota", "dada_test"):
                row += [q[k][r][1], q[k][r][0], m[k][r]["mean"]["score"], m[k][r]["part"]["score"]]
            w.writerow(row)
    print("cap_clips.csv", n)


def check(sets):
    bad = 0
    for s in sets:
        want = dict(reversed(l.split("  ", 1)) for l in unpack(f"{s}.sha256.gz").splitlines()); have = hashes(files(s))
        miss, diff, extra = sorted(set(want) - set(have)), sorted(k for k in want if k in have and have[k] != want[k]), sorted(set(have) - set(want))
        print(f"{s}: {len(want) - len(miss) - len(diff)}/{len(want)} identical, {len(miss)} missing, {len(diff)} different, {len(extra)} extra")
        for name, l in (("missing", miss), ("different", diff), ("extra", extra)):
            for k in l[:5]:
                print("  ", name, k)
        bad += len(miss) + len(diff) + len(extra)
    print("DATA OK" if not bad else "DATA DIFFERS"); return bool(bad)


def restore_cap():
    for n in CAP:
        p = os.path.join(ROOT, "data/CAP", n + ".json"); os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p + ".tmp", "w").write(unpack(f"cap_{n}.json.gz")); os.replace(p + ".tmp", p); print("restored", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["write", "check", "restore-cap"]); ap.add_argument("sets", nargs="*", default=[])
    a = ap.parse_args()
    sys.exit(write() if a.step == "write" else restore_cap() if a.step == "restore-cap" else check(a.sets or list(SETS)))
