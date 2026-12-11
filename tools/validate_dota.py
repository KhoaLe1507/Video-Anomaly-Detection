#!/usr/bin/env python
"""Validate an extracted DoTA copy against the OFFICIAL annotations/metadata/splits
shipped in the MoonBlvd/Detection-of-Traffic-Anomaly git repo (data/DoTA/dataset/).

Checks
  * every official video id has a frame folder, and no extra folders exist
  * each folder contains exactly frames 000000.jpg .. (num_frames-1).jpg
  * every JPEG fully decodes (PIL load), resolution recorded
  * zero-byte / unreadable frames
  * mirror annotation JSONs are byte-identical (sha256) to the official ones
  * train/test split sizes and disjointness, anomaly boundary sanity
Writes a permanent manifest (JSON) + per-video CSV.

Usage: python tools/validate_dota.py --frames data/DoTA/dota/frames \
          --official data/DoTA/dataset --mirror-anno data/DoTA/dota-anno/annotations \
          --out outputs/r2plus1d_scratch/dataset_manifest.json --workers 30
"""
import argparse, collections, csv, hashlib, json, os, re, time
from concurrent.futures import ProcessPoolExecutor
from PIL import Image


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_video(args):
    vdir, n_expected = args
    img = os.path.join(vdir, "images")
    res = {"exists": os.path.isdir(img), "n_files": 0, "missing": [], "extra": [], "zero": [], "corrupt": [],
           "sizes": collections.Counter(), "bytes": 0, "sha": hashlib.sha256()}
    if not res["exists"]:
        res["missing"] = list(range(n_expected)); res["sha"] = None; res["sizes"] = {}; return res
    names = sorted(os.listdir(img)); res["n_files"] = len(names)
    ids = {}
    for nm in names:
        m = re.fullmatch(r"(\d{6})\.jpg", nm)
        if not m: res["extra"].append(nm); continue
        ids[int(m[1])] = nm
    res["missing"] = [i for i in range(n_expected) if i not in ids]
    res["extra"] += [ids[i] for i in ids if i >= n_expected]
    for i in sorted(ids):
        p = os.path.join(img, ids[i]); sz = os.path.getsize(p); res["bytes"] += sz
        if sz == 0: res["zero"].append(ids[i]); continue
        with open(p, "rb") as f: data = f.read()
        res["sha"].update(ids[i].encode()); res["sha"].update(hashlib.sha256(data).digest())
        try:
            with Image.open(p) as im:
                im.load(); res["sizes"][im.size] += 1
        except Exception as e:
            res["corrupt"].append(f"{ids[i]}: {e}")
    res["sha"] = res["sha"].hexdigest(); res["sizes"] = {f"{w}x{h}": c for (w, h), c in res["sizes"].items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--official", required=True)
    ap.add_argument("--mirror-anno", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--source", default="Kaggle mirror uom200399g/dota-dataset (third-party re-upload of official 10FPS frames)")
    a = ap.parse_args(); t0 = time.time()
    O = a.official
    mt = json.load(open(os.path.join(O, "metadata_train.json"))); mv = json.load(open(os.path.join(O, "metadata_val.json")))
    meta = {**mt, **mv}
    tr = [l.strip() for l in open(os.path.join(O, "train_split.txt")) if l.strip()]
    te = [l.strip() for l in open(os.path.join(O, "val_split.txt")) if l.strip()]
    rep = {"source": a.source, "official_reference": "github.com/MoonBlvd/Detection-of-Traffic-Anomaly dataset/ (annotations zip, metadata_*.json, *_split.txt)",
           "frames_dir": os.path.abspath(a.frames), "validated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # split / metadata consistency
    rep["split"] = {"train": len(tr), "test": len(te), "train_unique": len(set(tr)), "test_unique": len(set(te)),
                    "overlap": len(set(tr) & set(te)), "meta_train": len(mt), "meta_test": len(mv),
                    "split_equals_metadata": set(tr) == set(mt) and set(te) == set(mv)}
    bad_bounds = [v for v, m in meta.items() if not (0 <= m["anomaly_start"] <= m["anomaly_end"] <= m["num_frames"])]
    rep["annotations"] = {"videos": len(meta), "expected_frames": sum(m["num_frames"] for m in meta.values()),
                          "anomaly_frames": sum(m["anomaly_end"] - m["anomaly_start"] for m in meta.values()),
                          "videos_with_invalid_anomaly_bounds": bad_bounds,
                          "num_frames_equals_end_minus_start_plus1": sum(m["num_frames"] == m["video_end"] - m["video_start"] + 1 for m in meta.values()),
                          "classes": collections.Counter(m["anomaly_class"] for m in meta.values()).most_common()}

    # folders
    present = set(os.listdir(a.frames))
    rep["folders"] = {"present": len(present), "missing_official": sorted(set(meta) - present),
                      "extra_not_official": sorted(present - set(meta))}

    # per-video frame check (parallel)
    vids = sorted(meta)
    with ProcessPoolExecutor(a.workers) as ex:
        results = dict(zip(vids, ex.map(check_video, [(os.path.join(a.frames, v), meta[v]["num_frames"]) for v in vids], chunksize=8)))
    sizes = collections.Counter()
    for r in results.values():
        sizes.update(r["sizes"])
    agg = {"frames_found": sum(r["n_files"] for r in results.values()),
           "videos_complete": sum(1 for r in results.values() if r["exists"] and not r["missing"] and not r["extra"] and not r["zero"] and not r["corrupt"]),
           "videos_missing_frames": {v: len(r["missing"]) for v, r in results.items() if r["missing"]},
           "videos_extra_files": {v: r["extra"][:5] for v, r in results.items() if r["extra"]},
           "zero_byte_frames": {v: r["zero"] for v, r in results.items() if r["zero"]},
           "corrupt_frames": {v: r["corrupt"] for v, r in results.items() if r["corrupt"]},
           "resolutions": dict(sizes), "total_bytes": sum(r["bytes"] for r in results.values())}
    rep["frames"] = agg

    # annotation byte-identity
    if a.mirror_anno and os.path.isdir(a.mirror_anno):
        oa = os.path.join(O, "annotations"); diff, miss = [], []
        for v in vids:
            p1, p2 = os.path.join(oa, v + ".json"), os.path.join(a.mirror_anno, v + ".json")
            if not os.path.exists(p2): miss.append(v); continue
            if sha256(p1) != sha256(p2): diff.append(v)
        extra = sorted(set(f[:-5] for f in os.listdir(a.mirror_anno) if f.endswith(".json")) - set(vids))
        rep["mirror_annotations"] = {"identical": len(vids) - len(diff) - len(miss), "different": diff, "missing": miss, "extra": extra}

    rep["verdict"] = {
        "all_official_videos_present": not rep["folders"]["missing_official"],
        "no_extra_videos": not rep["folders"]["extra_not_official"],
        "frame_count_exact_match": agg["frames_found"] == rep["annotations"]["expected_frames"] and not agg["videos_missing_frames"] and not agg["videos_extra_files"],
        "all_frames_decodable": not agg["zero_byte_frames"] and not agg["corrupt_frames"],
        "annotations_byte_identical": (rep.get("mirror_annotations", {}).get("identical") == len(vids)) if a.mirror_anno else None,
        "note": "No official per-frame checksums exist for DoTA, so pixel-level identity with the authors' "
                "Drive archive cannot be proven; structure, counts, annotations and decodability are verified.",
    }
    rep["per_video_csv"] = os.path.splitext(a.out)[0] + "_videos.csv"
    rep["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(rep["per_video_csv"], "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video_id", "subset", "num_frames_expected", "files_found", "missing", "extra", "zero", "corrupt", "bytes", "frames_sha256"])
        for v in vids:
            r = results[v]; w.writerow([v, meta[v]["subset"], meta[v]["num_frames"], r["n_files"], len(r["missing"]), len(r["extra"]), len(r["zero"]), len(r["corrupt"]), r["bytes"], r["sha"]])
    json.dump(rep, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: rep[k] for k in ("split", "folders", "verdict")}, indent=1)[:4000])
    print({k: (v if not isinstance(v, dict) or len(v) < 10 else f"{len(v)} entries") for k, v in agg.items()})


if __name__ == "__main__":
    main()
