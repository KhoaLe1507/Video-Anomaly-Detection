#!/usr/bin/env python
"""Resumable DoTA downloader.

Source priority (see outputs/r2plus1d_scratch/reports/dataset_blocker.md):
  1. Official Google Drive release (MoonBlvd/Detection-of-Traffic-Anomaly) -- probed first;
     all links returned HTTP 404 on 2026-11-20.
  2. Kaggle mirror `uom200399g/dota-dataset` (third-party re-upload of the official
     extracted 10 FPS frames + annotations, 58,958,710,595 bytes, updated 2024-12-19).

Features: existing-data check, disk-space check, resumable HTTP-Range download
(Kaggle client validates ETag before appending), outer retries with exponential
backoff, zip structural + CRC verification, extraction with a completion marker.
Nothing is re-downloaded or re-extracted once its marker exists.

Usage:
  python tools/download_dota.py --root data/DoTA            # download + verify + extract
  python tools/download_dota.py --root data/DoTA --stage download
"""
import argparse, json, logging, os, shutil, sys, time, zipfile, urllib.request

KAGGLE_DATASET = "uom200399g/dota-dataset"
EXPECTED_ZIP_BYTES = 58_958_710_595          # Kaggle-reported dataset size (sum of files)
OFFICIAL_DRIVE_IDS = ["1RQp4hOP9X7TW6S3_vbqZvFSkrbbFzrRj"]   # 55GB frames, official README

log = logging.getLogger("dota_dl")


def setup_logging(root):
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(os.path.join(root, "logs", "download.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); log.addHandler(h)


def official_available():
    for fid in OFFICIAL_DRIVE_IDS:
        try:
            r = urllib.request.urlopen(f"https://drive.google.com/file/d/{fid}/view", timeout=30)
            if r.status == 200:
                return True
        except Exception as e:
            log.info(f"official Drive {fid}: {e}")
    return False


def frames_ready(root):
    return os.path.exists(os.path.join(root, ".extract_done"))


def check_disk(root, need_bytes):
    free = shutil.disk_usage(root).free
    log.info(f"free disk at {root}: {free/1e9:.1f} GB, need ~{need_bytes/1e9:.1f} GB")
    if free < need_bytes:
        log.error("INSUFFICIENT DISK SPACE -- aborting without touching existing files")
        sys.exit(2)


def download(root, max_rounds=30, extract_too=True):
    raw = os.path.join(root, "raw"); os.makedirs(raw, exist_ok=True)
    zpath = os.path.join(raw, KAGGLE_DATASET.split("/")[1] + ".zip")
    done = zpath + ".done"
    if os.path.exists(done):
        log.info(f"download already complete: {zpath}"); return zpath
    from kaggle.api.kaggle_api_extended import KaggleApi      # only here: importing kaggle already needs a token
    have = os.path.getsize(zpath) if os.path.exists(zpath) else 0
    check_disk(root, max(0, EXPECTED_ZIP_BYTES - have) + (EXPECTED_ZIP_BYTES if extract_too else 0) + 5e9)  # zip remainder + extraction
    api = KaggleApi(); api.authenticate()
    for rnd in range(max_rounds):
        try:
            log.info(f"download round {rnd}: {KAGGLE_DATASET} -> {zpath} (have {have/1e9:.2f} GB)")
            # force=False -> Kaggle client resumes a validated partial via HTTP Range
            api.dataset_download_files(KAGGLE_DATASET, path=raw, force=False, quiet=False, unzip=False)
            if zipfile.is_zipfile(zpath):
                open(done, "w").write(json.dumps({"bytes": os.path.getsize(zpath), "time": time.time()}))
                log.info(f"download complete: {os.path.getsize(zpath)} bytes"); return zpath
            log.warning("downloaded file is not a valid zip yet; retrying")
        except Exception as e:
            have = os.path.getsize(zpath) if os.path.exists(zpath) else 0
            wait = min(600, 10 * 2 ** rnd)
            log.warning(f"round {rnd} failed ({type(e).__name__}: {str(e)[:200]}); have {have/1e9:.2f} GB; retry in {wait}s")
            time.sleep(wait)
    log.error("download failed after all retries"); sys.exit(1)


def verify_zip(zpath):
    marker = zpath + ".crc_ok"
    if os.path.exists(marker):
        log.info("zip CRC already verified"); return
    log.info("verifying zip central directory + CRC of every member (reads whole archive)")
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        n = len(z.infolist())
    if bad:
        log.error(f"CORRUPTED member in archive: {bad} -- delete {zpath}* and re-run"); sys.exit(3)
    open(marker, "w").write(json.dumps({"members": n}))
    log.info(f"zip OK: {n} members, all CRCs valid")


def extract(zpath, root):
    if frames_ready(root):
        log.info("already extracted"); return
    log.info(f"extracting {zpath} -> {root}")
    with zipfile.ZipFile(zpath) as z:
        members = z.infolist()
        for i, m in enumerate(members):
            dst = os.path.join(root, m.filename)
            if os.path.exists(dst) and os.path.getsize(dst) == m.file_size:
                continue  # resume-safe extraction
            z.extract(m, root)
            if i % 50000 == 0:
                log.info(f"extracted {i}/{len(members)}")
    open(os.path.join(root, ".extract_done"), "w").write(json.dumps({"members": len(members), "time": time.time()}))
    log.info("extraction complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DoTA")
    ap.add_argument("--stage", choices=["all", "download", "verify", "extract"], default="all")
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True); setup_logging(a.root)
    if frames_ready(a.root) and a.stage == "all":
        log.info("DoTA frames already present (marker found); nothing to do"); return
    if official_available():
        log.warning("Official Drive link responded 200 -- prefer it; this script currently implements the Kaggle mirror path")
    else:
        log.info("official Google Drive release unavailable (404); using Kaggle mirror")
    zpath = download(a.root, extract_too=a.stage in ("all", "extract"))
    if a.stage in ("all", "verify"): verify_zip(zpath)
    if a.stage in ("all", "extract"): extract(zpath, a.root)


if __name__ == "__main__":
    main()
