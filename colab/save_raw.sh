#!/usr/bin/env bash
# Runs ON the Colab VM: keep a copy of the raw Kaggle zip (~55 GB, all 10 FPS frames + annotations) on Drive,
# so caches at other resolutions can be rebuilt without Kaggle (the official DoTA links are already dead).
# Safe to start while setup_data.sh runs: waits for the download, pins the zip with a hard link (setup_data.sh
# deletes it after extraction), and holds stop_self.py (via /content/.hold_vm) until the copy is on Drive.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
DRIVE=/content/drive/MyDrive/VAD
ZIP=data/DoTA/raw/dota-dataset.zip
PIN=/content/dota-dataset.zip.pin
DST="$DRIVE/data/raw/dota-dataset.zip"

[ -d /content/drive/MyDrive ] || { echo "Drive not mounted"; exit 1; }
[ -f "$DST" ] && { echo "already on Drive: $(ls -lh "$DST")"; exit 0; }
touch /content/.hold_vm
trap 'rm -f /content/.hold_vm' EXIT

if [ ! -f "$PIN" ]; then
  echo "waiting for the download to finish ($ZIP.done) ..."
  while [ ! -f "$ZIP.done" ]; do sleep 15; done
  ln "$ZIP" "$PIN"
  echo "pinned zip: $(ls -lh "$PIN")"
fi
mkdir -p "$DRIVE/data/raw"
echo "copying to Drive ..."; t0=$(date +%s)
cp "$PIN" "$DST.part" && mv -f "$DST.part" "$DST"
cp data/DoTA/raw/dota-dataset.zip.done "$DRIVE/data/raw/" 2>/dev/null || true
ls -lh "$DST"; echo "copied in $(( $(date +%s) - t0 ))s"
rm -f "$PIN"
echo "RAW SAVED"
