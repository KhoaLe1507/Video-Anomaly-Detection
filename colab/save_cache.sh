#!/usr/bin/env bash
# Runs ON the Colab VM: save the local 128x128 cache to Drive as one tar (restored by bootstrap.sh next sessions).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
DRIVE=/content/drive/MyDrive/VAD
[ -d /content/drive/MyDrive ] || { echo "Drive not mounted: run 'colab drivemount -s vad' from WSL"; exit 1; }
SIZE=${SIZE:-128}; C=cache_$SIZE
[ -f data/DoTA/$C/index.json ] || { echo "no complete local cache (data/DoTA/$C/index.json missing)"; exit 1; }
mkdir -p "$DRIVE/data"
echo "writing $DRIVE/data/$C.tar ($(du -sh data/DoTA/$C | cut -f1)) ..."; t0=$(date +%s)
tar -cf "$DRIVE/data/$C.tar.part" -C data/DoTA $C
mv -f "$DRIVE/data/$C.tar.part" "$DRIVE/data/$C.tar"
ls -lh "$DRIVE/data/$C.tar"; echo "saved in $(( $(date +%s) - t0 ))s"
