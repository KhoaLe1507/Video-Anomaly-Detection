#!/usr/bin/env bash
# Runs ON the Colab VM: save the local 128x128 cache to Drive as one tar (restored by bootstrap.sh next sessions).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
DRIVE=/content/drive/MyDrive/VAD
[ -d /content/drive/MyDrive ] || { echo "Drive not mounted: run 'colab drivemount -s vad' from WSL"; exit 1; }
[ -f data/DoTA/.cache_ready ] || { echo "no complete local cache (data/DoTA/.cache_ready missing)"; exit 1; }
mkdir -p "$DRIVE/data"
echo "writing $DRIVE/data/cache_128.tar ($(du -sh data/DoTA/cache_128 | cut -f1)) ..."; t0=$(date +%s)
tar -cf "$DRIVE/data/cache_128.tar.part" -C data/DoTA cache_128
mv -f "$DRIVE/data/cache_128.tar.part" "$DRIVE/data/cache_128.tar"
ls -lh "$DRIVE/data/cache_128.tar"; echo "saved in $(( $(date +%s) - t0 ))s"
