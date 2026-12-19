#!/usr/bin/env bash
# Runs ON the Colab VM: save the local 128x128 cache to Drive as one tar (restored by bootstrap.sh next sessions).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
DRIVE=/content/drive/MyDrive/VAD
[ -d /content/drive/MyDrive ] || { echo "Drive not mounted: run 'colab drivemount -s vad' from WSL"; exit 1; }
SIZE=${SIZE:-128}; C=cache_$SIZE
[ -f data/DoTA/$C/index.json ] || { echo "no complete local cache (data/DoTA/$C/index.json missing)"; exit 1; }
mkdir -p "$DRIVE/data"
if [ "${SHARDS:-1}" -gt 1 ]; then   # cache_256.0of4.tar ...: restored in parallel by bootstrap.sh; finished shards are skipped
  for k in $(seq 0 $((SHARDS - 1))); do
    out="$DRIVE/data/$C.${k}of$SHARDS.tar"; t0=$(date +%s)
    [ -f "$out" ] && { echo "already there: $out"; continue; }
    (cd data/DoTA && ls "$C" | grep -v '\.tmp' | sort | awk -v n="$SHARDS" -v k="$k" -v c="$C" 'NR % n == k {print c "/" $0}') > "/tmp/shard_$k.txt"
    tar -cf "$out.part" -C data/DoTA -T "/tmp/shard_$k.txt"
    mv -f "$out.part" "$out"; echo "$(ls -l "$out") | $(wc -l < "/tmp/shard_$k.txt") files in $(( $(date +%s) - t0 ))s"
  done
  exit 0
fi
echo "writing $DRIVE/data/$C.tar ($(du -sh data/DoTA/$C | cut -f1)) ..."; t0=$(date +%s)
tar -cf "$DRIVE/data/$C.tar.part" -C data/DoTA $C
mv -f "$DRIVE/data/$C.tar.part" "$DRIVE/data/$C.tar"
ls -lh "$DRIVE/data/$C.tar"; echo "saved in $(( $(date +%s) - t0 ))s"
