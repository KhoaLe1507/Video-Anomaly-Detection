#!/usr/bin/env bash
# Runs ON a Colab CPU VM, once:  python colab/run_in_kernel.py colab/setup_cache256.sh cache256.log   (releases the VM itself)
# Raw zip on Drive -> frames -> 256x256 cache (about 94 GB) -> Drive VAD/data/cache_256.{0..3}of4.tar. The log is copied to VAD/data/logs.
set -euo pipefail
cd "$(dirname "$0")/.."
D=/content/drive/MyDrive/VAD/data
trap 'rc=$?; mkdir -p $D/logs; echo "CACHE256 rc=$rc"; cp cache256.log $D/logs/cache256.log || true' EXIT
[ -f $D/raw/dota-dataset.zip.done ] || { echo "raw zip missing on Drive"; exit 1; }
free() { df --output=avail --block-size=1G "$1" | tail -1 | tr -d ' '; }
have=$(du -c --block-size=1G $D/cache_256.*of4.tar 2>/dev/null | tail -1 | cut -f1 || true)
echo "free: Drive $(free /content/drive/MyDrive) GiB (shards already there: ${have:-0}), VM disk $(free /content) GiB"
[ $(( $(free /content/drive/MyDrive) + ${have:-0} )) -ge 90 ] || { echo "NOT ENOUGH DRIVE SPACE: 88 GiB needed"; exit 1; }
[ "$(free /content)" -ge 150 ] || { echo "NOT ENOUGH VM DISK: about 150 GiB needed"; exit 1; }
SIZE=256 SHARDS=4 AUTO_STOP=0 bash colab/setup_data.sh
python tools/check_cache.py data/DoTA/cache_256
ls -l $D/cache_256.*
echo "CACHE256 OK"
