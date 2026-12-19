#!/usr/bin/env bash
# Runs ON the Colab VM, first time only (run inside tmux):
#   tmux new -s data 'bash colab/setup_data.sh 2>&1 | tee data_setup.log'
# Raw zip (~55 GB): from Drive VAD/data/raw/ if saved there, else Kaggle (+ saved to Drive by save_raw.sh)
# -> CRC verify -> extract -> delete zip -> 128x128 cache (~22 GB) -> save cache as one tar on Drive
# (VAD/data/cache_128.tar). Later sessions only restore that tar (bootstrap.sh).
# Other resolution:  SIZE=224 bash colab/setup_data.sh   (cache_224 / cache_224.tar)
# Options:  VALIDATE=1  also run tools/validate_dota.py (decodes every JPEG; manifest goes to Drive)
#           KEEP_FRAMES=1  keep the extracted JPEG frames after the cache is built
#           AUTO_STOP=0    keep the VM after success (default: release it once the cache is safely on Drive)
# Run it on a cheap CPU VM (GPU=CPU HIGHMEM=1 bash colab/up.sh): no GPU is needed here.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DRIVE=/content/drive/MyDrive/VAD
cd "$REPO"
W=$(nproc)
SIZE=${SIZE:-128}
RAW_ON_DRIVE=0
if [ -f "$DRIVE/data/raw/dota-dataset.zip" ] && [ -f "$DRIVE/data/raw/dota-dataset.zip.done" ]; then
  RAW_ON_DRIVE=1
  if [ ! -f data/DoTA/raw/dota-dataset.zip.done ] && [ ! -f data/DoTA/.extract_done ]; then
    echo "== raw zip found on Drive: copying it instead of downloading from Kaggle"
    mkdir -p data/DoTA/raw
    cp "$DRIVE/data/raw/dota-dataset.zip" data/DoTA/raw/
    cp "$DRIVE/data/raw/dota-dataset.zip.done" data/DoTA/raw/
  fi
fi

[ -d /content/drive/MyDrive ] || echo "WARNING: Drive not mounted -- cache stays on local SSD; run colab/save_cache.sh once Drive is mounted"

# Kaggle credentials: /root/.kaggle (uploaded by up.sh) or Drive VAD/secrets/
has_token() { [ -f /root/.kaggle/kaggle.json ] || [ -f /root/.kaggle/access_token ]; }
if ! has_token; then
  for f in kaggle.json access_token; do
    [ -f "$DRIVE/secrets/$f" ] && mkdir -p /root/.kaggle && cp "$DRIVE/secrets/$f" /root/.kaggle/ && chmod 600 /root/.kaggle/$f
  done
fi
[ "$RAW_ON_DRIVE" = 1 ] || has_token || { echo "No Kaggle token (put kaggle.json in ~/.kaggle on your PC, or in Drive VAD/secrets/)"; exit 1; }

pip install -q -U "kaggle>=1.7.4"   # new-style tokens (~/.kaggle/access_token) need a recent client
python -c "import kaggle" && echo "kaggle client ok"

df -h /content | tail -1
echo "== download + verify + extract (resumable)"
if [ "$RAW_ON_DRIVE" = 0 ] && [ -d /content/drive/MyDrive ]; then
  tmux new-session -d -s raw "bash colab/save_raw.sh 2>&1 | tee raw_save.log"   # keep the zip on Drive too
fi
python tools/download_dota.py --root data/DoTA

if [ -f data/DoTA/.extract_done ] && [ -f data/DoTA/raw/dota-dataset.zip ]; then
  echo "== removing zip to free ~59 GB"; rm -f data/DoTA/raw/dota-dataset.zip
fi

if [ "${VALIDATE:-0}" = 1 ]; then
  echo "== validate vs official annotations"
  mkdir -p outputs/dataset_validation
  python tools/validate_dota.py --frames data/DoTA/dota/frames --official data/DoTA/dataset \
    --mirror-anno data/DoTA/dota-anno/annotations --out outputs/dataset_validation/dataset_manifest.json --workers "$W"
fi

echo "== build ${SIZE}x${SIZE} cache ($W workers)"
python tools/build_cache.py --frames data/DoTA/dota/frames --anno data/DoTA/dataset --out data/DoTA/cache_$SIZE --size "$SIZE" --workers "$W"
[ "$SIZE" = 128 ] && touch data/DoTA/.cache_ready

if [ "$SIZE" != 128 ] && [ "${KEEP_FRAMES:-0}" != 1 ]; then   # a larger cache and its Drive upload buffer need the space
  echo "== removing extracted JPEG frames before saving"; rm -rf data/DoTA/dota
fi
SAVED=0
if [ -d /content/drive/MyDrive ]; then SIZE=$SIZE bash colab/save_cache.sh && SAVED=1
else echo "!! Drive not mounted: cache NOT saved. Mount Drive, then: bash colab/save_cache.sh"; fi

if [ "${KEEP_FRAMES:-0}" != 1 ]; then
  echo "== removing extracted JPEG frames (cache is all training needs)"; rm -rf data/DoTA/dota
fi
df -h /content | tail -1
echo "DATA SETUP DONE"
if [ "$SAVED" = 1 ] && [ "${AUTO_STOP:-1}" = 1 ]; then python colab/stop_self.py; fi
