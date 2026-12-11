#!/usr/bin/env bash
# Runs ON the Colab VM, first time only (run inside tmux):
#   tmux new -s data 'bash colab/setup_data.sh 2>&1 | tee data_setup.log'
# Kaggle download (~59 GB) -> CRC verify -> extract -> delete zip -> 128x128 cache (~22 GB)
# -> save cache as one tar on Drive (VAD/data/cache_128.tar). Later sessions only restore that tar (bootstrap.sh).
# Options:  VALIDATE=1  also run tools/validate_dota.py (decodes every JPEG; manifest goes to Drive)
#           KEEP_FRAMES=1  keep the extracted JPEG frames after the cache is built
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DRIVE=/content/drive/MyDrive/VAD
cd "$REPO"
W=$(nproc)

[ -d /content/drive/MyDrive ] || { echo "Drive not mounted: run 'colab drivemount -s vad' from WSL first"; exit 1; }

# Kaggle credentials: /root/.kaggle (uploaded by up.sh) or Drive VAD/secrets/
if ! ls /root/.kaggle/kaggle.json /root/.kaggle/access_token >/dev/null 2>&1; then
  for f in kaggle.json access_token; do
    [ -f "$DRIVE/secrets/$f" ] && mkdir -p /root/.kaggle && cp "$DRIVE/secrets/$f" /root/.kaggle/ && chmod 600 /root/.kaggle/$f
  done
fi
ls /root/.kaggle/kaggle.json /root/.kaggle/access_token 2>/dev/null || { echo "No Kaggle token (put kaggle.json in ~/.kaggle on your PC, or in Drive VAD/secrets/)"; exit 1; }

pip install -q -U "kaggle>=1.7.4"   # new-style tokens (~/.kaggle/access_token) need a recent client
python -c "import kaggle" && echo "kaggle client ok"

df -h /content | tail -1
echo "== download + verify + extract (resumable)"
python tools/download_dota.py --root data/DoTA

if [ -f data/DoTA/.extract_done ] && [ -f data/DoTA/raw/dota-dataset.zip ]; then
  echo "== removing zip to free ~59 GB"; rm -f data/DoTA/raw/dota-dataset.zip
fi

if [ "${VALIDATE:-0}" = 1 ]; then
  echo "== validate vs official annotations"
  mkdir -p "$DRIVE/outputs/dataset_validation"
  python tools/validate_dota.py --frames data/DoTA/dota/frames --official data/DoTA/dataset \
    --mirror-anno data/DoTA/dota-anno/annotations --out "$DRIVE/outputs/dataset_validation/dataset_manifest.json" --workers "$W"
fi

echo "== build 128x128 cache ($W workers)"
python tools/build_cache.py --frames data/DoTA/dota/frames --anno data/DoTA/dataset --out data/DoTA/cache_128 --size 128 --workers "$W"
touch data/DoTA/.cache_ready

echo "== save cache to Drive"
mkdir -p "$DRIVE/data"
tar -cf "$DRIVE/data/cache_128.tar.part" -C data/DoTA cache_128
mv -f "$DRIVE/data/cache_128.tar.part" "$DRIVE/data/cache_128.tar"
ls -lh "$DRIVE/data/cache_128.tar"

if [ "${KEEP_FRAMES:-0}" != 1 ]; then
  echo "== removing extracted JPEG frames (cache is all training needs)"; rm -rf data/DoTA/dota
fi
df -h /content | tail -1
echo "DATA SETUP DONE"
